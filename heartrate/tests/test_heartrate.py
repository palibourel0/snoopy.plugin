"""Heart rate plugin: peaks, polarity, T wave, gaps, noise, blocks (synthetic ECG)."""
import numpy as np
import pytest

from heartrate import detect as D

FS = 256.0


def ecg(dur, rr=2.0, sign=1, noise=0.02, t_wave=0.5, seed=0):
    rng = np.random.default_rng(seed)
    beats = np.cumsum(rr * (1 + 0.05 * rng.standard_normal(int(dur / rr) + 5)))
    beats = beats[beats < dur - 1]
    t = np.arange(int(dur * FS)) / FS
    x = noise * rng.standard_normal(len(t)) + 0.5 * np.sin(2 * np.pi * 0.1 * t)
    for b in beats:
        m = slice(max(0, int((b - 1) * FS)), int((b + 2) * FS))
        u = t[m] - b
        x[m] += np.exp(-0.5 * (u / 0.012) ** 2) + t_wave * np.exp(-0.5 * ((u - 0.35 * rr) / 0.06) ** 2)
    return sign * x, beats


class Chan:
    fs = FS

    def __init__(self, x):
        self.x = x

    def read_time(self, a, b):
        s0, s1 = int(np.floor(a * FS)), int(np.ceil(b * FS))
        return s0, self.x[s0:s1].astype(np.float32)


@pytest.mark.parametrize("sign", [1, -1])
def test_every_beat_across_blocks(sign):
    x, beats = ecg(1500, sign=sign)
    t, pol = D.run(Chan(x), 1500, D.Params())
    assert pol == sign and len(t) == len(beats)
    assert np.abs(t - beats).max() < 0.004
    bpm = D.rr_rate(t, D.Params())
    assert np.isfinite(bpm).all() and abs(np.median(bpm) - 30) < 1


def test_rat_rate():
    x, beats = ecg(120, rr=0.15, t_wave=0.2)
    p = D.Params(200, 600, *D.default_band(600))
    t, _ = D.run(Chan(x), 120, p)
    assert len(t) == len(beats) and abs(np.nanmedian(D.rr_rate(t, p)) - 400) < 8


def test_gap_and_noise_give_no_rate():
    x, _ = ecg(900)
    a, b = int(300 * FS), int(600 * FS)
    for piece in (np.nan, np.random.default_rng(1).standard_normal(b - a)):
        y = x.copy()
        y[a:b] = piece
        p = D.Params()
        t, _ = D.run(Chan(y), 900, p)
        hr = D.rate_channel(t, D.rr_rate(t, p), 900)
        assert np.isfinite(hr[int(340 * 4):int(560 * 4)]).mean() < 0.1
        assert np.isfinite(hr[40:int(250 * 4)]).mean() > 0.95


def test_empty_flat_and_bad_band():
    assert len(D.run(Chan(np.zeros(int(60 * FS))), 60, D.Params())[0]) == 0
    assert len(D.run(Chan(np.full(int(60 * FS), np.nan)), 60, D.Params())[0]) == 0
    with pytest.raises(ValueError):
        D.Params(low=50, high=30).check(FS)


@pytest.mark.parametrize("lo, hi", [(4, 90), (35, 200), (60, 600), (200, 600), (250, 850)])
def test_noise_alone_gives_no_rate(lo, hi):
    x = np.random.default_rng(2).standard_normal(int(600 * FS))
    p = D.Params(lo, hi, *D.default_band(hi))
    hr = D.rate_channel(t := D.run(Chan(x), 600, p)[0], D.rr_rate(t, p), 600)
    assert np.isfinite(hr).mean() < 0.1
