"""R peaks of an ECG channel and heart rate (no GUI).

1. band-pass filter around the QRS (removes drift, most of the T wave, 50 Hz);
2. local R amplitude: median, over several windows, of the largest deflection of each window;
   a window always contains several beats at the minimum rate;
3. peaks above a fraction of this amplitude, two beats never closer than the maximum rate allows;
4. heart rate = 60 / RR; RR outside the limits, or far from its neighbours, gives no rate (NaN).
The recording is read in blocks; the data are never modified.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

# filter proposed for a maximum heart rate: (up to bpm, low cut Hz, high cut Hz)
BANDS = ((250, 8, 30), (650, 15, 90), (float("inf"), 20, 120))
RATE_FS = 4.0              # sampling rate of the heart rate channel (Hz)
BLOCK = 600.0              # s read at a time
FAST_BPM = 400.0
MIN_SNR = 5.0              # R amplitude / background noise (robust SD) below which there is no ECG
QUALITY_N, QUALITY = 11, 0.8   # share of accepted RR among the 11 around, below which there is no rate


@dataclass
class Params:
    min_bpm: float = 4.0
    max_bpm: float = 90.0
    low: float = 8.0
    high: float = 30.0
    polarity: int = 0              # 0 automatic, 1 upwards, -1 downwards
    threshold: float = 0.55        # fraction of the local R amplitude

    @property
    def fast(self):
        """Small mammals, birds: the QRS fill so much of the signal that the background noise cannot be
        measured (no SNR criterion); beats are regular, so the RR criterion is stricter instead."""
        return self.max_bpm > FAST_BPM

    @property
    def max_change(self):
        """Relative difference with the neighbouring RR above which an RR is rejected."""
        return 0.2 if self.fast else 0.4

    def to_dict(self):
        return asdict(self)

    def check(self, fs):
        if not 0 < self.min_bpm < self.max_bpm:
            raise ValueError("minimum rate >= maximum rate")
        if not 0 < self.low < min(self.high, 0.45 * fs):
            raise ValueError(f"band {self.low:g}-{self.high:g} Hz impossible at {fs:g} Hz")


def default_band(max_bpm):
    """(low, high) cuts in Hz suited to a maximum heart rate: the faster the heart, the shorter the QRS."""
    return next((lo, hi) for top, lo, hi in BANDS if max_bpm <= top)


def filtered(x, fs, p):
    """Band-passed signal; gaps (NaN) are bridged. Returns (signal, valid samples)."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < fs:
        return np.zeros(len(x)), np.zeros(len(x), bool)
    if not ok.all():
        i = np.arange(len(x))
        x = np.interp(i, i[ok], x[ok])
    sos = butter(3, [p.low, min(p.high, 0.45 * fs)], "bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x - np.median(x)), ok


def window_s(p):
    return max(2.0, 2.5 * 60.0 / p.min_bpm)


def _levels(y, ok, fs, p):
    """Per window: largest value of y, noise (robust SD)."""
    w = max(1, min(len(y), int(window_s(p) * fs)))
    n = max(1, len(y) // w)
    z = np.where(ok, y, 0.0)[:n * w].reshape(n, w)
    return w, z.max(1), np.median(np.abs(z), axis=1) * 1.4826


def find_polarity(y, ok, fs, p):
    """Side on which the peaks stand out most (median over the windows)."""
    up, down = _levels(y, ok, fs, p)[1], _levels(-y, ok, fs, p)[1]
    good = (up > 0) & (down > 0)
    return 1 if not good.any() or np.median(up[good] / down[good]) >= 1.0 else -1


def peaks(x, fs, p, polarity=0):
    """R peaks of a piece of signal: (positions in samples, fractional; polarity used)."""
    p.check(fs)
    y, ok = filtered(x, fs, p)
    if not ok.any() or not np.any(y):
        return np.empty(0), polarity or 1
    pol = polarity or p.polarity or find_polarity(y, ok, fs, p)
    y = y * pol
    w, top, noise = _levels(y, ok, fs, p)
    level = median_filter(top, 5, mode="nearest")
    level = np.where(level > (0.0 if p.fast else MIN_SNR) * np.maximum(noise, 1e-30), level, np.inf)   # inf: no ECG
    thr = p.threshold * level[np.minimum(np.arange(len(y)) // w, len(level) - 1)]
    i, _ = find_peaks(y, height=thr, distance=max(1, int(fs * 60.0 / p.max_bpm)))
    i = i[ok[i]]
    i = i[(i > 0) & (i < len(y) - 1)]
    a, b, c = y[i - 1], y[i], y[i + 1]                          # parabola: finer than one sample
    d = a - 2 * b + c
    return i + np.where(d < 0, 0.5 * (a - c) / np.where(d < 0, d, 1), 0.0), pol


def rr_rate(t, p):
    """Rate (bpm) of each interval between successive peaks `t` (s); NaN = rejected."""
    rr = np.diff(t)
    if not len(rr):
        return rr
    ok = (rr >= 60.0 / p.max_bpm) & (rr <= 60.0 / p.min_bpm)
    med = median_filter(rr, 7, mode="nearest")
    ok &= np.abs(rr - med) <= p.max_change * med
    # beats lost in noise give irregular intervals: no rate where too few neighbouring RR agree
    ok &= uniform_filter1d(ok.astype(float), QUALITY_N, mode="nearest") >= QUALITY - 1e-9
    return np.where(ok, 60.0 / np.maximum(rr, 1e-9), np.nan)


def rate_channel(t, bpm, duration, fs=RATE_FS):
    """Heart rate sampled at `fs`: each instant takes the rate of the RR interval containing it."""
    out = np.full(int(duration * fs), np.nan, np.float32)
    if len(t) > 1:
        at = np.arange(len(out)) / fs
        k = np.searchsorted(t, at, side="right") - 1
        m = (k >= 0) & (k < len(bpm))
        out[m] = bpm[k[m]]
    return out


def run(ch, duration, p, progress=None, cancel=None):
    """Whole channel: (times of the R peaks in s, polarity). InterruptedError if cancelled."""
    fs = ch.fs
    p.check(fs)
    pad = 3 * window_s(p)
    starts = np.arange(0.0, duration, BLOCK)
    pol = p.polarity
    if not pol:                                                 # one polarity for the whole recording
        votes = []
        for a in starts[::max(1, len(starts) // 12)]:
            if cancel and cancel():
                raise InterruptedError
            y, ok = filtered(ch.read_time(a, min(duration, a + BLOCK))[1], fs, p)
            w, up, noise = _levels(y, ok, fs, p)
            down = _levels(-y, ok, fs, p)[1]
            good = np.maximum(up, down) > (0.0 if p.fast else MIN_SNR) * np.maximum(noise, 1e-30)
            votes.extend(np.log(np.maximum(up[good], 1e-30) / np.maximum(down[good], 1e-30)))
        pol = 1 if not votes or np.median(votes) >= 0 else -1
    out = []
    for n, a in enumerate(starts):
        if cancel and cancel():
            raise InterruptedError
        b = min(duration, a + BLOCK)
        s0, x = ch.read_time(max(0.0, a - pad), min(duration, b + pad))
        t = (s0 + peaks(x, fs, p, pol)[0]) / fs
        out.append(t[(t >= a) & (t < b)])
        if progress:
            progress((n + 1) / len(starts))
    t = np.concatenate(out) if out else np.empty(0)
    if len(t) > 1:                                              # same beat seen on both sides of a block limit
        t = t[np.r_[True, np.diff(t) > 0.5 * 60.0 / p.max_bpm]]
    return t, pol
