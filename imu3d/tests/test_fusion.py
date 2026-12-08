"""Fusion accéléromètre + gyroscope (+ magnétomètre), filtre de Mahony : mouvement synthétique connu."""
import numpy as np
import pytest

from imu3d import fusion as F
from imu3d import orientation as O

FS = 32.0
UP = np.array([0.0, 0.0, 1.0])
FIELD = np.array([0.0, 0.2, -0.4])          # Est, Nord, Haut


def _rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def _truth(t):
    """Orientation vraie (monde ENU <- corps) : cap qui tourne, roulis et tangage qui oscillent."""
    return _rot("z", 0.3 * t) @ _rot("y", 0.4 * np.sin(0.5 * t)) @ _rot("x", 0.6 * np.sin(0.23 * t + 1))


def _simulate(dur=300.0, bias=(0.0, 0.0, 0.0), seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * FS)) / FS
    h = 1e-4
    R = np.array([_truth(x) for x in t])
    acc = np.einsum("nji,j->ni", R, UP) + rng.normal(0, 0.01, (len(t), 3))
    mag = np.einsum("nji,j->ni", R, FIELD) * 40 + rng.normal(0, 0.2, (len(t), 3))
    gyr = np.zeros((len(t), 3))
    for i, x in enumerate(t):                     # Ω_corps = Rᵀ dR/dt
        W = R[i].T @ (_truth(x + h) - _truth(x - h)) / (2 * h)
        gyr[i] = (W[2, 1], W[0, 2], W[1, 0])
    gyr += np.asarray(bias) + rng.normal(0, 0.005, (len(t), 3))
    return t, R, acc, gyr, mag


def _angle_err(Ra, Rb):
    c = (np.einsum("nij,nij->n", Ra, Rb) - 1) / 2         # trace(Raᵀ Rb) : angle entre deux orientations
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def test_quaternion_matrix_round_trip():
    R = _truth(7.3)
    q = F.quat_from_matrix(R)
    assert np.allclose(F.matrices(q[None])[0], R, atol=1e-9)


def test_nine_axis_follows_true_orientation():
    t, R, acc, gyr, mag = _simulate()
    q = F.run(acc, gyr, mag, FS)
    err = _angle_err(F.enu(q), R)
    assert np.nanmax(err[int(10 * FS):]) < 3.0               # après 10 s de mise en route
    assert np.nanmedian(err) < 1.0


def test_gyro_bias_corrected_by_integral_term():
    t, R, acc, gyr, mag = _simulate(dur=600.0, bias=(0.02, -0.015, 0.01))     # ~1°/s de biais
    q = F.run(acc, gyr, mag, FS)
    err = _angle_err(F.enu(q), R)
    assert np.nanmedian(err[int(300 * FS):]) < 1.5


def test_six_axis_roll_pitch_without_magnetometer():
    t, R, acc, gyr, _mag = _simulate()
    q = F.run(acc, gyr, None, FS)
    got, want = O.angles(F.enu(q)), O.angles(R)
    s = slice(int(10 * FS), None)
    for k in ("roll", "pitch", "tilt"):
        assert np.nanmax(np.abs(got[k][s] - want[k][s])) < 3.0, k


def test_chunks_and_gaps():
    t, R, acc, gyr, mag = _simulate(dur=120.0)
    whole = F.run(acc, gyr, mag, FS)
    st = None
    parts = []
    st = (np.array([np.nan, 0, 0, 0]), np.zeros(3))
    for a in range(0, len(t), 1000):                          # par morceaux : même résultat
        parts.append(F.run(acc[a:a + 1000], gyr[a:a + 1000], mag[a:a + 1000], FS, state=st))
    assert np.allclose(np.concatenate(parts), whole, atol=1e-9)
    acc2 = acc.copy()
    acc2[2000:2100] = np.nan                                  # trou : NaN, puis le filtre repart
    q = F.run(acc2, gyr, mag, FS)
    assert np.isnan(q[2000:2100]).all() and np.isfinite(q[2100:]).all()
    err = _angle_err(F.enu(q[2100:]), R[2100:])
    assert np.nanmax(err) < 3.0


def test_gyro_units():
    assert F.gyro_scale("deg/s") == pytest.approx(np.pi / 180)
    assert F.gyro_scale("°/s") == pytest.approx(np.pi / 180)
    assert F.gyro_scale("rad/s") == 1.0
