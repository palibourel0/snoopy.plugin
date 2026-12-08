"""Orientation à partir de l'accéléromètre et du magnétomètre (plugin imu3d), données synthétiques."""
import numpy as np
import pytest

from imu3d import orientation as O

FIELD = np.array([0.0, 0.2, -0.4])           # champ magnétique terrestre (Est, Nord, Haut) : vers le nord et le bas
UP = np.array([0.0, 0.0, 1.0])               # mesure de l'accéléromètre au repos (monde)


def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def _measure(R):
    """Mesures (repère du corps) pour l'orientation R (v_monde = R · v_corps)."""
    R = np.atleast_3d(R) if R.ndim == 3 else R[None]
    return np.einsum("nji,j->ni", R, UP), np.einsum("nji,j->ni", R, FIELD)


def _random_rotations(n, rng):
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def test_frame_recovers_any_orientation():
    R = _random_rotations(500, np.random.default_rng(0))
    a, m = _measure(R)
    assert np.allclose(O.frame(a * 0.98, m * 37.0), R, atol=1e-9)     # normes quelconques


def test_flat_heading():
    # X vers le nord : cap 0 ; X vers l'est : cap 90 (sens horaire depuis le nord)
    north = np.stack([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], axis=1).astype(float)   # X=N, Y=Ouest, Z=Haut
    for R, want in ((north, 0.0), (_rot("z", -90) @ north, 90.0), (_rot("z", 90) @ north, 270.0)):
        a, m = _measure(R)
        ang = O.angles(O.frame(a, m))
        assert ang["heading"][0] == pytest.approx(want, abs=1e-9)
        assert ang["roll"][0] == pytest.approx(0, abs=1e-9) and ang["tilt"][0] == pytest.approx(0, abs=1e-6)


def test_roll_pitch_match_core_accelerometer_angles():
    R = _random_rotations(200, np.random.default_rng(1))
    a, m = _measure(R)
    ang = O.angles(O.frame(a, m))
    assert np.allclose(ang["roll"], np.degrees(np.arctan2(a[:, 1], a[:, 2])))
    assert np.allclose(ang["pitch"], np.degrees(np.arctan2(-a[:, 0], np.hypot(a[:, 1], a[:, 2]))))
    assert np.allclose(ang["tilt"], np.degrees(np.arccos(np.clip(a[:, 2], -1, 1))), atol=1e-6)


def test_accelerometer_only_has_no_heading():
    R = _random_rotations(50, np.random.default_rng(2))
    a, _m = _measure(R)
    ang = O.angles(O.frame(a))
    assert np.allclose(ang["heading"] % 360, 0, atol=1e-6) | np.allclose(ang["heading"] % 360, 360, atol=1e-6)
    assert np.allclose(ang["roll"], np.degrees(np.arctan2(a[:, 1], a[:, 2])))


def test_axis_signs_and_order():
    R = _random_rotations(20, np.random.default_rng(3))
    a, m = _measure(R)
    # voies câblées autrement : capteur = (−Y, X, Z) du corps
    a_s, m_s = np.stack([-a[:, 1], a[:, 0], a[:, 2]], 1), np.stack([-m[:, 1], m[:, 0], m[:, 2]], 1)
    fixed_a = np.stack([a_s[:, 1], a_s[:, 0], a_s[:, 2]], 1)          # ordre choisi : X <- voie 2, Y <- voie 1
    fixed_m = np.stack([m_s[:, 1], m_s[:, 0], m_s[:, 2]], 1)
    Rb = O.orientation(fixed_a, fixed_m, signs=[1, -1, 1, 1, -1, 1])
    assert np.allclose(Rb, R, atol=1e-9)


def test_level_reference_flattens_a_tilted_logger():
    rng = np.random.default_rng(4)
    M = _rot("x", 25) @ _rot("y", -10)                 # logger penché dans son boîtier (capteur -> boîtier)
    box = _random_rotations(100, rng)                  # orientations du boîtier (animal)
    box[0] = _rot("z", 30)                             # référence : boîtier à plat, cap quelconque
    sensor = box @ M                                   # v_monde = boîtier · M · v_capteur
    a, m = _measure(sensor)
    raw = O.angles(O.orientation(a, m))
    assert raw["tilt"][0] == pytest.approx(np.degrees(np.arccos(M[2, 2])), abs=1e-6)   # penché sans référence
    C = O.mounting(a[0], m[0], "level")
    ang = O.angles(O.orientation(a, m, C=C))
    assert ang["tilt"][0] == pytest.approx(0, abs=1e-6)
    want = O.angles(box)                               # l'angle du boîtier est retrouvé
    assert np.allclose(ang["tilt"], want["tilt"], atol=1e-6)
    assert abs(((ang["heading"][0] - want["heading"][0]) + 180) % 360 - 180) < 15     # cap réel gardé (~)


def test_full_reference_zeroes_heading():
    rng = np.random.default_rng(5)
    R = _random_rotations(30, rng)
    a, m = _measure(R)
    C = O.mounting(a[0], m[0], "full")
    ang = O.angles(O.orientation(a, m, C=C), rel_heading=True)
    for k in O.OUTPUTS:
        assert ang[k][0] == pytest.approx(0, abs=1e-6)
    assert np.all(np.abs(ang["heading"]) <= 180)


def test_angle_channel():
    R = _random_rotations(10, np.random.default_rng(6))
    a, m = _measure(R)
    ys = [a[:, 0], a[:, 1], a[:, 2], m[:, 0], m[:, 1], m[:, 2]]
    y = O.angle_channel(ys, 32.0, out="heading")
    assert y.dtype == np.float32 and np.allclose(y, O.angles(R)["heading"], atol=1e-3)
    assert np.all(np.isnan(O.angle_channel([np.zeros(3)] * 3, 32.0, out="roll")))     # pas de mesure : vide
