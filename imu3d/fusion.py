"""Fusion accéléromètre + gyroscope (+ magnétomètre) : filtre de Mahony (complémentaire non
linéaire), calculé une fois sur tout l'enregistrement en tâche de fond, résultat gardé dans le
cache du plugin (quaternions int16, lus en memmap à la volée).

Pourquoi Mahony : formules simples, un seul gain (confiance gyroscope ↔ accéléromètre), et un terme
intégral qui estime le biais du gyroscope au fil de l'eau (gyroscope non calibré accepté).

Repère du filtre : Nord, Ouest, Haut (NWU) ; q : capteur -> monde (v_monde = q v q*). Converti en
Est, Nord, Haut (ENU) comme orientation.py : R_enu = Q_ENU_NWU · R(q).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading

import numpy as np

try:
    from numba import njit
except ImportError:                     # pragma: no cover  (sans numba : lent mais juste)
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

from . import orientation as O

VERSION = 1                              # change le cache si le calcul change
GAINS = {"fast": (3.0, 0.02), "balanced": (1.0, 0.01), "smooth": (0.3, 0.005)}   # Kp, Ki
Q_ENU_NWU = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])     # E = −O, N = N, H = H
CHUNK = 1 << 20                          # échantillons lus à la fois


# ---------------------------------------------------------------------------- quaternions
def quat_from_matrix(R):
    """Matrice (3, 3) capteur -> monde -> quaternion (w, x, y, z)."""
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = np.zeros(4)
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.asarray(q, np.float64)
    return q / np.linalg.norm(q)


def matrices(q):
    """Quaternions (n, 4) -> R (n, 3, 3) capteur -> monde (NWU)."""
    w, x, y, z = (q[:, i] for i in range(4))
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def enu(q):
    """Quaternions (n, 4) du filtre -> R (n, 3, 3) au format d'orientation.py (lignes E, N, H)."""
    return np.einsum("ij,njk->nik", Q_ENU_NWU, matrices(q))


def init_quat(a, m=None):
    """Quaternion de départ d'après l'accéléromètre (et le magnétomètre), comme orientation.frame."""
    R_enu = O.frame(a[None], None if m is None else m[None])[0]
    return quat_from_matrix(Q_ENU_NWU.T @ R_enu)


# ---------------------------------------------------------------------------- filtre
@njit(nogil=True)
def _mahony(acc, gyr, mag, use_mag, dt, kp, ki, q, integ, out):
    """Filtre sur un morceau sans trou ; q (4) et integ (3) : état, mis à jour sur place."""
    n = acc.shape[0]
    for i in range(n):
        ax, ay, az = acc[i, 0], acc[i, 1], acc[i, 2]
        gx, gy, gz = gyr[i, 0], gyr[i, 1], gyr[i, 2]
        if use_mag:
            mx, my, mz = mag[i, 0], mag[i, 1], mag[i, 2]
        else:
            mx = my = mz = 0.0
        q0, q1, q2, q3 = q[0], q[1], q[2], q[3]
        na = np.sqrt(ax * ax + ay * ay + az * az)
        ex = ey = ez = 0.0
        if na > 1e-9:
            ax /= na
            ay /= na
            az /= na
            vx = 2.0 * (q1 * q3 - q0 * q2)            # pesanteur (Haut) estimée, repère du capteur
            vy = 2.0 * (q0 * q1 + q2 * q3)
            vz = 1.0 - 2.0 * (q1 * q1 + q2 * q2)
            ex = ay * vz - az * vy
            ey = az * vx - ax * vz
            ez = ax * vy - ay * vx
            if use_mag:
                nm = np.sqrt(mx * mx + my * my + mz * mz)
                if nm > 1e-12:
                    mx /= nm
                    my /= nm
                    mz /= nm
                    # champ dans le monde, ramené au plan Nord / Haut
                    r00 = 1 - 2 * (q2 * q2 + q3 * q3)
                    r01 = 2 * (q1 * q2 - q0 * q3)
                    r02 = 2 * (q1 * q3 + q0 * q2)
                    r10 = 2 * (q1 * q2 + q0 * q3)
                    r11 = 1 - 2 * (q1 * q1 + q3 * q3)
                    r12 = 2 * (q2 * q3 - q0 * q1)
                    r20 = 2 * (q1 * q3 - q0 * q2)
                    r21 = 2 * (q2 * q3 + q0 * q1)
                    r22 = 1 - 2 * (q1 * q1 + q2 * q2)
                    hx = r00 * mx + r01 * my + r02 * mz
                    hy = r10 * mx + r11 * my + r12 * mz
                    hz = r20 * mx + r21 * my + r22 * mz
                    bx = np.sqrt(hx * hx + hy * hy)
                    bz = hz
                    wx = bx * r00 + bz * r20             # champ estimé, repère du capteur
                    wy = bx * r01 + bz * r21
                    wz = bx * r02 + bz * r22
                    ex += my * wz - mz * wy
                    ey += mz * wx - mx * wz
                    ez += mx * wy - my * wx
            if ki > 0:
                integ[0] += ki * ex * dt
                integ[1] += ki * ey * dt
                integ[2] += ki * ez * dt
            gx += kp * ex + integ[0]
            gy += kp * ey + integ[1]
            gz += kp * ez + integ[2]
        h = 0.5 * dt
        a0 = q0 + (-q1 * gx - q2 * gy - q3 * gz) * h
        a1 = q1 + (q0 * gx + q2 * gz - q3 * gy) * h
        a2 = q2 + (q0 * gy - q1 * gz + q3 * gx) * h
        a3 = q3 + (q0 * gz + q1 * gy - q2 * gx) * h
        nq = np.sqrt(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3)
        q[0], q[1], q[2], q[3] = a0 / nq, a1 / nq, a2 / nq, a3 / nq
        out[i, 0], out[i, 1], out[i, 2], out[i, 3] = q[0], q[1], q[2], q[3]


def run(acc, gyr, mag, fs, gain="balanced", state=None):
    """Fusion d'un bloc (n, 3) : acc (unités quelconques), gyr (rad/s), mag ou None -> q (n, 4).
    state : (q, integ) d'un bloc précédent (continuité), mis à jour sur place."""
    kp, ki = GAINS.get(gain, GAINS["balanced"])
    n = len(acc)
    if state is None:
        state = (np.array([np.nan, 0, 0, 0], np.float64), np.zeros(3))
    q, integ = state
    out = np.full((n, 4), np.nan, np.float64)
    acc = np.ascontiguousarray(acc, np.float64)
    gyr = np.ascontiguousarray(gyr, np.float64)
    use_mag = mag is not None
    mag = np.ascontiguousarray(mag if use_mag else np.zeros((n, 3)), np.float64)
    ok = np.isfinite(acc).all(1) & np.isfinite(gyr).all(1) & np.isfinite(mag).all(1)
    # morceaux sans trou : le filtre y tourne ; après un trou, il repart de l'accéléromètre
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(np.int8), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        if a > 0 or not np.isfinite(q[0]):           # (re)départ : orientation de l'accéléromètre
            q[:] = init_quat(acc[a], mag[a] if use_mag else None)
            out[a] = q
            a += 1
        if b > a:                                     # suite d'un morceau précédent : filtre continu
            _mahony(acc[a:b], gyr[a:b], mag[a:b], use_mag, 1.0 / fs, kp, ki, q, integ, out[a:b])
    if n and not ok[-1]:
        q[0] = np.nan
    return out


# ---------------------------------------------------------------------------- unités
def gyro_scale(unit: str) -> float:
    """Facteur vers rad/s d'après l'unité de la voie (défaut : degrés par seconde)."""
    u = (unit or "").strip().lower().replace("°", "deg").replace(" ", "")
    if u.startswith("rad"):
        return 1.0
    if u.startswith("mrad"):
        return 1e-3
    return np.pi / 180.0


# ---------------------------------------------------------------------------- cache et calcul de fond
def cache_key(exp_path, st) -> str:
    stat = []
    for it in st["acc"] + st["gyro"] + (st.get("mag") or []):
        stat.append(json.dumps(it["spec"], sort_keys=True) + str(it["sign"]))
    try:
        mt = os.path.getmtime(exp_path)
    except OSError:
        mt = 0
    raw = json.dumps([VERSION, os.path.abspath(exp_path), mt, stat, st.get("fusion", {}).get("gain", "balanced")])
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


_MAPS: dict = {}


def open_cache(path):
    """Quaternions en cache (memmap n × 4 int16) ou None."""
    m = _MAPS.get(path)
    if m is None and os.path.isfile(path):
        m = np.memmap(path, dtype="<i2", mode="r").reshape(-1, 4)
        _MAPS[path] = m
    return m


def read_quats(path, s0, s1, step=1):
    m = open_cache(path)
    if m is None:
        return None
    q = np.asarray(m[s0:s1:step], np.float64) / 32767.0
    q[(m[s0:s1:step] == -32768).any(1)] = np.nan                  # trous
    return q


class Job:
    """Fusion de tout l'enregistrement dans un fil : progress (0–1), done, error, cancel()."""

    def __init__(self, channels, signs, gscale, fs, gain, path):
        self.channels, self.signs, self.gscale, self.fs, self.gain, self.path = \
            channels, np.asarray(signs, float), gscale, fs, gain, path
        self.progress, self.done, self.error = 0.0, False, None
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def cancel(self):
        self._stop.set()

    def _read(self, s0, s1):
        cols = []
        for c in self.channels:
            if c.fs == self.fs:
                x = np.asarray(c.read(s0, s1), np.float64).ravel()
            else:                                      # autre fréquence : échantillon le plus proche
                idx = np.minimum((np.arange(s0, s1) * (c.fs / self.fs)).astype(np.int64), c.n_samples - 1)
                y = np.asarray(c.read(int(idx[0]), int(idx[-1]) + 1), np.float64).ravel()
                x = y[idx - idx[0]]
            cols.append(x)
        X = np.stack(cols, 1) * self.signs
        return X

    def _bias(self, n, nblocks=60, block_s=100):
        """Biais du gyroscope : médiane des secondes IMMOBILES (accéléromètre stable, rotation faible)
        prises dans des blocs répartis sur l'enregistrement ; 0 s'il n'y en a pas. Le terme intégral
        du filtre corrige le reste."""
        w = max(2, int(round(self.fs)))
        size = min(n, w * block_s)
        means = []
        for b in np.linspace(0, max(0, n - size), min(nblocks, max(1, n // max(size, 1)))):
            X = self._read(int(b), int(b) + size)
            k = len(X) // w
            if k == 0:
                continue
            X = X[:k * w].reshape(k, w, -1)
            acc, gyr = X[:, :, 0:3], X[:, :, 3:6] * self.gscale
            g = np.nanmedian(np.linalg.norm(acc, axis=2))
            still = ((np.nanstd(acc, 1).max(1) < 0.01 * g)
                     & (np.nanstd(gyr, 1).max(1) < 0.05)         # rad/s : < 3 °/s de variation
                     & np.isfinite(gyr).all((1, 2)))
            if still.any():
                means.append(np.nanmean(gyr[still], 1))
        if not means:
            return np.zeros(3)
        M = np.concatenate(means)
        # une rotation lente et régulière passe le test : garder les secondes proches de la médiane
        med = np.median(M, 0)
        keep = np.abs(M - med).max(1) <= 3 * np.median(np.abs(M - med).max(1)) + 1e-9
        return np.median(M[keep], 0)

    def _run(self):
        tmp = self.path + ".part"
        try:
            n = int(min(np.floor(c.n_samples / c.fs * self.fs) for c in self.channels))
            nmag = len(self.channels) == 9
            bias = self._bias(n)
            out = np.memmap(tmp, dtype="<i2", mode="w+", shape=(n, 4))
            state = None
            for s0 in range(0, n, CHUNK):
                if self._stop.is_set():
                    raise InterruptedError
                s1 = min(n, s0 + CHUNK)
                X = self._read(s0, s1)
                acc, gyr = X[:, 0:3], X[:, 3:6] * self.gscale - bias
                mag = X[:, 6:9] if nmag else None
                if state is None:
                    state = (np.array([np.nan, 0, 0, 0], np.float64), np.zeros(3))
                q = run(acc, gyr, mag, self.fs, self.gain, state)
                qi = np.round(np.nan_to_num(q, nan=0.0) * 32767).astype("<i2")
                qi[~np.isfinite(q[:, 0])] = -32768
                out[s0:s1] = qi
                self.progress = s1 / n
            out.flush()
            del out
            os.replace(tmp, self.path)
            self.done = True
        except InterruptedError:
            self.error = "cancelled"
        except Exception as e:      # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
        finally:
            if not self.done and os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass


def fused_channel(ys, fs, s0=0, step=1, cache="", out="roll", C=None, rel_heading=False, **_p):
    """Voie calculée « imu3d.fused » : angles d'après les quaternions en cache (entrées : les voies
    de l'accéléromètre, pour la longueur et la fréquence)."""
    n = len(ys[0])
    q = read_quats(cache, s0, s0 + n * step, step) if cache else None
    if q is None or len(q) == 0:
        return np.full(n, np.nan, np.float32)
    R = enu(q)
    if C is not None:
        R = R @ np.asarray(C, np.float64).T                          # corps = C · capteur
    y = O.angles(R, rel_heading)[out].astype(np.float32)
    if len(y) < n:
        y = np.r_[y, np.full(n - len(y), np.nan, np.float32)]
    return y
