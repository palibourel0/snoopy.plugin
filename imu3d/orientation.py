"""Orientation d'une centrale inertielle à partir de l'accéléromètre (et du magnétomètre), sans
interface ni mémoire : chaque instant se calcule seul (rapide, sur la fenêtre affichée).

Repères (main droite) :
  capteur  : axes X, Y, Z choisis par l'utilisateur (voie + signe pour chaque axe) ;
  corps    : capteur tourné par la correction de montage C (référence ; identité sans référence) ;
  monde    : Est, Nord, Haut (ENU) ; sans magnétomètre, « Nord » = direction horizontale de X.

R (3×3) : v_monde = R · v_corps ; ses lignes sont Est, Nord, Haut vus dans le corps, ses colonnes
les axes du corps vus dans le monde. Au repos, l'accéléromètre mesure le Haut (−pesanteur).

Angles (°), mêmes conventions que Signaux ▸ Accéléromètre (snoopy.core.derived : roll, pitch) :
  roll    = atan2(a_y, a_z)                 rotation autour de X
  pitch   = atan2(−a_x, √(a_y² + a_z²))     élévation de X (positif : X vers le bas)
  heading = cap de X, 0–360° depuis le nord magnétique, sens horaire (magnétomètre requis) ;
            avec une référence complète : écart au cap de la référence (−180…180°)
  tilt    = angle entre Z et la verticale (0 = à plat), sans le problème des angles d'Euler

Référence (« Définir la position au curseur comme référence ») :
  « level » (mise à plat) : C = plus petite rotation qui amène la pesanteur mesurée à la
             référence sur −Z : le logger penché dans son boîtier est remis à plat, cap réel gardé ;
  « full »  (tout à zéro) : en plus, le cap de la référence devient 0.
"""
from __future__ import annotations

import numpy as np

OUTPUTS = ("roll", "pitch", "heading", "tilt")
EPS = 1e-12


def _unit(V):
    n = np.linalg.norm(V, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return V / np.where(n > EPS, n, np.nan)


def frame(acc, mag=None):
    """acc, mag : (n, 3) dans le repère du corps -> R (n, 3, 3), lignes Est, Nord, Haut."""
    acc = np.atleast_2d(np.asarray(acc, np.float64))
    U = _unit(acc)
    if mag is not None:
        E = _unit(np.cross(np.atleast_2d(np.asarray(mag, np.float64)), U))
        N = np.cross(U, E)
    else:                                   # sans cap : « Nord » = X projeté sur l'horizontale
        x = np.array([1.0, 0.0, 0.0])
        Nx = x - (U @ x)[:, None] * U
        y = np.array([0.0, 1.0, 0.0])        # X presque vertical : Y sert de repère
        Ny = np.cross(U, np.cross(y, U))
        use_y = (np.linalg.norm(Nx, axis=1) < 1e-3)[:, None]
        N = _unit(np.where(use_y, Ny, Nx))
        E = np.cross(N, U)
    return np.stack([E, N, U], axis=1)


def angles(R, rel_heading=False):
    """R (n, 3, 3) -> {"roll", "pitch", "heading", "tilt"} en degrés."""
    up = R[:, 2, :]                          # le Haut vu dans le corps (= accélération au repos)
    roll = np.degrees(np.arctan2(up[:, 1], up[:, 2]))
    pitch = np.degrees(np.arctan2(-up[:, 0], np.hypot(up[:, 1], up[:, 2])))
    tilt = np.degrees(np.arccos(np.clip(up[:, 2], -1.0, 1.0)))
    hd = np.degrees(np.arctan2(R[:, 0, 0], R[:, 1, 0]))      # X : composantes Est, Nord
    heading = ((hd + 180.0) % 360.0) - 180.0 if rel_heading else hd % 360.0
    return {"roll": roll, "pitch": pitch, "heading": heading, "tilt": tilt}


def _rot_between(u, v):
    """Plus petite rotation amenant le vecteur unitaire u sur v (Rodrigues)."""
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    c = float(np.dot(u, v))
    w = np.cross(u, v)
    s = float(np.linalg.norm(w))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        a = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        k = np.cross(u, a)
        k /= np.linalg.norm(k)
        return 2 * np.outer(k, k) - np.eye(3)                 # demi-tour
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / s
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def mounting(acc_ref, mag_ref=None, mode="level"):
    """Correction de montage C (corps <- capteur) d'après la position de référence (moyennes
    de l'accéléromètre et du magnétomètre, repère du capteur)."""
    a = np.asarray(acc_ref, np.float64)
    C = _rot_between(a, np.array([0.0, 0.0, 1.0]))            # pesanteur de la référence -> −Z
    if mode == "full":
        m = None if mag_ref is None else (C @ np.asarray(mag_ref, np.float64))[None]
        C = zero_heading(C, frame((C @ a)[None], m)[0])
    return C


def zero_heading(C, R_ref):
    """C suivie d'une rotation autour de la verticale qui met à 0 le cap de X à la référence
    (R_ref : orientation du corps à la référence, d'après C)."""
    h = np.arctan2(R_ref[0, 0], R_ref[1, 0])
    ch, sh = np.cos(h), np.sin(h)
    Rz = np.array([[ch, sh, 0.0], [-sh, ch, 0.0], [0.0, 0.0, 1.0]])     # nouvel X = cap de la référence
    return Rz @ np.asarray(C, np.float64)


def body(V, signs=None, C=None):
    """(n, 3) mesures du capteur (voies choisies) -> repère du corps."""
    V = np.asarray(V, np.float64)
    if signs is not None:
        V = V * np.asarray(signs, np.float64)
    if C is not None:
        V = V @ np.asarray(C, np.float64).T
    return V


def orientation(acc, mag=None, signs=None, C=None):
    """Mesures brutes (n, 3) [+ (n, 3)] -> R (n, 3, 3) du corps."""
    s = list(signs) if signs is not None else [1.0] * 6
    a = body(acc, s[:3], C)
    m = None if mag is None else body(mag, s[3:6], C)
    return frame(a, m)


def angle_channel(ys, fs, out="roll", signs=None, C=None, rel_heading=False, **_p):
    """Voie calculée « imu3d.angle » : ys = [ax, ay, az] (+ [mx, my, mz]) -> angle (°)."""
    acc = np.stack(ys[:3], axis=1)
    mag = np.stack(ys[3:6], axis=1) if len(ys) >= 6 else None
    R = orientation(acc, mag, signs, C)
    return angles(R, rel_heading)[out].astype(np.float32)
