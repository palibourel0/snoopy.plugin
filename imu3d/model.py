"""Modèles 3D importés (STL binaire ou texte, OBJ), sans dépendance : lecture, simplification
(regroupement des sommets sur une grille), mise à l'échelle de la vue, rotations par 90°.

Le fichier du modèle n'est jamais modifié ; seuls son chemin et sa rotation sont mémorisés."""
from __future__ import annotations

import os

import numpy as np

MAX_FACES = 150_000          # au-delà : simplifié (affichage fluide au curseur)
SIZE = 1.6                   # plus grande dimension dans la vue (comme le boîtier par défaut)
_CACHE: dict = {}            # (chemin, date, taille) -> (sommets, faces)


# ---------------------------------------------------------------------------- lecture
def _stl_binary(data):
    n = int(np.frombuffer(data, "<u4", 1, 80)[0])
    if 84 + 50 * n != len(data):
        raise ValueError("STL binaire de taille incohérente")
    rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    tri = np.frombuffer(data, rec, n, 84)["v"].astype(np.float64)
    return tri.reshape(-1, 3), np.arange(3 * n).reshape(n, 3)


def _stl_ascii(text):
    vals = [line.split()[1:4] for line in text.splitlines() if line.strip().lower().startswith("vertex")]
    v = np.array(vals, np.float64)
    if not len(v) or len(v) % 3:
        raise ValueError("STL texte sans triangles")
    return v, np.arange(len(v)).reshape(-1, 3)


def read_stl(path):
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 84 and 84 + 50 * int(np.frombuffer(data, "<u4", 1, 80)[0]) == len(data):
        v, f_ = _stl_binary(data)
    else:                                            # STL texte (« solid … facet … vertex »)
        v, f_ = _stl_ascii(data.decode("latin-1"))
    return merge_vertices(v, f_)


def read_obj(path):
    verts, faces = [], []
    with open(path, encoding="latin-1") as f:
        for line in f:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
                idx = [i - 1 if i > 0 else len(verts) + i for i in idx]           # OBJ : 1-based, négatifs relatifs
                faces += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]   # polygone -> triangles
    if not verts or not faces:
        raise ValueError("OBJ sans sommets ou sans faces")
    return np.array(verts, np.float64), np.array(faces, np.int64)


def read(path):
    """(sommets (n, 3), faces (m, 3)) d'un .stl ou .obj (gardé en mémoire tant qu'il ne change pas)."""
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_mtime, st.st_size)
    if key not in _CACHE:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".stl":
            v, f = read_stl(path)
        elif ext == ".obj":
            v, f = read_obj(path)
        else:
            raise ValueError(f"format non pris en charge : {ext} (STL ou OBJ)")
        if len(f) > MAX_FACES:
            v, f = simplify(v, f, MAX_FACES)
        _CACHE.clear()                               # un seul modèle à la fois
        _CACHE[key] = (v, f)
    return _CACHE[key]


# ---------------------------------------------------------------------------- géométrie
def merge_vertices(v, f, decimals=6):
    """Sommets identiques fusionnés (le STL répète chaque sommet dans chaque triangle)."""
    scale = np.abs(v).max() or 1.0
    q = np.round(v / scale, decimals)
    _u, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    return v[first], inv.reshape(-1)[f]


def simplify(v, f, max_faces):
    """Simplification par regroupement des sommets sur une grille (rapide, sans dépendance) :
    la grille est affinée jusqu'à rester sous max_faces."""
    lo, hi = v.min(0), v.max(0)
    ext = float((hi - lo).max()) or 1.0
    best = None
    for n in (512, 384, 256, 192, 128, 96, 64, 48, 32):
        cell = np.floor((v - lo) / ext * n).astype(np.int64)
        _u, inv = np.unique(cell, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        ff = inv[f]
        ff = ff[(ff[:, 0] != ff[:, 1]) & (ff[:, 1] != ff[:, 2]) & (ff[:, 0] != ff[:, 2])]   # triangles aplatis
        keep = np.unique(np.sort(ff, axis=1), axis=0, return_index=True)[1]               # doublons
        ff = ff[np.sort(keep)]                                                            # sens gardé
        vv = np.zeros((inv.max() + 1, 3))
        np.add.at(vv, inv, v)
        vv /= np.bincount(inv)[:, None]
        best = (vv, ff)
        if len(ff) <= max_faces:
            break
    return best


def rot90(axis, k=1):
    """Rotation de k × 90° autour de l'axe x, y ou z (matrice entière)."""
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k % 4]
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis].astype(float)


def prepare(v, rot=None, size=SIZE):
    """Sommets centrés (milieu de la boîte englobante), tournés, mis à l'échelle de la vue."""
    v = np.asarray(v, np.float64)
    v = v - (v.min(0) + v.max(0)) / 2
    if rot is not None:
        v = v @ np.asarray(rot, np.float64).T
        v = v - (v.min(0) + v.max(0)) / 2                # rotation quelconque : recentré
    ext = float((v.max(0) - v.min(0)).max()) or 1.0
    return (v * (size / ext)).astype(np.float32)


def rot_deg(axis, deg):
    """Rotation de `deg` degrés autour de l'axe x, y ou z."""
    a = np.radians(float(deg))
    c, s = np.cos(a), np.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def principal_axes(v, f=None):
    """Rotation qui aligne le modèle sur ses axes principaux : le plus long sur X (avant du logger),
    le moyen sur Y, le plus court sur Z (haut). Calculée sur la surface (centres des faces pondérés par
    leur aire : indépendant de la densité du maillage) ; sens de chaque axe : côté où la matière
    s'étend le plus loin (asymétrie positive), repère direct. Le fichier n'est pas modifié."""
    v = np.asarray(v, np.float64)
    if f is not None and len(f):
        tri = v[np.asarray(f)]
        p = tri.mean(1)
        w = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        if w.sum() <= 0:
            p, w = v, np.ones(len(v))
    else:
        p, w = v, np.ones(len(v))
    w = w / w.sum()
    c = (p * w[:, None]).sum(0)
    q = p - c
    cov = (q * w[:, None]).T @ q
    val, vec = np.linalg.eigh(cov)
    R = vec[:, np.argsort(val)[::-1]].T                  # lignes : axes du plus long au plus court
    proj = q @ R.T
    sk = (w[:, None] * proj ** 3).sum(0)
    R[:2] *= np.where(sk[:2] < 0, -1.0, 1.0)[:, None]
    if np.linalg.det(R) < 0:                              # Z déduit : repère direct
        R[2] *= -1
    return R
