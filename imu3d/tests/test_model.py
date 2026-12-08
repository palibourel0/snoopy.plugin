"""Modèles 3D : lecture STL (binaire little endian, texte) et OBJ, simplification, préparation."""
import numpy as np
import pytest

from imu3d import model as M


def _cube():
    v = np.array([[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0], [0, 0, 1], [2, 0, 1], [2, 1, 1], [0, 1, 1]], float)
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [2, 3, 7], [2, 7, 6], [1, 2, 6], [1, 6, 5], [0, 4, 7], [0, 7, 3]])
    return v, f


def _write_stl_binary(path, v, f):
    rec = np.zeros(len(f), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["v"] = v[f]
    with open(path, "wb") as fh:
        fh.write(b"\0" * 80 + np.array([len(f)], "<u4").tobytes() + rec.tobytes())


def test_stl_binary_and_ascii(tmp_path):
    v, f = _cube()
    _write_stl_binary(tmp_path / "c.stl", v, f)
    vb, fb = M.read_stl(tmp_path / "c.stl")
    assert len(vb) == 8 and len(fb) == 12                       # sommets répétés fusionnés
    assert np.allclose(np.sort(vb, axis=0), np.sort(v, axis=0))
    lines = ["solid cube"]
    for tri in v[f]:
        lines += ["facet normal 0 0 0", "outer loop"] + [f"vertex {a} {b} {c}" for a, b, c in tri] + ["endloop", "endfacet"]
    (tmp_path / "a.stl").write_text("\n".join(lines + ["endsolid cube"]))
    va, fa = M.read_stl(tmp_path / "a.stl")
    assert len(va) == 8 and len(fa) == 12


def test_obj_with_quads_and_slashes(tmp_path):
    (tmp_path / "q.obj").write_text("# carré\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvn 0 0 1\nf 1//1 2//1 3//1 4//1\n")
    v, f = M.read_obj(tmp_path / "q.obj")
    assert len(v) == 4 and f.tolist() == [[0, 1, 2], [0, 2, 3]]
    with pytest.raises(ValueError):
        (tmp_path / "e.obj").write_text("v 0 0 0\n")
        M.read_obj(tmp_path / "e.obj")


def test_simplify_big_sphere():
    th, ph = np.meshgrid(np.linspace(0, np.pi, 300), np.linspace(0, 2 * np.pi, 600), indexing="ij")
    v = np.c_[(np.sin(th) * np.cos(ph)).ravel(), (np.sin(th) * np.sin(ph)).ravel(), np.cos(th).ravel()]
    i = np.arange(300 * 600).reshape(300, 600)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    f = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    vv, ff = M.simplify(v, f, 50_000)
    assert len(ff) <= 50_000 and len(ff) > 5_000
    assert np.allclose(np.linalg.norm(vv, axis=1), 1, atol=0.05)   # toujours une sphère


def test_prepare_centres_scales_and_rotates():
    v, _f = _cube()
    p = M.prepare(v, M.rot90("z"))
    assert np.allclose((p.min(0) + p.max(0)) / 2, 0, atol=1e-6)
    ext = p.max(0) - p.min(0)
    assert ext.max() == pytest.approx(M.SIZE) and ext[1] == pytest.approx(M.SIZE)   # le long côté passe sur Y
    assert np.allclose(M.rot90("x", 4), np.eye(3))
