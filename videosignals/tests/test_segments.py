"""Analysis by segments: cuts, zones of each segment, segments added later to the same group, parts
done again. Synthetic videos in a temporary folder."""
import json

import numpy as np
import pytest
from snoopy.io.exp import load_exp, save_exp, set_time_shift

from videosignals import motion as M
from videosignals import segments as G

from .test_videosignals import FPS, _App, _wait, camera, make_exp

N = 400                                           # 20 s at 20 Hz
Z = {"kind": "rect", "name": "Cage", "xy": [[0.0, 0.0], [0.5, 1.0]], "angle": 0.0}


def test_cut_merge_and_kept_times(tmp_path):
    cam = camera(tmp_path / "a.avi", N, start=3.0)
    segs = G.whole(cam, [Z])
    assert G.cut(cam, segs, 10.0) == 1 and G.cut(cam, segs, 15.0) == 2
    assert G.cut(cam, segs, 10.1) is None and G.cut(cam, segs, 22.9) is None       # too short
    assert G.ranges(cam, segs) == [(3.0, 10.0), (10.0, 15.0), (15.0, 23.0)]
    segs[1]["zones"][0]["xy"][0] = [0.2, 0.1]
    assert segs[0]["zones"][0]["xy"][0] == [0.0, 0.0] or segs[0]["zones"] is not segs[1]["zones"]
    segs[1]["on"] = False
    data = json.loads(json.dumps(G.save(cam, segs)))
    cam.files[0].start += 5                       # camera shifted: the cuts follow the images
    back = G.load(cam, data)
    assert [s["t"] for s in back] == pytest.approx([8.0, 15.0, 20.0]) and [s["on"] for s in back] == [True, False, True]
    G.merge(back, 1)
    assert len(back) == 2 and [G.at(back, t) for t in (0, 19, 21)] == [0, 0, 1]


def test_runs():
    r = G.add_run([], 0, 10, "a")
    assert G.covered(r, 0, 10, "a") and G.covered(r, 4, 10, "a") and not G.covered(r, 0, 10, "b")
    r = G.add_run(r, 4, 6, "b")
    assert r == [(0, 4, "a"), (4, 6, "b"), (6, 10, "a")]
    assert G.covered(r, 0, 4, "a") and not G.covered(r, 0, 10, "a")


def test_zone_outline_same_as_on_screen(tmp_path, monkeypatch):
    """Outline computed without GUI = outline drawn, rotation included."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    import pyqtgraph as pg
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication
    _qt = QApplication.instance() or QApplication([])
    W, H = 1000.0, 750.0
    roi = pg.RectROI((200, 150), (300, 120), angle=25)
    pts = [roi.mapToParent(QPointF(*q)) for q in ((0, 0), (300, 0), (300, 120), (0, 120))]
    z = {"kind": "rect", "name": "Z", "xy": [[0.2, 0.2], [0.3, 0.16]], "angle": 25.0}
    np.testing.assert_allclose(G.zone_points(z, H / W), [(q.x() / W, q.y() / H) for q in pts], atol=1e-9)


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QMessageBox
    qt = QApplication.instance() or QApplication([])

    def modal(*a):
        raise AssertionError(a[1:3])
    for k in ("warning", "critical"):
        monkeypatch.setattr(QMessageBox, k, staticmethod(modal))
    from videosignals.dialog import VideoSignalsDialog
    app = _App(make_exp(tmp_path, n=N, start=0.0))

    def open_(reload=True):
        app.rec = load_exp(app.rec.path) if reload else app.rec
        app.st = json.loads(json.dumps(app.st))
        return VideoSignalsDialog(app)

    def run(d):
        app.opened.clear()
        d.run()
        _wait(qt, lambda: app.opened)
        return load_exp(app.rec.path).groups[-1]
    return app, qt, open_, run


def _data(g):
    """(times, values) of the group on its grid, NaN between the files."""
    y = np.asarray(g.read_raw(list(range(len(g.channels))), 0, g.n_samples), float)
    return np.arange(len(y)) / g.fs, y


def test_segments_in_the_window(window):
    """Zones moved from one segment to the next, segments left out then added to the same group."""
    app, qt, open_, run = window
    d = open_(False)
    d.add_zone("rect")
    d.rois[0][3].setText("Cage")
    d.rois[0][1].setPos((0, 0))
    d.rois[0][1].setSize((500, d.size_xy[1]))
    d.goto(8.0)
    _wait(qt, lambda: d.seek is None)
    assert abs(d.t_img - 8.0) < 0.5 / FPS + 1e-3
    d.cut()
    d.goto(14.0)
    d.cut()
    assert len(d.segs) == 3 and d.cur == 2
    d.goto(10.0)
    d.rois[0][1].setPos((500, 0))                 # second segment: right half, where nothing moves
    assert [s["zones"][0]["xy"][0][0] for s in d.segs] == [0.0, 0.5, 0.0]
    d.goto(2.0)
    assert d.rois[0][1].pos().x() == 0            # zones of the first segment shown again
    d._toggle(2)
    d.add_zone("ellipse")                         # in every segment
    assert [len(s["zones"]) for s in d.segs] == [2, 2, 2]
    d.zones.setCurrentRow(1)
    d._delete()
    assert [len(s["zones"]) for s in d.segs] == [1, 1, 1]
    assert [s[2:] for s in d._states()] == [(True, False), (True, False), (False, False)]
    g = run(d)
    t, y = _data(g)
    assert [c.name for c in g.channels] == ["Movement Cage"] and len(g.segments) == 2
    assert np.nanmax(y[(t > 2.3) & (t < 3.8)]) > 1 and t[-1] < 14.01
    assert np.nanmax(y[(t > 8.2) & (t < 13.8)]) < 0.2

    # later: the third one, in the same group
    d = open_()
    assert d.group.text() == "Video Top" and [s[2:] for s in d._states()] == [(True, True), (True, True), (False, False)]
    d._toggle(2)
    first = [s.path for s in g.segments]
    g = run(d)
    assert [s.path for s in g.segments[:2]] == first and len(g.segments) == 3 and not g.overlaps()
    assert len(load_exp(app.rec.path).groups) == 2 and g.link

    # zones moved in half of the first segment: only this half is computed again
    d = open_()
    assert all(s[3] for s in d._states())
    d.goto(4.0)
    d.cut()
    assert all(s[3] for s in d._states())         # a cut alone changes nothing
    before = _data(g)
    d.rois[0][1].setPos((500, 0))
    assert [s[3] for s in d._states()] == [True, False, True, True]
    g = run(d)
    t, y = _data(g)
    k = t < 3.9
    np.testing.assert_allclose(y[k], before[1][:len(y)][k], equal_nan=True)
    assert len(g.segments) == 4 and not g.overlaps()


@pytest.mark.parametrize("shift, scale", [(7.0, 1.0), (2.0, 1.01)])
def test_segment_added_after_a_resync(window, shift, scale):
    """Camera and group resynced between two computations: the new segment is in time with the images."""
    from snoopy.core import timesync as T
    from snoopy.io.exp import calibrate_video_file
    app, _qt, open_, run = window
    d = open_(False)
    d.goto(10.0)
    d.cut()
    d._toggle(1)
    run(d)
    rec = load_exp(app.rec.path)
    cam = rec.videos[0]
    T.move_with_linked(rec, "camera:Top", lambda: set_time_shift(rec, cam, shift) if scale == 1 else
                       calibrate_video_file(rec, cam, cam.files[0], shift, scale))
    save_exp(rec)
    d = open_()
    assert [s[3] for s in d._states()] == [True, False] and d._target() is not None
    assert d.segs[1]["t"] - d.segs[0]["t"] == pytest.approx(10 * scale, abs=1e-3)
    d._toggle(0)
    d._toggle(1)
    g = run(d)
    assert g.scale == pytest.approx(scale, abs=1e-6) and len(g.segments) == 2 and not g.overlaps()
    cam = load_exp(app.rec.path).videos[0]
    ref = M.compute(cam, M.MotionParams(every=2))
    t = np.concatenate([p[0] for p in ref["pieces"]])
    s = g.segments[1]
    assert s.start_sample / g.fs == pytest.approx(t[np.searchsorted(t, d.segs[1]["t"] + 1.5 / g.fs)], abs=1.6 / g.fs)
    assert (s.start_sample + s.n_samples) / g.fs == pytest.approx(t[-1], abs=2.1 / g.fs)
