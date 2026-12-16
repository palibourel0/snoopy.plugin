"""Video signals plugin: frames and their times, movement per zone, channels added to a .exp."""
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from snoopy.io.exp import VideoFile, VideoGroup, format_tstart, load_exp, save_exp, write_exp_v2
from snoopy.plugin import add_signal_group
from videosignals import motion as M
from videosignals.frames import video_frames, video_info

FPS, W, H = 20, 160, 120
T0 = datetime(2026, 1, 1, 8, tzinfo=timezone(timedelta(hours=1)))
LEFT = M.Zone("Left", [(0, 0), (0.5, 0), (0.5, 1), (0, 1)])
RIGHT = M.Zone("Right", [(0.5, 0), (1, 0), (1, 1), (0.5, 1)])


def write_video(path, n, flash=None):
    """White square moving in the left half between 2 and 4 s; the right half never moves."""
    import av
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=FPS)
        s.width, s.height, s.pix_fmt, s.bit_rate = W, H, "yuv420p", 4_000_000
        for i in range(n):
            img = np.full((H, W, 3), 60 if flash is None or i < flash else 100, np.uint8)
            x = 10 + 2 * min(max(i - 2 * FPS, 0), 2 * FPS) % 50
            img[40:60, x:x + 20] = 200
            for pkt in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


def camera(path, n, start=0.0, **kw):
    return VideoGroup("Top", FPS, [VideoFile(str(path), start, n / FPS, T0 + timedelta(seconds=start), **kw)])


def test_frames_times_every_and_range(tmp_path):
    p = tmp_path / "a.avi"
    write_video(p, 100)
    cam = camera(p, 100, start=5.0)
    assert video_info(cam) == {"width": W, "height": H, "fps": FPS}
    fr = list(video_frames(cam))
    assert len(fr) == 100 and fr[0][1].shape == (H, W) and fr[0][1].dtype == np.uint8
    np.testing.assert_allclose([t for t, _ in fr], 5 + np.arange(100) / FPS, atol=1e-3)
    part = list(video_frames(cam, 7.0, 8.0, every=4, width=80))
    np.testing.assert_allclose([t for t, _ in part], 7 + np.arange(5) * 0.2, atol=1e-3)
    assert part[0][1].shape == (60, 80)


def test_frames_timers_and_stretch(tmp_path):
    p = tmp_path / "a.avi"
    write_video(p, 60)
    at = np.arange(60) / FPS + np.where(np.arange(60) >= 30, 10.0, 0)     # 10 s pause after image 30
    tf = tmp_path / "a_Timers.txt"
    tf.write_text("\n".join(f"{i} {T0.replace(tzinfo=None) + timedelta(seconds=x):%Y-%m-%d_%H-%M-%S.%f}"
                            for i, x in enumerate(at)))
    cam = VideoGroup("Top", FPS, [VideoFile(str(p), 2.0, at[-1], T0, str(tf), 0.0, 1.5)])
    np.testing.assert_allclose([t for t, _ in video_frames(cam)], 2 + at * 1.5, atol=1e-3)
    t = [t for t, _ in video_frames(cam, 2 + 11.0 * 1.5)]
    np.testing.assert_allclose(t, 2 + at[at >= 11.0 - 1e-6] * 1.5, atol=1e-3)
    res = M.compute(cam, M.MotionParams())
    assert len(res["pieces"]) == 2                                       # nothing compared across the pause


def test_missing_and_damaged_files(tmp_path):
    p = tmp_path / "a.avi"
    write_video(p, 40)
    (tmp_path / "bad.avi").write_bytes(b"not a video" * 100)
    cam = camera(p, 40)
    cam.files += [VideoFile(str(tmp_path / n), 10.0 + i, 1.0, T0) for i, n in enumerate(("none.avi", "bad.avi"))]
    with pytest.raises(FileNotFoundError):
        list(video_frames(cam))
    res = M.compute(cam, M.MotionParams())
    assert len(res["errors"]) == 2 and sum(len(t) for t, _ in res["pieces"]) == 39


def test_mask():
    m = M.polygon_mask([(0, 0), (0.5, 0), (0.5, 1), (0, 1)], 10, 20)
    assert m[:, :10].all() and not m[:, 10:].any()
    assert abs(M.polygon_mask([(0, 0), (1, 0), (0, 1)], 200, 200).mean() - 0.5) < 0.01
    with pytest.raises(ValueError):
        M.zone_indices([M.Zone("x", [(0.1, 0.1), (0.1001, 0.1), (0.1, 0.1001)])], 10, 10)


def test_movement_per_zone(tmp_path):
    p = tmp_path / "a.avi"
    write_video(p, 120)
    res = M.compute(camera(p, 120), M.MotionParams([LEFT, RIGHT], every=2))
    (t, v), = res["pieces"]
    assert res["fs"] == FPS / 2 and abs(t[0] - 0.1) < 1e-3
    run = (t > 2.15) & (t < 3.95)
    assert (v[run, 0] > 0.5).all()
    assert v[(t < 1.95) | (t > 4.15), 0].max() < 0.1 and v[:, 1].max() < 0.1


def test_one_piece_per_video_file(tmp_path):
    """Files that follow each other: one .bin each, without losing the comparison between them."""
    cam = camera(tmp_path / "a.avi", 40)
    write_video(tmp_path / "a.avi", 40)
    write_video(tmp_path / "b.avi", 40)
    second = camera(tmp_path / "b.avi", 40, start=cam.files[0].start + cam.files[0].duration)
    cam.files += second.files
    pieces = M.compute(cam, M.MotionParams([]))["pieces"]
    assert len(pieces) == 2 and sum(len(t) for t, _v in pieces) == 80 // M.MotionParams([]).every - 1
    assert abs(pieces[1][0][0] - second.files[0].start) < 1e-3


def test_brightness_compensation(tmp_path):
    p = tmp_path / "a.avi"
    write_video(p, 30, flash=20)
    on = M.compute(camera(p, 30), M.MotionParams([RIGHT]))["pieces"][0][1]
    off = M.compute(camera(p, 30), M.MotionParams([RIGHT], compensate=False))["pieces"][0][1]
    assert on.max() < 1 and off.max() > 90


def test_cancel(tmp_path):
    p = tmp_path / "a.avi"
    write_video(p, 30)
    with pytest.raises(InterruptedError):
        M.compute(camera(p, 30), M.MotionParams(), cancel=lambda: True)


def make_exp(tmp_path, n=120, start=3.0, **kw):
    np.zeros((1000, 1), "<i2").tofile(tmp_path / "a.bin")
    write_video(tmp_path / "top.avi", n)
    exp = str(tmp_path / "v.exp")
    write_exp_v2(exp, [{"Name": "G", "SamplingRate": 100, "AcquisitionType": "int16", "NbChan": 1,
                        "Files": [{"FileName": "a.bin", "TStart": format_tstart(T0)}],
                        "Channels": [{"Name": "C"}]}])
    rec = load_exp(exp)
    rec.videos.append(camera(tmp_path / "top.avi", n, start=start, **kw))
    save_exp(rec)
    return load_exp(exp)


@pytest.mark.parametrize("scale", [1.0, 1.05])
def test_channels_in_the_recording(tmp_path, scale):
    """The channels read back by SnooPy are in time with the video, drift correction included."""
    rec = make_exp(tmp_path, scale=scale)
    cam = rec.videos[0]
    assert cam.files[0].scale == scale
    res = M.compute(cam, M.MotionParams([LEFT, RIGHT]))
    files = M.write(res, rec.start, str(tmp_path / "Bin"), "Video Top")
    new, _bak, _n = add_signal_group(rec.path, "Video Top", res["fs"], files,
                                     [(c, "%") for c in M.channel_names([LEFT, RIGHT])])
    g = next(g for g in new.groups if g.name == "Video Top")
    assert [c.name for c in g.channels] == ["Movement Left", "Movement Right"] and g.channels[0].unit == "%"
    s0 = int(3 * g.fs)
    y = g.channels[0].read(s0, s0 + int(6 * scale * g.fs))
    on = np.flatnonzero(np.nan_to_num(y) > 0.3) / g.fs
    assert abs(on[0] - 2 * scale) < 0.15 and abs(on[-1] - 4 * scale) < 0.15
    assert [v.name for v in new.videos] == ["Top"]


class _App:
    """Plugin API reduced to what the window uses."""

    def __init__(self, rec):
        self.rec, self.window, self.view, self.st, self.opened = rec, None, (0.0, 10.0), {}, []

    def recording_state(self):
        return self.st

    def save_current(self):
        return True

    def open_recording(self, path, ask_save=True):
        self.opened.append(path)

    def save_view(self):
        pass

    def message(self, *_a):
        pass


def _wait(app, cond, s=20):
    import time
    end = time.monotonic() + s
    while not cond():
        assert time.monotonic() < end, "timeout"
        app.processEvents()
        time.sleep(0.01)


def test_window(tmp_path, monkeypatch):
    """Zones, preview, computation, then zones found again at the next opening."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QMessageBox
    qt = QApplication.instance() or QApplication([])

    def modal(*a):
        raise AssertionError(a[1:3])
    for k in ("warning", "critical"):
        monkeypatch.setattr(QMessageBox, k, staticmethod(modal))
    from videosignals.dialog import VideoSignalsDialog
    app = _App(make_exp(tmp_path))
    d = VideoSignalsDialog(app)
    assert d.every.currentData() == 2 and abs(d.cursor - 3) < 1e-3       # 10 Hz; first image of the window
    for kind in ("rect", "ellipse", "polygon"):
        d.add_zone(kind)
    d.rois[0][1].setPos((0, 0))
    d.rois[0][1].setSize((500, d.size_xy[1]))
    d.rois[0][3].setText("Cage")
    z = d.zone_list()
    np.testing.assert_allclose(z[0].points, LEFT.points, atol=1e-6)
    assert abs(M.polygon_mask(z[1].points, 400, 400).mean() - np.pi * 0.15 ** 2) < 0.003
    np.testing.assert_allclose(z[2].points[0], (0.38, 0.38), atol=1e-6)
    d.preview()
    _wait(qt, lambda: d.frames is not None)
    d.line.setValue(3.0)
    assert d.over.image[..., 3].any()
    assert len(d.plot.listDataItems()) == 3
    d.run()
    _wait(qt, lambda: app.opened)
    g = load_exp(app.rec.path).groups[-1]
    assert g.name == "Video Top"
    cam = load_exp(app.rec.path).videos[0]
    assert g.link and getattr(cam, "link", g.link) == g.link              # follows the resyncs of its camera
    assert [c.name for c in g.channels] == ["Movement Cage", "Movement Zone 2", "Movement Zone 3"]
    app.rec = load_exp(app.rec.path)
    import json
    app.st = json.loads(json.dumps(app.st))                               # kept as JSON in the .pysleep
    d2 = VideoSignalsDialog(app)
    for a, b in zip(z, d2.zone_list(), strict=True):
        assert a.name == b.name
        np.testing.assert_allclose(a.points, b.points, atol=1e-6)
    assert d2.group.text() == "Video Top" and d2._states()[0][3]           # same group, already done
    d2.reject()


def test_seek_without_key_index(tmp_path):
    """Index without key image (some recorders): same images as with the normal seek."""
    import av
    from videosignals.frames import _seek
    p = tmp_path / "a.avi"
    write_video(p, 200)

    class NoKey:
        def __init__(self, c):
            self.c = c

        def seek(self, *a, any_frame=False, **k):
            if not any_frame:
                raise PermissionError(1, "Operation not permitted")
            self.c.seek(*a, any_frame=True, **k)

        def decode(self, s):
            return self.c.decode(s)
    with av.open(str(p)) as c:
        s = c.streams.video[0]
        for local in (0.5, 3.0, 8.0):
            t = [fr.time for fr in _seek(NoKey(c), s, local)]
            assert t[0] <= local + 1e-6 and abs(min(t, key=lambda x: abs(x - local)) - local) < 0.5 / FPS


def test_same_times_as_snoopy(tmp_path):
    """The timer file is read as SnooPy reads it (undated images included)."""
    from snoopy.io.videotimers import read_timers as ref
    from videosignals.frames import read_timers
    p = tmp_path / "t.txt"
    p.write_text("TimerCnt Image TimeStamp\n1 2026-01-01_08-00-00.000\n2 No Date\n3 2026-01-01_08-00-00.100\n"
                 "4 2026-01-01_08-00-00-050\n5 No Date\n")
    np.testing.assert_allclose(read_timers(str(p)), ref(str(p)))
