"""Sequential reading of the images of a camera (element of rec.videos), each with its time in the
recording. No GUI, nothing from SnooPy.

Same times as the video panel of SnooPy: file start (shifts included), per-frame timer file
(<video>_Timers.txt) if there is one, stretch (drift correction). Video files are only read.
A camera has `fps` and `files`; a file has `path`, `start` (s in the recording), `duration`,
`scale` (stretch) and `timestamps` (timer file or "").
"""
from __future__ import annotations

import itertools
import os
import re
from datetime import datetime

import numpy as np

_STAMP = re.compile(r"(\d{4})-(\d{2})-(\d{2})[_ T](\d{2})[-:](\d{2})[-:](\d{2})(?:[.\-,](\d{1,6}))?")


def span(f) -> float:
    """Duration of a file on the time line of the recording."""
    return max(f.duration, 0.0) * (f.scale or 1.0)


# ------------------------------------------------------------------ times
def _stamp(line):
    m = _STAMP.search(line)
    if not m:
        return None
    *d, frac = m.groups()
    try:
        return datetime(*map(int, d), int((frac or "0").ljust(6, "0")[:6]))
    except ValueError:
        return None


def read_timers(path) -> np.ndarray | None:
    """Time of each image (s since the first dated image), one line per image; images without a
    date ("No Date") are interpolated. None if there is no date."""
    vals, t0 = [], None
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                d = _stamp(line)
                if d is not None:
                    t0 = t0 or d
                    vals.append((d - t0).total_seconds())
                elif t0 is not None and line.strip():
                    vals.append(np.nan)
    except OSError:
        return None
    if not vals:
        return None
    v = np.asarray(vals, float)
    ok, i = np.isfinite(v), np.arange(len(v))
    return np.maximum.accumulate(np.interp(i, i[ok], v[ok]))     # never back in time


def _timers(f):
    return read_timers(f.timestamps) if f.timestamps else None


# ------------------------------------------------------------------ decoding
def _open(path):
    import av
    c = av.open(path)
    if not c.streams.video:
        c.close()
        raise ValueError(f"{os.path.basename(path)}: no video stream")
    s = c.streams.video[0]
    s.thread_type = "AUTO"
    return c, s


def _rate(s, camera) -> float:
    return float(s.average_rate or camera.fps or 25)


def _seek(c, s, local, margin=2.0):
    """Images from the key image at or before `local` s. Some recorders write an index without any
    key image: the normal seek then fails; go to any packet before `local` and start at the first
    real key image, further back if needed."""
    try:
        c.seek(int(local / s.time_base), stream=s, backward=True, any_frame=False)
        return c.decode(s)
    except Exception:                             # noqa: BLE001 — index without key image
        pass
    while True:
        start = max(0.0, local - margin)
        c.seek(int(start / s.time_base), stream=s, backward=True, any_frame=True)
        it = c.decode(s)
        key = None
        for fr in it:
            if fr.key_frame:
                key = fr
                break
            if fr.time is not None and fr.time > local + 60:
                break
        if start <= 0 or (key is not None and (key.time is None or key.time <= local)):
            return iter(()) if key is None else itertools.chain([key], it)
        margin *= 4


def video_info(camera) -> dict | None:
    """{"width", "height", "fps"} of the first readable file (fps: real rate in the recording, from
    the timer file and the stretch if any); None if no file can be read."""
    for f in sorted(camera.files, key=lambda f: f.start):
        if not os.path.isfile(f.path):
            continue
        try:
            c, s = _open(f.path)
        except Exception:                         # noqa: BLE001 — unreadable file: next one
            continue
        with c:
            fps, times = _rate(s, camera), _timers(f)
            if times is not None and len(times) > 1 and times[-1] > times[0]:
                fps = (len(times) - 1) / float(times[-1] - times[0])
            return {"width": s.codec_context.width, "height": s.codec_context.height,
                    "fps": fps / (f.scale or 1.0)}
    return None


def video_frames(camera, t0=None, t1=None, every=1, width=None, on_error=None):
    """Generator (t, image) between t0 (included) and t1 (excluded), in s from the start of the
    recording (None = no limit), in time order. image: uint8 grey levels (h, w), reduced to `width`
    pixels wide (never enlarged). every=k: one image out of k. Missing or damaged file: skipped or
    cut short, on_error(path, message) called if given, otherwise the error is raised."""
    last_t = -np.inf                              # overlapping files: never back in time
    for f in sorted(camera.files, key=lambda f: f.start):
        if t1 is not None and f.start >= t1:
            break
        if t0 is not None and f.duration > 0 and f.start + span(f) <= t0:
            continue
        try:
            for t, fr in _file_frames(camera, f, t0, t1, max(1, int(every))):
                if t > last_t:
                    last_t = t
                    yield t, _grey(fr, width)
        except Exception as e:                    # noqa: BLE001 — missing file, FFmpeg error
            if on_error is None:
                raise
            on_error(f.path, str(e))


def _grey(fr, width):
    w, h = fr.width, fr.height
    if width and width < w:
        w, h = int(width), max(1, int(round(h * width / w)))
    return fr.reformat(width=w, height=h, format="gray", interpolation="AREA").to_ndarray()


def _file_frames(camera, f, t0, t1, every):
    if not os.path.isfile(f.path):
        raise FileNotFoundError(f"{f.path}: file not found")
    scale = f.scale or 1.0
    c, s = _open(f.path)
    with c:
        fps, times = _rate(s, camera), _timers(f)
        first = 0.0                               # time in the file of the first image wanted
        if t0 is not None and t0 > f.start:
            first = (t0 - f.start) / scale
            if times is not None:
                first = int(np.searchsorted(times, first - 1e-6)) / fps
        n = 0
        for k, fr in enumerate(_seek(c, s, first) if first > 1.0 else c.decode(s)):
            local = fr.time if fr.time is not None else k / fps
            if local < first - 0.5 / fps:
                continue
            if times is not None:
                i = int(round(local * fps))
                if i >= len(times):               # images without a time: not usable
                    break
                local = float(times[i])
            t = f.start + local * scale
            if t0 is not None and t < t0 - 1e-6:
                continue
            if t1 is not None and t >= t1:
                break
            if n % every == 0:
                yield t, fr
            n += 1
