"""Movement per zone of a camera, without GUI.

Measure: at each analysed frame, percentage of the pixels of the zone whose grey level changed by
more than `threshold` since the previous analysed frame. The value is dated at the second of the
two frames. One analysed frame out of `every`: the interval between two compared frames is thus
constant, and the sampling rate of the channels is fps / every.

Zones are polygons in fractions of the image (0…1), so independent of the analysis resolution.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np

from .frames import video_frames, video_info

WHOLE = "Whole image"


@dataclass
class Zone:
    name: str
    points: list                                  # [(x, y), …] in fractions of the image


@dataclass
class MotionParams:
    zones: list = field(default_factory=list)     # [Zone]; empty = whole image
    every: int = 1                                # one frame out of `every`
    threshold: float = 10.0                       # grey levels (0-255)
    width: int = 320                              # analysis width (pixels); 0 = original
    compensate: bool = True                       # remove the overall brightness change


def polygon_mask(points, h, w) -> np.ndarray:
    """Pixels (h, w) whose centre is inside the polygon (even-odd rule)."""
    pts = np.asarray(points, float) * (w, h)
    x, y = np.arange(w) + 0.5, (np.arange(h) + 0.5)[:, None]
    inside = np.zeros((h, w), bool)
    for (x0, y0), (x1, y1) in zip(pts, np.roll(pts, -1, axis=0)):
        if y0 == y1:
            continue
        cross = (y0 > y) != (y1 > y)
        inside ^= cross & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    return inside


def zone_indices(zones, h, w) -> list:
    """Flat pixel indices of each zone (whole image if there is no zone)."""
    if not zones:
        return [np.arange(h * w)]
    out = []
    for z in zones:
        idx = np.flatnonzero(polygon_mask(z.points, h, w))
        if not len(idx):
            raise ValueError(f"{z.name}: zone too small")
        out.append(idx)
    return out


def moving(prev, cur, threshold, compensate=True) -> np.ndarray:
    """Mask (h, w) of the pixels that changed by more than `threshold` grey levels."""
    d = cur.astype(np.int16) - prev
    if compensate:                                # light, exposure: same change over the image
        d = d - np.int16(np.median(d[::2, ::2]))
    return np.abs(d) > threshold


def movement(prev, cur, idx, threshold, compensate=True) -> np.ndarray:
    """% of moving pixels in each zone (idx: result of zone_indices)."""
    m = moving(prev, cur, threshold, compensate).ravel()
    return np.array([100.0 * np.count_nonzero(m[i]) / len(i) for i in idx], np.float32)


def channel_names(zones) -> list:
    return [f"Movement {z.name}" for z in zones] or [f"Movement {WHOLE}"]


def compute(camera, p: MotionParams, t0=None, t1=None, progress=None, cancel=None):
    """Movement over [t0, t1]: {"fs", "pieces": [(times, values (n, zones))], "errors"}. A new
    piece starts at each interruption of the video (no comparison across it) and at each video
    file (a file shifted later, alone, takes its own piece with it).
    progress(t) ; cancel() -> True: InterruptedError."""
    info = video_info(camera)
    if info is None:
        raise ValueError("no readable video file")
    fs = info["fps"] / p.every
    gap = max(1.0, 3 / fs)
    pieces, errors, idx = [], [], None
    ts, vs, prev, prev_t = [], [], None, None
    starts = np.array(sorted(f.start for f in camera.files)) - 0.5 / info["fps"]

    def close():
        nonlocal ts, vs
        if ts:
            pieces.append((np.array(ts), np.stack(vs)))
        ts, vs = [], []

    for t, im in video_frames(camera, t0, t1, p.every, p.width or None,
                              on_error=lambda path, msg: errors.append(f"{os.path.basename(path)}: {msg}")):
        if cancel is not None and cancel():
            raise InterruptedError
        if prev is None or im.shape != prev.shape or t - prev_t > gap:
            close()
            if idx is None or prev is None or im.shape != prev.shape:
                idx = zone_indices(p.zones, *im.shape)
        else:
            if np.searchsorted(starts, t, "right") != np.searchsorted(starts, prev_t, "right"):
                close()                           # next video file: same comparison, new .bin
            ts.append(t)
            vs.append(movement(prev, im, idx, p.threshold, p.compensate))
        prev, prev_t = im, t
        if progress is not None:
            progress(t)
    close()
    return {"fs": fs, "pieces": pieces, "errors": errors}


def compute_parts(camera, parts, progress=None, cancel=None):
    """compute() on each part [(t0, t1, MotionParams)], in one result. The images on each side of a
    limit between two parts are not compared. progress(fraction of the total duration)."""
    total, before = sum(b - a for a, b, _p in parts) or 1.0, 0.0
    out = {"fs": None, "pieces": [], "errors": []}
    for a, b, p in parts:
        res = compute(camera, p, a, b, cancel=cancel, progress=None if progress is None else
                      lambda t, a=a, before=before: progress((before + t - a) / total))
        before += b - a
        out["fs"] = res["fs"]
        out["pieces"] += res["pieces"]
        out["errors"] += [e for e in res["errors"] if e not in out["errors"]]
    return out


def split_existing(group, start, parts):
    """Files of the group already in the recording that overlap `parts` [(t0, t1)], about to be
    computed again: (paths of these files, pieces [(times, values)] of what they hold outside
    `parts`, to be written again). `start`: start of the recording."""
    paths, pieces = [], []
    for s in group.segments:
        t0 = s.start_sample / group.fs
        if group.scale == 1.0 and s.tstart is not None:       # exact, not rounded to the sample
            t0 = (s.tstart - start).total_seconds() + group.shift + (s.shift or 0.0)
        rel = np.arange(len(s.data)) / group.fs_nominal if s.times is None else np.asarray(s.times)
        t = t0 + rel * group.scale
        keep = np.ones(len(t), bool)
        for a, b in parts:
            keep &= (t < a) | (t >= b)
        if keep.all():
            continue
        paths.append(s.path)
        lim = np.flatnonzero(np.diff(np.r_[0, keep.astype(int), 0]))
        for i, j in zip(lim[::2], lim[1::2]):
            pieces.append((t[i:j], np.array(s.data[i:j], np.float32)))
    return paths, pieces


def write(res, start, out_dir, base, scale=1.0) -> list:
    """Writes each piece to a NEW float32 .bin in `out_dir` (`<base>_<start>.bin`), with a time file
    if the instants differ from a regular grid by more than half a sample. `start`: start of the
    recording (aware datetime). `scale`: drift correction of the group the files are added to (its
    clock: real durations / scale). Returns the `files` argument of add_signal_group."""
    os.makedirs(out_dir, exist_ok=True)
    files, fs = [], res["fs"]
    base = "".join(c if c.isalnum() or c in "-_" else "_" for c in base)
    try:
        pieces = sorted(res["pieces"], key=lambda x: x[0][0])
        for k, (t, v) in enumerate(pieces):
            if k + 1 < len(pieces):               # no file over the next one, even by a rounded sample
                end = round(pieces[k + 1][0][0] * fs / scale)
                n = len(t)
                while n > 1 and max(round(t[0] * fs / scale) + n,
                                    round(t[0] * fs / scale) + int((t[n - 1] - t[0]) * fs / scale) + 1) > end \
                        and t[n - 1] > pieces[k + 1][0][0] - 2 * scale / fs:
                    n -= 1
                t, v = t[:n], v[:n]
            d = start + timedelta(seconds=float(t[0]))
            stem = os.path.join(out_dir, f"{base}_{d:%Y-%m-%d_%H-%M-%S}-{d.microsecond // 1000:03d}")
            path, k = stem + ".bin", 2
            while os.path.exists(path) or os.path.exists(path[:-4] + ".time"):
                path, k = f"{stem}_{k}.bin", k + 1
            rel = (t - t[0]) / scale
            irregular = np.abs(rel - np.arange(len(t)) / fs).max() > 0.5 / fs
            tp = path[:-4] + ".time" if irregular else ""
            files.append((path, d, len(t), tp))
            v.astype("<f4").tofile(path)
            if tp:
                rel.astype("<f8").tofile(tp)
    except BaseException:
        remove(files)
        raise
    return files


def remove(files):
    """Deletes the files just written by write() (failure only)."""
    for f in files:
        for p in (f[0], f[3]):
            if p and os.path.exists(p):
                os.remove(p)
