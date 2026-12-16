"""Segments of a camera, without GUI: cuts in time, zones of each segment, what is already computed.

The zones are THE SAME in every segment (same names, same order: one channel each); only their
geometry changes from one segment to the next, e.g. when the camera has moved.

A segment is a dict {"t", "on", "zones"}: it runs from `t` (s in the recording) to the next one, the
last one to the end of the camera; on = to be analysed. A zone is a dict {"kind", "name", "xy",
"angle"}, `xy` in fractions of the image (polygon: its points; rect, ellipse: position, size).

Kept times are anchored to a video file (its name, time in the file): they follow the camera when it
is shifted later, like the channels linked to it.
"""
from __future__ import annotations

import hashlib
import json
import math
import os

from .frames import span

MIN_LEN = 0.5                                     # s: shortest segment
TOL = 0.05                                        # s: precision of the limits of what is computed


def bounds(camera) -> tuple:
    """(start, end) of the camera, s in the recording."""
    return min(f.start for f in camera.files), max(f.start + span(f) for f in camera.files)


# ------------------------------------------------------------------ anchored times
def anchor(camera, t) -> dict:
    files = sorted(camera.files, key=lambda f: f.start)
    f = next((f for f in reversed(files) if f.start <= t + 1e-9), files[0])
    return {"file": os.path.basename(f.path), "v": (t - f.start) / (f.scale or 1.0)}


def time_of(camera, a) -> float | None:
    f = next((f for f in camera.files if os.path.basename(f.path) == a.get("file")), None)
    return None if f is None else f.start + a["v"] * (f.scale or 1.0)


# ------------------------------------------------------------------ segments
def whole(camera, zones=()) -> list:
    return [{"t": bounds(camera)[0], "on": True, "zones": [dict(z) for z in zones]}]


def ranges(camera, segs) -> list:
    """[(start, end)] of the segments."""
    end = max(bounds(camera)[1], segs[-1]["t"])
    return [(s["t"], n["t"] if n else end) for s, n in zip(segs, segs[1:] + [None])]


def at(segs, t) -> int:
    """Segment displayed at time t."""
    return max([0] + [i for i, s in enumerate(segs) if s["t"] <= t + 1e-6])


def cut(camera, segs, t) -> int | None:
    """New segment from t on, with the zones of the one it cuts; its index (None: too short)."""
    i = at(segs, t)
    a, b = ranges(camera, segs)[i]
    if t - a < MIN_LEN or b - t < MIN_LEN:
        return None
    segs.insert(i + 1, {"t": float(t), "on": segs[i]["on"], "zones": [dict(z) for z in segs[i]["zones"]]})
    return i + 1


def merge(segs, i):
    """Removes the cut at the start of segment i: it joins the previous one, with its zones."""
    if 0 < i < len(segs):
        segs.pop(i)


def save(camera, segs) -> list:
    return [{"at": anchor(camera, s["t"]) if i else None, "on": s["on"], "zones": s["zones"]}
            for i, s in enumerate(segs)]


def load(camera, data) -> list:
    """Segments kept by save(); a cut in a video no longer in the recording is dropped."""
    out = whole(camera, data[0]["zones"])
    out[0]["on"] = bool(data[0].get("on", True))
    rest = [(time_of(camera, d["at"]), d) for d in data[1:] if d.get("at")]
    for t, d in sorted((x for x in rest if x[0] is not None), key=lambda x: x[0]):
        if t - out[-1]["t"] >= MIN_LEN / 2:
            out.append({"t": t, "on": bool(d.get("on", True)), "zones": [dict(z) for z in d["zones"]]})
    return out


# ------------------------------------------------------------------ zones
def zone_points(z, ratio) -> list:
    """Outline of a zone, [(x, y)] in fractions of the image. ratio: height / width (angles)."""
    if z["kind"] == "polygon":
        return [tuple(p) for p in z["xy"]]
    (x, y), (w, h) = z["xy"]
    y, h = y * ratio, h * ratio
    if z["kind"] == "rect":
        pts = [(0, 0), (w, 0), (w, h), (0, h)]
    else:
        pts = [(w / 2 * (1 + math.cos(k * math.pi / 32)), h / 2 * (1 + math.sin(k * math.pi / 32))) for k in range(64)]
    c, s = math.cos(math.radians(z.get("angle", 0.0))), math.sin(math.radians(z.get("angle", 0.0)))
    return [(x + c * p - s * q, (y + s * p + c * q) / ratio) for p, q in pts]


# ------------------------------------------------------------------ what is computed
def signature(zones, settings) -> str:
    """Identifies the geometry of the zones and the settings used for a computation."""
    g = [[z["kind"], z["name"], [[round(c, 5) for c in p] for p in z["xy"]], round(z.get("angle", 0.0), 3)]
         for z in zones]
    return hashlib.md5(json.dumps([g, settings], sort_keys=True).encode()).hexdigest()[:16]


def covered(runs, a, b, sig) -> bool:
    """True if [a, b] is entirely computed with this signature. runs: [(a, b, signature)] in s."""
    t = a
    for p, q, s in sorted(runs):
        if s == sig and p <= t + TOL:
            t = max(t, q)
    return t >= b - TOL


def add_run(runs, a, b, sig) -> list:
    """runs where [a, b] is now computed with `sig` (replaces what was there)."""
    out = []
    for p, q, s in runs:
        if q <= a or p >= b:
            out.append((p, q, s))
            continue
        if p < a - TOL:
            out.append((p, a, s))
        if q > b + TOL:
            out.append((b, q, s))
    return sorted(out + [(a, b, sig)])


def save_runs(camera, runs) -> list:
    return [{"a": anchor(camera, a), "b": anchor(camera, b - 1e-6), "sig": s} for a, b, s in runs]


def load_runs(camera, data) -> list:
    out = [(time_of(camera, d["a"]), time_of(camera, d["b"]), d["sig"]) for d in data or []]
    return sorted(r for r in out if r[0] is not None and r[1] is not None)
