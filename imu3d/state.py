"""Réglages du plugin pour l'enregistrement ouvert (gardés dans le .pysleep : recording_state) et
liens avec SnooPy : voies proposées, lecture au curseur, référence, voies d'angles.

État :
  {"acc": [{"spec": spec, "sign": ±1, "name": str} × 3],
   "mag": [... × 3] | None,
   "ref": {"t": s, "mode": "level" | "full", "acc": [3], "mag": [3] | None, "C": 3×3} | None}
"""
from __future__ import annotations

import re

import numpy as np

from snoopy.plugin import channel_key, tr

from . import orientation as O

OP = "imu3d.angle"
AXES = "XYZ"
SENSORS = (("acc", r"acc"), ("mag", r"mag"))
NAMES = {"roll": "Roll", "pitch": "Pitch", "heading": "Heading", "tilt": "Tilt from vertical"}
REF_HALF = 0.5               # référence : moyenne sur ± 0,5 s autour du curseur
VIEW_HALF = 0.25             # vue 3D : médiane sur ± 0,25 s (bruit, petits mouvements)


def state(app) -> dict:
    return app.recording_state()


# ---------------------------------------------------------------------------- voies proposées
def candidates(app) -> list[tuple[str, dict]]:
    """[(nom, spec)] : voies affichées (dont « … cal ») puis voies brutes non affichées."""
    out, seen = [], set()
    for lane in getattr(app.ctx, "lanes", []):
        if not lane.traces:
            continue
        spec = lane.traces[0].spec
        if spec.get("op") == OP:
            continue
        k = repr(spec)
        if k not in seen:
            seen.add(k)
            out.append((lane.name, spec))
    for c in (app.rec.channels if app.rec is not None else []):
        spec = {"op": "ch", "key": channel_key(c)}
        if repr(spec) not in seen:
            seen.add(repr(spec))
            out.append((c.name, spec))
    return out


def guess(cands, key) -> list | None:
    """Voies X, Y, Z d'un capteur d'après les noms ; voies calibrées (« … cal ») d'abord."""
    best = None
    for want_cal in (True, False):
        found = []
        for ax in AXES:
            pat = re.compile(rf"{key}\w*?[ _-]?{ax}(?![a-z])", re.I)
            hit = next(((n, s) for n, s in cands if pat.search(n) and (n.lower().endswith(" cal") == want_cal)),
                       None)
            found.append(hit)
        if all(found):
            best = found
            break
    if best is None:
        return None
    return [{"spec": s, "sign": 1, "name": n} for n, s in best]


def ensure_defaults(app) -> dict:
    st = state(app)
    if "acc" not in st:
        cands = candidates(app)
        st["acc"] = guess(cands, "acc")
        st["mag"] = guess(cands, "mag")
        st.setdefault("ref", None)
    return st


def configured(st) -> bool:
    return bool(st.get("acc")) and len(st["acc"]) == 3


def signs(st) -> list:
    out = [float(a["sign"]) for a in st["acc"]]
    if st.get("mag"):
        out += [float(a["sign"]) for a in st["mag"]]
    return out


def input_specs(st) -> list:
    return [a["spec"] for a in st["acc"]] + ([a["spec"] for a in st["mag"]] if st.get("mag") else [])


# ---------------------------------------------------------------------------- lecture
def read_vectors(app, st, t, half):
    """Moyennes robustes (médianes) de l'accéléromètre et du magnétomètre sur [t ± half] :
    (acc (3,), mag (3,) | None), repère du capteur (voies et signes choisis), ou (None, None)."""
    def vec(items, robust=True):
        out = []
        for it in items:
            ch = app.channel(it["spec"])
            if ch is None:
                return None
            s0 = max(0, int((t - half) * ch.fs))
            s1 = min(ch.n_samples, max(s0 + 1, int((t + half) * ch.fs) + 1))
            if s1 <= s0:
                return None
            x = np.asarray(ch.read(s0, s1), np.float64).ravel()
            x = x[np.isfinite(x)]
            if not x.size:
                return None
            out.append((np.median(x) if robust else np.mean(x)) * float(it["sign"]))
        return np.array(out)
    if not configured(st):
        return None, None
    a = vec(st["acc"])
    m = vec(st["mag"]) if st.get("mag") else None
    return a, m


def matrix_at(app, st, t):
    """Orientation R (3×3, monde <- corps) à l'instant t, ou None."""
    a, m = read_vectors(app, st, t, VIEW_HALF)
    if a is None:
        return None
    C = np.asarray(st["ref"]["C"]) if st.get("ref") else None
    R = O.frame(O.body(a[None], None, C), None if m is None else O.body(m[None], None, C))[0]
    return None if not np.all(np.isfinite(R)) else R


# ---------------------------------------------------------------------------- référence
def set_reference(app, st, t, mode="level") -> bool:
    a, m = read_vectors(app, st, t, REF_HALF)
    if a is None or not np.all(np.isfinite(a)):
        return False
    C = O.mounting(a, m, mode)
    st["ref"] = {"t": float(t), "mode": mode, "acc": a.tolist(), "mag": None if m is None else m.tolist(),
                 "C": C.tolist()}
    return True


def set_mode(st, mode) -> None:
    ref = st.get("ref")
    if ref:
        ref["mode"] = mode
        ref["C"] = O.mounting(np.asarray(ref["acc"]), None if ref["mag"] is None else np.asarray(ref["mag"]),
                              mode).tolist()


# ---------------------------------------------------------------------------- voies d'angles
def angle_spec(st, out) -> dict:
    ref = st.get("ref")
    p = {"out": out, "signs": signs(st), "C": ref["C"] if ref else None,
         "rel_heading": bool(ref and ref["mode"] == "full"), "name": NAMES[out]}
    return {"op": OP, "args": input_specs(st), "p": p}


def angle_lanes(app) -> list:
    return [l for l in getattr(app.ctx, "lanes", []) if l.traces and l.traces[0].spec.get("op") == OP]


def update_angle_lanes(app, st, wanted=None) -> int:
    """Voies d'angles recréées avec les réglages actuels (axes, référence) ; wanted : sorties à
    avoir (None = celles déjà affichées). Renvoie le nombre de voies."""
    old = angle_lanes(app)
    have = [l.traces[0].spec["p"].get("out") for l in old]
    outs = [o for o in O.OUTPUTS if o in (wanted if wanted is not None else have)]
    if "heading" in outs and not st.get("mag"):
        outs.remove("heading")
    after = old[-1] if old else None
    if after is None:                                  # après les voies de l'accéléromètre
        keys = [repr(a["spec"]) for a in st["acc"]]
        after = next((l for l in reversed(getattr(app.ctx, "lanes", []))
                      if l.traces and repr(l.traces[0].spec) in keys), None)
    made = []
    for o in outs:
        lane = app.new_lane(angle_spec(st, o), after, NAMES[o])
        if lane is not None:
            made.append(lane)
            after = lane
    if old:
        app.ctx.remove_lanes(old)
    return len(made)


def ref_text(app, st) -> str:
    ref = st.get("ref")
    if not ref:
        return tr("Aucune (axes du capteur)")
    from snoopy.plugin import fmt_clock
    mode = tr("mise à plat") if ref["mode"] == "level" else tr("tout à zéro")
    return f"{fmt_clock(app.rec.start, ref['t'])} — {mode}" if app.rec is not None else mode
