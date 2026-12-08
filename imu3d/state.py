"""Réglages du plugin pour l'enregistrement ouvert (gardés dans le .pysleep : recording_state) et
liens avec SnooPy : voies proposées, lecture au curseur, référence, voies d'angles.

État :
  {"acc": [{"spec": spec, "sign": ±1, "name": str} × 3],
   "mag": [... × 3] | None,
   "gyro": [... × 3] | None,                    (fusion : calcul de fond, résultat en cache)
   "fusion": {"gain": "fast" | "balanced" | "smooth"},
   "ref": {"t": s, "mode": "level" | "full", "acc": [3], "mag": [3] | None, "C": 3×3,
           "R": 3×3 | None (orientation fusionnée du capteur à la référence)} | None}
"""
from __future__ import annotations

import hashlib
import os
import re

import numpy as np

from snoopy.plugin import channel_key, tr

from . import fusion as F
from . import orientation as O

OP = "imu3d.angle"
OP_FUSED = "imu3d.fused"
OPS = (OP, OP_FUSED)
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
        if spec.get("op") in OPS:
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
    if "gyro" not in st:                               # (réglages d'avant la fusion : gyroscope deviné)
        st["gyro"] = guess(candidates(app), "gyr")
    st.setdefault("fusion", {"gain": "balanced"})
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
    """Orientation R (3×3, monde <- corps) à l'instant t, ou None : fusion (gyroscope) si elle est
    calculée, sinon accéléromètre (+ magnétomètre)."""
    C = np.asarray(st["ref"]["C"]) if st.get("ref") else None
    Rs = fused_sensor_matrix(app, st, t)
    if Rs is not None:
        R = Rs if C is None else Rs @ C.T
    else:
        a, m = read_vectors(app, st, t, VIEW_HALF)
        if a is None:
            return None
        R = O.frame(O.body(a[None], None, C), None if m is None else O.body(m[None], None, C))[0]
    return None if not np.all(np.isfinite(R)) else R


# ---------------------------------------------------------------------------- fusion (gyroscope)
_JOBS: dict = {}             # chemin du cache -> fusion.Job en cours


def uses_gyro(st) -> bool:
    return configured(st) and bool(st.get("gyro")) and len(st["gyro"]) == 3


def cache_path(app, st):
    """Fichier de cache des quaternions pour ces réglages (None sans gyroscope)."""
    if not uses_gyro(st) or app.rec is None:
        return None
    pre = hashlib.sha1(os.path.abspath(app.rec.path).encode()).hexdigest()[:8]
    return os.path.join(app.cache_dir(), f"{pre}_{F.cache_key(app.rec.path, st)}.q16")


def fused_ready(app, st):
    p = cache_path(app, st)
    return p if p and os.path.isfile(p) else None


def job(app, st):
    p = cache_path(app, st)
    return _JOBS.get(p) if p else None


def start_fusion(app, st):
    """Lance la fusion en tâche de fond (si besoin) ; renvoie le Job, ou None (rien à faire / impossible)."""
    p = cache_path(app, st)
    if p is None or os.path.isfile(p):
        return None
    j = _JOBS.get(p)
    if j is not None and not j.error:
        return j
    items = st["acc"] + st["gyro"] + (st.get("mag") or [])
    chans = [app.channel(it["spec"]) for it in items]
    if any(c is None for c in chans):
        return None
    pre = os.path.basename(p).split("_")[0]
    for f in os.listdir(os.path.dirname(p)):             # anciens résultats de cet enregistrement
        if f.startswith(pre + "_") and os.path.join(os.path.dirname(p), f) != p and f not in \
                {os.path.basename(k) + ".part" for k in _JOBS}:
            try:
                os.remove(os.path.join(os.path.dirname(p), f))
            except OSError:
                pass
    j = F.Job(chans, [float(it["sign"]) for it in items], F.gyro_scale(chans[3].unit), chans[0].fs,
              st["fusion"].get("gain", "balanced"), p)
    _JOBS[p] = j.start()
    return j


def cancel_all():
    for j in _JOBS.values():
        j.cancel()
    _JOBS.clear()


def fused_sensor_matrix(app, st, t):
    p = fused_ready(app, st)
    if p is None:
        return None
    ch = app.channel(st["acc"][0]["spec"])
    s = int(round(t * ch.fs))
    q = F.read_quats(p, max(0, s), max(0, s) + 1)
    if q is None or not len(q) or not np.isfinite(q[0, 0]):
        return None
    return F.enu(q)[0]


# ---------------------------------------------------------------------------- référence
def set_reference(app, st, t, mode="level") -> bool:
    a, m = read_vectors(app, st, t, REF_HALF)
    if a is None or not np.all(np.isfinite(a)):
        return False
    Rs = fused_sensor_matrix(app, st, t)
    st["ref"] = {"t": float(t), "mode": mode, "acc": a.tolist(), "mag": None if m is None else m.tolist(),
                 "R": None if Rs is None else Rs.tolist()}
    st["ref"]["C"] = _mounting(st["ref"]).tolist()
    return True


def _mounting(ref):
    """Correction de montage ; avec la fusion, « tout à zéro » prend le cap fusionné de la référence."""
    a = np.asarray(ref["acc"])
    m = None if ref.get("mag") is None else np.asarray(ref["mag"])
    if ref["mode"] != "full" or ref.get("R") is None:
        return O.mounting(a, m, ref["mode"])
    C = O.mounting(a, None, "level")
    return O.zero_heading(C, np.asarray(ref["R"]) @ C.T)


def set_mode(st, mode) -> None:
    ref = st.get("ref")
    if ref:
        ref["mode"] = mode
        ref["C"] = _mounting(ref).tolist()


# ---------------------------------------------------------------------------- voies d'angles
def angle_spec(st, out, cache=None) -> dict:
    ref = st.get("ref")
    p = {"out": out, "C": ref["C"] if ref else None, "rel_heading": bool(ref and ref["mode"] == "full"),
         "name": NAMES[out]}
    if cache:                                          # fusion : quaternions en cache
        p.update(cache=cache, stamp=os.path.getmtime(cache))
        return {"op": OP_FUSED, "args": [a["spec"] for a in st["acc"]], "p": p}
    p["signs"] = signs(st)
    return {"op": OP, "args": input_specs(st), "p": p}


def angle_lanes(app) -> list:
    return [l for l in getattr(app.ctx, "lanes", []) if l.traces and l.traces[0].spec.get("op") in OPS]


def update_angle_lanes(app, st, wanted=None) -> int:
    """Voies d'angles recréées avec les réglages actuels (axes, référence) ; wanted : sorties à
    avoir (None = celles déjà affichées). Renvoie le nombre de voies."""
    old = angle_lanes(app)
    have = [l.traces[0].spec["p"].get("out") for l in old]
    if wanted is not None:
        st["outs"] = list(wanted)                      # voies voulues (le cap peut attendre la fusion)
    else:
        wanted = st.get("outs", have)
    outs = [o for o in O.OUTPUTS if o in wanted]
    cache = fused_ready(app, st)
    if "heading" in outs and not st.get("mag") and not cache:
        outs.remove("heading")
    after = old[-1] if old else None
    if after is None:                                  # après les voies de l'accéléromètre
        keys = [repr(a["spec"]) for a in st["acc"]]
        after = next((l for l in reversed(getattr(app.ctx, "lanes", []))
                      if l.traces and repr(l.traces[0].spec) in keys), None)
    made = []
    for o in outs:
        lane = app.new_lane(angle_spec(st, o, cache), after, NAMES[o])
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
