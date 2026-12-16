"""Lecture des projets BORIS (Behavioral Observation Research Interactive Software).

Un projet .boris est un JSON (éventuellement compressé gzip) :
  * "behaviors_conf" : l'éthogramme — {"0": {"type": "State event" | "Point event"
    (± "with coding map"), "key", "code" (= nom), "description", "color", "category",
    "modifiers", "excluded"}, ...} ;
  * "subjects_conf" : {"0": {"key", "name", "description"}} ;
  * "observations" : {id: {"type": "MEDIA" | "LIVE" | "IMAGES", "date", "description",
    "time offset", "file": {"1": [vidéos du lecteur 1], ...}, "media_info": {"length":
    {chemin: durée}}, "events": [[temps, sujet, code, modificateur, commentaire, (image)]]}}.

Temps des événements (cf. boris/core.py : getLaps + TIME_OFFSET) :
    temps enregistré = temps dans la vidéo + « time offset ». Les observations ne
    sont pas liées aux vidéos de l'enregistrement : avec un « time offset » absolu
    (horodatage Unix), les temps sont des dates ; sinon des secondes depuis le début
    de l'enregistrement. Un décalage supplémentaire corrige un offset faux.
Les événements d'état sont des paires START / STOP successives d'un même
(sujet, comportement, modificateur) ; BORIS écrit lui-même les STOP des états
exclusifs.
"""
from __future__ import annotations

import gzip
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

STATE, POINT = "state", "point"

# référence de temps : comment passer du temps BORIS au temps de l'enregistrement
TIME_REFS = (
    ("epoch", "Date absolue (« time offset » = horodatage Unix UTC)"),
    ("rec", "Secondes depuis le début de l’enregistrement"),
)


@dataclass
class Behavior:
    code: str
    kind: str                      # STATE | POINT
    key: str = ""
    description: str = ""
    color: str = ""
    category: str = ""
    excluded: list = field(default_factory=list)
    modifiers: list = field(default_factory=list)


@dataclass
class Observation:
    id: str
    type: str = "MEDIA"
    date: datetime | None = None
    description: str = ""
    time_offset: float = 0.0
    media: list = field(default_factory=list)          # [(chemin, durée s)] du lecteur 1, dans l'ordre
    events: list = field(default_factory=list)         # [(t, sujet, code, modificateur, commentaire)]
    creation_offset: bool = False                      # media_creation_date_as_offset
    interval: tuple = (0.0, 0.0)                       # « observation time interval » (temps média)

    @property
    def media_length(self):
        return sum(d for _p, d in self.media)


@dataclass
class Interval:
    start: float                   # temps BORIS
    stop: float
    subject: str
    code: str
    modifier: str = ""
    comment: str = ""
    unpaired: bool = False


@dataclass
class Project:
    path: str
    name: str = ""
    behaviors: list = field(default_factory=list)      # dans l'ordre de l'éthogramme
    subjects: list = field(default_factory=list)       # noms
    observations: list = field(default_factory=list)

    def behavior(self, code):
        return next((b for b in self.behaviors if b.code == code), None)


def _f(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _ordered(d):
    """Dictionnaire {"0": ..., "1": ...} -> valeurs dans l'ordre numérique des clés."""
    if isinstance(d, list):
        return d
    return [d[k] for k in sorted(d or {}, key=lambda k: (int(k) if str(k).isdigit() else 1 << 30, str(k)))]


def _date(s):
    if not s:
        return None
    s = str(s).strip().replace("Z", "")
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    try:
        return datetime.fromisoformat(s).replace(tzinfo=None)
    except ValueError:
        return None


def _modifier_text(m):
    if m is None:
        return ""
    if isinstance(m, (list, tuple)):
        return "|".join(str(x) for x in m if str(x))
    return str(m)


def _modifier_names(mods):
    """Modificateurs d'un comportement : {"0": {"name", "values": [...]}} (ou ancienne chaîne)."""
    out = []
    if isinstance(mods, str):
        return [x for x in mods.replace("(", "|").replace(")", "|").split("|") if x.strip()]
    for m in _ordered(mods or {}):
        if isinstance(m, dict):
            vals = ", ".join(str(v) for v in m.get("values", []))
            out.append(f"{m.get('name', '')}: {vals}" if vals else str(m.get("name", "")))
    return out


def read_boris(path: str) -> Project:
    with open(path, "rb") as fh:
        raw = fh.read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    pj = json.loads(raw.decode("utf-8"))
    if "behaviors_conf" not in pj or "observations" not in pj:
        raise ValueError("ce fichier n'est pas un projet BORIS (behaviors_conf / observations absents)")
    p = Project(path, pj.get("project_name") or os.path.splitext(os.path.basename(path))[0])
    for b in _ordered(pj.get("behaviors_conf", {})):
        t = str(b.get("type", "Point event")).lower()
        ex = b.get("excluded", "")
        p.behaviors.append(Behavior(
            code=str(b.get("code", "")), kind=STATE if "state" in t else POINT, key=str(b.get("key", "") or ""),
            description=str(b.get("description", "") or ""), color=str(b.get("color", "") or ""),
            category=str(b.get("category", "") or ""),
            excluded=[x for x in (ex if isinstance(ex, list) else str(ex).split(",")) if str(x).strip()],
            modifiers=_modifier_names(b.get("modifiers"))))
    p.subjects = [str(s.get("name", "")) for s in _ordered(pj.get("subjects_conf", {})) if s.get("name")]
    for oid, o in (pj.get("observations") or {}).items():
        files = (o.get("file") or {}).get("1", []) or []
        lengths = (o.get("media_info") or {}).get("length", {}) or {}
        ob = Observation(str(oid), str(o.get("type", "MEDIA")), _date(o.get("date")), str(o.get("description", "") or ""),
                         _f(o.get("time offset", 0)), [(f, _f(lengths.get(f, 0))) for f in files],
                         creation_offset=bool(o.get("media_creation_date_as_offset", False)))
        iv = o.get("observation time interval") or [0, 0]
        if isinstance(iv, (list, tuple)) and len(iv) == 2:
            ob.interval = (_f(iv[0]), _f(iv[1]))
        for e in o.get("events", []) or []:
            if len(e) < 3:
                continue
            t = _f(e[0], float("nan"))
            if t != t:                                   # NaN (images sans horodatage)
                continue
            ob.events.append((t, str(e[1] or ""), str(e[2]), _modifier_text(e[3] if len(e) > 3 else ""),
                              str(e[4] or "") if len(e) > 4 else ""))
        ob.events.sort(key=lambda x: x[0])
        p.observations.append(ob)
    p.observations.sort(key=lambda o: (o.date or datetime.min, o.id))
    return p


def split_events(project: Project, obs: Observation):
    """-> (intervalles d'états, événements ponctuels [(t, sujet, code, modificateur, commentaire)]).
    Un état sans STOP se termine à la fin de l'observation (marqué unpaired)."""
    states, points, open_ = [], [], {}
    for t, subj, code, mod, com in obs.events:
        b = project.behavior(code)
        if b is None or b.kind == POINT:
            points.append((t, subj, code, mod, com))
            continue
        k = (subj, code, mod)
        if k in open_:
            t0, com0 = open_.pop(k)
            states.append(Interval(t0, t, subj, code, mod, " ; ".join(x for x in (com0, com) if x)))
        else:
            open_[k] = (t, com)
    if obs.interval[1] > obs.interval[0]:              # intervalle observé : fin des états ouverts
        end = obs.interval[1] + obs.time_offset
    else:
        end = max([e[0] for e in obs.events] + [obs.media_length + obs.time_offset])
    for (subj, code, mod), (t0, com) in open_.items():
        states.append(Interval(t0, max(end, t0), subj, code, mod, com, unpaired=True))
    states.sort(key=lambda i: i.start)
    return states, points


# ---------------------------------------------------------------------------
# Temps BORIS -> temps de l'enregistrement
# ---------------------------------------------------------------------------
def is_absolute(obs: Observation) -> bool:
    """Temps exprimés en horodatage Unix (« time offset » absolu ou date de création du média)."""
    return obs.creation_offset or obs.time_offset > 1e8 or bool(obs.events and obs.events[0][0] > 1e8)


def default_ref(obs: Observation, rec=None) -> str:
    return "epoch" if is_absolute(obs) else "rec"


def offset_datetime(seconds: float, utc_hours: float = 0.0):
    """Horodatage BORIS -> date/heure de l'horloge UTC+x (x = utc_hours).
    x = 0 : vrai horodatage Unix UTC. x = 1 : l'horodatage a été calculé avec
    l'heure locale UTC+1 prise pour de l'UTC (l'horloge affichée est conservée)."""
    return datetime.fromtimestamp(seconds, timezone.utc).replace(tzinfo=timezone(timedelta(hours=utc_hours)))


def fmt_utc(hours: float) -> str:
    sign = "+" if hours >= 0 else "−"
    h = abs(hours)
    return f"UTC{sign}{int(h)}" + (f":{int(round((h % 1) * 60)):02d}" if h % 1 else "")


class TimeMapper:
    """Temps BORIS -> secondes depuis le début de l'enregistrement, + décalage `extra`.
    "epoch" : le temps BORIS (temps vidéo + « time offset ») est un horodatage absolu,
    lu dans le fuseau UTC+`utc_hours` ; "rec" : des secondes depuis le début de
    l'enregistrement."""

    def __init__(self, obs: Observation, rec, ref: str, extra: float = 0.0, utc_hours: float = 0.0):
        self.obs, self.rec, self.ref = obs, rec, ref
        self.extra, self.utc_hours = float(extra), float(utc_hours)

    def __call__(self, t: float):
        if self.ref == "epoch":
            s = self.rec.start
            if s is None:
                return None
            if s.tzinfo is None:                         # début sans fuseau : heure locale du PC
                s = s.astimezone()
            r = (offset_datetime(t, self.utc_hours) - s).total_seconds()
        else:
            r = t
        return r + self.extra

    def offset_text(self) -> str:
        """« time offset » de l'observation, tel qu'importé (date absolue UTC+x, ou secondes)."""
        o = self.obs
        if self.ref == "epoch" and o.time_offset > 1e8:
            d = offset_datetime(o.time_offset, self.utc_hours)
            return d.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + " " + fmt_utc(self.utc_hours)
        return f"{o.time_offset:g} s"


def to_datetime(rec, r):
    """Temps de l'enregistrement -> date/heure (fuseau de l'enregistrement)."""
    return None if r is None or rec.start is None else rec.start + timedelta(seconds=r)


# ---------------------------------------------------------------------------
# Création des pistes SnooPy : une piste d'événements (états BORIS) et une
# piste de marqueurs (événements ponctuels BORIS), enregistrées dans Events/.
# ---------------------------------------------------------------------------
PALETTE = ["#f7768e", "#9ece6a", "#7aa2f7", "#e0af68", "#bb9af7", "#2ac3de", "#ff9e64", "#73daca",
           "#c0caf5", "#db4b4b", "#41a6b5", "#b4f9f8"]


def _color(c, i):
    c = (c or "").strip()
    if c:
        try:
            from PySide6.QtGui import QColor
            q = QColor(c)
            if q.isValid():
                return q.name()
        except ImportError:
            if c.startswith("#") and len(c) in (4, 7):
                return c
    return PALETTE[i % len(PALETTE)]


def behavior_states(project: Project, kind=None):
    """Éthogramme -> états SnooPy (code = rang dans l'éthogramme + 1) : Code -> nom,
    Key -> touche, Color -> couleur, Description, Category. Le Type choisit la piste
    (états -> événements, événements ponctuels -> marqueurs)."""
    from snoopy.plugin import State
    return [State(i + 1, b.code, b.key[:1], _color(b.color, i), b.description.strip(), b.category.strip())
            for i, b in enumerate(project.behaviors) if kind is None or b.kind == kind]


def _comment(subject, mod, com, with_subject):
    parts = [f"sujet : {subject}"] if with_subject and subject else []
    if mod:
        parts.append(mod)
    if com:
        parts.append(com)
    return " | ".join(parts)


def import_boris(rec, project: Project, plan, name="BORIS"):
    """plan : [(Observation, TimeMapper)]. Crée et enregistre (Events/) au plus deux
    pistes : « <name> » (événements = états BORIS) et « <name> markers » (événements
    ponctuels). Renvoie (pistes, stats)."""
    from snoopy.plugin import new_event_track, new_marker_track
    code = {b.code: i + 1 for i, b in enumerate(project.behaviors)}
    stats = dict(states=0, points=0, outside=0, unmapped=0, unpaired=0)
    ivs, pts = [], []
    subjects = {e[1] for o, _ in plan for e in o.events if e[1]}
    multi = len(subjects) > 1
    for obs, tm in plan:
        st, pt = split_events(project, obs)
        for iv in st:
            a, b = tm(iv.start), tm(iv.stop)
            if a is None or b is None:
                stats["unmapped"] += 1
            elif b <= 0 or a >= rec.duration:
                stats["outside"] += 1
            else:
                stats["unpaired"] += iv.unpaired
                ivs.append((max(0.0, a), min(rec.duration, b), code[iv.code],
                            _comment(iv.subject, iv.modifier, iv.comment, multi)))
        for t, s, c, mod, com in pt:
            r = tm(t)
            if r is None:
                stats["unmapped"] += 1
            elif not 0 <= r <= rec.duration:
                stats["outside"] += 1
            else:
                pts.append((r, c, _comment(s, mod, com, multi)))
    tracks = []
    src = os.path.abspath(project.path)
    meta = {"boris_project": project.name}
    for obs, tm in plan:                                   # offset absolu importé, par observation
        meta[f"boris_time_offset {obs.id}"] = tm.offset_text() + (f" ; décalage {tm.extra:+g} s" if tm.extra else "")
    if ivs:
        t = new_event_track(rec, name, behavior_states(project, STATE))
        for a, b, c, com in ivs:
            t.add(a, b, c, com)
        tracks.append(t)
    if pts:
        states = behavior_states(project, POINT)
        for c in sorted({p[1] for p in pts} - {s.label for s in states}):      # absent de l'éthogramme
            code.setdefault(c, max(code.values(), default=0) + 1)
            from snoopy.plugin import State
            states.append(State(code[c], c, "", PALETTE[len(states) % len(PALETTE)]))
        t = new_marker_track(rec, f"{name} markers", states)
        for r, c, com in pts:
            t.add(r, code[c], com)
        tracks.append(t)
    for t in tracks:
        t.source = src
        t.meta = dict(meta)
        t.save()
    stats["states"], stats["points"] = len(ivs), len(pts)
    return tracks, stats
