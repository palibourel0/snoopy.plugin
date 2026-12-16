"""Import des exports CSV d'événements de BORIS (« aggregated events », avec heures
absolues : colonnes « Start abs » / « Stop abs », ou leurs versions corrigées
« Start abs (corrected) » / « Stop abs (corrected) », prioritaires).

Comportements de type STATE -> événements (début, fin) ; POINT -> marqueurs.
L'éthogramme du fichier (touche, description, catégorie) donne les états SnooPy.
Les heures du fichier sont des heures murales : celles de l'enregistrement (son fuseau)."""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from datetime import datetime

START_COLS = ("Start abs (corrected)", "Start abs", "Start (absolute)")
STOP_COLS = ("Stop abs (corrected)", "Stop abs", "Stop (absolute)")


@dataclass
class BorisRow:
    behavior: str
    kind: str                 # "STATE" | "POINT"
    start: datetime
    stop: datetime
    key: str = ""
    description: str = ""
    category: str = ""
    subject: str = ""
    comment: str = ""
    file: str = ""            # fichier d'origine (import de plusieurs fichiers)


@dataclass
class BorisCsv:
    path: str
    rows: list
    time_column: str
    observations: list
    paths: list = None            # fichiers fusionnés (merge_boris_csv) ; None = [path]
    duplicates: int = 0           # lignes identiques présentes dans plusieurs fichiers (gardées une fois)
    per_file: list = None         # [(chemin, nombre de lignes)]

    def files(self):
        return self.paths or [self.path]


def _dt(s):
    s = (s or "").strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None


def read_boris_csv(path: str) -> BorisCsv:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        sample = fh.read(4096)
        fh.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        rd = csv.DictReader(fh, dialect=dialect)
        cols = rd.fieldnames or []
        c0 = next((c for c in START_COLS if c in cols), None)
        c1 = next((c for c in STOP_COLS if c in cols), None)
        if c0 is None or "Behavior" not in cols:
            raise ValueError("Ce CSV n'est pas un export d'événements BORIS avec heures absolues "
                             "(colonnes « Behavior » et « Start abs » attendues).")
        rows, obs = [], []
        for r in rd:
            a = _dt(r.get(c0))
            if a is None:
                continue
            b = _dt(r.get(c1)) if c1 else None
            kind = (r.get("Behavior type") or "").strip().upper()
            if kind not in ("STATE", "POINT"):
                kind = "POINT" if b is None or b == a else "STATE"
            com = " | ".join(x for x in ((r.get("Comment start") or "").strip(), (r.get("Comment stop") or "").strip()) if x)
            rows.append(BorisRow(r["Behavior"].strip(), kind, a, b or a, (r.get("Ethogram key") or "").strip()[:1],
                                 (r.get("Ethogram description") or "").strip(),
                                 (r.get("Behavioral category") or "").strip(), (r.get("Subject") or "").strip(), com,
                                 os.path.basename(path)))
            o = (r.get("Observation id") or "").strip()
            if o and o not in obs:
                obs.append(o)
    rows.sort(key=lambda x: x.start)
    return BorisCsv(os.path.abspath(path), rows, c0, obs, per_file=[(os.path.abspath(path), len(rows))])


def read_many(paths) -> BorisCsv:
    """Plusieurs exports BORIS -> une seule source (voir merge_boris_csv)."""
    seen, uniq = set(), []
    for p in paths:
        k = os.path.normcase(os.path.abspath(p))
        if k not in seen:
            seen.add(k)
            uniq.append(p)
    return merge_boris_csv([read_boris_csv(p) for p in uniq])


def merge_boris_csv(datas) -> BorisCsv:
    """Fusionne plusieurs exports (ex. une observation par fichier) pour les importer dans
    les mêmes pistes. Les comportements de tous les fichiers sont gardés (l'éthogramme est
    l'union des éthogrammes) ; une ligne identique dans deux fichiers n'est gardée qu'une fois."""
    datas = list(datas)
    if len(datas) == 1:
        return datas[0]
    rows, seen, dup, obs, per = [], set(), 0, [], []
    for d in datas:
        per += d.per_file or [(d.path, len(d.rows))]
        for o in d.observations:
            if o not in obs:
                obs.append(o)
        for r in d.rows:
            k = (r.behavior, r.kind, r.start, r.stop, r.subject)
            if k in seen:
                dup += 1
                continue
            seen.add(k)
            rows.append(r)
    rows.sort(key=lambda x: x.start)
    cols = sorted({d.time_column for d in datas})
    return BorisCsv(datas[0].path, rows, " / ".join(cols), obs,
                    paths=[p for d in datas for p in d.files()], duplicates=dup, per_file=per)


def behaviors(data: BorisCsv):
    """[(nom, type, nombre, touche, description, catégorie)] : un par (nom, type), dans l'ordre
    d'apparition. Touche, description et catégorie : la 1re valeur non vide trouvée (les fichiers
    fusionnés n'ont pas tous l'éthogramme complet)."""
    out = {}
    for r in data.rows:
        k = (r.behavior, r.kind)
        if k not in out:
            out[k] = [r.behavior, r.kind, 0, r.key, r.description, r.category]
        b = out[k]
        b[2] += 1
        for i, v in ((3, r.key), (4, r.description), (5, r.category)):
            if not b[i] and v:
                b[i] = v
    return [tuple(v) for v in out.values()]


def _state_for(track, b, palette_i):
    """Code de l'état « b » dans la piste (état créé s'il manque : touche libre, couleur)."""
    from snoopy.plugin import State
    from .project import PALETTE
    st = next((s for s in track.states if s.label == b[0]), None)
    if st is not None:
        return st.code
    code = max((s.code for s in track.states), default=0) + 1
    used = {s.key.lower() for s in track.states if s.key}
    key = b[3] if b[3] and b[3].lower() not in used else ""
    track.states.append(State(code, b[0], key, PALETTE[palette_i % len(PALETTE)], b[4], b[5]))
    track.states.sort(key=lambda s: s.code)
    return code


def import_rows(rec, data: BorisCsv, event_track, marker_track, keep=None):
    """Ajoute les lignes aux pistes (STATE -> event_track, POINT -> marker_track ; None = ignorer).
    keep : comportements à importer, noms ou (nom, type) (None = tous). Toutes les
    définitions d'états sont créées avant d'ajouter les lignes. Renvoie les comptes."""
    tz = rec.start.tzinfo if rec.start is not None else None
    stats = {"states": 0, "points": 0, "outside": 0, "created": 0}
    codes = {}
    for i, b in enumerate(behaviors(data)):
        tgt = event_track if b[1] == "STATE" else marker_track
        if tgt is not None and (keep is None or b[0] in keep or (b[0], b[1]) in keep):
            n0 = len(tgt.states)
            codes[(b[0], b[1])] = _state_for(tgt, b, i)
            stats["created"] += len(tgt.states) - n0
    for r in data.rows:
        code = codes.get((r.behavior, r.kind))
        if code is None:
            continue
        a = (r.start.replace(tzinfo=tz) - rec.start).total_seconds()
        b = (r.stop.replace(tzinfo=tz) - rec.start).total_seconds()
        if b < 0 or a > rec.duration:
            stats["outside"] += 1
            continue
        if r.kind == "STATE":
            if b > a:
                event_track.add(max(0.0, a), min(rec.duration, b), code, r.comment)
                stats["states"] += 1
        else:
            marker_track.add(a, code, r.comment)
            stats["points"] += 1
    src = "; ".join(data.files())
    for t in (event_track, marker_track):
        if t is not None:
            t.dirty = True
            if not getattr(t, "source", ""):
                t.source = src
    return stats
