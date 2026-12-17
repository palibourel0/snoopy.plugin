"""Ajout des voies d'un CSV TDR (profondeur, température…) à un .exp existant, sans interface.

Le CSV n'est ni modifié ni déplacé. Ses mesures sont écrites en float32 dans de NOUVEAUX
fichiers .bin (un par morceau régulier, voir reader.py), dans le dossier Signals/ du .exp (Bin/ s'il existe déjà) :
``<nom du CSV>_<AAAA-MM-JJ_hh-mm-ss-mmm>.bin`` (jamais d'écrasement). Ils forment un NOUVEAU
groupe d'acquisition (autre enregistreur : « Time-depth recorder », fréquence du CSV),
placé dans le temps d'après l'horodatage du CSV, dans le fuseau choisi (UTC par
défaut : horloge du TDR en temps universel, comme dans les scripts Matlab chinstrap). Le format du .exp ne change pas : un groupe float32 ordinaire
(Gain 1, Offset 0 : valeur physique = valeur écrite), unité par voie (profondeur en m, température en °C).

Comme pour l'ajout de .bin (plugin phynitty) : copie <nom>.exp.before_append_<date>.bak,
.exp réécrit, hypnogrammes prolongés (.H vides) sur les plages non couvertes.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np

from .reader import TdrData

try:
    from snoopy.plugin import signals_dir
except ImportError:                     # SnooPy <= 0.9.8
    def signals_dir(exp):
        return os.path.join(os.path.dirname(exp), "Bin")

DEFAULT_GROUP = "Time-depth recorder"


@dataclass
class TdrPart:
    i0: int                  # lignes du CSV (après lecture)
    i1: int
    tstart: datetime         # avec fuseau
    path: str = ""           # .bin à écrire

    @property
    def n(self) -> int:
        return self.i1 - self.i0


@dataclass
class TdrPlan:
    exp_path: str
    data: TdrData
    group: str = DEFAULT_GROUP
    channels: list = field(default_factory=list)    # [(indice de colonne, nom, unité)] importées
    parts: list = field(default_factory=list)       # [TdrPart]
    tz: timezone | None = None
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    rec_span: tuple = None                          # (début, fin) de l'enregistrement, datetime

    @property
    def ok(self) -> bool:
        return bool(self.parts) and bool(self.channels) and not self.errors

    @property
    def start(self):
        return self.parts[0].tstart if self.parts else None

    @property
    def end(self):
        if not self.parts:
            return None
        p = self.parts[-1]
        return p.tstart + timedelta(seconds=p.n / self.data.fs)


def _tz(hours):
    return timezone(timedelta(hours=float(hours)))


def _to_dt(t64, tz) -> datetime:
    ms = int(np.asarray(t64).astype("datetime64[ms]").astype(np.int64))
    return (datetime(1970, 1, 1) + timedelta(milliseconds=ms)).replace(tzinfo=tz)


def bin_name(csv_path: str, tstart: datetime) -> str:
    stem = os.path.splitext(os.path.basename(csv_path))[0]
    return f"{stem}_{tstart:%Y-%m-%d_%H-%M-%S}-{tstart.microsecond // 1000:03d}.bin"


def plan_tdr(exp_path: str, data: TdrData, utc_offset_h: float | None = 0.0, group_name: str = "",
             channels=None, crop: bool = False) -> TdrPlan:
    """Vérifie l'ajout (rien n'est écrit).

    utc_offset_h : fuseau des heures du CSV (0 par défaut : horloge du TDR en UTC ;
                   None : celui de l'enregistrement) ;
    channels : [(indice de colonne, nom, unité)] à importer (None : toutes, noms proposés) ;
    crop : ne garder que les mesures pendant l'enregistrement (sinon tout le CSV)."""
    from snoopy.plugin import exp_problems, free_group_name, open_recording

    exp_path = os.path.abspath(exp_path)
    plan = TdrPlan(exp_path, data)
    plan.errors += exp_problems(exp_path)
    if plan.errors:
        return plan
    rec = open_recording(exp_path)
    try:
        tz_rec = rec.start.tzinfo if rec.start is not None else None
        plan.tz = _tz(utc_offset_h) if utc_offset_h is not None else (tz_rec or datetime.now().astimezone().tzinfo)
        plan.rec_span = (rec.start, rec.start + timedelta(seconds=rec.duration)) if rec.start else None

        taken = [g.name for g in rec.groups]
        name = group_name.strip()
        if name:
            if name.lower() in {x.lower() for x in taken}:
                plan.errors.append(f"Groupe « {name} » : ce nom existe déjà dans l'enregistrement")
            plan.group = name
        else:
            plan.group = free_group_name(DEFAULT_GROUP, taken)

        if channels is None:
            channels = [(i, c.name, c.unit) for i, c in enumerate(data.columns)]
        plan.channels = [(int(i), str(n).strip() or data.columns[i].name, str(u).strip())
                         for i, n, u in channels]
        if not plan.channels:
            plan.errors.append("Aucune voie à importer")
        names = [n.lower() for _i, n, _u in plan.channels]
        if len(set(names)) != len(names):
            plan.errors.append("Deux voies importées ont le même nom")

        # déjà importé ? (.bin de ce CSV dans un groupe de l'enregistrement)
        stem = os.path.splitext(os.path.basename(data.path))[0] + "_"
        for g in rec.groups:
            if getattr(g, "dtype", "") == "float32" and any(os.path.basename(s.path).startswith(stem) and
                                                            s.path.lower().endswith(".bin") for s in g.segments):
                plan.errors.append(f"{os.path.basename(data.path)} : déjà importé (groupe « {g.name} »)")
                break

        fs = data.fs
        for i0, i1 in data.runs:
            ts = _to_dt(data.times[i0], plan.tz)
            if crop and plan.rec_span is not None:
                a, b = plan.rec_span
                k0 = int(np.ceil(max(0.0, (a - ts).total_seconds()) * fs - 1e-6))
                k1 = int(np.floor((b - ts).total_seconds() * fs + 1e-6))
                k0, k1 = max(0, k0), min(i1 - i0, k1)
                if k1 <= k0:
                    continue
                i0, i1 = i0 + k0, i0 + k1
                ts = ts + timedelta(seconds=k0 / fs)
            plan.parts.append(TdrPart(i0, i1, ts))
        if not plan.parts:
            plan.errors.append("Aucune mesure du CSV pendant l'enregistrement" if crop else "Aucune mesure")
            return plan

        bdir = signals_dir(exp_path)
        used = set()
        for p in plan.parts:
            path = os.path.join(bdir, bin_name(data.path, p.tstart))
            base, k = path[:-4], 2
            while os.path.exists(path) or os.path.normcase(path) in used:
                path = f"{base}_{k}.bin"
                k += 1
            used.add(os.path.normcase(path))
            p.path = path

        if plan.rec_span is not None:
            a, b = plan.rec_span
            if plan.end <= a or plan.start >= b:
                plan.warnings.append(
                    f"Le CSV ({plan.start:%d/%m/%Y %H:%M} – {plan.end:%d/%m/%Y %H:%M}) ne recouvre pas "
                    f"l'enregistrement ({a:%d/%m/%Y %H:%M} – {b:%d/%m/%Y %H:%M}) : fuseau ou fichier à vérifier.")
            elif plan.start < a - timedelta(seconds=1):
                plan.warnings.append("Le CSV commence avant l'enregistrement : son début sera avancé "
                                     "(cocher « Seulement pendant l'enregistrement » pour l'éviter).")
            elif plan.end > b + timedelta(hours=1):
                plan.warnings.append("Le CSV se poursuit après l'enregistrement : sa durée sera allongée "
                                     "(cocher « Seulement pendant l'enregistrement » pour l'éviter).")
        plan.warnings += list(data.warnings)
        return plan
    finally:
        del rec


def write_tdr(plan: TdrPlan):
    """Applique un plan vérifié : .bin float32 écrits (nouveaux fichiers), puis nouveau groupe
    ajouté au .exp (snoopy.plugin.add_signal_group : copie .bak, hypnogrammes prolongés).
    Renvoie (enregistrement rechargé, chemin de la sauvegarde, nb de fichiers d'hypnogramme ajoutés)."""
    from snoopy.plugin import add_signal_group
    if not plan.ok:
        raise ValueError("\n".join(plan.errors) or "Rien à importer")
    cols = [i for i, _n, _u in plan.channels]
    written = []
    try:
        for p in plan.parts:
            os.makedirs(os.path.dirname(p.path), exist_ok=True)
            block = np.ascontiguousarray(plan.data.values[p.i0:p.i1][:, cols], dtype="<f4")
            with open(p.path, "xb") as f:                    # "x" : jamais d'écrasement
                f.write(block.tobytes())
            written.append(p.path)
        return add_signal_group(plan.exp_path, plan.group, plan.data.fs,
                                [(p.path, p.tstart, p.n) for p in plan.parts],
                                [(n, u) for _i, n, u in plan.channels], dtype="float32")
    except Exception:
        for w in written:                                     # rien de partiel : .bin écrits retirés
            try:
                os.remove(w)
            except OSError:
                pass
        raise


__all__ = ["DEFAULT_GROUP", "TdrPart", "TdrPlan", "bin_name", "plan_tdr", "write_tdr"]
