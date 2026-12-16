"""Scorage non supervisé : voies par rôle (devinées d'après leur nom), calcul complet, piste de sortie.

Sans interface. Rien n'est écrit dans les données : le résultat est une NOUVELLE piste
d'hypnogramme et sa piste d'hypnodensité, dans l'enregistrement ouvert.
"""
from __future__ import annotations

import re

import numpy as np

from snoopy.plugins.autoscore.scorer import V          # chaîne commune (snoopy.core.vigilance)

from . import features as FE
from . import model as M

TRACK_NAME = "Unsupervised hypnogram"
PRESETS = {
    # préréglage : noms d'états proposés et plage de pouls de DÉPART ; le reste est commun (vigilance.py)
    "rodent": {"pulse": (200.0, 700.0), "states": ["AW", "QW", "SWS", "PS"], "active": "AW"},
    "human": {"pulse": (40.0, 180.0), "states": ["W", "N1", "N2", "N3", "R"], "active": "W"},
}


def all_channels(rec):
    """Voies brutes de l'enregistrement (tous les groupes)."""
    return [c for g in rec.groups for c in g.channels]


def guess_role(name):
    """Rôle d'une voie d'après son nom (l'utilisateur corrige dans la fenêtre)."""
    n = name.lower().replace(" ", "")
    if re.match(r"^(eeg|ecog|lfp|eog)", n) or re.match(r"^(fp|f|c|p|o|t)[z0-9]", n):
        return "eeg"
    if n.startswith("emg") or "chin" in n:
        return "emg"
    m = re.match(r"^(acc|accel)[a-z]*([xyz])", n)
    if m:
        return "acc" + m.group(2)
    if "ppg" in n or "pleth" in n or "photopl" in n or n.startswith("pulse"):
        return "ppg"
    if any(k in n for k in ("temp", "skin", "gps", "speed", "vitesse", "pos", "lat", "lon")):
        return "other"
    return ""


def roles_from(assign):
    """[(voie, rôle ('eeg', 'accx'…))] -> {rôle: [voies]} pour features.Extractor."""
    roles = {r: [] for r in FE.ROLES}
    tri = {"acc": {}}
    for c, r in assign:
        if not r:
            continue
        if r[:3] in tri and len(r) == 4:
            tri[r[:3]][r[3]] = c
        elif r in roles:
            roles[r].append(c)
    for k, d in tri.items():
        if d:
            if set(d) != {"x", "y", "z"}:
                raise ValueError(f"{k} : choisir les 3 voies X, Y, Z")
            roles[k] = [d["x"], d["y"], d["z"]]
    return roles


def measure(rec, assign, preset="rodent", origin=None, progress=None, cancel=None, pulse=None, resample=None,
            notch=0):
    """Étape 1 : mesures de chaque pas (le plus long). -> dict(F, blocks, interp, spectra, n, step,
    origin, ex)."""
    p = PRESETS.get(preset, PRESETS["rodent"])
    step = V.STEP
    if origin is None:
        from snoopy.plugins.autoscore.job import grid_offset
        origin = grid_offset(rec, step)
    ex = FE.Extractor(roles_from(assign), pulse or p["pulse"], resample=resample, notch=notch)
    F = ex.compute(rec.duration, origin, progress=progress, cancel=cancel)
    n = len(next(iter(F.values())))
    spectra = None
    eeg = [name for name, mod, _ in ex.blocks() if mod == "eeg"]
    if eeg:
        spectra = np.mean([F[nm][:, :len(FE.EEG_F)] for nm in eeg], axis=0)
    return dict(F=F, blocks=ex.blocks(), interp=FE.interpretable(F, ex), spectra=spectra, n=n, step=step,
                origin=origin, ex=ex)


def activity_mask(meas, activity):
    """activity : None ou (événements [(début, fin)], élargissement s, durée minimale s)."""
    if activity is None:
        return None
    ev, smooth_s, min_s = activity
    return M.sustained_activity(ev, meas["n"], meas["step"], meas["origin"], smooth_s, min_s)


def inactive_steps(events, n, step, origin, smooth_s=10.0):
    """Pas INACTIFS d'après une piste d'activité : aucun mouvement à moins de smooth_s s (même règle
    que la normalisation du scorage automatique)."""
    t = origin + (np.arange(n) + 0.5) * step
    active = np.zeros(n, bool)
    for a, b in events:
        active[int(np.searchsorted(t, a - smooth_s)):int(np.searchsorted(t, b + smooth_s))] = True
    return ~active


def reduce(meas, activity=None, norm="inactive", norm_activity=None, context=True, method="pca", progress=None,
           cancel=None, weights=None):
    """Étape 2 : normalisation + réduction (ACP / UMAP) sur les mesures déjà calculées.
    activity : activité soutenue retirée du clustering (voir activity_mask) ; norm_activity :
    (événements, lissage s) de la piste d'activité, référence de la normalisation « activity »."""
    ref = None
    if norm == "activity" and norm_activity is not None:
        ref = inactive_steps(norm_activity[0], meas["n"], meas["step"], meas["origin"], norm_activity[1])
    return M.reduce_stage(meas["F"], meas["blocks"], meas["n"], meas["step"], activity_mask(meas, activity),
                          norm, ref, context, method, progress=progress, cancel=cancel, weights=weights)


def cluster(meas_or_res, red, k=None, k_range=(2, 10), strength=V.HMM_STRENGTH):
    """Étape 3 : clustering + hypnodensité. meas_or_res : mesures (dict) ou résultat chargé (Result)."""
    if isinstance(meas_or_res, dict):
        interp, step, origin, spectra = (meas_or_res["interp"], meas_or_res["step"], meas_or_res["origin"],
                                         meas_or_res["spectra"])
        return M.cluster_stage(red, interp, step, origin, k, k_range, strength, spectra)
    r = meas_or_res                                     # résultat chargé : spectres par cluster seulement
    res = M.cluster_stage(red, r.interp, r.step, r.origin, k, k_range, strength, None)
    return res


def compute(rec, assign, preset="rodent", activity=None, norm="inactive", norm_activity=None, context=True,
            method="pca", k=None, k_range=(2, 10), strength=V.HMM_STRENGTH, origin=None, progress=None,
            cancel=None, weights=None):
    """Calcul complet (étapes 1 à 3). -> (Result, Extractor)."""
    def prog(a, b):
        return (lambda x: progress(a + (b - a) * x)) if progress else None
    meas = measure(rec, assign, preset, origin, prog(0.0, 0.6), cancel)
    red = reduce(meas, activity, norm, norm_activity, context, method, prog(0.6, 0.95), cancel, weights)
    res = cluster(meas, red, k, k_range, strength)
    if progress:
        progress(1.0)
    return res, meas["ex"]


def make_states(rec, names):
    """États SnooPy pour ces noms : couleur et touche reprises d'une piste existante qui a le même
    état (ex. un hypnogramme manuel AW / QW / SWS / PS), sinon celles des stades connus."""
    from snoopy.plugin import stage_states
    states, codes = stage_states(names)
    known = {}
    for t in getattr(rec, "tracks", []):
        for s in getattr(t, "states", []):
            known.setdefault(s.label.upper(), s)
    for s in states:
        k = known.get(s.label.upper())
        if k is not None and s.code:
            s.color = k.color
            if k.key and k.key not in {x.key for x in states if x is not s}:
                s.key = k.key
    return states, codes


def add_tracks(sc, rec, res, mapping, active_state=None, name=TRACK_NAME):
    """Nouvelles pistes (hypnogramme + hypnodensité) dans l'enregistrement ouvert. -> piste."""
    from snoopy.plugin import unique_track_name
    names, idx, S = M.state_probabilities(res, mapping, active_state)
    states, code_of = make_states(rec, names)
    codes = np.array([0] + [code_of[s] for s in names])[idx]
    t = sc.new_track("Epoch", unique_track_name(rec, name), states, res.step, 1.0 / res.step)
    _put(t, codes, res.origin)
    td = sc.new_track("Epoch", unique_track_name(rec, f"{t.name} (hypnodensity)"), states, res.step, 1.0 / res.step)
    _put(td, codes, res.origin)
    td.set_density(S, [code_of[s] for s in names], rec_offset=res.origin)
    sc.set_active(t)
    return t


def _put(track, vals, origin):
    """vals[k] = pas [origin + k·step, …) ; values[0] = instant track.origin."""
    off = int(round((origin - track.origin) * track.rate))
    j = np.arange(len(vals)) + off
    ok = (j >= 0) & (j < len(track.values))
    track.values[j[ok]] = vals[ok]
    track.dirty = True
