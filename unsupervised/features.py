"""Mesures du scorage non supervisé : celles de la chaîne commune (snoopy.core.vigilance), plus les
mesures lisibles servant à décrire les clusters."""
from __future__ import annotations

import numpy as np

from snoopy.plugins.autoscore.scorer import V          # chaîne commune (snoopy.core.vigilance)

EEG_F, EEG_MEASURES, ROLES, Extractor = V.EEG_F, V.EEG_MEASURES, V.ROLES, V.Extractor
read_common, read_native = V.read_common, V.read_native


def _col(names, suffix):
    return next((j for j, n in enumerate(names) if n.endswith(" " + suffix) or n == suffix), None)


def interpretable(F, ex):
    """Quelques mesures lisibles par pas, pour décrire les clusters : {nom: valeurs}."""
    out = {}
    for name, mod, names in ex.blocks():
        A = F[name]
        if mod == "eeg":                                           # aucune bande propre à une espèce
            for key, suf in (("power", "activity"), ("SEF90", "SEF90"), ("peak", "peak freq"),
                             ("slope", "slope"), ("spectral entropy", "spectral entropy")):
                out.setdefault(key, []).append(A[:, _col(names, suf)])
        elif mod == "emg":
            out.setdefault("EMG", []).append(A[:, 0])                  # log10 RMS
        elif mod == "movement":
            out["movement"] = [A[:, 0]]                                # log10 VeDBA
            out["move frac"] = [A[:, _col(names, "move frac")]]
        elif mod == "posture":
            out["pitch"], out["roll"] = [A[:, 0]], [A[:, 1]]
        elif mod == "pulse":
            out.setdefault("pulse", []).append(A[:, 0])
            out.setdefault("pulse regularity", []).append(A[:, 1])
        elif mod == "other":
            out[name] = [A[:, 0]]
    res = {k: np.mean(np.vstack(v), axis=0) for k, v in out.items()}
    for k in ("EMG", "movement"):                                      # unités de la voie
        if k in res:
            res[k] = 10.0 ** res[k]
    return res


# mesures lisibles : (clé, libellé) dans l'ordre d'affichage
READABLE = (("EMG", "Tonus (EMG RMS)"), ("pulse", "Pouls (bpm)"), ("pulse regularity", "Régularité du pouls"),
            ("movement", "Mouvement (VeDBA)"), ("move frac", "Part du temps en mouvement (VeDBA > 0,02 g)"),
            ("pitch", "Posture : élévation (pitch, °)"),
            ("roll", "Posture : inclinaison latérale (roll / bank, °)"),
            ("power", "EEG : puissance (log)"), ("SEF90", "EEG : SEF90 (Hz)"),
            ("peak", "EEG : pic spectral sans le 1/f (Hz)"), ("slope", "EEG : pente 1/f"),
            ("spectral entropy", "EEG : entropie spectrale"))
