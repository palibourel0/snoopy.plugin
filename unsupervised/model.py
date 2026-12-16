"""Scorage non supervisé : équilibre des modalités, réduction (ACP par bloc puis UMAP), clustering
(mélange de gaussiennes, nombre choisi par BIC), hypnodensité par distance de Mahalanobis aux
centroïdes, lissage HMM (transitions apprises sur l'enregistrement lui-même).

AUCUN seuil sur un signal, aucun scorage manuel. Option : les périodes d'activité SOUTENUE (d'après
une piste d'activité choisie) forment un état à part et sont retirées du clustering.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from snoopy.plugins.autoscore.scorer import V          # chaîne commune (snoopy.core.vigilance)

MODALITIES = ("eeg", "emg", "movement", "posture", "pulse", "other")
# poids de chaque modalité (variance totale) ; posture 0 par défaut : décidé le 2026-12-05 (5 rats ISIKOU) :
# avec la posture, le sommeil se coupe en îlots par position de sommeil et AUCUN cluster n'est du PS
# (sensibilité 0) ; sans elle (UMAP), PS 0,73–0,92 et kappa +0,08 à +0,15
DEFAULT_WEIGHTS = {"eeg": 1.0, "emg": 1.0, "movement": 1.0, "posture": 0.0, "pulse": 1.0, "other": 1.0}
CONTEXT_S = V.CTX_S                     # s : moyennes glissantes (contexte temporel), communes au supervisé
UMAP_NEIGHBORS, UMAP_MIN_DIST = 30, 0.0


def has_umap() -> bool:
    try:
        import umap  # noqa: F401
        return True
    except Exception:                                   # noqa: BLE001  (numba absent…)
        return False


# ---------------------------------------------------------------------------
# activité soutenue
def sustained_activity(events, n, step=1.0, origin=0.0, smooth_s=10.0, min_s=30.0):
    """Masque (n pas) de l'activité SOUTENUE : chaque événement d'activité [(début, fin)] (s depuis
    le début de l'enregistrement) élargi de smooth_s de chaque côté, puis périodes d'au moins min_s.
    Durées seulement, aucun seuil sur un signal."""
    t = origin + (np.arange(n) + 0.5) * step
    act = np.zeros(n, bool)
    for a, b in events:
        i0 = int(np.searchsorted(t, a - smooth_s))
        i1 = int(np.searchsorted(t, b + smooth_s))
        act[i0:i1] = True
    x = np.r_[False, act, False].astype(np.int8)
    d = np.diff(x)
    out = np.zeros(n, bool)
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if (b - a) * step >= min_s:
            out[a:b] = True
    return out


# ---------------------------------------------------------------------------
# préparation : z-score robuste, ACP par bloc, poids par modalité, contexte
PERSIST_S = 5.0                         # s : décalage de l'autocorrélation (continuité d'un état)


def persistence(Y, step=1.0, lag_s=PERSIST_S):
    """Poids de chaque colonne = son autocorrélation à PERSIST_S (bornée à [0, 1]) : un état dure
    plusieurs secondes, le bruit non. Critère non supervisé, sans seuil : une mesure qui ne varie
    qu'au hasard d'une seconde à l'autre pèse peu ; une mesure qui suit les états pèse pleinement."""
    if not lag_s or lag_s <= 0:                    # 0 : pas de pondération
        return np.ones(Y.shape[1])
    lag = max(1, int(round(lag_s / step)))
    if len(Y) <= lag + 2:
        return np.ones(Y.shape[1])
    a, b = Y[:-lag] - Y[:-lag].mean(axis=0), Y[lag:] - Y[lag:].mean(axis=0)
    r = (a * b).mean(axis=0) / np.maximum(a.std(axis=0) * b.std(axis=0), 1e-12)
    return np.clip(r, 0.0, 1.0)


def prepare(Fz, blocks, mask, context=True, step=1.0, var_keep=0.9, max_comp=12, persist_s=PERSIST_S,
            weights=None):
    """Matrice (n, D) prête pour la réduction, à partir des mesures NORMALISÉES (vigilance.normalize).
    Chaque MODALITÉ a pour variance totale son poids (weights, défaut : 1, sauf DEFAULT_WEIGHTS si
    weights est None ; 0 = modalité ignorée) ; au sein d'une modalité, chaque bloc (voie) pèse autant.
    mask : pas utilisés pour estimer les ACP (tous les pas sont transformés)."""
    wts = dict(DEFAULT_WEIGHTS if weights is None else weights)
    from sklearn.decomposition import PCA
    per_mod = {}
    for _name, mod, _names in blocks:
        per_mod[mod] = per_mod.get(mod, 0) + 1
    cols = []
    rng = np.random.default_rng(0)
    idx = np.where(mask)[0]
    fit_idx = idx if len(idx) <= 60000 else np.sort(rng.choice(idx, 60000, replace=False))
    for name, mod, _names in blocks:
        wm = float(wts.get(mod, 1.0))
        if wm <= 0:
            continue
        Z = np.asarray(Fz[name], np.float64)
        keep = Z.std(axis=0) > 1e-9
        Z = Z[:, keep]
        if Z.shape[1] == 0:
            continue
        if Z.shape[1] > 2:
            p = PCA(n_components=min(max_comp, Z.shape[1]), random_state=0).fit(Z[fit_idx])
            nk = int(np.searchsorted(np.cumsum(p.explained_variance_ratio_), var_keep) + 1)
            Y = p.transform(Z)[:, :max(1, min(nk, max_comp))]
        else:
            Y = Z - Z[fit_idx].mean(axis=0)
        tot = Y[fit_idx].var(axis=0).sum()
        Y = Y * np.sqrt(wm / per_mod[mod] / max(tot, 1e-12))
        Y = Y * persistence(Y, step, persist_s)[None, :]       # composantes sans continuité (bruit) atténuées
        cols.append(Y)
    if not cols:
        raise ValueError("aucune mesure utilisable (poids des modalités tous nuls ?)")
    X = np.hstack(cols)
    spans = CONTEXT_S if context is True else tuple(s for s in (context or ()) if s and s > 0)
    if spans:                                    # context : True (défaut), False / None, ou (±s, ±s…)
        from scipy.ndimage import uniform_filter1d
        ctx = [uniform_filter1d(X, max(1, int(round(2 * s / step)) | 1), axis=0, mode="nearest") for s in spans]
        X = np.hstack([X] + ctx)
    return X.astype(np.float32)


# ---------------------------------------------------------------------------
# réduction
def _umap_compat():
    """Comportement d'UMAP figé (umap-learn ≥ 0.6 : compatibility_layout) : résultats reproductibles."""
    import inspect
    import umap
    return {"compatibility_layout": True} if "compatibility_layout" in inspect.signature(umap.UMAP).parameters else {}


def embed(X, mask, method="pca", n_components=8, n_fit=30000, seed=0, progress=None, cancel=None,
          n_neighbors=UMAP_NEIGHBORS, min_dist=UMAP_MIN_DIST):
    """(Z de dimension n_components pour le clustering, Z2 en 2D pour l'affichage), sur les pas
    du masque (les autres : NaN). UMAP appris sur au plus n_fit pas, puis appliqué à tous."""
    n = len(X)
    idx = np.where(mask)[0]
    rng = np.random.default_rng(seed)
    fit = idx if len(idx) <= n_fit else np.sort(rng.choice(idx, n_fit, replace=False))
    Z = np.full((n, n_components), np.nan, np.float32)
    Z2 = np.full((n, 2), np.nan, np.float32)
    if method == "umap" and has_umap():
        import umap
        outs = []
        for dim, frac in ((n_components, 0.5), (2, 0.5)):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("annulé")
            r = umap.UMAP(n_components=dim, n_neighbors=int(n_neighbors), min_dist=float(min_dist), random_state=seed, n_jobs=1,
                          low_memory=True, **_umap_compat()).fit(X[fit])
            out = np.full((n, dim), np.nan, np.float32)
            rest = np.setdiff1d(idx, fit)
            out[fit] = r.embedding_
            for j in range(0, len(rest), 20000):
                out[rest[j:j + 20000]] = r.transform(X[rest[j:j + 20000]])
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("annulé")
            outs.append(out)
            if progress:
                progress(frac if dim == n_components else 1.0)
        Z, Z2 = outs
    else:
        from sklearn.decomposition import PCA
        p = PCA(n_components=min(n_components, X.shape[1]), random_state=seed).fit(X[fit])
        Z[idx, :p.n_components_] = p.transform(X[idx])
        Z = Z[:, :p.n_components_]
        Z2[idx] = Z[idx, :2]
        if progress:
            progress(1.0)
    return Z, Z2


# ---------------------------------------------------------------------------
# clustering + hypnodensité
def fit_clusters(Z, mask, k=None, k_range=(2, 10), n_fit=30000, seed=0):
    """Mélange de gaussiennes (covariances complètes) ; k=None : choisi par le BIC sur k_range.
    -> (modèle, {k: BIC})."""
    from sklearn.mixture import GaussianMixture
    idx = np.where(mask)[0]
    rng = np.random.default_rng(seed)
    fit = idx if len(idx) <= n_fit else np.sort(rng.choice(idx, n_fit, replace=False))
    D = Z[fit].astype(np.float64)
    bic = {}
    best = None
    for kk in ([k] if k else range(k_range[0], k_range[1] + 1)):
        g = GaussianMixture(kk, covariance_type="full", n_init=3, reg_covar=1e-4, random_state=seed).fit(D)
        bic[kk] = float(g.bic(D))
        if best is None or bic[kk] < bic[best.n_components]:
            best = g
    return best, bic


def mahalanobis_proba(Z, gm):
    """P(cluster) ∝ exp(−d²/2), d = distance de Mahalanobis au centroïde (forme et étendue de chaque
    cluster prises en compte) ; normalisé. -> (n, k) ; lignes NaN pour les pas non classés."""
    n, k = len(Z), gm.n_components
    P = np.full((n, k), np.nan)
    ok = np.all(np.isfinite(Z), axis=1)
    D = Z[ok].astype(np.float64)
    d2 = np.empty((len(D), k))
    for j in range(k):
        L = np.linalg.cholesky(gm.covariances_[j])
        y = np.linalg.solve(L, (D - gm.means_[j]).T)
        d2[:, j] = (y ** 2).sum(axis=0)
    a = -0.5 * d2
    a -= a.max(axis=1, keepdims=True)
    e = np.exp(a)
    P[ok] = e / e.sum(axis=1, keepdims=True)
    return P


def smooth_hmm(P, strength=V.HMM_STRENGTH, pseudo=1.0):
    """Lissage temporel : HMM dont les transitions sont COMPTÉES sur l'enregistrement (argmax des
    probabilités), pseudo-compte : aucune transition interdite. strength 0 : aucun lissage."""
    if strength <= 0 or len(P) < 2:
        return P
    lab = np.argmax(P, axis=1)
    k = P.shape[1]
    C = np.full((k, k), float(pseudo))
    np.add.at(C, (lab[:-1], lab[1:]), 1.0)
    A = C / C.sum(axis=1, keepdims=True)
    prior = np.bincount(lab, minlength=k) + 1.0
    prior = prior / prior.sum()
    return V.posterior(P, prior, A, strength=strength)


@dataclass
class Result:
    step: float
    origin: float
    labels: np.ndarray            # (n,) cluster 0..k-1 ; -1 = activité soutenue ; -2 = non classé
    proba: np.ndarray             # (n, k) hypnodensité des clusters (lignes nulles hors clustering)
    Z2: np.ndarray                # (n, 2) nuage UMAP (NaN hors clustering)
    active: np.ndarray            # (n,) activité soutenue
    bic: dict = field(default_factory=dict)
    profiles: dict = field(default_factory=dict)   # {mesure: (k,) médiane par cluster}
    spectra: np.ndarray | None = None              # (k, bandes) log-spectre EEG moyen par cluster
    order_note: str = ""
    interp: dict = field(default_factory=dict)     # {mesure lisible: (n,)} par pas

    @property
    def k(self):
        return self.proba.shape[1]


def order_clusters(P, labels, interp):
    """Renumérote les clusters du plus « éveillé » au moins éveillé (rang moyen de l'EMG et du
    mouvement, décroissant ; à défaut : puissance rapide) : numérotation stable d'une fois à l'autre."""
    k = P.shape[1]
    keys = [v for n, v in interp.items() if n in ("EMG", "movement")] or \
           [v for n, v in interp.items() if n == "SEF90"]
    if not keys:
        return P, labels
    score = np.zeros(k)
    for v in keys:
        med = np.array([np.nanmedian(v[labels == j]) if (labels == j).any() else -np.inf for j in range(k)])
        score += np.argsort(np.argsort(med))
    order = np.argsort(-score)
    remap = np.empty(k, int)
    remap[order] = np.arange(k)
    lab = np.where(labels >= 0, remap[np.maximum(labels, 0)], labels)
    return P[:, order], lab


def profiles(labels, k, interp):
    return {n: np.array([np.nanmedian(v[labels == j]) if (labels == j).any() else np.nan for j in range(k)])
            for n, v in interp.items()}


def suggest_names(res, preset):
    """Noms proposés par CLASSEMENT des profils (pas de seuil) ; l'utilisateur confirme.
    rongeur : AW, QW, SWS, PS ; humain : W, N1, N2, N3, R. Clusters en trop : « Cluster n »."""
    k = res.k
    pr = res.profiles
    names = [f"Cluster {j + 1}" for j in range(k)]
    if k < 2:
        return names

    def rank(key, high=True):
        v = pr.get(key)
        if v is None:
            return np.zeros(k)
        r = np.argsort(np.argsort(np.where(np.isfinite(v), v, np.nanmedian(v))))
        return r if high else (k - 1 - r)
    # aucun ratio ni bande propre à une espèce : tonus, mouvement, amplitude et SEF90 de l'EEG
    slow = rank("power") + rank("SEF90", False)                    # sommeil lent : ample, lent
    wake = rank("EMG") + rank("movement") + rank("SEF90") + rank("power", False)
    free = list(range(k))

    def take(score):
        j = max(free, key=lambda i: score[i])
        free.remove(j)
        return j
    if preset == "human":
        names[take(wake)] = "W"
        if free:
            names[take(slow)] = "N3"
        if free:
            names[take(-2 * rank("EMG") - slow)] = "R"
        if free:
            names[take(slow)] = "N2"
        if free:
            names[take(wake)] = "N1"
    else:
        names[take(wake)] = "AW"
        if free:
            names[take(-2 * rank("EMG") - slow)] = "PS"
        if free:
            names[take(slow)] = "SWS"
        if free:
            names[take(wake)] = "QW"
    # clusters en trop : nom du cluster nommé le plus proche (profils en rangs) -> regroupés d'office
    named = [j for j in range(k) if j not in free]
    R = np.column_stack([rank(key) for key in pr]) if pr else np.zeros((k, 1))
    for j in free:
        near = min(named, key=lambda i: float(((R[i] - R[j]) ** 2).sum()))
        names[j] = names[near]
    return names


def reduce_stage(F, blocks, n, step, active=None, norm="inactive", ref=None, context=True, method="pca",
                 progress=None, cancel=None, weights=None):
    """Étape 2 : normalisation (chaîne commune), préparation, réduction (ACP / UMAP).
    norm : référence de la normalisation (vigilance.NORM_MODES) ; ref : pas inactifs d'après la piste
    d'activité (norm = « activity »). -> dict(mask, active, Z, Z2, method)."""
    finite = np.ones(n, bool)
    for name, _m, _names in blocks:
        finite &= np.isfinite(np.asarray(F[name])).any(axis=1)
    active = np.zeros(n, bool) if active is None else np.asarray(active, bool)[:n]
    mask = finite & ~active
    if mask.sum() < 50:
        raise ValueError("trop peu de secondes à classer")
    rows = V.reference_rows(F, blocks, n, norm, ref, step, within=mask)
    Fz, desc = V.normalize(F, blocks, rows, step, window_s=V.norm_window(norm))
    X = prepare(Fz, desc, mask, context, step, weights=weights)
    if progress:
        progress(0.15)
    Z, Z2 = embed(X, mask, method, progress=(lambda x: progress(0.15 + 0.85 * x)) if progress else None,
                  cancel=cancel)
    return dict(mask=mask, active=active, Z=Z, Z2=Z2, method=method)


def cluster_stage(red, interp, step, origin, k=None, k_range=(2, 10), strength=V.HMM_STRENGTH, eeg_spectra=None):
    """Étape 3 : mélange de gaussiennes (k fixé ou BIC), hypnodensité (Mahalanobis), lissage HMM.
    -> Result."""
    Z, mask, active = red["Z"], red["mask"], red["active"]
    n = len(Z)
    gm, bic = fit_clusters(Z, mask, k, k_range)
    P = mahalanobis_proba(Z, gm)
    P[~mask] = np.nan
    lab = np.full(n, -2)
    lab[mask] = np.argmax(P[mask], axis=1)
    lab[active] = -1
    P, lab = order_clusters(P, lab, interp)
    Ps = np.zeros_like(P)
    Ps[mask] = smooth_hmm(P[mask], strength)
    lab[mask] = np.argmax(Ps[mask], axis=1)
    res = Result(step, origin, lab, Ps, red["Z2"], active, bic)
    res.profiles = profiles(lab, res.k, interp)
    res.interp = {k_: np.asarray(v, float) for k_, v in interp.items()}
    if eeg_spectra is not None:
        res.spectra = np.array([np.nanmean(eeg_spectra[lab == j], axis=0) if (lab == j).any() else
                                np.full(eeg_spectra.shape[1], np.nan) for j in range(res.k)])
    return res


def run(F, blocks, interp, n, step, origin, active=None, norm="inactive", ref=None, context=True, method="pca",
        k=None, k_range=(2, 10), strength=V.HMM_STRENGTH, eeg_spectra=None, progress=None, cancel=None,
        weights=None):
    """Chaîne complète (étapes 2 et 3) -> Result. active : masque d'activité soutenue (retirée du
    clustering)."""
    red = reduce_stage(F, blocks, n, step, active, norm, ref, context, method,
                       progress=(lambda x: progress(0.85 * x)) if progress else None, cancel=cancel,
                       weights=weights)
    res = cluster_stage(red, interp, step, origin, k, k_range, strength, eeg_spectra)
    if progress:
        progress(1.0)
    return res


def state_probabilities(res, mapping, active_state=None):
    """Clusters regroupés en états : mapping[j] = nom de l'état du cluster j. -> (états dans l'ordre
    d'apparition, codes par pas (0 = non classé), probabilités (n, nb d'états))."""
    states = list(dict.fromkeys(list(mapping) + ([active_state] if active_state else [])))
    S = np.zeros((len(res.labels), len(states)))
    for j, s in enumerate(mapping):
        S[:, states.index(s)] += res.proba[:, j]
    if active_state:
        S[res.active, :] = 0.0
        S[res.active, states.index(active_state)] = 1.0
    codes = np.where(S.sum(axis=1) > 0, np.argmax(S, axis=1) + 1, 0)
    return states, codes, S


# ---------------------------------------------------------------------- fichier de résultat
FILE_VERSION = 1


def save_result(path, res, meta, red=None):
    """Résultat + réglages (meta : dict JSON) dans un .npz (fichier NOUVEAU choisi par l'utilisateur)."""
    import json
    keys = list(res.profiles)
    arrays = dict(labels=res.labels, proba=res.proba, Z2=res.Z2, active=res.active,
                  bic_k=np.array(list(res.bic), np.int64), bic_v=np.array(list(res.bic.values()), float),
                  profiles=np.array([res.profiles[k] for k in keys], float).reshape(len(keys), res.k))
    if res.spectra is not None:
        arrays["spectra"] = res.spectra
    if red is not None:
        arrays["Z"] = np.asarray(red["Z"], np.float32)
        arrays["mask"] = red["mask"]
    ikeys = list(res.interp)
    if ikeys:
        arrays["interp"] = np.array([res.interp[k] for k in ikeys], float)
    head = dict(version=FILE_VERSION, step=res.step, origin=res.origin, profile_keys=keys, interp_keys=ikeys,
                order_note=res.order_note, meta=meta)
    with open(path, "wb") as f:                  # nom gardé tel quel (np.savez ajouterait .npz)
        np.savez_compressed(f, header=np.array(json.dumps(head)), **arrays)


def load_result(path):
    """-> (Result, meta, réduction (dict ou None : ancien fichier))."""
    import json
    with np.load(path, allow_pickle=False) as z:
        head = json.loads(str(z["header"]))
        if head.get("version", 0) > FILE_VERSION:
            raise ValueError("fichier créé par une version plus récente")
        prof = z["profiles"]
        res = Result(float(head["step"]), float(head["origin"]), z["labels"], z["proba"], z["Z2"],
                     z["active"].astype(bool),
                     {int(k): float(v) for k, v in zip(z["bic_k"], z["bic_v"])},
                     {k: prof[i] for i, k in enumerate(head["profile_keys"])},
                     z["spectra"] if "spectra" in z.files else None, head.get("order_note", ""))
        if "interp" in z.files:
            res.interp = {k: z["interp"][i] for i, k in enumerate(head.get("interp_keys", []))}
        red = None
        if "Z" in z.files:
            red = dict(Z=z["Z"].astype(float), Z2=res.Z2, mask=z["mask"].astype(bool), active=res.active,
                       method=head.get("meta", {}).get("method", ""))
    return res, head.get("meta", {}), red


def state_summary(res, mapping, active_state=None):
    """Bilan par ÉTAT (clusters regroupés selon mapping, activité soutenue comprise) :
    [(état, % du temps classé, épisode moyen (s), {mesure: médiane})]."""
    states, codes, _S = state_probabilities(res, mapping, active_state)
    n_ok = max(1, int((codes > 0).sum()))
    rows = []
    for i, st in enumerate(states, 1):
        m = codes == i
        x = np.r_[0, m.astype(np.int8), 0]
        nep = max(1, int((np.diff(x) == 1).sum()))
        med = {k: (float(np.nanmedian(v[m])) if m.any() and np.isfinite(v[m]).any() else np.nan)
               for k, v in res.interp.items()}
        rows.append((st, 100.0 * m.sum() / n_ok, m.sum() * res.step / nep, med))
    return rows
