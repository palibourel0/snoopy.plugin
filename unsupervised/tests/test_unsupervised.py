"""Scorage non supervisé : mesures par rôle de voie, exclusion de l'activité soutenue, clustering
et hypnodensité sur un enregistrement synthétique à 3 états (éveil, SWS, PS)."""
import numpy as np
import pytest

from unsupervised import features as FE
from unsupervised import model as M


class FakeChannel:
    def __init__(self, name, x, fs):
        self.name, self.x, self.fs = name, np.asarray(x, np.float32), float(fs)
        self.n_samples = len(self.x)
        self.unit = ""

    def read(self, a, b):
        return self.x[a:b]


def synth(dur=1800, fs=128, seed=0, n_eeg=2):
    """Épisodes de 60 s : 0 = éveil (rapide, EMG fort, mouvement), 1 = SWS (delta), 2 = PS (thêta,
    EMG très faible) ; pouls plus lent en sommeil ; température plus haute en sommeil."""
    rng = np.random.default_rng(seed)
    states = rng.integers(0, 3, dur // 60).repeat(60)
    t = np.arange(dur * fs) / fs
    st = states.repeat(fs)
    eegs = []
    for c in range(n_eeg):
        x = rng.normal(0, 1, t.size)
        x += np.where(st == 1, 6 * np.sin(2 * np.pi * 2.0 * t + c), 0)
        x += np.where(st == 2, 5 * np.sin(2 * np.pi * 7.5 * t + c), 0)
        x += np.where(st == 0, 2 * np.sin(2 * np.pi * 30 * t), 0)
        eegs.append(FakeChannel(f"EEG{c + 1}", x, fs))
    emg = FakeChannel("EMG", rng.normal(0, 1, t.size) * np.choose(st, [8.0, 2.0, 0.5]), fs)
    acc = [FakeChannel(f"Acc{a}", rng.normal(0, 1, t.size) * np.choose(st, [0.3, 0.01, 0.01])
                       + (1.0 if a == "Z" else 0.0), fs) for a in "XYZ"]
    hr = np.choose(st, [6.0, 4.5, 5.0])                               # Hz (360, 270, 300 bpm)
    ppg = FakeChannel("PPG", np.sin(2 * np.pi * np.cumsum(hr) / fs) + 0.1 * rng.normal(0, 1, t.size), fs)
    temp = FakeChannel("Temp", 36 + 0.5 * (states > 0).astype(float) + 0.01 * rng.normal(0, 1, dur), 1.0)
    return states, {"eeg": eegs, "emg": [emg], "acc": acc, "ppg": [ppg], "other": [temp]}


def _agreement(truth, lab):
    """Meilleure correspondance cluster -> état (accord, fraction des secondes)."""
    ok = lab >= 0
    acc = 0
    for j in np.unique(lab[ok]):
        acc += np.bincount(truth[ok][lab[ok] == j], minlength=3).max()
    return acc / ok.sum()


def test_feature_blocks_and_values():
    truth, roles = synth(dur=600)
    ex = FE.Extractor(roles, win=2.0, step=1.0, pulse_bpm=(200, 700))
    F = ex.compute(600)
    blocks = ex.blocks()
    assert [b[0] for b in blocks][:3] == ["EEG EEG1", "EEG EEG2", "EMG EMG"]     # plus de cohérence
    for name, _mod, names in blocks:
        assert F[name].shape == (600, len(names)), name
        assert np.isfinite(F[name]).all(), name
    rate = F["Pulse PPG"][:, 0]
    exp = np.choose(truth, [360, 270, 300])
    inner = np.ones(600, bool)
    inner[np.where(np.diff(truth) != 0)[0][:, None] + np.arange(-5, 6)] = False
    assert np.median(np.abs(rate[inner] - exp[inner])) < 10            # pouls retrouvé (bpm)
    nm = dict((b[0], b[2]) for b in blocks)["EEG EEG1"]
    pe = F["EEG EEG1"][:, nm.index("EEG1 permutation entropy")]
    assert ((pe > 0) & (pe <= 1)).all()                                 # entropie de permutation normalisée
    pk = F["EEG EEG1"][:, nm.index("EEG1 peak freq")]
    assert np.median(pk[inner & (truth == 2)]) == 7.5                   # pic sans le 1/f : thêta du PS
    assert np.median(pk[inner & (truth == 1)]) in (1.5, 2.5)           # ondes lentes du SWS
    assert "Rotation" not in F                                          # magnétomètre retiré


def test_unsupervised_finds_states_pca():
    truth, roles = synth()
    ex = FE.Extractor(roles, pulse_bpm=(200, 700))
    F = ex.compute(1800)
    interp = FE.interpretable(F, ex)
    res = M.run(F, ex.blocks(), interp, 1800, 1.0, 0.0, method="pca", k=3, strength=0.3)
    assert res.k == 3
    assert _agreement(truth, res.labels) > 0.9
    P = res.proba[res.labels >= 0]
    assert np.allclose(P.sum(axis=1), 1.0)
    names = M.suggest_names(res, "rodent")
    lab_state = {0: "AW", 1: "SWS", 2: "PS"}
    for j, nm in enumerate(names):                                    # noms proposés = états réels (k = 3)
        assert lab_state[np.bincount(truth[res.labels == j], minlength=3).argmax()] == nm


def test_bic_chooses_number_of_clusters():
    truth, roles = synth(seed=1)
    ex = FE.Extractor(roles, pulse_bpm=(200, 700))
    F = ex.compute(1800)
    res = M.run(F, ex.blocks(), FE.interpretable(F, ex), 1800, 1.0, 0.0, method="pca", k=None,
                k_range=(2, 6))
    assert 3 <= res.k <= 6 and min(res.bic, key=res.bic.get) == res.k
    assert _agreement(truth, res.labels) > 0.9


def test_sustained_activity_excluded():
    truth, roles = synth(seed=2)
    ex = FE.Extractor(roles, pulse_bpm=(200, 700))
    F = ex.compute(1800)
    wake = np.where(truth == 0)[0]
    ev = [(float(s), float(s) + 1.0) for s in wake[::3]]               # mouvements brefs pendant l'éveil
    act = M.sustained_activity(ev, 1800, smooth_s=5.0, min_s=30.0)
    assert act[wake].mean() > 0.8 and act[truth > 0].mean() < 0.1
    res = M.run(F, ex.blocks(), FE.interpretable(F, ex), 1800, 1.0, 0.0, active=act, method="pca", k=2)
    assert (res.labels[act] == -1).all()
    states, codes, S = M.state_probabilities(res, ["SWS", "PS"], active_state="Active")
    assert states == ["SWS", "PS", "Active"]
    assert (codes[act] == 3).all() and np.allclose(S[codes > 0].sum(axis=1), 1.0)
    assert _agreement(truth[~act], res.labels[~act]) > 0.9


def test_merge_clusters_into_states():
    res = M.Result(1.0, 0.0, np.array([0, 1, 2, 2]), np.array([[.7, .2, .1], [.1, .8, .1], [.1, .1, .8],
                                                              [.2, .2, .6]]), np.zeros((4, 2)), np.zeros(4, bool))
    states, codes, S = M.state_probabilities(res, ["W", "N2", "N2"])
    assert states == ["W", "N2"] and list(codes) == [1, 2, 2, 2]
    assert np.allclose(S[2], [.1, .9])


@pytest.mark.skipif(not M.has_umap(), reason="umap-learn absent")
def test_unsupervised_umap():
    truth, roles = synth(seed=3)
    ex = FE.Extractor(roles, pulse_bpm=(200, 700))
    F = ex.compute(1800)
    res = M.run(F, ex.blocks(), FE.interpretable(F, ex), 1800, 1.0, 0.0, method="umap", k=3)
    assert _agreement(truth, res.labels) > 0.9
    assert np.isfinite(res.Z2[res.labels >= 0]).all()


def test_result_file_roundtrip(tmp_path):
    truth, roles = synth(dur=600, seed=5)
    ex = FE.Extractor(roles, pulse_bpm=(200, 700))
    F = ex.compute(600)
    res = M.run(F, ex.blocks(), FE.interpretable(F, ex), 600, 1.0, 0.0, method="pca", k=3)
    p = tmp_path / "r_unsupervised.npz"
    meta = {"roles": {"EEG1": "eeg"}, "names": ["AW", "SWS", "PS"]}
    M.save_result(str(p), res, meta)
    back, m2, _red = M.load_result(str(p))
    assert m2 == meta and back.k == res.k and back.step == res.step and back.origin == res.origin
    for a in ("labels", "proba", "Z2", "active"):
        assert np.array_equal(getattr(back, a), getattr(res, a), equal_nan=a == "Z2"), a
    assert (back.spectra is None) == (res.spectra is None)
    if res.spectra is not None:
        assert np.allclose(back.spectra, res.spectra, equal_nan=True)
    assert back.bic == res.bic and set(back.profiles) == set(res.profiles)


def test_posture_angles_match_main_software():
    """Élévation et inclinaison latérale : mêmes formules et même signe que snoopy.core.derived."""
    fs, dur = 128, 120
    n = dur * fs
    g = np.array([0.5, 0.3, 0.81])
    acc = [FakeChannel(f"Acc{a}", np.full(n, g[i]), fs) for i, a in enumerate("XYZ")]
    eeg = FakeChannel("EEG1", np.random.default_rng(0).normal(0, 1, n), fs)
    ex = FE.Extractor({"eeg": [eeg], "acc": acc}, win=2.0, step=1.0)
    P = ex.compute(dur)["Posture"]
    pitch = np.degrees(np.arctan2(-g[0], np.hypot(g[1], g[2])))
    roll = np.degrees(np.arctan2(g[1], g[2]))
    assert np.allclose(np.median(P, axis=0), [pitch, roll], atol=0.5)


def test_native_rate_and_optional_resampling():
    """Par défaut chaque voie est traitée à SA fréquence (EMG à 1 kHz : bandes jusqu'à 475 Hz, pas de
    dérive avec une fréquence non entière) ; le rééchantillonnage commun reste une option."""
    rng = np.random.default_rng(1)
    dur = 300
    fe, fm = 1017.25, 1000.0                                   # fréquence non entière (TDT)
    t_e = np.arange(int(dur * fe)) / fe
    eeg = FakeChannel("EEG1", np.sin(2 * np.pi * 8 * t_e) + 0.1 * rng.normal(0, 1, t_e.size), fe)
    on = (np.arange(int(dur * fm)) / fm) % 60 < 30               # 30 s actif / 30 s calme
    emg = FakeChannel("EMG", rng.normal(0, 1, on.size) * np.where(on, 5.0, 0.5), fm)
    ex = FE.Extractor({"eeg": [eeg], "emg": [emg]}, win=2.0, step=1.0)
    names = dict((b[0], b[2]) for b in ex.blocks())
    assert names["EMG EMG"][-3].endswith("475Hz")                 # bandes jusqu'à 0,95 × fs/2
    F = ex.compute(dur)
    rms = F["EMG EMG"][:, 0]
    k = np.arange(dur)
    act = (k % 60 >= 2) & (k % 60 < 28)
    calm = (k % 60 >= 32) & (k % 60 < 58)
    assert rms[act].min() > rms[calm].max() + 0.5               # tonus : log10, contraste ≈ ×10
    pk = F["EEG EEG1"][:, :len(FE.EEG_F)].argmax(axis=1)
    assert (FE.EEG_F[pk] == 7.5).mean() > 0.95 or (FE.EEG_F[pk] == 8.5).mean() > 0.95   # pas de dérive
    ex2 = FE.Extractor({"eeg": [eeg], "emg": [emg]}, win=2.0, step=1.0, resample=128)
    assert dict((b[0], b[2]) for b in ex2.blocks())["EMG EMG"][-3].endswith("61Hz")
    assert np.isfinite(ex2.compute(dur)["EMG EMG"]).all()


def test_eeg_filters_and_movement_threshold():
    """EEG : passe-haut 0,3 Hz toujours, notch 50 Hz en option ; part du temps en mouvement : VeDBA > 0,02 g."""
    from snoopy.core import vigilance as V
    fs, dur = 256, 120
    t = np.arange(dur * fs) / fs
    rng = np.random.default_rng(4)
    eeg = FakeChannel("EEG1", 0.2 * rng.normal(0, 1, t.size) + 5 * np.sin(2 * np.pi * 50 * t) + 3 * t / dur, fs)
    nm = FE.Extractor({"eeg": [eeg]}).blocks()[0][2]
    i50 = nm.index("EEG1 44.5Hz")
    a = FE.Extractor({"eeg": [eeg]}).compute(dur)["EEG EEG1"]
    b = FE.Extractor({"eeg": [eeg]}, notch=50).compute(dur)["EEG EEG1"]
    assert b[:, nm.index("EEG1 activity")].mean() < a[:, nm.index("EEG1 activity")].mean() - 1   # 50 Hz retiré
    assert np.isfinite(b[:, i50]).all()
    sl = FE.Extractor({"eeg": [FakeChannel("EEG1", 100 * t, fs)]}).compute(dur)["EEG EEG1"]
    assert np.median(sl[10:-10, nm.index("EEG1 activity")]) < 0          # rampe (dérive) supprimée par le passe-haut
    # mouvement : 0,05 g pendant la 1re minute, 0,005 g ensuite ; unité en mg (convertie en g)
    amp = np.where(t < 60, 50.0, 5.0)
    acc = [FakeChannel(f"Acc{a_}", amp * np.sin(2 * np.pi * 3 * t + k) + (1000.0 if a_ == "Z" else 0.0), fs)
           for k, a_ in enumerate("XYZ")]
    for c in acc:
        c.unit = "mg"
    mv = FE.Extractor({"acc": acc}).compute(dur)["Movement"]
    frac = mv[:, 3]
    assert frac[5:55].mean() > 0.9 and frac[65:115].mean() < 0.1
    assert V.acc_to_g("m/s²") == pytest.approx(1 / 9.80665) and V.acc_to_g("G") == 1.0


def test_shared_normalisation_reference():
    """Normalisation commune : TOUTES les mesures (EEG, mouvement, EMG…) sur la référence choisie
    (phases d'inactivité automatiques, piste d'activité ou tout)."""
    from snoopy.core import vigilance as V
    rng = np.random.default_rng(0)
    n = 6 * 3600
    active = np.zeros(n, bool)
    for s in range(0, n, 3600):
        active[s:s + 1200] = True
    F = {"Movement": np.column_stack([rng.normal(size=n) + np.where(active, 3.0, 0.0)] + [rng.normal(size=n)] * 4),
         "EEG E": np.column_stack([rng.normal(size=n) + np.where(active, 0.0, 2.0)])}
    blocks = [("Movement", "movement", ["vedba", "vedba var", "vedba p90", "move frac", "vedba 1s"]),
              ("EEG E", "eeg", ["E 0.5Hz"])]
    m = V.inactive_mask(F, blocks)
    assert m is not None and abs(m.mean() - 2 / 3) < 0.05 and m[active].mean() < 0.05
    zi, desc = V.normalize(F, blocks, V.reference_rows(F, blocks, n, "inactive"))
    za, _ = V.normalize(F, blocks, V.reference_rows(F, blocks, n, "all"))
    zt, _ = V.normalize(F, blocks, V.reference_rows(F, blocks, n, "activity", ref=~active))
    assert abs(np.median(zi["EEG E"][~active, 0])) < 0.1 and abs(np.median(zt["EEG E"][~active, 0])) < 0.1
    assert abs(np.median(za["EEG E"][~active, 0])) > 0.2
    assert desc[0][2][-1] == "vedba 1s dev"                            # écart au niveau local ajouté
    # mouvement : sur la même référence (inactivité : centré sur l'immobilité, éveil actif bien au-dessus)
    assert abs(np.median(zi["Movement"][~active, 0])) < 0.1 and abs(np.median(za["Movement"][:, 0])) < 0.1
    assert np.median(zi["Movement"][active, 0]) > 2 and not np.array_equal(zi["Movement"], za["Movement"])


def test_daily_inactivity_normalisation():
    """« inactive_daily » : chaque heure normalisée sur l'inactivité des 24 h centrées sur elle : un
    niveau qui dérive d'un jour à l'autre est recentré chaque jour (global : non) ; enregistrement
    de moins de 24 h : identique à « inactive »."""
    from snoopy.core import vigilance as V
    rng = np.random.default_rng(1)
    step, n = 10.0, 3 * 8640                      # 3 jours, pas de 10 s (test rapide)
    day = np.arange(n) // 8640
    F = {"EEG E": np.column_stack([rng.normal(size=n) + 3.0 * day])}
    blocks = [("EEG E", "eeg", ["E 0.5Hz"])]
    ref = np.ones(n, bool)
    assert V.norm_window("inactive_daily") == V.DAY_S and V.norm_window("inactive") is None
    zg, _ = V.normalize(F, blocks, ref, step)
    zd, _ = V.normalize(F, blocks, ref, step, window_s=V.norm_window("inactive_daily"))
    mid = [(d * 8640 + 3000, d * 8640 + 5640) for d in range(3)]   # milieu de chaque jour
    for a, b in mid:
        assert abs(np.median(zd["EEG E"][a:b, 0])) < 0.3
    assert np.median(zg["EEG E"][mid[0][0]:mid[0][1], 0]) < -0.5
    short = {"EEG E": F["EEG E"][:8000]}
    z1, _ = V.normalize(short, blocks, ref[:8000], step)
    z2, _ = V.normalize(short, blocks, ref[:8000], step, window_s=V.DAY_S)
    assert np.allclose(z1["EEG E"], z2["EEG E"])


def test_modality_weights():
    """Poids des modalités : variance totale = poids ; 0 = modalité ignorée ; posture 0 par défaut."""
    from unsupervised import model as M
    rng = np.random.default_rng(3)
    n = 2000
    Fz = {"E": rng.normal(size=(n, 4)), "P": rng.normal(size=(n, 2))}
    blocks = [("E", "eeg", ["a", "b", "c", "d"]), ("P", "posture", ["pitch", "roll"])]
    mask = np.ones(n, bool)
    kw = dict(context=False, persist_s=0)
    assert M.DEFAULT_WEIGHTS["posture"] == 0.0
    X0 = M.prepare(Fz, blocks, mask, **kw)                                  # défaut : posture ignorée
    X1 = M.prepare(Fz, blocks, mask, weights={"eeg": 1, "posture": 1}, **kw)
    X2 = M.prepare(Fz, blocks, mask, weights={"eeg": 2, "posture": 1}, **kw)
    assert X1.shape[1] == X0.shape[1] + 2
    assert abs(X0.var(axis=0).sum() - 1.0) < 0.02 and abs(X1.var(axis=0).sum() - 2.0) < 0.05
    assert abs(X2.var(axis=0).sum() - 3.0) < 0.05
    with pytest.raises(ValueError):
        M.prepare(Fz, blocks, mask, weights={"eeg": 0, "posture": 0}, **kw)
