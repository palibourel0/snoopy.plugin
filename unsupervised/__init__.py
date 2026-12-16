"""Plugin Scorage non supervisé (Outils ▸ Scorage non supervisé) : états découverts sans scorage
manuel ni seuil, sur toutes les voies utiles (plusieurs EEG, EMG, accéléromètre, pouls (PPG),
température, position…) ; rongeur ou humain.

  features.py : mesures de la chaîne commune (snoopy.core.vigilance, partagée avec le scorage
                automatique) + mesures lisibles décrivant les clusters
  model.py    : équilibre des modalités, ACP par bloc, UMAP, mélange de gaussiennes (BIC),
                hypnodensité (distance de Mahalanobis aux centroïdes), lissage HMM
  job.py      : rôles des voies, calcul complet, pistes de sortie
  dialog.py   : fenêtre
Écrit de NOUVELLES pistes « Unsupervised hypnogram » + hypnodensité ; rien n'est écrasé.
Approche inspirée de Nyx (BoccaraLab, LGPL-3.0), réécrite : pas de seuil EMG, mesures multimodales.

PROTOTYPE, plugin externe (dépôt snoopy.plugin ; fourni avec SnooPy jusqu'à la 0.9.8). N'importe de
SnooPy que snoopy.plugin et le plugin requis autoscore, qui donne la chaîne commune.
"""
from snoopy.plugin import Menu, Plugin, tr


class UnsupervisedPlugin(Plugin):
    id = "unsupervised"
    name = "Unsupervised scoring (prototype)"
    version = "1.0"
    author = "SnooPy"
    description = ("Scorage non supervisé, sans seuil : mesures multimodales (EEG, EMG, accéléromètre, "
                   "pouls…), UMAP, clustering, hypnodensité ; nouvelle piste d'hypnogramme. Prototype.")
    requires = ("autoscore",)
    translations = {"en": {
        "Scorage non supervisé": "Unsupervised scoring", "Scorage non supervisé…": "Unsupervised scoring…",
        # chaîne commune (aussi utilisées par le scorage automatique)
        "Normalisation": "Normalisation", "Notch EEG": "EEG notch", "aucun": "none",
        "Lissage de l'activité": "Activity smoothing", "Pouls attendu (bpm)": "Expected pulse (bpm)",
        "Fréquence commune": "Common rate",
        "Poids des modalités": "Modality weights", "Mouvement": "Movement", "Pouls": "Pulse",
        "Autres": "Other", "Poids :": "Weights:",
        "Poids de chaque modalité dans la réduction (ACP / UMAP) : variance totale de ses mesures ; 0 = ignorée. Posture 0 par défaut : sur les rats, elle coupe le sommeil en îlots (un par position de sommeil) et le sommeil paradoxal n'est plus séparé.":
            "Weight of each modality in the reduction (PCA / UMAP): total variance of its measures; 0 = "
            "ignored. Posture 0 by default: in rats it cuts sleep into islands (one per sleeping position) "
            "and paradoxical sleep is no longer separated.",
        "Noms d'états proposés et plage de pouls de départ (gardée par préréglage)":
            "Suggested state names and starting pulse range (kept per preset)",
        "Lissage temporel (HMM, transitions comptées sur l'enregistrement) ; 0 = aucun. Même réglage que le "
        "scorage automatique.":
            "Temporal smoothing (HMM, transitions counted on the recording); 0 = none. Same setting as "
            "automatic scoring.",
        "Contexte temporel (moyennes glissantes sur ±5 s et ±30 s)":
            "Temporal context (moving means over ±5 s and ±30 s)",
        "Référence de la normalisation de chaque mesure (EEG, EMG, mouvement, posture, pouls) : médiane / écart interquartile par enregistrement. Phases d'inactivité (automatique) : immobilité repérée sur l'accéléromètre (sinon l'EMG). Phases d'inactivité, par 24 h : les mêmes, mais chaque heure est normalisée sur l'inactivité des 24 h centrées sur elle (enregistrements de plusieurs jours). Piste d'activité : secondes sans mouvement d'après la piste d'événements (Outils ▸ Détection de l'activité), lissée. Tout l'enregistrement.":
            "Reference of the normalisation of each measure (EEG, EMG, movement, posture, pulse): median / "
            "interquartile range per recording. Inactivity periods (automatic): immobility found on the "
            "accelerometer (else the EMG). Inactivity periods, per 24 h: the same, but each hour is "
            "normalised on the inactivity of the 24 h centred on it (multi-day recordings). Activity track: seconds without movement according to the event track "
            "(Tools ▸ Activity detection), smoothed. Whole recording.",
        "Même réglage que le scorage automatique.": "Same setting as automatic scoring.",
        "Fixé à l'apprentissage du modèle.": "Fixed when the model is trained.",
        "Filtre du secteur sur l'EEG (en plus du passe-haut 0,3 Hz, toujours appliqué)":
            "Mains filter on the EEG (in addition to the 0.3 Hz high-pass, always applied)",
        "Filtre du secteur sur l'EEG (en plus du passe-haut 0,3 Hz, toujours appliqué). "
        "Fixé à l'apprentissage du modèle.":
            "Mains filter on the EEG (in addition to the 0.3 Hz high-pass, always applied). "
            "Fixed when the model is trained.",
        "Pouls le plus lent attendu (battements par minute) ; voie PPG seulement":
            "Slowest expected pulse (beats per minute); PPG channel only",
        "Pouls le plus rapide attendu (battements par minute) ; voie PPG seulement":
            "Fastest expected pulse (beats per minute); PPG channel only",
        "Chaque mouvement est élargi de cette durée de chaque côté": "Each movement is widened by this on each side",
        "Aucun seuil : mesures continues, réduction (ACP / UMAP), mélange de gaussiennes ; hypnodensité = "
        "distance de Mahalanobis aux centroïdes. Mesures et valeurs fixes : manuel § 10.4.":
            "No threshold: continuous measures, reduction (PCA / UMAP), Gaussian mixture; hypnodensity = "
            "Mahalanobis distance to the centroids. Measures and fixed values: manual § 10.4.",
        "Mesures de chaque pas sur les voies choisies (le plus long). À refaire seulement si les rôles, le "
        "pouls, le notch ou le rééchantillonnage changent.":
            "Measures of each step on the chosen channels (the longest). Redone only if the roles, pulse, "
            "notch or resampling change.",
        "Normalisation puis ACP ou UMAP sur les mesures déjà calculées (contexte, activité soutenue) ; "
        "affiche le nuage avant clustering":
            "Normalisation then PCA or UMAP on the measures already computed (context, sustained activity); "
            "shows the cloud before clustering",
        "Normalisation « Piste d'activité » : aucune piste d'activité.":
            "\"Activity track\" normalisation: no activity track.",
        "Part du temps en mouvement (VeDBA > 0,02 g)": "Time moving (VeDBA > 0.02 g)",
        "EEG : pic spectral sans le 1/f (Hz)": "EEG: spectral peak without 1/f (Hz)",
        "Mesures, fenêtre (2 s), pas (1 s), filtres (EEG passe-haut 0,3 Hz, EMG passe-haut 10 Hz), contexte "
        "(±5 s, ±30 s) et forêt aléatoire (400 arbres) : fixes, communs au scorage non supervisé (manuel § 10.4).":
            "Measures, window (2 s), step (1 s), filters (EEG high-pass 0.3 Hz, EMG high-pass 10 Hz), context "
            "(±5 s, ±30 s) and random forest (400 trees): fixed, shared with unsupervised scoring (manual § 10.4).",
        "Voies utilisées pour chaque enregistrement (proposées d'après leur nom : eeg…, emg…, accX/Y/Z…, ppg…). "
        "Chaque voie EEG garde ses propres mesures : un modèle demande le même nombre de voies EEG, dans le même "
        "ordre. Sans accéléromètre (ou sans PPG) pour un des enregistrements appris, le modèle ne s'en sert pas.":
            "Channels used for each recording (suggested from their names: eeg…, emg…, accX/Y/Z…, ppg…). Each "
            "EEG channel keeps its own measures: a model needs the same number of EEG channels, in the same "
            "order. Without accelerometer (or PPG) for one of the training recordings, the model does not use it.",
        "Modèle chargé : normalisation, éveil calme, lissage de l'activité, notch, pouls et rééchantillonnage "
        "sont ceux de son apprentissage (pour les changer : entraîner un nouveau modèle).":
            "Loaded model: normalisation, quiet wake, activity smoothing, notch, pulse and resampling are those "
            "of its training (to change them: train a new model).",
        "voies incompatibles avec le modèle": "channels incompatible with the model", "attendu": "expected",
        "voie PPG non choisie": "PPG channel not chosen",
        "les enregistrements appris doivent avoir le même nombre de voies EEG":
            "training recordings must have the same number of EEG channels",
        "Voies (rôle de chaque voie ; plusieurs EEG, EMG, PPG, autres possibles)":
            "Channels (role of each channel; several EEG, EMG, PPG, others allowed)",
        "Sélectionner plusieurs lignes (Maj / Ctrl + clic) puis choisir le rôle sur l'une d'elles : "
        "il s'applique à toutes.":
            "Select several rows (Shift / Ctrl + click), then pick the role on one of them: "
            "it applies to all of them.",
        "Voie": "Channel", "Fréq. (Hz)": "Rate (Hz)", "Rôle": "Role", "—": "—",
        "PPG (pouls)": "PPG (pulse)", "Autre (température, position…)": "Other (temperature, position…)",
        "Acc X": "Acc X", "Acc Y": "Acc Y", "Acc Z": "Acc Z", "Mag X": "Mag X", "Mag Y": "Mag Y", "Mag Z": "Mag Z",
        "Cohérence EEG": "EEG coherence", "Mouvement": "Movement", "Posture": "Posture",
        "Rotation (magnétomètre)": "Rotation (magnetometer)", "Pouls": "Pulse", "Autres voies": "Other channels",
        "Réglages": "Settings", "Préréglage": "Preset", "Rongeur": "Rodent", "Humain": "Human",
        "Fenêtre / pas": "Window / step", "Réduction": "Reduction", "ACP seule": "PCA only",
        "umap-learn absent : mettre à jour l'environnement (environment.yml)":
            "umap-learn missing: update the environment (environment.yml)",
        "Nombre de clusters automatique (BIC)": "Automatic number of clusters (BIC)", "Clusters": "Clusters",
        "fixe": "fixed", "auto": "auto", "Lissage HMM": "HMM smoothing",
        "Lissage temporel (HMM, transitions apprises sur l'enregistrement) ; 0 = aucun":
            "Temporal smoothing (HMM, transitions learnt on the recording); 0 = none",
        "Contexte temporel (moyennes sur ±5 s et ±30 s)": "Temporal context (means over ±5 s and ±30 s)",
        "Poids": "Weights",
        "Poids de chaque modalité (toutes ses voies réunies) ; 0 = ignorée":
            "Weight of each modality (all its channels together); 0 = ignored",
        "Retirer l'activité soutenue du clustering": "Remove sustained activity from the clustering",
        "Piste d'activité": "Activity track", "Élargir chaque mouvement de": "Widen each movement by",
        "Période active d'au moins": "Active period of at least", "État des périodes actives": "State of active periods",
        "Aucune piste d'événements : Outils ▸ Détection de l'activité":
            "No event track: Tools ▸ Activity detection",
        "Aucun seuil : mesures continues, réduction (UMAP), mélange de gaussiennes ; "
        "hypnodensité = distance de Mahalanobis aux centroïdes.":
            "No threshold: continuous measures, reduction (UMAP), Gaussian mixture; "
            "hypnodensity = Mahalanobis distance to the centroids.",
        "Calculer": "Compute", "Arrêter": "Stop", "Calcul en cours…": "Computing…", "Annulé.": "Cancelled.",
        "Choisir le rôle d'au moins une voie.": "Choose the role of at least one channel.",
        "choisis par le BIC parmi": "chosen by BIC among", "activité soutenue": "sustained activity",
        "Nuage UMAP (2D) coloré par cluster ; clic : aller à cet instant":
            "UMAP cloud (2D) colored by cluster; click: go to that time",
        "Clusters : nommer chaque cluster (même nom = regroupés dans un même état)":
            "Clusters: name each cluster (same name = merged into one state)",
        "Cluster": "Cluster", "% du temps": "% of time", "Épisode moyen": "Mean episode", "État": "State",
        "Nom de la piste": "Track name", "Créer la piste": "Create the track",
        "Pistes ajoutées à l'enregistrement ouvert": "Tracks added to the open recording",
        "Nuage UMAP (2D) ; clic : aller à cet instant": "UMAP cloud (2D); click: go to that time",
        "Couleur des points : clusters, ou états d'un hypnogramme existant "
        "(aide à choisir le nombre de clusters et à les nommer)":
            "Point colors: clusters, or states of an existing hypnogram "
            "(helps choose the number of clusters and name them)",
        "Couleurs": "Colors", "Hypnogramme": "Hypnogram", "non scoré": "not scored",
        "Hypnogramme (majoritaire)": "Hypnogram (majority)",
        "Enregistrer…": "Save…", "Charger…": "Load…",
        "Enregistrer le résultat (nuage, clusters, noms, réglages) dans un fichier .npz":
            "Save the result (cloud, clusters, names, settings) to a .npz file",
        "Recharger un résultat enregistré (sans recalculer)": "Reload a saved result (no recomputation)",
        "Enregistrer le résultat": "Save the result", "Charger un résultat": "Load a result",
        "Résultat non supervisé": "Unsupervised result", "Résultat enregistré": "Result saved",
        "Résultat chargé": "Result loaded",
        "Ce résultat a été calculé sur un autre enregistrement": "This result was computed on another recording",
        "Le charger quand même ?": "Load it anyway?",
        "États (après regroupement) : médianes": "States (after merging): medians",
        "Médianes par état, après regroupement des clusters (même nom = même état), activité soutenue comprise":
            "Medians per state, after merging clusters (same name = same state), sustained activity included",
        "Tonus (EMG RMS)": "Muscle tone (EMG RMS)", "Pouls (bpm)": "Heart rate (bpm)",
        "Régularité du pouls": "Pulse regularity", "Mouvement (VeDBA)": "Movement (VeDBA)",
        "Posture : élévation (pitch, °)": "Posture: elevation (pitch, °)",
        "Posture : inclinaison latérale (roll / bank, °)": "Posture: bank (roll, °)",
        "Contexte temporel (moyennes glissantes, durées ci-dessous)":
            "Temporal context (moving averages, durations below)",
        "Contexte : court / long (±)": "Context: short / long (±)",
        "Continuité d'un état (pondération)": "State continuity (weighting)",
        "Pouls attendu (bpm)": "Expected pulse (bpm)", "Fenêtre du pouls": "Pulse window",
        "UMAP : voisins / distance min.": "UMAP: neighbors / min. distance",
        "Contexte court : moyenne sur ± cette durée autour de chaque pas ; 0 = aucun":
            "Short context: mean over ± this duration around each step; 0 = none",
        "Contexte long : moyenne sur ± cette durée ; 0 = aucun": "Long context: mean over ± this duration; 0 = none",
        "Durée sur laquelle une mesure doit rester cohérente pour compter pleinement (autocorrélation à ce "
        "décalage) ; ordre de grandeur de l'épisode le plus court ; 0 = pas de pondération":
            "Duration over which a measure must stay consistent to count fully (autocorrelation at this lag); "
            "about the shortest episode; 0 = no weighting",
        "Pouls le plus lent attendu (battements par minute)": "Slowest expected pulse (beats per minute)",
        "Pouls le plus rapide attendu (battements par minute)": "Fastest expected pulse (beats per minute)",
        "Fenêtre d'estimation du pouls : au moins 4–5 battements au pouls le plus lent":
            "Pulse estimation window: at least 4–5 beats at the slowest pulse",
        "UMAP : nombre de voisins (structure locale ↔ globale)": "UMAP: number of neighbors (local ↔ global structure)",
        "UMAP : distance minimale entre points du nuage (0 = groupes serrés)":
            "UMAP: minimum distance between cloud points (0 = tight groups)",
        "Passe-haut EMG (tonus)": "EMG high-pass (tone)", "Fréquence commune": "Common rate",
        "Passe-haut de l'EMG avant le calcul du tonus (RMS) et des bouffées":
            "EMG high-pass before computing tone (RMS) and bursts",
        "Rééchantillonner toutes les voies (plus rapide, perd les hautes fréquences)":
            "Resample all channels (faster, loses high frequencies)",
        "Tout calculer": "Compute all", "1 · Mesures": "1 · Measures", "2 · Réduction": "2 · Reduction",
        "3 · Clustering": "3 · Clustering", "Mesures": "Measures", "Réduction": "Reduction",
        "Clustering": "Clustering", "à refaire": "to redo", "mesures": "measures", "réduction": "reduction",
        "clustering": "clustering", "Déjà à jour.": "Already up to date.", "pas": "steps",
        "Mesures calculées": "Measures computed", "Étape suivante : 2 · Réduction.": "Next step: 2 · Reduction.",
        "Étape suivante : 3 · Clustering.": "Next step: 3 · Clustering.",
        "Refait seulement les étapes dont les réglages ont changé": "Redoes only the steps whose settings changed",
        "Mesures de chaque pas sur les voies choisies (le plus long). "
        "À refaire seulement si les rôles, la fenêtre, le pas ou le préréglage changent.":
            "Measures of each step on the chosen channels (the longest part). "
            "Needed again only if the roles, window, step or preset change.",
        "ACP ou UMAP sur les mesures déjà calculées (poids, contexte, activité soutenue) ; "
        "affiche le nuage avant clustering":
            "PCA or UMAP on the measures already computed (weights, context, sustained activity); "
            "shows the cloud before clustering",
        "Clusters (nombre fixé ou BIC), hypnodensité, lissage HMM, sur la réduction déjà calculée":
            "Clusters (fixed number or BIC), hypnodensity, HMM smoothing, on the reduction already computed",
        "Avant clustering : choisir un hypnogramme ou une variable dans « Couleurs »":
            "Before clustering: choose a hypnogram or a variable in “Colors”",
        "Spectre EEG": "EEG spectrum", "par": "by", "États (regroupés)": "States (merged)",
        "Spectre EEG moyen, ou distribution d'une mesure (violon, boîte, tous les points) par groupe":
            "Mean EEG spectrum, or distribution of a measure (violin, box, all points) per group",
        "Groupes : clusters, états après regroupement, ou états d'un hypnogramme existant":
            "Groups: clusters, states after merging, or states of an existing hypnogram",
        "Variable": "Variable", "5e – 95e centile": "5th – 95th percentile",
        "EEG : puissance (log)": "EEG: power (log)", "EEG : SEF90 (Hz)": "EEG: SEF90 (Hz)",
        "EEG : pente 1/f": "EEG: 1/f slope", "EEG : entropie spectrale": "EEG: spectral entropy",
    }}

    def activate(self, app):
        app.add_action(Menu.TOOLS, "Scorage non supervisé…", self.run, needs="recording")
        self._dlg = None

    def run(self, app):
        try:
            import sklearn  # noqa: F401
        except ImportError:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(app.window, tr("Scorage non supervisé"),
                                tr("Le module scikit-learn est nécessaire (environnement à mettre à jour)."))
            return
        from .dialog import UnsupervisedDialog
        if self._dlg is None or self._dlg.ctx.rec is not app.rec:      # même enregistrement : résultat gardé
            self._dlg = UnsupervisedDialog(app, app.window)
        self._dlg.show()
        self._dlg.raise_()
