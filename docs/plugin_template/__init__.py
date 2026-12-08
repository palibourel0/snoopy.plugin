"""Plugin modèle SnooPy — à copier pour démarrer un nouveau plugin.

Copier ce dossier dans %APPDATA%\\SnooPy\\plugins\\, le renommer (ex. « mon_plugin »),
changer `id` et `name`, puis relancer SnooPy : le plugin apparaît dans Outils ▸ Plugins.

Il montre les trois branchements les plus courants (voir docs/PLUGINS.md) :
  1. un TRAITEMENT DE VOIE   (voie dérivée calculée à la volée)  -> menu Signaux
  2. un OUTIL                (calcul sur l'enregistrement)        -> menu Outils
  3. un PANNEAU              (fenêtre ancrable qui suit la vue)   -> menu Vue
"""
import numpy as np

from snoopy.plugin import Menu, Panel, Plugin, tr


# --- 1. traitement de voie : fonction pure, testable seule (x : signal, fs : Hz) --------------
def smoothed_abs(x, fs, win=1.0):
    """Valeur absolue lissée sur `win` secondes (moyenne glissante)."""
    n = max(1, int(round(win * fs)))
    k = np.ones(n) / n
    return np.convolve(np.abs(x), k, mode="same")


# --- 3. panneau : un QWidget qui s'abonne au bus de l'application (ctx) ---------------------
class ExampleViewPanel(Panel):
    title = "Exemple : vue courante"
    area = "right"                      # left | right | bottom | float
    visible_by_default = False          # affiché par Vue ▸ « Exemple : vue courante »

    def __init__(self, ctx, parent=None):
        super().__init__(ctx, parent)
        from PySide6.QtWidgets import QLabel, QVBoxLayout
        self.label = QLabel("—")
        QVBoxLayout(self).addWidget(self.label)
        ctx.viewChanged.connect(self.on_view)           # t0, t1 en secondes

    def on_view(self, t0, t1):
        self.label.setText(f"{t0:.1f} – {t1:.1f} s ({t1 - t0:.1f} s)")


class ExamplePlugin(Plugin):
    id = "example"                      # unique, en minuscules ; préfixe des noms de traitements
    name = "Example plugin"
    version = "1.0"
    author = "Votre nom"
    description = "Exemple : valeur absolue lissée, statistiques de la vue, panneau de la vue courante."
    api = 1
    translations = {"en": {
        "Exemple : valeur absolue lissée…": "Example: smoothed absolute value…",
        "Exemple : statistiques de la vue": "Example: statistics of the view",
        "Exemple : vue courante": "Example: current view",
    }}

    def activate(self, app):
        # 1. traitement « example.smoothabs » (nom préfixé par l'id du plugin)
        app.add_process("example.smoothabs", smoothed_abs,
                        label=lambda p: f"|x| {p.get('win', 1):g}s",
                        pad=lambda p, fs: int(p.get("win", 1) * fs))
        app.add_action(Menu.SIGNALS, "Exemple : valeur absolue lissée…", self.apply_smoothabs, needs="selection")
        # 2. outil
        app.add_action(Menu.TOOLS, "Exemple : statistiques de la vue", self.view_stats, needs="recording")
        # 3. panneau
        app.add_panel(ExampleViewPanel)

    def apply_smoothabs(self, app):
        from PySide6.QtWidgets import QInputDialog
        win0 = app.settings.value("win", 1.0, type=float)           # réglage gardé d'une séance à l'autre
        win, ok = QInputDialog.getDouble(app.window, tr("Exemple : valeur absolue lissée…"),
                                         "s", win0, 0.01, 600.0, 2)
        if ok:
            app.settings.setValue("win", win)
            app.apply_process(app.selected, "example.smoothabs", win=win)

    def view_stats(self, app):
        from PySide6.QtWidgets import QMessageBox
        t0, t1 = app.view
        lines = []
        for g in app.rec.groups:
            for ch in g.channels[:8]:
                _s0, x = ch.read_time(t0, t1)                        # voir docs/PLUGINS.md, « Données »
                x = x[np.isfinite(x)]                                # NaN : hors données
                if len(x):
                    lines.append(f"{ch.name} : moyenne {np.mean(x):.4g}, écart-type {np.std(x):.4g}")
        QMessageBox.information(app.window, tr("Exemple : statistiques de la vue"), "\n".join(lines) or "—")
