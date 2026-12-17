"""Plugin Heart rate: R peaks of an ECG channel -> heart rate channel (bpm) + optional marker track.

  detect.py : filter, peaks, RR, rate (no GUI)
  dialog.py : settings, preview on the displayed window, computation
The data are never modified: the rate goes to a NEW float32 .bin in Signals/ (new acquisition group),
the peaks to a NEW marker track.

External plugin (snoopy.plugin repository): from SnooPy it imports only snoopy.plugin.
"""
from snoopy.plugin import Menu, Plugin

from .translations import EN


class HeartRatePlugin(Plugin):
    id = "heartrate"
    name = "Heart rate (ECG, beta)"
    version = "0.1 beta"
    author = "SnooPy"
    description = "Détecte les pics R d'une voie ECG et calcule la fréquence cardiaque (nouvelle voie, en bpm)."
    api = 1
    translations = {"en": EN}

    def activate(self, app):
        app.add_action(Menu.TOOLS, "Fréquence cardiaque (ECG, beta)…", self.run, needs="recording")

    def run(self, app):
        from .dialog import HeartRateDialog
        HeartRateDialog(app, app.window).exec()
