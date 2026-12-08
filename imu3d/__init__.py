"""Plugin Orientation 3D (IMU) : position du logger dans l'espace à l'instant du curseur, et voies
d'angles (roll, pitch, cap, inclinaison) avec les autres voies.

Niveaux : panneau (vue 3D), outil (Outils ▸ Orientation 3D (IMU)…), voie calculée à plusieurs
entrées (« imu3d.angle », add_combine).
  orientation.py : calcul (sans interface) : repère, angles, référence (correction de montage)
  state.py       : réglages par enregistrement (recording_state, dans le .pysleep), lecture au curseur
  dialog.py      : fenêtre de réglages (voies et signes des axes, référence, voies d'angles)
  panel.py       : vue 3D (OpenGL)
Capteurs : accéléromètre seul (roll, pitch) ou accéléromètre + magnétomètre (cap en plus).
Gyroscope (fusion) et modèles 3D importés : à venir.

Plugin externe (dépôt snoopy.plugin) : n'importe de SnooPy que snoopy.plugin.
"""
from snoopy.plugin import Menu, Plugin, tr

from .translations import EN


def _label(p, labels):
    from .state import NAMES
    return p.get("name") or NAMES.get(p.get("out"), "angle")


class Imu3dPlugin(Plugin):
    id = "imu3d"
    name = "IMU 3D orientation"
    version = "0.1"
    author = "SnooPy"
    description = ("Vue 3D de l'orientation du logger au curseur (accéléromètre, magnétomètre) et voies "
                   "d'angles par rapport à une position de référence.")
    api = 1
    translations = {"en": EN}

    def activate(self, app):
        from . import orientation, panel
        panel.APP = app
        app.add_combine("imu3d.angle", orientation.angle_channel, label=_label, unit="°")
        app.add_panel(panel.OrientationPanel)
        app.add_action(Menu.TOOLS, "Orientation 3D (IMU)…", self.run, needs="recording")

    def run(self, app):
        from .panel import settings
        settings(app)
        app.panel("OrientationPanel", show=True)


__all__ = ["Imu3dPlugin", "tr"]
