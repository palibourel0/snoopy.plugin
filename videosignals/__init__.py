"""Plugin Video signals: channels computed from the images of a camera, added to the recording
as a NEW acquisition group. First measure: movement per zone.

Level: tool (Menu.TOOLS).
  frames.py : images of a camera with their time in the recording (no GUI)
  motion.py : zones, movement between images, writing of the .bin (no GUI, tested alone)
  segments.py : cuts in time, zones of each segment, what is already computed (no GUI, tested alone)
  timeline.py : time bar
  dialog.py : zones drawn on the image, settings, preview, computation
Videos are only read; the channels are written once to new float32 .bin in Signals/ of the .exp.

External plugin (repository snoopy.plugin): imports only snoopy.plugin from SnooPy.
"""
from snoopy.plugin import Menu, Plugin

from .translations import EN


class VideoSignalsPlugin(Plugin):
    id = "videosignals"
    name = "Video signals"
    version = "1.3"
    author = "SnooPy"
    description = ("Mesure le mouvement dans des zones dessinées sur l'image d'une caméra et l'ajoute à "
                   "l'enregistrement comme de nouvelles voies.")
    api = 1
    translations = {"en": EN}

    def activate(self, app):
        app.add_action(Menu.TOOLS, "Mouvement dans la vidéo…", self.run, needs="videos")

    def run(self, app):
        from .dialog import VideoSignalsDialog
        VideoSignalsDialog(app, app.window).exec()
