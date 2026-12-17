"""Plugin TDR : ajoute à un .exp existant les voies d'un CSV d'enregistreur TDR
(profondeur, température…), placées dans le temps d'après l'horodatage du CSV.

Niveau : création / ajout de signaux (Menu.FILE_IMPORT : Fichier ▸ Importer des signaux).
  reader.py   : lecture du CSV (en-tête, heure, séparateur, fréquence, trous), sans interface
  importer.py : plan et écriture (nouveaux .bin float32 dans Signals/, nouveau groupe dans le .exp)
  dialog.py   : fenêtre d'import
Le CSV n'est jamais modifié ; une copie de l'ancien .exp est gardée (.bak), les hypnogrammes
sont prolongés (snoopy.plugin.add_signal_group).

Plugin externe (dépôt snoopy.plugin) : n'importe de SnooPy que snoopy.plugin.
"""
import os

from snoopy.plugin import Menu, Plugin, tr

from .translations import EN


class TdrPlugin(Plugin):
    id = "tdr"
    name = "TDR import"
    version = "1.2"
    author = "SnooPy"
    description = ("Ajoute à un .exp les voies d'un CSV d'enregistreur TDR (profondeur, température), "
                   "placées d'après l'heure du CSV, dans un nouveau groupe d'acquisition.")
    api = 1
    translations = {"en": EN}

    def activate(self, app):
        app.add_action(Menu.FILE_IMPORT, "Ajouter des données TDR (profondeur, température) à un .exp…", self.run)

    def run(self, app):
        from PySide6.QtWidgets import QMessageBox
        from .dialog import TdrImportDialog
        rec = app.rec
        cur = rec.path if rec is not None and rec.meta.get("format", "").startswith("exp") else ""
        d = TdrImportDialog(cur, app.window)
        is_open = lambda: bool(cur) and os.path.normcase(os.path.abspath(d.exp.text().strip())) \
            == os.path.normcase(os.path.abspath(cur))                                    # noqa: E731
        d.before_apply = lambda: (not is_open()) or app.save_current()
        if not d.exec() or d.result is None:
            return
        _rec, bak, n_h = d.result
        path = d.plan.exp_path
        msg = f"{tr('Données TDR ajoutées')} : {', '.join(n for _i, n, _u in d.plan.channels)}"
        if n_h:
            msg += f" ; {n_h} {tr('fichier(s) d’hypnogramme ajouté(s)')}"
        if is_open():
            app.open_recording(path, ask_save=False)      # déjà enregistré : rien à redemander
        elif QMessageBox.question(app.window, tr("Ajouter au .exp"), f"{msg}\n\n{tr('Ouvrir cet enregistrement ?')}") \
                == QMessageBox.Yes:
            app.open_recording(path)
        app.message(f"{msg} — {tr('copie de l’ancien .exp')} : {os.path.basename(bak)}", 8000)
