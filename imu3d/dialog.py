"""Fenêtre de réglages : voies et signes des axes, référence, voies d'angles."""
from __future__ import annotations

import copy

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QMessageBox, QPushButton, QRadioButton, QVBoxLayout)

from snoopy.plugin import fmt_clock, tr

from . import orientation as O
from . import state as S


class OrientationDialog(QDialog):
    def __init__(self, app, parent=None):
        super().__init__(parent)
        self.app = app
        self.st = S.ensure_defaults(app)
        self._before = copy.deepcopy(self.st)          # Annuler : réglages d'avant
        self.setWindowTitle(tr("Orientation 3D (IMU)"))
        self.cands = S.candidates(app)
        lay = QVBoxLayout(self)

        # --- 1. capteurs et axes
        g1 = QGroupBox(tr("1. Capteurs et axes"))
        grid = QGridLayout(g1)
        for c, ax in enumerate(S.AXES):
            grid.addWidget(QLabel(f"<b>{ax}</b>"), 0, 1 + 2 * c)
        self.combos, self.sign_boxes = {}, {}
        self.use_mag = QCheckBox(tr("Magnétomètre (cap)"))
        self.use_gyro = QCheckBox(tr("Gyroscope (fusion)"))
        checks = {"mag": self.use_mag, "gyro": self.use_gyro}
        for r, (k, label) in enumerate((("acc", tr("Accéléromètre")), ("mag", None), ("gyro", None)), start=1):
            grid.addWidget(QLabel(label) if label else checks[k], r, 0)
            cur = self.st.get(k) or [None] * 3
            self.combos[k], self.sign_boxes[k] = [], []
            for c in range(3):
                co = QComboBox()
                co.addItem("—", None)
                for i, (n, _s) in enumerate(self.cands):
                    co.addItem(n, i)
                if cur[c]:
                    i = next((j for j, (_n, s) in enumerate(self.cands) if s == cur[c]["spec"]), None)
                    co.setCurrentIndex(co.findData(i) if i is not None else 0)
                sg = QComboBox()
                sg.addItem("+", 1)
                sg.addItem("−", -1)
                sg.setCurrentIndex(0 if not cur[c] or cur[c]["sign"] > 0 else 1)
                sg.setToolTip(tr("Signe de l'axe (− : axe inversé)"))
                grid.addWidget(co, r, 1 + 2 * c)
                grid.addWidget(sg, r, 2 + 2 * c)
                self.combos[k].append(co)
                self.sign_boxes[k].append(sg)
        self.use_mag.setChecked(bool(self.st.get("mag")))
        self.use_gyro.setChecked(bool(self.st.get("gyro")))
        self.use_gyro.setToolTip(tr("Fusion accéléromètre + gyroscope (+ magnétomètre) : orientation juste pendant "
                                    "les mouvements ; calculée une fois sur tout l'enregistrement, en tâche de fond"))
        self.gain = QComboBox()
        for key, lab in (("fast", tr("Réactif (suit l'accéléromètre)")), ("balanced", tr("Équilibré")),
                         ("smooth", tr("Lisse (suit le gyroscope)"))):
            self.gain.addItem(lab, key)
        self.gain.setCurrentIndex(max(0, self.gain.findData(self.st.get("fusion", {}).get("gain", "balanced"))))
        self.gain.setToolTip(tr("Confiance gyroscope ↔ accéléromètre : « Lisse » ignore mieux les secousses, "
                                "« Réactif » corrige plus vite la dérive du gyroscope"))
        hg = QHBoxLayout()
        hg.addWidget(QLabel(tr("Filtre")))
        hg.addWidget(self.gain)
        hg.addStretch(1)
        grid.addLayout(hg, 4, 1, 1, 6)
        note = QLabel(tr("Voies calibrées (« … cal ») proposées d'abord. Changez l'ordre ou le signe si les axes "
                         "du capteur ont été recâblés ; sans magnétomètre, pas de cap (roll, pitch seulement)."))
        note.setWordWrap(True)
        grid.addWidget(note, 5, 0, 1, 7)
        lay.addWidget(g1)

        # --- 2. référence
        g2 = QGroupBox(tr("2. Position de référence"))
        v2 = QVBoxLayout(g2)
        self.ref_lab = QLabel()
        v2.addWidget(self.ref_lab)
        h = QHBoxLayout()
        self.r_level = QRadioButton(tr("Mise à plat (le cap réel est gardé)"))
        self.r_full = QRadioButton(tr("Tout à zéro (le cap de la référence devient 0)"))
        full = bool(self.st.get("ref") and self.st["ref"]["mode"] == "full")
        (self.r_full if full else self.r_level).setChecked(True)
        h.addWidget(self.r_level)
        h.addWidget(self.r_full)
        v2.addLayout(h)
        h = QHBoxLayout()
        self.b_ref = QPushButton()
        self.b_ref.clicked.connect(self._set_ref)
        b_clear = QPushButton(tr("Retirer la référence"))
        b_clear.clicked.connect(self._clear_ref)
        h.addWidget(self.b_ref)
        h.addWidget(b_clear)
        h.addStretch(1)
        v2.addLayout(h)
        n2 = QLabel(tr("Placez le curseur sur un moment où le logger est dans la position voulue (animal immobile, "
                       "à plat…). Les orientations et les angles sont ensuite calculés par rapport à elle."))
        n2.setWordWrap(True)
        v2.addWidget(n2)
        lay.addWidget(g2)

        # --- 3. voies d'angles
        g3 = QGroupBox(tr("3. Voies d'angles (avec les autres voies)"))
        h3 = QHBoxLayout(g3)
        have = {l.traces[0].spec["p"].get("out") for l in S.angle_lanes(app)}
        self.outs = {}
        for o in O.OUTPUTS:
            cb = QCheckBox(S.NAMES[o])
            cb.setChecked(o in have)
            self.outs[o] = cb
            h3.addWidget(cb)
        self.outs["tilt"].setToolTip(tr("Angle entre l'axe Z et la verticale : un seul angle, sans le problème des "
                                        "angles d'Euler vers ±90°"))
        self.outs["heading"].setToolTip(tr("Cap de l'axe X depuis le nord magnétique (magnétomètre requis)"))
        h3.addStretch(1)
        lay.addWidget(g3)

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self._refresh()

    # ------------------------------------------------------------------
    def _picked(self, k):
        out = []
        for co, sg in zip(self.combos[k], self.sign_boxes[k]):
            i = co.currentData()
            if i is None:
                return None
            n, s = self.cands[i]
            out.append({"spec": s, "sign": int(sg.currentData()), "name": n})
        if len({repr(a["spec"]) for a in out}) < 3:
            return None
        return out

    def _store_axes(self) -> bool:
        acc = self._picked("acc")
        if acc is None:
            QMessageBox.warning(self, self.windowTitle(), tr("Choisissez trois voies différentes pour l'accéléromètre."))
            return False
        mag = self._picked("mag") if self.use_mag.isChecked() else None
        if self.use_mag.isChecked() and mag is None:
            QMessageBox.warning(self, self.windowTitle(), tr("Choisissez trois voies différentes pour le magnétomètre "
                                                             "(ou décochez-le)."))
            return False
        gyro = self._picked("gyro") if self.use_gyro.isChecked() else None
        if self.use_gyro.isChecked() and gyro is None:
            QMessageBox.warning(self, self.windowTitle(), tr("Choisissez trois voies différentes pour le gyroscope "
                                                             "(ou décochez-le)."))
            return False
        gain = self.gain.currentData()
        changed = acc != self.st.get("acc") or mag != self.st.get("mag")
        self.st["acc"], self.st["mag"], self.st["gyro"] = acc, mag, gyro
        self.st["fusion"] = {"gain": gain}
        if changed and self.st.get("ref"):               # axes changés : référence recalculée au même instant
            S.set_reference(self.app, self.st, self.st["ref"]["t"], self._mode())
        return True

    def _mode(self):
        return "full" if self.r_full.isChecked() else "level"

    def _refresh(self):
        self.ref_lab.setText(f"{tr('Référence')} : {S.ref_text(self.app, self.st)}")
        rec = self.app.rec
        t = self.app.ctx.cursor
        self.b_ref.setText(f"{tr('Définir la position au curseur comme référence')}  "
                           f"({fmt_clock(rec.start, t) if rec is not None else ''})")

    def _set_ref(self):
        if not self._store_axes():
            return
        if not S.set_reference(self.app, self.st, self.app.ctx.cursor, self._mode()):
            QMessageBox.warning(self, self.windowTitle(), tr("Pas de données de l'accéléromètre à cet instant."))
        self._refresh()

    def _clear_ref(self):
        self.st["ref"] = None
        self._refresh()

    def reject(self):
        self.st.clear()
        self.st.update(self._before)
        super().reject()

    def accept(self):
        if not self._store_axes():
            return
        if self.st.get("ref") and self.st["ref"]["mode"] != self._mode():
            S.set_mode(self.st, self._mode())
        wanted = [o for o, cb in self.outs.items() if cb.isChecked()]
        S.update_angle_lanes(self.app, self.st, wanted)
        S.start_fusion(self.app, self.st)                 # gyroscope : calcul de fond (voies mises à jour à la fin)
        super().accept()
