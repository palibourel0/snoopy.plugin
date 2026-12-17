"""Tools ▸ Heart rate (ECG): channel, settings, preview on the displayed window, computation."""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import fields

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFormLayout, QHBoxLayout, QLabel, QMessageBox, QProgressDialog, QVBoxLayout)

from snoopy.plugin import (State, add_signal_group, channel_key, exp_problems, free_group_name, ink, new_marker_track,
                           tr, unique_path, unique_track_name)

from . import detect as D

try:
    from snoopy.plugin import signals_dir
except ImportError:                     # SnooPy <= 0.9.8
    def signals_dir(exp):
        return os.path.join(os.path.dirname(exp), "Bin")

NAME = "Heart rate"
PREVIEW_MAX = 60.0


class HeartRateDialog(QDialog):
    def __init__(self, app, parent=None):
        super().__init__(parent)
        self.app, self.rec = app, app.rec
        self.setWindowTitle(tr("Fréquence cardiaque (ECG, beta)"))
        self.resize(900, 600)
        try:
            saved = json.loads(app.settings.value("params", "{}") or "{}")
        except ValueError:
            saved = {}
        known = {f.name for f in fields(D.Params)}
        p = D.Params(**{k: v for k, v in saved.items() if k in known})

        lay, f = QVBoxLayout(self), QFormLayout()
        self.chans = [c for g in self.rec.groups for c in g.channels]
        self.ch = QComboBox()
        for c in self.chans:
            self.ch.addItem(channel_key(c))
        self.ch.setCurrentIndex(self._default_channel())
        f.addRow(tr("Voie ECG"), self.ch)

        def spin(v, lo, hi, dec, step, suffix=""):
            s = QDoubleSpinBox(decimals=dec, minimum=lo, maximum=hi, singleStep=step, suffix=suffix)
            s.setValue(v)
            return s

        def pair(a, b):
            h = QHBoxLayout()
            h.addWidget(a)
            h.addWidget(b)
            h.addStretch(1)
            return h
        self.lo, self.hi = spin(p.min_bpm, 1, 1000, 0, 5, " bpm"), spin(p.max_bpm, 5, 1500, 0, 10, " bpm")
        f.addRow(tr("Fréquence cardiaque min – max"), pair(self.lo, self.hi))
        self.f1, self.f2 = spin(p.low, 0.5, 500, 1, 1, " Hz"), spin(p.high, 2, 1000, 1, 5, " Hz")
        for w in (self.f1, self.f2):
            w.setToolTip(tr("Proposé d'après la fréquence cardiaque max quand elle change ; modifiable ensuite."))
        f.addRow(tr("Filtre passe-bande"), pair(self.f1, self.f2))
        self.band = D.default_band(p.max_bpm)
        self.pol = QComboBox()
        for t, v in (("Automatique", 0), ("Vers le haut", 1), ("Vers le bas", -1)):
            self.pol.addItem(tr(t), v)
        self.pol.setCurrentIndex(max(0, self.pol.findData(p.polarity)))
        f.addRow(tr("Sens des pics"), self.pol)
        self.thr = spin(p.threshold, 0.2, 0.9, 2, 0.05)
        self.thr.setToolTip(tr("Plus haut : moins de faux pics (onde T, bruit) ; plus bas : moins de pics R manqués."))
        f.addRow(tr("Seuil (fraction du pic R local)"), self.thr)
        lay.addLayout(f)

        self.problems = exp_problems(self.rec.path) if self.rec.path.lower().endswith(".exp") else [".exp only"]
        self.do_rate = QCheckBox(tr("Ajouter la voie « Heart rate » (bpm, 4 Hz)"))
        self.do_rate.setChecked(not self.problems)
        self.do_rate.setEnabled(not self.problems)
        if self.problems:
            self.do_rate.setToolTip(tr("La voie ne peut pas être ajoutée à cet enregistrement :") + "\n"
                                    + "\n".join(self.problems))
        self.do_peaks = QCheckBox(tr("Ajouter les pics R (piste de marqueurs)"))
        self.do_peaks.setChecked(bool(self.problems))
        self.do_peaks.setToolTip(tr("Un marqueur par battement : sur un long enregistrement, des centaines de "
                                    "milliers de marqueurs ralentissent l'affichage."))
        lay.addWidget(self.do_rate)
        lay.addWidget(self.do_peaks)

        self.plot = pg.PlotWidget(title=tr("Aperçu de la fenêtre affichée (60 s au plus) : ECG filtré et pics R"))
        self.plot.setLabel("bottom", "s")
        lay.addWidget(self.plot, 1)
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText(tr("Calculer"))
        bb.accepted.connect(self.compute)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

        self.timer = QTimer(self, singleShot=True, interval=250)
        self.timer.timeout.connect(self.preview)
        self.hi.valueChanged.connect(self._propose_band)
        for w in (self.lo, self.hi, self.f1, self.f2, self.thr):
            w.valueChanged.connect(lambda *_: self.timer.start())
        for w in (self.ch, self.pol):
            w.currentIndexChanged.connect(lambda *_: self.timer.start())
        self.timer.start()

    def _default_channel(self):
        """Selected channel, else the first one whose name contains ECG / EKG."""
        keys = [channel_key(c) for c in self.chans]
        for lane in self.app.selected:
            try:
                k = channel_key(getattr(lane, "channel", lane))
            except Exception:           # noqa: BLE001  (derived channel)
                continue
            if k in keys:
                return keys.index(k)
        return next((i for i, c in enumerate(self.chans) if any(s in c.name.upper() for s in ("ECG", "EKG"))), 0)

    def _propose_band(self, max_bpm):
        """New filter only when the maximum rate reaches another range (a manual filter is kept otherwise)."""
        band = D.default_band(max_bpm)
        if band != self.band:
            self.band = band
            self.f1.setValue(band[0])
            self.f2.setValue(band[1])

    def params(self):
        return D.Params(min_bpm=self.lo.value(), max_bpm=self.hi.value(), low=self.f1.value(), high=self.f2.value(),
                        polarity=self.pol.currentData(), threshold=self.thr.value())

    def preview(self):
        """Detection around the displayed window; same code as the full computation."""
        self.plot.clear()
        p, ch = self.params(), self.chans[self.ch.currentIndex()]
        a, b = self.app.view
        a = max(0.0, a)
        b = min(self.rec.duration, b, a + PREVIEW_MAX)
        pad = 3 * D.window_s(p)
        try:
            s0, x = ch.read_time(max(0.0, a - pad), min(self.rec.duration, b + pad))
            i, pol = D.peaks(x, ch.fs, p)
        except ValueError as e:
            self.info.setText(str(e))
            return
        y, _ok = D.filtered(x, ch.fs, p)
        at = (s0 + np.arange(len(y))) / ch.fs
        m = (at >= a) & (at <= b)
        self.plot.plot(at[m], y[m], pen=pg.mkPen(ink("#7aa2f7"), width=1))
        t, bpm = (s0 + i) / ch.fs, D.rr_rate(i / ch.fs, p)
        k = (t >= a) & (t <= b)
        self.plot.plot(t[k], np.interp(t[k], at, y), pen=None, symbol="o", symbolSize=8, symbolPen=None,
                       symbolBrush=ink("#f7768e"))
        v = bpm[k[:-1] & k[1:]] if len(t) > 1 else bpm
        if not len(v):
            self.info.setText(tr("Aucun pic R ici."))
            return
        good = np.isfinite(v)
        med = f"{np.median(v[good]):.1f} bpm" if good.any() else "—"
        self.info.setText(f"{int(k.sum())} {tr('pics R')} {'↑' if pol > 0 else '↓'}, {tr('médiane')} {med}, "
                          f"{100 * good.mean():.0f} % {tr('des intervalles retenus')}")

    def _run(self, func):
        """func(progress, cancel) in a thread, with a progress bar. None if cancelled."""
        dlg = QProgressDialog(tr("Détection des pics R…"), tr("Annuler"), 0, 1000, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        box = {"f": 0.0, "stop": False}

        def work():
            try:
                box["res"] = func(lambda f: box.update(f=f), lambda: box["stop"])
            except InterruptedError:
                pass
            except Exception as e:      # noqa: BLE001
                box["err"] = e
        th = threading.Thread(target=work, daemon=True)
        th.start()
        while th.is_alive():
            if dlg.wasCanceled():
                box["stop"] = True
            else:
                dlg.setValue(min(999, int(1000 * box["f"])))
            QApplication.processEvents()
            time.sleep(0.02)
        dlg.close()
        if "err" in box:
            raise box["err"]
        return box.get("res")

    def compute(self):
        title, p = self.windowTitle(), self.params()
        rate, marks = self.do_rate.isChecked(), self.do_peaks.isChecked()
        if not (rate or marks):
            QMessageBox.information(self, title, tr("Rien à créer : cocher la voie ou les pics."))
            return
        ch, dur = self.chans[self.ch.currentIndex()], self.rec.duration
        try:
            res = self._run(lambda prog, stop: D.run(ch, dur, p, prog, stop))
        except Exception as e:          # noqa: BLE001
            QMessageBox.warning(self, title, str(e))
            return
        if res is None:
            return
        t, _pol = res
        if len(t) < 2:
            QMessageBox.information(self, title, tr("Aucun pic R trouvé."))
            return
        self.app.settings.setValue("params", json.dumps(p.to_dict()))
        bpm = D.rr_rate(t, p)
        if rate and not self._add_channel(D.rate_channel(t, bpm, dur)):
            return
        if marks:                       # after the channel: the recording has been opened again
            rec = self.app.rec
            track = new_marker_track(rec, unique_track_name(rec, "R peak"), [State(1, "R peak", color="#f7768e")])
            for x in t:
                track.add(float(x), 1)
            self.app.tracks_changed(track)
        good = bpm[np.isfinite(bpm)]
        med = f"{np.median(good):.1f}" if len(good) else "—"
        self.accept()
        self.app.message(f"{len(t)} {tr('pics R')}, {tr('médiane')} {med} bpm, "
                         f"{100 * len(good) / len(bpm):.0f} % {tr('des intervalles retenus')}", 15000)

    def _add_channel(self, y):
        """Writes the rate to a new .bin and adds it to the .exp as a new group. False if not done."""
        if not self.app.save_current():
            return False
        exp, start = self.rec.path, self.rec.start
        folder = signals_dir(exp)
        stem = os.path.splitext(os.path.basename(exp))[0]
        path = unique_path(os.path.join(folder, f"{stem}_heart_rate.bin"))
        try:
            os.makedirs(folder, exist_ok=True)
            y.astype("<f4").tofile(path)
            name = free_group_name(NAME, [g.name for g in self.rec.groups])
            add_signal_group(exp, name, D.RATE_FS, [(path, start, len(y))], [(NAME, "bpm")], "float32")
        except Exception as e:          # noqa: BLE001
            if os.path.isfile(path):
                os.remove(path)         # file just written by this function
            QMessageBox.critical(self, self.windowTitle(), str(e))
            return False
        self.app.open_recording(exp, ask_save=False)
        return True
