"""Window: zones drawn on the image of a camera, settings, preview on an excerpt, then
computation in a background thread and addition of the channels as a new acquisition group.
Zones and settings are kept per recording (app.recording_state())."""
from __future__ import annotations

import os
import threading
import time

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QProgressDialog, QPushButton, QSpinBox, QVBoxLayout)

from snoopy.plugin import add_signal_group, exp_problems, fmt_duration, free_group_name, ink, tr

from . import motion as M
from .frames import span, video_frames, video_info

COLORS = ["#7aa2f7", "#e0af68", "#9ece6a", "#bb9af7", "#f7768e", "#7dcfff"]
UNIT = 1000.0                                     # width of the image in the scene
EVERY = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 50, 60)


class _Task:
    """Function run in a thread, watched by a timer: done(result, error) in the GUI thread."""

    def __init__(self, parent, func, done, tick=None):
        self.stop, self.frac, self.res, self.err = False, 0.0, None, None
        self._done, self._tick = done, tick

        def work():
            try:
                self.res = func(self)
            except BaseException as e:            # noqa: BLE001 — reported by done
                self.err = e
        self.th = threading.Thread(target=work, daemon=True)
        self.timer = QTimer(parent, interval=100)
        self.timer.timeout.connect(self._poll)
        self.th.start()
        self.timer.start()

    def _poll(self):
        if self._tick is not None:
            self._tick(self)
        if not self.th.is_alive():
            self.timer.stop()
            self._done(self.res, self.err)


class VideoSignalsDialog(QDialog):
    def __init__(self, app, parent=None):
        super().__init__(parent)
        self.app, self.rec = app, app.rec
        self.setWindowTitle(tr("Mouvement dans la vidéo"))
        self.resize(1150, 780)
        self.state = app.recording_state()
        st = self.state.get("params", {})
        self.info = None
        self.rois = []                            # [(kind, roi, label, list item)]
        self.frames = None                        # preview: (times, images)
        self.task = None
        self._cam = None                          # camera whose zones are displayed

        # --- image
        self.glw = pg.GraphicsLayoutWidget()
        self.vb = self.glw.addViewBox(lockAspect=True, invertY=True, enableMenu=False)
        self.img = pg.ImageItem(axisOrder="row-major")
        self.over = pg.ImageItem(axisOrder="row-major")
        self.vb.addItem(self.img)
        self.vb.addItem(self.over)

        # --- settings
        self.camera = QComboBox()
        for v in self.rec.videos:
            self.camera.addItem(v.name)
        self.zones = QListWidget()
        self.zones.setMaximumHeight(130)
        self.zones.itemChanged.connect(self._renamed)
        self.zones.currentRowChanged.connect(lambda _r: self._recolor())
        row = QHBoxLayout()
        for kind, lab in (("rect", "Rectangle"), ("ellipse", "Ellipse"), ("polygon", "Polygone")):
            b = QPushButton("+ " + tr(lab), autoDefault=False)
            b.clicked.connect(lambda _c=False, k=kind: self.add_zone(k))
            row.addWidget(b)
        self.b_del = QPushButton(tr("Supprimer la zone"), autoDefault=False)
        self.b_del.clicked.connect(self._delete)
        hint = QLabel(tr("Aucune zone : image entière. Double-clic sur un nom pour le changer ; clic sur un côté "
                         "d'un polygone pour ajouter un sommet. Éviter la date incrustée dans l'image."), wordWrap=True)
        self.every = QComboBox()
        self.every.setToolTip(tr("Fréquence des voies créées. Le mouvement est mesuré entre deux images comparées : "
                                 "un intervalle plus long rend les mouvements lents plus visibles."))
        self.width_box = QComboBox()
        for w in (160, 320, 640, 0):
            self.width_box.addItem(f"{w} px" if w else tr("Originale"), w)
        self.width_box.setCurrentIndex(max(0, self.width_box.findData(st.get("width", 320))))
        self.width_box.setToolTip(tr("Image réduite à cette largeur : plus rapide et moins sensible au bruit ; "
                                     "plus grande pour un petit animal."))
        self.thr = QDoubleSpinBox(minimum=1, maximum=200, decimals=1, value=float(st.get("threshold", 10)),
                                  suffix=tr(" niveaux de gris"))
        self.thr.setToolTip(tr("Un pixel bouge si son niveau de gris (0 à 255) change de plus que ce seuil entre "
                               "deux images comparées."))
        self.comp = QCheckBox(tr("Compenser les changements d'éclairage"), checked=bool(st.get("compensate", True)))
        self.comp.setToolTip(tr("Retire la variation de luminosité commune à toute l'image."))
        self.period = QComboBox()
        self.period.addItem(tr("Toute la vidéo"), "all")
        self.period.addItem(tr("Fenêtre affichée"), "view")
        self.group = QLineEdit()

        # --- preview
        self.plot = pg.PlotWidget()
        self.plot.setLabel("left", tr("pixels en mouvement (%)"))
        self.plot.setLabel("bottom", "s")
        self.plot.setMouseEnabled(y=False)
        self.plot.addLegend(offset=(5, 5))
        self.line = pg.InfiniteLine(0, movable=True, pen=pg.mkPen(ink("#c0caf5"), width=2))
        self.line.sigPositionChanged.connect(self._show_frame)
        self.prev_len = QSpinBox(minimum=5, maximum=600, value=int(st.get("preview_s", 60)), suffix=" s")
        self.b_prev = QPushButton(tr("Calculer l'aperçu"), autoDefault=False)
        self.b_prev.clicked.connect(self.preview)
        self.prev_txt = QLabel()

        form = QFormLayout()
        form.addRow(tr("Caméra"), self.camera)
        form.addRow(tr("Zones"), row)
        form.addRow(self.zones)
        form.addRow(self.b_del)
        form.addRow(hint)
        form.addRow(tr("Images comparées"), self.every)
        form.addRow(tr("Largeur d'analyse"), self.width_box)
        form.addRow(tr("Seuil"), self.thr)
        form.addRow(self.comp)
        form.addRow(tr("Période"), self.period)
        form.addRow(tr("Nom du groupe"), self.group)
        form.addRow(QLabel(tr("Synchroniser la vidéo avant : les voies créées ne suivront pas un recalage ultérieur "
                              "de la caméra."), wordWrap=True))
        top = QHBoxLayout()
        top.addWidget(self.glw, 3)
        top.addLayout(form, 2)
        bar = QHBoxLayout()
        bar.addWidget(QLabel(tr("Aperçu")))
        bar.addWidget(self.prev_len)
        bar.addWidget(self.b_prev)
        bar.addWidget(self.prev_txt, 1)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.b_run = bb.addButton(tr("Créer les voies"), QDialogButtonBox.AcceptRole)
        bb.accepted.connect(self.run)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(top, 3)
        lay.addLayout(bar)
        lay.addWidget(self.plot, 1)
        lay.addWidget(bb)

        self._redo = QTimer(self, interval=150, singleShot=True)
        self._redo.timeout.connect(self._update_preview)
        self.thr.valueChanged.connect(lambda _v: self._redo.start())
        self.comp.toggled.connect(lambda _v: self._redo.start())
        self.every.currentIndexChanged.connect(lambda _i: self._clear_preview())
        self.width_box.currentIndexChanged.connect(lambda _i: self._clear_preview())
        i = self.camera.findText(st.get("camera", ""))
        if i > 0:
            self.camera.setCurrentIndex(i)
        self.camera.currentIndexChanged.connect(self._load_camera)
        self._load_camera()

    # ------------------------------------------------------------------ camera and zones
    @property
    def cam(self):
        return self.rec.videos[self.camera.currentIndex()]

    def _load_camera(self, *_):
        self._keep()
        while self.rois:
            self._remove(0)
        cam = self._cam = self.cam
        self._clear_preview()
        self.info = video_info(cam)
        self.b_run.setEnabled(self.info is not None)
        self.b_prev.setEnabled(self.info is not None)
        self.group.setText(free_group_name(f"Video {cam.name}", [g.name for g in self.rec.groups]))
        self.every.blockSignals(True)
        self.every.clear()
        if self.info is None:
            self.every.blockSignals(False)
            self.img.clear()
            self.prev_txt.setText(tr("Aucun fichier vidéo lisible pour cette caméra."))
            return
        fps = self.info["fps"]
        ks = [k for k in EVERY if k == 1 or fps / k >= 0.5]
        for k in ks:
            txt = tr("1 image sur {0}").format(k) if k > 1 else tr("toutes les images")
            self.every.addItem(f"{fps / k:.4g} Hz ({txt})", k)
        want = self.state.get("params", {}).get("rate", 10.0)
        self.every.setCurrentIndex(int(np.argmin([abs(np.log(fps / k / want)) for k in ks])))
        self.every.blockSignals(False)
        self.size_xy = (UNIT, UNIT * self.info["height"] / self.info["width"])
        self.prev_t0, im = self._first_image()
        if im is not None:
            self._set_image(im)
        self.vb.setRange(xRange=(0, self.size_xy[0]), yRange=(0, self.size_xy[1]), padding=0.02)
        for z in self.state.get("zones", {}).get(cam.name, []):
            self.add_zone(z["kind"], z)

    def _first_image(self):
        """(t, image) at the start of the displayed window, or at the first image of the camera."""
        for t0 in (self.app.view[0], None):
            try:
                for t, im in video_frames(self.cam, t0, width=640, on_error=lambda *_a: None):
                    if t0 is None or t < self.app.view[1]:
                        return t, im
                    break
            except Exception:                     # noqa: BLE001 — no image: empty view
                pass
        return self.app.view[0], None

    def _set_image(self, im):
        self.img.setImage(im, levels=(0, 255))
        self.img.setRect(0, 0, *self.size_xy)

    def add_zone(self, kind, saved=None):
        W, H = self.size_xy
        if saved:
            xy = [(x * W, y * H) for x, y in saved["xy"]]
            angle, name = saved.get("angle", 0.0), saved["name"]
        else:
            n = len(self.rois)
            x, y = W * (0.3 + 0.04 * (n % 6)), H * (0.3 + 0.04 * (n % 6))
            xy = [(x, y), (0.3 * W, 0.3 * H)]
            if kind == "polygon":
                xy = [(x, y), (x + 0.3 * W, y), (x + 0.3 * W, y + 0.3 * H), (x, y + 0.3 * H)]
            angle, k = 0.0, 1
            taken = {z.name for z in self.zone_list()}
            while f"Zone {k}" in taken:
                k += 1
            name = f"Zone {k}"
        if kind == "polygon":
            roi = pg.PolyLineROI(xy, closed=True)
        else:
            roi = (pg.RectROI if kind == "rect" else pg.EllipseROI)(xy[0], xy[1], angle=angle)
        label = pg.TextItem(name, anchor=(0, 1))
        self.vb.addItem(roi)
        self.vb.addItem(label)
        item = QListWidgetItem(name)
        item.setFlags(item.flags() | Qt.ItemIsEditable)
        self.rois.append((kind, roi, label, item))
        roi.sigRegionChanged.connect(self._moved)
        self.zones.addItem(item)
        self.zones.setCurrentItem(item)
        self._recolor()
        self._moved()

    def _recolor(self):
        cur = self.zones.currentRow()
        self.zones.blockSignals(True)
        for i, (_k, roi, label, item) in enumerate(self.rois):
            c = COLORS[i % len(COLORS)]
            roi.setPen(pg.mkPen(c, width=4 if i == cur else 2))
            label.setColor(c)
            item.setForeground(pg.mkColor(ink(c)))
        self.zones.blockSignals(False)

    def _renamed(self, item):
        for _k, _roi, label, it in self.rois:
            if it is item:
                label.setText(item.text())
        self._redo.start()

    def _moved(self, *_):
        for (_k, _roi, label, _it), z in zip(self.rois, self.zone_list()):
            p = np.array(z.points) * self.size_xy
            label.setPos(p[:, 0].min(), p[:, 1].min())
        self._redo.start()

    def _delete(self):
        if self.zones.currentRow() >= 0:
            self._remove(self.zones.currentRow())
            self._recolor()
            self._redo.start()

    def _remove(self, i):
        _k, roi, label, _item = self.rois.pop(i)
        self.vb.removeItem(roi)
        self.vb.removeItem(label)
        self.zones.takeItem(i)

    def zone_list(self) -> list:
        """Zones as polygons, in fractions of the image."""
        out = []
        for kind, roi, _label, item in self.rois:
            if kind == "polygon":
                pts = [p for _n, p in roi.getLocalHandlePositions()]
            else:
                w, h = roi.size()
                if kind == "rect":
                    pts = [QPointF(0, 0), QPointF(w, 0), QPointF(w, h), QPointF(0, h)]
                else:
                    a = np.linspace(0, 2 * np.pi, 64, endpoint=False)
                    pts = [QPointF(w / 2 * (1 + np.cos(x)), h / 2 * (1 + np.sin(x))) for x in a]
            pts = [roi.mapToParent(QPointF(p)) for p in pts]
            out.append(M.Zone(item.text().strip(), [(p.x() / self.size_xy[0], p.y() / self.size_xy[1]) for p in pts]))
        return out

    def _keep(self):
        """Zones and settings -> recording_state (kept with the display)."""
        if self._cam is None or self.info is None:
            return
        W, H = self.size_xy
        saved = []
        for (kind, roi, _l, item), z in zip(self.rois, self.zone_list()):
            d = {"kind": kind, "name": item.text().strip()}
            if kind == "polygon":
                d["xy"] = [list(p) for p in z.points]
            else:
                d["xy"] = [[roi.pos().x() / W, roi.pos().y() / H], [roi.size().x() / W, roi.size().y() / H]]
                d["angle"] = float(roi.angle())
            saved.append(d)
        self.state.setdefault("zones", {})[self._cam.name] = saved
        self.state["params"] = {"camera": self._cam.name, "rate": self.info["fps"] / self.every.currentData(),
                                "width": self.width_box.currentData(), "threshold": self.thr.value(),
                                "compensate": self.comp.isChecked(), "preview_s": self.prev_len.value()}

    def params(self) -> M.MotionParams:
        return M.MotionParams(self.zone_list(), self.every.currentData(), self.thr.value(),
                              self.width_box.currentData(), self.comp.isChecked())

    # ------------------------------------------------------------------ preview
    def _clear_preview(self):
        if self.task is not None:
            self.task.stop = True
        self.frames = None
        self.over.clear()
        self.plot.clear()
        self.prev_txt.setText("")

    def preview(self):
        """Reads the images of the excerpt (thread); the measure is then redone at once when a zone
        or the threshold changes."""
        self._clear_preview()
        cam, p, t0, t1 = self.cam, self.params(), self.prev_t0, self.prev_t0 + self.prev_len.value()

        def read(task):
            ts, ims = [], []
            for t, im in video_frames(cam, t0, t1, p.every, p.width or None, on_error=lambda *_a: None):
                if task.stop:
                    return None
                if ims and im.shape != ims[0].shape:
                    break
                ts.append(t)
                ims.append(im)
            return np.array(ts), ims

        def done(res, err):
            self.b_prev.setEnabled(self.info is not None)
            if self.task is not task:
                return
            self.task = None
            if task.stop:
                return
            if err is not None or res is None or len(res[0]) < 2:
                self.prev_txt.setText(str(err) if err is not None else tr("Aucune image dans cette période."))
                return
            self.frames = res
            self.line.setValue(0)
            self._update_preview()
            self.plot.setXRange(0, res[0][-1] - t0)
        self.b_prev.setEnabled(False)
        self.prev_txt.setText(tr("Lecture des images…"))
        task = self.task = _Task(self, read, done)

    def _update_preview(self):
        if self.frames is None:
            return
        ts, ims = self.frames
        p = self.params()
        self.plot.clear()
        try:
            idx = M.zone_indices(p.zones, *ims[0].shape)
        except ValueError as e:
            self.prev_txt.setText(str(e))
            return
        v = np.stack([M.movement(a, b, idx, p.threshold, p.compensate) for a, b in zip(ims[:-1], ims[1:])])
        for i in range(v.shape[1]):
            self.plot.plot(ts[1:] - self.prev_t0, v[:, i], name=p.zones[i].name if p.zones else M.WHOLE,
                           pen=pg.mkPen(ink(COLORS[i % len(COLORS)]), width=1.5))
        self.plot.addItem(self.line)
        self.prev_txt.setText(tr("Déplacer le trait : image à cet instant, pixels en mouvement en rouge."))
        self._show_frame()

    def _show_frame(self, *_):
        if self.frames is None:
            return
        ts, ims = self.frames
        i = int(np.clip(np.searchsorted(ts, self.prev_t0 + self.line.value()), 1, len(ts) - 1))
        m = M.moving(ims[i - 1], ims[i], self.thr.value(), self.comp.isChecked())
        rgba = np.zeros(m.shape + (4,), np.uint8)
        rgba[m] = (255, 40, 40, 170)
        self._set_image(ims[i])
        self.over.setImage(rgba, levels=(0, 255))
        self.over.setRect(0, 0, *self.size_xy)

    # ------------------------------------------------------------------ computation
    def run(self):
        cam, p, name = self.cam, self.params(), self.group.text().strip()

        def warn(txt):
            QMessageBox.warning(self, self.windowTitle(), txt)
        names = [z.name.lower() for z in p.zones]
        if not name or name.lower() in {g.name.lower() for g in self.rec.groups}:
            return warn(tr("Nom de groupe vide ou déjà pris."))
        if len(set(names)) < len(names):
            return warn(tr("Deux zones portent le même nom."))
        try:
            w = min(p.width or self.info["width"], self.info["width"])
            M.zone_indices(p.zones, max(1, round(w * self.info["height"] / self.info["width"])), w)
        except ValueError as e:
            return warn(str(e))
        problems = exp_problems(self.rec.path)
        if problems:
            return warn("\n".join(problems))
        self._clear_preview()
        self._keep()
        if not self.app.save_current():
            return
        t0, t1 = self.app.view if self.period.currentData() == "view" else (None, None)
        a = max(t0 if t0 is not None else -np.inf, min(f.start for f in cam.files))
        b = min(t1 if t1 is not None else np.inf, max(f.start + span(f) for f in cam.files))
        out_dir = os.path.join(os.path.dirname(self.rec.path), "Bin")
        start = self.rec.start

        def work(task):
            res = M.compute(cam, p, t0, t1, cancel=lambda: task.stop,
                            progress=lambda t: setattr(task, "frac", (t - a) / max(b - a, 1e-3)))
            return res, M.write(res, start, out_dir, name)

        dlg = QProgressDialog(tr("Mesure du mouvement…"), tr("Annuler"), 0, 1000, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoReset(False)
        dlg.setAutoClose(False)
        began = time.monotonic()

        def tick(task):
            f = min(max(task.frac, 0.0), 1.0)
            el = time.monotonic() - began
            if f > 0 and el > 3:
                left = tr("reste environ {0}").format(fmt_duration(el * (1 - f) / f))
                dlg.setLabelText(f"{tr('Mesure du mouvement…')} {left}")
            dlg.setValue(int(1000 * f))

        def done(res, err):
            self.task = None
            dlg.canceled.disconnect()
            dlg.close()
            self._finish(res, err, name, p)
        task = self.task = _Task(self, work, done, tick)
        dlg.canceled.connect(lambda: setattr(task, "stop", True))

    def _finish(self, res, err, name, p):
        if isinstance(err, InterruptedError):
            return
        if err is not None:
            QMessageBox.critical(self, self.windowTitle(), f"{tr('Échec du calcul')} :\n{err}")
            return
        res, files = res
        bad = ""
        if res["errors"]:
            bad = f"{tr('Fichiers vidéo ignorés ou lus en partie')} :\n" + "\n".join(res["errors"])
        if not files:
            QMessageBox.warning(self, self.windowTitle(), f"{tr('Aucune image dans cette période.')}\n{bad}".strip())
            return
        chans = [(c, "%") for c in M.channel_names(p.zones)]
        exp = self.rec.path
        try:
            add_signal_group(exp, name, res["fs"], files, chans, "float32")
        except Exception as e:                    # noqa: BLE001
            M.remove(files)
            QMessageBox.critical(self, self.windowTitle(), str(e))
            return
        if bad:
            QMessageBox.warning(self, self.windowTitle(), bad)
        self.accept()
        self.app.open_recording(exp, ask_save=False)
        self.app.message(f"{name} : {len(chans)} {tr('voie(s)')}, {res['fs']:.4g} Hz", 12000)

    def done(self, code):
        if self.task is not None:
            self.task.stop = True
        if code == QDialog.Rejected:
            self._keep()
        super().done(code)
