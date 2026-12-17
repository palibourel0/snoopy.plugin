"""Window: zones drawn on the image of a camera, time bar where the video is cut into segments (zones
moved from one segment to the next), settings, preview on an excerpt, then computation in a background
thread and addition of the channels as a new acquisition group, or to the group of a previous
computation. Segments, zones and settings are kept per recording (app.recording_state())."""
from __future__ import annotations

import inspect
import os
import threading
import time

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QProgressDialog, QPushButton, QSpinBox, QVBoxLayout)

from snoopy.plugin import add_signal_group, exp_problems, fmt_clock, fmt_duration, free_group_name, ink, tr

from . import motion as M
from . import segments as G
from .frames import span, video_frames, video_info
from .timeline import TimeLine

try:                                              # SnooPy > 0.9.8: segments added to the same group
    from snoopy.plugin import extend_signal_group
except ImportError:
    extend_signal_group = None
try:
    from snoopy.plugin import signals_dir
except ImportError:                     # SnooPy <= 0.9.8
    def signals_dir(exp):
        return os.path.join(os.path.dirname(exp), "Bin")

COLORS = ["#7aa2f7", "#e0af68", "#9ece6a", "#bb9af7", "#f7768e", "#7dcfff"]
# channels linked to their camera: they follow its later resyncs (SnooPy > 0.9.8)
LINKED = "camera" in inspect.signature(add_signal_group).parameters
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
        self.segs, self.cur = [], 0               # segments of the camera (segments.py), displayed one
        self.runs = []                            # [(a, b, signature)] already in the group `run_group`
        self.run_group = ""
        self.cursor = self.t_img = 0.0            # cursor of the time bar; time of the image displayed
        self.seek, self._want = None, None        # image being read; next one wanted
        self._loading = False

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
        self.group = QLineEdit()
        self.group.textChanged.connect(lambda _t: self._refresh())
        self.group_txt = QLabel(wordWrap=True)

        # --- time bar
        self.bar = TimeLine(self.rec.start)
        self.bar.moved.connect(self.goto)
        self.bar.toggled.connect(self._toggle)
        self.bar.setToolTip(tr("Cliquer ou glisser : aller à cet instant ; molette : zoom ; double-clic sur un "
                               "morceau : l'analyser ou non"))
        self.clock = QLabel()
        steps = QHBoxLayout()
        steps.addWidget(self.clock)
        for d in (-60, -10, -1, 1, 10, 60):
            b = QPushButton(f"{d:+d} s".replace("-", "−"), autoDefault=False)
            b.setMaximumWidth(58)
            b.clicked.connect(lambda _c=False, d=d: self.goto(self.cursor + d))
            steps.addWidget(b)
        steps.addStretch()
        self.on = QCheckBox(tr("Analyser ce morceau"))
        self.on.clicked.connect(lambda _v: self._toggle(self.cur))
        self.b_cut = QPushButton("✂ " + tr("Couper ici"), autoDefault=False)
        self.b_cut.setToolTip(tr("Commence un nouveau morceau à cette image : déplacer ensuite les zones, "
                                 "les autres morceaux ne changent pas"))
        self.b_cut.clicked.connect(self.cut)
        self.b_merge = QPushButton(tr("Supprimer la coupure"), autoDefault=False)
        self.b_merge.setToolTip(tr("Réunit ce morceau avec le précédent, dont il prend les zones"))
        self.b_merge.clicked.connect(self.merge)
        for b in (self.on, self.b_cut, self.b_merge):
            steps.addWidget(b)
        self.seg_txt = QLabel()

        # --- preview
        self.plot = pg.PlotWidget()
        self.plot.setMinimumHeight(150)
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
        form.addRow(tr("Nom du groupe"), self.group)
        form.addRow(self.group_txt)
        form.addRow(QLabel(tr("Les voies créées sont liées à la caméra : elles suivront ses recalages.") if LINKED else
                           tr("Synchroniser la vidéo avant : les voies créées ne suivront pas un recalage ultérieur "
                              "de la caméra."), wordWrap=True))
        top = QHBoxLayout()
        left = QVBoxLayout()
        left.addWidget(self.glw, 1)
        left.addWidget(self.bar)
        left.addLayout(steps)
        left.addWidget(self.seg_txt)
        top.addLayout(left, 3)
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
        self._redo.timeout.connect(self._refresh)
        self.thr.valueChanged.connect(lambda _v: self._redo.start())
        self.comp.toggled.connect(lambda _v: self._redo.start())
        for box in (self.every, self.width_box):
            box.currentIndexChanged.connect(lambda _i: (self._clear_preview(), self._refresh()))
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
        self._drop_rois()
        cam = self._cam = self.cam
        self.segs, self.cur, self.runs, self.run_group = [], 0, [], ""
        self._clear_preview()
        self.info = video_info(cam)
        self.b_run.setEnabled(self.info is not None)
        self.b_prev.setEnabled(self.info is not None)
        run = self.state.get("runs", {}).get(cam.name)
        if run and extend_signal_group is not None and run["group"] in [g.name for g in self.rec.groups]:
            self.run_group, self.runs = run["group"], G.load_runs(cam, run["list"])
        self.group.setText(self.run_group or free_group_name(f"Video {cam.name}", [g.name for g in self.rec.groups]))
        self.every.blockSignals(True)
        self.every.clear()
        if self.info is None:
            self.every.blockSignals(False)
            self.img.clear()
            self.bar.set_camera(0, 1, [])
            self._refresh()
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
        a, b = G.bounds(cam)
        self.bar.set_camera(a, b, [(f.start, f.start + span(f)) for f in cam.files])
        t, im = self._first_image()
        if im is not None:
            self._set_image(im)
        self.cursor = self.t_img = min(max(t, a), b)
        self.vb.setRange(xRange=(0, self.size_xy[0]), yRange=(0, self.size_xy[1]), padding=0.02)
        kept = self.state.get("segments", {}).get(cam.name)
        self.segs = G.load(cam, kept) if kept else G.whole(cam, self.state.get("zones", {}).get(cam.name, []))
        self._show_segment(G.at(self.segs, self.cursor))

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

    # ------------------------------------------------------------------ time bar and segments
    def goto(self, t):
        """Cursor at time t: segment at that time, image read in a thread (only the last one wanted)."""
        if self.info is None:
            return
        a, b = G.bounds(self.cam)
        self.cursor = min(max(float(t), a), b - 0.5 / self.info["fps"])
        self._clear_preview()
        i = G.at(self.segs, self.cursor)
        if i != self.cur:
            self._show_segment(i)
        else:
            self._refresh()
        self._want = self.cursor
        if self.seek is None:
            self._read_image()

    def _read_image(self):
        t, cam = self._want, self.cam
        self._want = None
        # (overlapping files: the time wanted may be slightly before the first image)
        def read(_task):
            return next(iter(video_frames(cam, t - 0.5 / self.info["fps"], None, width=640,
                                          on_error=lambda *_a: None)), None)

        def done(res, _err):
            self.seek = None
            if res is not None and cam is self.cam and self.frames is None:
                self.t_img = res[0]
                self._set_image(res[1])
            if self._want is not None:
                self._read_image()
        self.seek = _Task(self, read, done)
        self.seek.timer.setInterval(15)

    def _drop_rois(self):
        while self.rois:
            self._remove(0)

    def _show_segment(self, i):
        """Zones of segment i on the image."""
        row = self.zones.currentRow()
        self.cur = i
        self._loading = True
        self._drop_rois()
        for z in self.segs[i]["zones"]:
            self.add_zone(z["kind"], z)
        self._loading = False
        self.zones.setCurrentRow(min(max(row, 0), len(self.rois) - 1))
        self._refresh()

    def cut(self):
        # the image displayed starts the new segment
        t = self.t_img if 0 <= self.t_img - self.cursor < 1.0 else self.cursor
        i = G.cut(self.cam, self.segs, t)
        if i is None:
            self.seg_txt.setText(tr("Trop près d'une coupure ou d'un bout de la vidéo."))
            return
        self.cursor = t
        self._show_segment(i)

    def merge(self):
        if self.cur > 0:
            G.merge(self.segs, self.cur)
            self._clear_preview()
            self._show_segment(self.cur - 1)

    def _toggle(self, i):
        if 0 <= i < len(self.segs):
            self.segs[i]["on"] = not self.segs[i]["on"]
            self._refresh()

    def _settings(self) -> dict:
        return {"every": self.every.currentData(), "threshold": self.thr.value(),
                "width": self.width_box.currentData(), "compensate": self.comp.isChecked()}

    def _target(self):
        """Group of the previous computation the segments can be added to, or None."""
        g = next((g for g in self.rec.groups if g.name == self.group.text().strip()), None)
        if g is None or g.name != self.run_group or self.info is None or extend_signal_group is None:
            return None
        names = M.channel_names([M.Zone(z["name"], []) for z in self.segs[0]["zones"]])
        fs = self.info["fps"] / self.every.currentData()
        return g if [c.name for c in g.channels] == names and abs(g.fs / fs - 1) < 1e-3 else None

    def _states(self) -> list:
        """[(start, end, to analyse, already computed with these zones and settings)]."""
        runs = self.runs if self._target() is not None else []
        return [(a, b, s["on"], G.covered(runs, a, b, G.signature(s["zones"], self._settings())))
                for (a, b), s in zip(G.ranges(self.cam, self.segs), self.segs)]

    def _refresh(self):
        """Time bar, texts and buttons."""
        ok = self.info is not None and bool(self.segs)
        for w in (self.on, self.b_cut, self.b_merge):
            w.setEnabled(ok)
        if not ok:
            self.bar.set_segments([])
            return
        states = self._states()
        self.bar.set_segments(states)
        self.bar.set_cursor(self.cursor)
        self.clock.setText(f"<b>{fmt_clock(self.rec.start, self.cursor)}</b>")
        self.on.setChecked(self.segs[self.cur]["on"])
        self.b_merge.setEnabled(self.cur > 0)
        todo = [(a, b) for a, b, on, done in states if on and not done]
        a, b, _on, done = states[self.cur]
        self.seg_txt.setText(f"{tr('Morceau')} {self.cur + 1} / {len(states)} ({fmt_duration(b - a)})"
                             + (f", {tr('déjà analysé')}" if done else "") + "   —   "
                             + f"{tr('à analyser')} : {len(todo)} ({fmt_duration(sum(b - a for a, b in todo))})")
        name = self.group.text().strip()
        self.group_txt.setText(
            tr("Les morceaux seront ajoutés à ce groupe.") if self._target() is not None else
            tr("Ce groupe existe déjà, avec d'autres zones ou une autre fréquence : choisir un autre nom.")
            if name.lower() in {g.name.lower() for g in self.rec.groups} else tr("Nouveau groupe."))

    # ------------------------------------------------------------------ zones
    def add_zone(self, kind, saved=None):
        """Zone on the image; a new one (saved=None) is added to every segment, at the same place."""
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
        if saved is None:
            z = self._geometry()[-1]
            for s in self.segs:
                s["zones"].append(dict(z))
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
                for s in self.segs:
                    s["zones"][self.zones.row(item)]["name"] = item.text().strip()
        self._redo.start()

    def _moved(self, *_):
        for (_k, _roi, label, _it), z in zip(self.rois, self.zone_list()):
            p = np.array(z.points) * self.size_xy
            label.setPos(p[:, 0].min(), p[:, 1].min())
        if not self._loading:
            self.segs[self.cur]["zones"] = self._geometry()           # this segment only
            self._redo.start()

    def _delete(self):
        i = self.zones.currentRow()
        if i >= 0:
            for s in self.segs:
                s["zones"].pop(i)
            self._remove(i)
            self._recolor()
            self._redo.start()

    def _remove(self, i):
        _k, roi, label, _item = self.rois.pop(i)
        self.vb.removeItem(roi)
        self.vb.removeItem(label)
        self.zones.takeItem(i)

    def _geometry(self) -> list:
        """Zones displayed, as kept (segments.py)."""
        (W, H), out = self.size_xy, []
        for kind, roi, _label, item in self.rois:
            z = {"kind": kind, "name": item.text().strip()}
            if kind == "polygon":
                pts = [roi.mapToParent(QPointF(q)) for _n, q in roi.getLocalHandlePositions()]
            else:
                pts = [roi.pos(), roi.size()]
                z["angle"] = round(float(roi.angle()), 4)
            z["xy"] = [[round(q.x() / W, 6), round(q.y() / H, 6)] for q in pts]
            out.append(z)
        return out

    def zone_list(self, zones=None) -> list:
        """Zones (default: those displayed) as polygons, in fractions of the image."""
        ratio = self.size_xy[1] / self.size_xy[0]
        return [M.Zone(z["name"], G.zone_points(z, ratio)) for z in (self._geometry() if zones is None else zones)]

    def _keep(self):
        """Segments and settings -> recording_state (kept with the display)."""
        if self._cam is None or self.info is None or not self.segs:
            return
        self.state.setdefault("segments", {})[self._cam.name] = G.save(self._cam, self.segs)
        self.state["params"] = {"camera": self._cam.name, "rate": self.info["fps"] / self.every.currentData(),
                                "width": self.width_box.currentData(), "threshold": self.thr.value(),
                                "compensate": self.comp.isChecked(), "preview_s": self.prev_len.value()}

    def params(self, zones=None) -> M.MotionParams:
        return M.MotionParams(self.zone_list(zones), self.every.currentData(), self.thr.value(),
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
        cam, p, t0 = self.cam, self.params(), self.cursor
        t1 = min(t0 + self.prev_len.value(), G.ranges(cam, self.segs)[self.cur][1])      # this segment only
        self.prev_t0 = t0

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
        """Computes the segments to analyse that are not done yet."""
        cam, name, target = self.cam, self.group.text().strip(), self._target()

        def warn(txt):
            QMessageBox.warning(self, self.windowTitle(), txt)
        names = [z["name"].lower() for z in self.segs[0]["zones"]]
        if not name or (target is None and name.lower() in {g.name.lower() for g in self.rec.groups}):
            return warn(tr("Nom de groupe vide ou déjà pris."))
        if len(set(names)) < len(names):
            return warn(tr("Deux zones portent le même nom."))
        parts, sigs = [], []
        for (a, b, on, done), s in zip(self._states(), self.segs):
            if on and not done:
                parts.append((a, b, self.params(s["zones"])))
                sigs.append((a, b, G.signature(s["zones"], self._settings())))
        if not parts:
            return warn(tr("Aucun morceau à analyser : tous sont décochés ou déjà analysés."))
        try:
            w = min(parts[0][2].width or self.info["width"], self.info["width"])
            for _a, _b, p in parts:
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
        out_dir = signals_dir(self.rec.path)
        start = self.rec.start

        def work(task):
            res = M.compute_parts(cam, parts, cancel=lambda: task.stop, progress=lambda f: setattr(task, "frac", f))
            drop = []
            if target is not None and res["pieces"]:          # same group: same clock, parts done again replaced
                drop, old = M.split_existing(target, start, [x[:2] for x in parts])
                res["pieces"] += old
                res["fs"] = target.fs_nominal
            return res, M.write(res, start, out_dir, name, target.scale if target is not None else 1.0), drop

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
            self._finish(res, err, name, target, sigs)
        task = self.task = _Task(self, work, done, tick)
        dlg.canceled.connect(lambda: setattr(task, "stop", True))

    def _finish(self, res, err, name, target, sigs):
        if isinstance(err, InterruptedError):
            return
        if err is not None:
            QMessageBox.critical(self, self.windowTitle(), f"{tr('Échec du calcul')} :\n{err}")
            return
        res, files, drop = res
        bad = ""
        if res["errors"]:
            bad = f"{tr('Fichiers vidéo ignorés ou lus en partie')} :\n" + "\n".join(res["errors"])
        if not files:
            QMessageBox.warning(self, self.windowTitle(), f"{tr('Aucune image dans cette période.')}\n{bad}".strip())
            return
        chans = [(c, "%") for c in M.channel_names([M.Zone(z["name"], []) for z in self.segs[0]["zones"]])]
        exp = self.rec.path
        link = {"camera": self.cam.name} if LINKED else {}
        try:
            if target is not None:
                extend_signal_group(exp, name, files, drop)
            else:
                add_signal_group(exp, name, res["fs"], files, chans, "float32", **link)
        except Exception as e:                    # noqa: BLE001
            M.remove(files)
            QMessageBox.critical(self, self.windowTitle(), str(e))
            return
        if bad:
            QMessageBox.warning(self, self.windowTitle(), bad)
        runs = self.runs if target is not None else []
        for a, b, sig in sigs:
            runs = G.add_run(runs, a, b, sig)
        self.state.setdefault("runs", {})[self.cam.name] = {"group": name, "list": G.save_runs(self.cam, runs)}
        self.app.save_view()                      # kept before the recording is opened again
        self.accept()
        self.app.open_recording(exp, ask_save=False)
        self.app.message(f"{name} : {len(chans)} {tr('voie(s)')}, {res['fs']:.4g} Hz", 12000)

    def done(self, code):
        if self.task is not None:
            self.task.stop = True
        if code == QDialog.Rejected:
            self._keep()
        super().done(code)
