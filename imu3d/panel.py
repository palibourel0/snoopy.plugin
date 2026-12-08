"""Panneau « Orientation 3D » : le logger à l'instant du curseur (ligne pointillée bleue), dans un
repère Est / Nord / Haut ; suit le curseur et la lecture vidéo. Clic droit : référence, réglages."""
from __future__ import annotations

import json
import os

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QColorDialog, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QLabel, QMenu, QMessageBox, QVBoxLayout)

from snoopy.plugin import Panel, css, tr

from . import model as MD
from . import orientation as O
from . import state as S

APP = None                    # PluginAPI, donné par le plugin à l'activation
BOX = (1.6, 1.0, 0.35)        # boîtier par défaut : longueur (X), largeur (Y), épaisseur (Z)
MODEL_COLOR = "#e6e1d6"      # modèle importé : clair (os, ivoire), visible sur le fond sombre


def _box_mesh(lx, ly, lz):
    x, y, z = lx / 2, ly / 2, lz / 2
    v = np.array([[-x, -y, -z], [x, -y, -z], [x, y, -z], [-x, y, -z],
                  [-x, -y, z], [x, -y, z], [x, y, z], [-x, y, z]], np.float32)
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [2, 3, 7], [2, 7, 6], [1, 2, 6], [1, 6, 5], [0, 4, 7], [0, 7, 3]])
    col = np.array([[.25, .27, .33, 1]] * 4 + [[.42, .45, .55, 1]] * 4 + [[.3, .32, .4, 1]] * 4, np.float32)
    col[8:10] = (.75, .45, .3, 1)                 # face avant (+X) colorée : on voit où regarde le logger
    return v, f, col


class OrientationPanel(Panel):
    title = "Orientation 3D"
    area = "right"
    visible_by_default = False

    def __init__(self, ctx, parent=None):
        super().__init__(ctx, parent)
        self._t = None
        self.gl = self._body = None
        self._model_key = None                 # modèle affiché (chemin, rotation)
        self._mesh = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        try:
            import pyqtgraph.opengl as gl
            self._gl = gl
            self.gl = gl.GLViewWidget()
            self.gl.setBackgroundColor((22, 22, 30))
            self.gl.setCameraPosition(distance=6, elevation=22, azimuth=-60)
            self._build_scene()
            lay.addWidget(self.gl, 1)
        except Exception as e:      # noqa: BLE001
            lay.addWidget(QLabel(f"{tr('Vue 3D indisponible (OpenGL)')} : {e}"), 1)
        self.info = QLabel()
        self.info.setStyleSheet(css("color:#a9b1d6;"))
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        if self.gl is not None:
            self.gl.setContextMenuPolicy(Qt.CustomContextMenu)
            self.gl.customContextMenuRequested.connect(self._menu)
        self._timer = QTimer(self, singleShot=True, interval=40)      # au plus ~25 images/s
        self._timer.timeout.connect(self.refresh)
        self._poll = QTimer(self, interval=400)                       # fusion en cours : avancement
        self._poll.timeout.connect(self._poll_fusion)
        ctx.recordingClosed.connect(S.cancel_all)
        ctx.cursorMoved.connect(lambda _t: self._timer.start())
        ctx.recordingOpened.connect(lambda *_: self.refresh())
        ctx.channelsChanged.connect(lambda: self._timer.start())

    # ------------------------------------------------------------------ scène
    def _build_scene(self):
        gl = self._gl
        grid = gl.GLGridItem()
        grid.setSize(6, 6)
        grid.setSpacing(0.5, 0.5)
        grid.translate(0, 0, -1.2)
        self.gl.addItem(grid)
        for txt, pos in (("N", (0, 2.9, -1.2)), ("E", (2.9, 0, -1.2))):         # repère du monde
            try:
                self.gl.addItem(gl.GLTextItem(pos=pos, text=txt, color=(200, 200, 210, 255)))
            except Exception:       # noqa: BLE001
                pass
        self._north = gl.GLLinePlotItem(pos=np.array([[0, 0, -1.2], [0, 2.6, -1.2]], np.float32),
                                        color=(.9, .9, .95, .8), width=2, antialias=True)
        self.gl.addItem(self._north)
        v, f, col = _box_mesh(*BOX)
        self._mesh = gl.GLMeshItem(vertexes=v, faces=f, faceColors=col, smooth=False, drawEdges=True,
                                   edgeColor=(.8, .8, .9, .6))
        self._body = [self._mesh]
        for i, c in enumerate(((1, .35, .35, 1), (.4, .9, .4, 1), (.45, .6, 1, 1))):   # axes X, Y, Z du logger
            e = np.zeros((2, 3), np.float32)
            e[1, i] = (1.4, 1.0, 0.9)[i]
            self._body.append(gl.GLLinePlotItem(pos=e, color=c, width=3, antialias=True,
                                                glOptions="additive"))    # visibles à travers le modèle
        for it in self._body:
            self.gl.addItem(it)

    def _set_model(self, st):
        """Modèle importé (ou boîtier par défaut) ; refait seulement s'il a changé."""
        if self.gl is None:
            return
        md = model_of(st)
        key = None if md is None else (md["path"], repr(md["rot"]), md.get("color", MODEL_COLOR))
        if key == self._model_key:
            return
        gl = self._gl
        try:
            if md is None:
                v, f, col = _box_mesh(*BOX)
                item = gl.GLMeshItem(vertexes=v, faces=f, faceColors=col, smooth=False, drawEdges=True,
                                     edgeColor=(.8, .8, .9, .6))
            else:
                v, f = MD.read(md["path"])
                c = QColor(md.get("color", MODEL_COLOR))
                item = gl.GLMeshItem(meshdata=gl.MeshData(vertexes=MD.prepare(v, md["rot"]), faces=f),
                                     shader="shaded", color=(c.redF(), c.greenF(), c.blueF(), 1), smooth=False)
        except (OSError, ValueError) as e:
            self.info.setText(f"{tr('Modèle 3D illisible')} : {e}")
            st["model"] = None                      # boîtier par défaut
            return self._set_model(st)
        tr_ = self._mesh.transform() if self._mesh is not None else None
        if self._mesh is not None:
            self.gl.removeItem(self._mesh)
            self._body.remove(self._mesh)
        self._mesh = item
        if tr_ is not None:
            item.setTransform(tr_)
        self.gl.addItem(item)
        self._body.insert(0, item)
        self._model_key = key

    def _place(self, R):
        from PySide6.QtGui import QMatrix4x4
        m = QMatrix4x4(*[float(x) for x in np.r_[np.c_[R, np.zeros(3)], [[0, 0, 0, 1]]].ravel()])
        for it in self._body:
            it.setTransform(m)
            it.setVisible(True)

    # ------------------------------------------------------------------ mise à jour
    def refresh(self):
        app = APP
        if app is None or app.rec is None:
            self.info.setText(tr("Aucun enregistrement."))
            return
        st = S.ensure_defaults(app)
        self._set_model(st)
        if not S.configured(st):
            self.info.setText(tr("Accéléromètre introuvable : clic droit ▸ Réglages…"))
            return
        t = app.ctx.cursor
        if S.uses_gyro(st) and not S.fused_ready(app, st):
            if S.start_fusion(app, st) is not None and not self._poll.isActive():
                self._poll.start()
        R = S.matrix_at(app, st, t)
        if R is None:
            self.info.setText(tr("Pas de données à cet instant."))
            if self._body:
                for it in self._body:
                    it.setVisible(False)
            return
        if self._body:
            self._place(R)
            self._north.setVisible(bool(st.get("mag")))
        ang = O.angles(R[None], rel_heading=bool(st.get("ref") and st["ref"]["mode"] == "full"))
        parts = [f"Roll {ang['roll'][0]:+.0f}°", f"Pitch {ang['pitch'][0]:+.0f}°"]
        if st.get("mag"):
            parts.append(f"Heading {ang['heading'][0]:.0f}°")
        parts.append(f"Tilt {ang['tilt'][0]:.0f}°")
        j = S.job(app, st)
        if S.fused_ready(app, st):
            src = tr("fusion avec le gyroscope")
        elif j is not None and not j.error:
            src = f"{tr('fusion en cours')} : {100 * j.progress:.0f} %"
        else:
            src = tr("accéléromètre") + (" + " + tr("magnétomètre") if st.get("mag") else "")
        self.info.setText("   ".join(parts) + f"\n{tr('Référence')} : {S.ref_text(app, st)}   ·   {src}")

    def _poll_fusion(self):
        app = APP
        if app is None or app.rec is None:
            self._poll.stop()
            return
        st = S.ensure_defaults(app)
        j = S.job(app, st)
        if j is None or j.done or j.error:
            self._poll.stop()
            if j is not None and j.error and j.error != "cancelled":
                app.message(f"{tr('Fusion impossible')} : {j.error}", 10000)
            elif S.fused_ready(app, st):
                if st.get("ref"):                      # cap fusionné de la référence (mode « tout à zéro »)
                    S.set_reference(app, st, st["ref"]["t"], st["ref"]["mode"])
                S.update_angle_lanes(app, st)
                app.save_view()
                app.message(tr("Orientation calculée avec le gyroscope : voies d'angles mises à jour"), 8000)
        self.refresh()

    # ------------------------------------------------------------------ menu
    def _menu(self, pos):
        app = APP
        if app is None or app.rec is None:
            return
        st = S.ensure_defaults(app)
        m = QMenu(self)
        m.addAction(tr("Définir la position au curseur comme référence"), lambda: self.set_reference())
        a = m.addAction(tr("Retirer la référence"), self.clear_reference)
        a.setEnabled(bool(st.get("ref")))
        m.addSeparator()
        m.addAction(tr("Réglages…"), lambda: settings(app))
        sm = m.addMenu(tr("Modèle 3D"))
        sm.addAction(tr("Importer un modèle (STL, OBJ)…"), self.import_model)
        md = model_of(st)
        acts = [sm.addAction(tr("Orienter…"), self.orient_dialog),
                sm.addAction(tr("Aligner sur ses axes (le plus long vers l'avant, le plus court vers le haut)"),
                             self.align_model)]
        for ax in "xyz":
            acts.append(sm.addAction(f"{tr('Tourner autour de')} {ax.upper()} +90°", lambda ax=ax: self.rotate_model(ax)))
        acts += [sm.addAction(tr("Orientation du fichier"), self.reset_rotation),
                 sm.addAction(tr("Couleur…"), self.color_model)]
        for a in acts:
            a.setEnabled(md is not None)
        a = sm.addAction(tr("Boîtier par défaut"), self.default_model)
        a.setEnabled(md is not None)
        if self.gl is not None:
            m.addAction(tr("Vue initiale"), lambda: self.gl.setCameraPosition(distance=6, elevation=22, azimuth=-60))
        m.exec(self.mapToGlobal(pos) if self.sender() is self else self.gl.mapToGlobal(pos))

    # ------------------------------------------------------------------ modèle
    def import_model(self):
        app = APP
        st = S.ensure_defaults(app)
        md = model_of(st)
        start = md["path"] if md else (app.settings.value("model_dir", "") or "")
        p, _ = QFileDialog.getOpenFileName(self, tr("Importer un modèle 3D"), start,
                                           tr("Modèles 3D") + " (*.stl *.obj)")
        if not p:
            return
        try:
            v, f = MD.read(p)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, tr("Modèle 3D"), f"{p}\n\n{e}")
            return
        old = model_of(st)
        color = old.get("color", MODEL_COLOR) if old else MODEL_COLOR
        self._store_model(app, st, {"path": p, "rot": MD.principal_axes(v, f).tolist(), "color": color})
        app.settings.setValue("model_dir", os.path.dirname(p))
        app.message(f"{tr('Modèle 3D')} : {os.path.basename(p)} ({len(f)} {tr('faces')}) — "
                    + tr("aligné sur ses axes ; ajustez-le (clic droit ▸ Modèle 3D ▸ Orienter…)"), 10000)

    def rotate_model(self, axis):
        app = APP
        st = S.ensure_defaults(app)
        md = model_of(st)
        if md is None:
            return
        self._store_model(app, st, dict(md, rot=(MD.rot90(axis) @ np.asarray(md["rot"])).tolist()))

    def align_model(self):
        app = APP
        st = S.ensure_defaults(app)
        md = model_of(st)
        if md is None:
            return
        try:
            v, f = MD.read(md["path"])
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, tr("Modèle 3D"), f"{md['path']}\n\n{e}")
            return
        self._store_model(app, st, dict(md, rot=MD.principal_axes(v, f).tolist()))

    def reset_rotation(self):
        app = APP
        st = S.ensure_defaults(app)
        md = model_of(st)
        if md is not None:
            self._store_model(app, st, dict(md, rot=np.eye(3).tolist()))

    def color_model(self):
        app = APP
        st = S.ensure_defaults(app)
        md = model_of(st)
        if md is None:
            return
        c = QColorDialog.getColor(QColor(md.get("color", MODEL_COLOR)), self, tr("Couleur du modèle 3D"))
        if c.isValid():
            self._store_model(app, st, dict(md, color=c.name()))

    def orient_dialog(self):
        """Rotations libres (degrés) autour des axes X, Y, Z du logger, appliquées dans cet ordre à
        l'orientation actuelle ; aperçu immédiat, Annuler revient à l'orientation de départ."""
        app = APP
        st = S.ensure_defaults(app)
        md = model_of(st)
        if md is None:
            return
        base = np.asarray(md["rot"], np.float64)
        d = QDialog(self)
        d.setWindowTitle(tr("Orienter le modèle 3D"))
        lay = QFormLayout(d)
        lay.addRow(QLabel(tr("Axes du logger : X rouge (avant), Y vert, Z bleu (haut). "
                             "Rotations ajoutées à l'orientation actuelle.")))
        boxes = {}
        for ax in "xyz":
            b = QDoubleSpinBox(d)
            b.setRange(-180, 180)
            b.setDecimals(0)
            b.setSingleStep(5)
            b.setSuffix(" °")
            b.setWrapping(True)
            boxes[ax] = b
            lay.addRow(f"{tr('Autour de')} {ax.upper()}", b)

        def rot():
            R = base
            for ax in "xyz":
                R = MD.rot_deg(ax, boxes[ax].value()) @ R
            return R

        def preview():
            st["model"] = dict(md, rot=rot().tolist())
            self.refresh()
        for b in boxes.values():
            b.valueChanged.connect(preview)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, parent=d)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        lay.addRow(bb)
        if d.exec():
            self._store_model(app, st, dict(md, rot=rot().tolist()))
        else:
            st["model"] = md
            self.refresh()

    def default_model(self):
        app = APP
        st = S.ensure_defaults(app)
        self._store_model(app, st, None)

    def _store_model(self, app, st, md):
        if md is None:
            st["model"] = None
        else:
            st["model"] = md
        app.settings.setValue("model", json.dumps(md) if md else "")      # proposé aux autres enregistrements
        app.save_view()
        self.refresh()

    def set_reference(self, mode=None):
        app = APP
        st = S.ensure_defaults(app)
        mode = mode or (st["ref"]["mode"] if st.get("ref") else "level")
        if not S.set_reference(app, st, app.ctx.cursor, mode):
            app.message(tr("Pas de données de l'accéléromètre à cet instant."))
            return
        S.update_angle_lanes(app, st)
        app.save_view()
        self.refresh()
        app.message(f"{tr('Référence')} : {S.ref_text(app, st)}")

    def clear_reference(self):
        app = APP
        st = S.ensure_defaults(app)
        st["ref"] = None
        S.update_angle_lanes(app, st)
        app.save_view()
        self.refresh()


def model_of(st):
    """Modèle de l'enregistrement : le sien, sinon le dernier importé (autres enregistrements) ;
    None = boîtier par défaut."""
    md = st.get("model", "unset")
    if md == "unset":
        try:
            md = json.loads(APP.settings.value("model", "") or "null") if APP is not None else None
        except ValueError:
            md = None
    if md and not os.path.isfile(md.get("path", "")):
        return None
    return md or None


def settings(app):
    from .dialog import OrientationDialog
    if app.rec is None:
        return
    d = OrientationDialog(app, app.window)
    if d.exec():
        app.save_view()
        p = app.panel("OrientationPanel", show=True)
        if p is not None:
            p.refresh()
