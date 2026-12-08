"""Panneau « Orientation 3D » : le logger à l'instant du curseur (ligne pointillée bleue), dans un
repère Est / Nord / Haut ; suit le curseur et la lecture vidéo. Clic droit : référence, réglages."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QLabel, QMenu, QVBoxLayout

from snoopy.plugin import Panel, css, tr

from . import orientation as O
from . import state as S

APP = None                    # PluginAPI, donné par le plugin à l'activation
BOX = (1.6, 1.0, 0.35)        # boîtier par défaut : longueur (X), largeur (Y), épaisseur (Z)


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
        self._body = [gl.GLMeshItem(vertexes=v, faces=f, faceColors=col, smooth=False, drawEdges=True,
                                    edgeColor=(.8, .8, .9, .6))]
        for i, c in enumerate(((1, .35, .35, 1), (.4, .9, .4, 1), (.45, .6, 1, 1))):   # axes X, Y, Z du logger
            e = np.zeros((2, 3), np.float32)
            e[1, i] = (1.4, 1.0, 0.9)[i]
            self._body.append(gl.GLLinePlotItem(pos=e, color=c, width=3, antialias=True))
        for it in self._body:
            self.gl.addItem(it)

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
        if not S.configured(st):
            self.info.setText(tr("Accéléromètre introuvable : clic droit ▸ Réglages…"))
            return
        t = app.ctx.cursor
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
        self.info.setText("   ".join(parts) + f"\n{tr('Référence')} : {S.ref_text(app, st)}")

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
        if self.gl is not None:
            m.addAction(tr("Vue initiale"), lambda: self.gl.setCameraPosition(distance=6, elevation=22, azimuth=-60))
        m.exec(self.mapToGlobal(pos) if self.sender() is self else self.gl.mapToGlobal(pos))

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
