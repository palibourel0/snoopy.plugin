"""Time bar of a camera: its segments, its video files, the cursor. Click or drag: moves the cursor;
double-click: segment to analyse or not; wheel: zoom around the mouse."""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

from snoopy.plugin import fmt_clock, ink

TODO, DONE, OFF, CURSOR = "#7aa2f7", "#9ece6a", "#565f89", "#f7768e"


class TimeLine(QWidget):
    moved = Signal(float)                         # cursor, s in the recording
    toggled = Signal(int)                         # segment double-clicked

    def __init__(self, start, parent=None):
        super().__init__(parent)
        self.start = start                        # start of the recording (clock labels)
        self.files, self.segs = [], []            # [(a, b)], [(a, b, on, done)]
        self.cursor = 0.0
        self.full = self.shown = (0.0, 1.0)
        self.setMinimumHeight(58)
        self.setMaximumHeight(58)
        self.setCursor(Qt.PointingHandCursor)

    def set_camera(self, a, b, files):
        self.full = self.shown = (a, max(b, a + 1e-3))
        self.files = files
        self.update()

    def set_segments(self, segs):
        self.segs = segs
        self.update()

    def set_cursor(self, t):
        self.cursor = t
        a, b = self.shown
        if not a <= t <= b:                       # zoomed: the view follows the cursor
            self._show(t - (b - a) / 2, b - a)
        self.update()

    def _show(self, a, w):
        lo, hi = self.full
        w = min(max(w, 2.0), hi - lo)
        a = min(max(a, lo), hi - w)
        self.shown = (a, a + w)

    def x(self, t) -> float:
        a, b = self.shown
        return (t - a) / (b - a) * self.width()

    def time(self, x) -> float:
        a, b = self.shown
        return min(max(a + x / max(self.width(), 1) * (b - a), self.full[0]), self.full[1])

    # ------------------------------------------------------------------ mouse
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.moved.emit(self.time(e.position().x()))

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.LeftButton:
            self.moved.emit(self.time(e.position().x()))

    def mouseDoubleClickEvent(self, e):
        t = self.time(e.position().x())
        i = next((i for i, s in enumerate(self.segs) if s[0] <= t <= s[1]), None)
        if i is not None:
            self.toggled.emit(i)

    def wheelEvent(self, e):
        a, b = self.shown
        x = e.position().x()
        t, w = a + x / max(self.width(), 1) * (b - a), (b - a) * 0.8 ** (e.angleDelta().y() / 120)
        w = min(max(w, 2.0), self.full[1] - self.full[0])
        self._show(t - x / max(self.width(), 1) * w, w)
        self.update()
        e.accept()

    # ------------------------------------------------------------------ drawing
    def paintEvent(self, _e):
        p = QPainter(self)
        h = self.height() - 18
        p.fillRect(QRectF(0, 0, self.width(), h), QColor(ink("#24283b")))
        for a, b in self.files:                   # where there is video
            p.fillRect(QRectF(self.x(a), 0, max(self.x(b) - self.x(a), 1), 5), QColor(ink("#a9b1d6")))
        for i, (a, b, on, done) in enumerate(self.segs):
            x0, x1 = self.x(a), self.x(b)
            if x1 < 0 or x0 > self.width():
                continue
            col = QColor(ink(DONE if done else TODO if on else OFF))
            col.setAlpha(200 if on else 70)
            r = QRectF(x0 + 1, 8, max(x1 - x0 - 2, 1), h - 8)
            p.fillRect(r, col)
            r = r.intersected(QRectF(0, 0, self.width(), h))
            if r.width() > 14:
                p.setPen(QColor("#1a1b26" if on else ink("#a9b1d6")))
                p.drawText(r, Qt.AlignCenter, f"{i + 1}" + (" ✓" if done else ""))
        x = self.x(self.cursor)
        p.setPen(QPen(QColor(ink(CURSOR)), 2))
        p.drawLine(int(x), 0, int(x), h)
        p.setPen(QColor(ink("#a9b1d6")))
        a, b = self.shown
        fm = p.fontMetrics()
        n = max(1, int(self.width() // (fm.horizontalAdvance("00:00:00") * 2)))
        for k in range(n + 1):
            t = a + (b - a) * k / n
            s = fmt_clock(self.start, t, ms=False)
            w = fm.horizontalAdvance(s)
            p.drawText(int(min(max(self.x(t) - w / 2, 0), self.width() - w)), self.height() - 3, s)
