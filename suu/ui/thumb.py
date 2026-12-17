"""A small model preview for the spawner and library lists: flat-shaded triangles drawn with QPainter (no GL
context of its own), turning by itself until it is dragged."""
import math

import numpy as np
from PyQt6.QtCore import QPointF, Qt, QTimer
from PyQt6.QtGui import QColor, QPainter, QPolygonF
from PyQt6.QtWidgets import QWidget

from . import theme

MAX_TRIS = 6000
SPIN_TRIS = 2500     # bigger models stand still (QPainter draws every triangle on the GUI thread)


class Thumb(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(160)
        self.tris = None
        self.text = ""
        self.yaw, self.pitch = 0.7, 0.35
        self._last = None
        self._spin = QTimer(self)
        self._spin.setInterval(60)
        self._spin.timeout.connect(self._turn)

    def set_meshes(self, meshes, text=""):
        """meshes: [{pos (n, 3), idx (m, 3)}] in the model's own space, or None (text only)."""
        self.text = text
        self.tris = None
        if meshes:
            parts = [np.asarray(m["pos"], np.float32)[np.asarray(m["idx"], np.int64).reshape(-1, 3)]
                     for m in meshes if len(m["pos"]) and len(m["idx"])]
            if parts:
                t = np.concatenate(parts)
                if len(t) > MAX_TRIS:
                    t = t[np.linspace(0, len(t) - 1, MAX_TRIS).astype(np.int64)]
                lo, hi = t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)
                t = (t - (lo + hi) / 2) / max(float(np.max(hi - lo)), 1e-6)
                self.tris = t
        if self.tris is not None and self.isVisible() and len(self.tris) <= SPIN_TRIS:
            self._spin.start()
        else:
            self._spin.stop()
        self.update()

    def _turn(self):
        if self._last is None:
            self.yaw += 0.03
            self.update()

    def showEvent(self, e):
        if self.tris is not None and len(self.tris) <= SPIN_TRIS:
            self._spin.start()
        super().showEvent(e)

    def hideEvent(self, e):
        self._spin.stop()
        super().hideEvent(e)

    def mousePressEvent(self, e):
        self._last = e.position()

    def mouseMoveEvent(self, e):
        if self._last is not None:
            d = e.position() - self._last
            self._last = e.position()
            self.yaw += d.x() * 0.01
            self.pitch = max(-1.5, min(1.5, self.pitch + d.y() * 0.01))
            self.update()

    def mouseReleaseEvent(self, e):
        self._last = None

    def paintEvent(self, _e):
        p = QPainter(self)
        pal = theme.palette()
        p.fillRect(self.rect(), QColor(pal["panel2"]))
        if self.tris is None:
            p.setPen(QColor(pal["muted"]))
            p.drawText(self.rect().adjusted(8, 8, -8, -8), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.text)
            return
        cy, sy, cp, sp = math.cos(self.yaw), math.sin(self.yaw), math.cos(self.pitch), math.sin(self.pitch)
        R = np.array([[cy, sy * sp, -sy * cp], [0, cp, sp], [sy, -cy * sp, cy * cp]], np.float32)
        t = self.tris @ R                                       # x right, y up, z towards the viewer
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        shade = np.abs(n @ np.array([0.35, 0.6, 0.72], np.float32))
        order = np.argsort(t[:, :, 2].mean(1))
        w, h = self.width(), self.height() - (16 if self.text else 0)
        s = min(w, h) * 0.8
        X = w / 2 + t[:, :, 0] * s
        Y = h / 2 - t[:, :, 1] * s
        base = np.array([0x9a, 0xa6, 0xb4], np.float32)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, len(t) < 3000)
        p.setPen(Qt.PenStyle.NoPen)
        for i in order.tolist():
            c = base * (0.35 + 0.65 * float(shade[i]))
            p.setBrush(QColor(int(c[0]), int(c[1]), int(c[2])))
            p.drawPolygon(QPolygonF([QPointF(X[i, 0], Y[i, 0]), QPointF(X[i, 1], Y[i, 1]), QPointF(X[i, 2], Y[i, 2])]))
        if self.text:
            p.setPen(QColor(pal["muted"]))
            p.drawText(6, self.height() - 4, self.text)
