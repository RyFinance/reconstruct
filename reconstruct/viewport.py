"""Orbit, orthographic drawing and image registration views."""

from math import cos, radians, sin

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from .draw import dimension, elevation, plan
from .model import divisions
from .solids import colors


def qimage(a):
    return QImage(
        a.data, a.shape[1], a.shape[0], a.strides[0], QImage.Format_RGB888
    ).copy()


def stroke(p, color, width=1):
    p.setPen(QPen(QColor(color), width))


def caption(p, x, y, s, color="#485154", size=11, bold=False):
    ft = QFont("Menlo")
    ft.setPixelSize(size)
    ft.setBold(bold)
    p.setFont(ft)
    stroke(p, color)
    p.drawText(QPointF(x, y), s)


class View(QWidget):
    selected = Signal(int, int)
    mode = "Model"
    flat = None
    ref = None
    selection = None
    imperial = False
    variant = 0
    perspective = False

    def __init__(self):
        super().__init__()
        self.setMinimumSize(360, 320)
        self.fit()

    def fit(self):
        self.zoom, self.yaw, self.tilt, self.pan = 1, 26, 16, QPointF()
        self.update()

    def mousePressEvent(self, e):
        self.origin = self.last = e.position()

    def mouseMoveEvent(self, e):
        if not e.buttons() or not hasattr(self, "last"):
            return
        d = e.position() - self.last
        if self.mode == "Model" and e.buttons() == Qt.LeftButton:
            self.yaw = min(78, max(-78, self.yaw - d.x() * 0.38))
            self.tilt = min(72, max(0, self.tilt + d.y() * 0.32))
        else:
            self.pan += d
        self.last = e.position()
        self.update()

    def mouseReleaseEvent(self, e):
        if (
            not hasattr(self, "origin")
            or (e.position() - self.origin).manhattanLength() > 4
        ):
            return
        for polygon, f, b in reversed(self.targets):
            if polygon.containsPoint(e.position(), Qt.OddEvenFill):
                self.selected.emit(f, b)
                return
        self.selected.emit(-1, -1)

    def wheelEvent(self, e):
        old = self.zoom
        self.zoom = max(0.35, min(18, self.zoom * 1.0015 ** e.angleDelta().y()))
        d = e.position() - QPointF(self.rect().center()) - self.pan
        self.pan += d * (1 - self.zoom / old)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.Antialiasing)
            self.targets = []
            self.render_view(p)
        finally:
            p.end()

    def render_view(self, p):
        mode = self.mode
        m = self.model
        W, H, D = m.width, m.height, m.depth
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#e1e4e3" if mode == "Model" else "#f1f2ef"))
        center = QPointF(w / 2, h / 2) + self.pan
        mat = colors(m)
        if mode == "Model":
            a, t = radians(self.yaw), radians(self.tilt)
            extent = abs(sin(a)) * W + cos(a) * D
            k = self.zoom * min(
                (w - 125) / (cos(a) * W + abs(sin(a)) * D),
                (h - 125) / (cos(t) * H + sin(t) * extent),
            )

            def pt(x, y, z):
                x, y, z = x - W / 2, y - D / 2, z - H / 2
                u, v = cos(a) * x + sin(a) * y, cos(a) * y - sin(a) * x
                factor = (
                    1 / (1 + (cos(t) * v - sin(t) * z) / (max(W, H, D) * 3.6))
                    if self.perspective
                    else 1
                )
                return center + QPointF(
                    u * k * factor, -(z * cos(t) + v * sin(t)) * k * factor
                )

            def face(points, color, edge="#454f5566", thick=0.65):
                stroke(p, edge, thick)
                p.setBrush(QColor(color))
                pg = QPolygonF([pt(*q) for q in points])
                p.drawPolygon(pg)
                return pg

            def front(x, z, span_w, r, y, col, edge="#34444c88", thick=0.55):
                return face(
                    [
                        (x, y, z),
                        (x + span_w, y, z),
                        (x + span_w, y, z + r),
                        (x, y, z + r),
                    ],
                    col,
                    edge,
                    thick,
                )

            stroke(p, "#cbd0d0", 0.65)
            span = max(W, D)
            if not self.perspective:
                for i in range(-30, 31):
                    v = i * span / 12
                    p.drawLine(pt(v, -span * 2, 0), pt(v, 3 * span, 0))
                    p.drawLine(pt(-span * 2, v, 0), pt(3 * span, v, 0))
            face(
                [
                    (0, 0, 0),
                    (W, 0, 0),
                    (W + H * 0.47, H * 0.3, 0),
                    (W + H * 0.47, D + H * 0.3, 0),
                    (H * 0.47, D + H * 0.3, 0),
                ],
                "#38474e28",
                "transparent",
            )
            s = W if a > 0 else 0
            side = QColor(mat["Wall"]).darker(128).name()
            face([(s, 0, 0), (s, D, 0), (s, D, H), (s, 0, H)], side)
            face([(0, 0, H), (W, 0, H), (W, D, H), (0, D, H)], mat["Roof"])
            front(0, 0, W, H, 0, mat["Wall"])
            for i in range(1, m.floors):
                z = i * m.storey
                stroke(p, "#27323947", 0.75)
                p.drawLine(pt(0, 0, z), pt(W, 0, z))
                p.drawLine(pt(s, 0, z), pt(s, D, z))
            for f, b, v, x, z in m.cells():
                win = v.kind == "window"
                span_w, r = v.w, v.h
                pg = front(x, z, span_w, r, 0, mat["Trim"])
                inset = min(0.065, span_w * 0.14, r * 0.14)
                front(
                    x + inset,
                    z + inset,
                    span_w - 2 * inset,
                    r - 2 * inset,
                    0,
                    mat["Glass" if win else "Door"],
                )
                if win:
                    front(
                        x + inset,
                        z + inset,
                        span_w - 2 * inset,
                        0.28 * r,
                        0,
                        "#557585",
                        "transparent",
                    )
                    cols, rows = divisions(v)
                    for col in cols:
                        front(x + col - 0.018, z, 0.036, r, 0, mat["Trim"])
                    for row in rows:
                        front(x, z + row - 0.018, span_w, 0.036, 0, mat["Trim"])
                else:
                    front(x + 0.8 * span_w, z + 0.9, 0.035, 0.3, 0, "#e6cf95")
                self.targets.append((pg, f, b))
            for f, _, v, x, _ in m.cells():
                if not v.balcony:
                    continue
                d, span_w, y = v.balcony, v.w, f * m.storey
                face(
                    [
                        (x, 0, y + 0.14),
                        (x + span_w, 0, y + 0.14),
                        (x + span_w, -d, y + 0.14),
                        (x, -d, y + 0.14),
                    ],
                    "#afb1ab",
                )
                front(x, y, span_w, 0.14, -d, mat["Slab"])
                front(x, y + 0.14, span_w, 0.88, -d, "#597280bc")
                front(x, y + 1.02, span_w, 0.045, -d, mat["Trim"])
            for pg, f, b in self.targets:
                if self.selection == (f, b):
                    stroke(p, "#f68a38", 2.4)
                    p.setBrush(QColor("#ff92333a"))
                    p.drawPolygon(pg)
        else:
            isplan = mode == "Plan"
            Y = D if isplan else H
            k = self.zoom * min((w - 174) / W, (h - 158) / Y)
            left, base = center.x() - W * k / 2, center.y() + Y * k / 2

            def pos(x, z):
                return QPointF(left + x * k, base - z * k)

            source = mode == "Source" and self.flat is not None
            if source:
                p.drawImage(QRectF(left, base - H * k, W * k, H * k), self.flat)
            if not isplan:
                for f in range(m.floors):
                    for b in range(m.bays):
                        v = m.at(f, b)
                        x, z = m.x(b) + v.dx - v.w / 2, f * m.storey + v.sill
                        rect = QRectF(pos(x, z + v.h), pos(x + v.w, z))
                        if v.kind == "empty":
                            rect = QRectF(
                                pos(m.x(b) - 0.18 * m.pitch, (f + 0.68) * m.storey),
                                pos(m.x(b) + 0.18 * m.pitch, (f + 0.32) * m.storey),
                            )
                        self.targets.append((QPolygonF(rect), f, b))
                        state, q = m.evidence(f, b)
                        if mode == "Evidence":
                            c = QColor(
                                {
                                    "Edited": "#d89443",
                                    "Observed": "#238773",
                                    "Generated": "#8395a2",
                                    "Unresolved": "#c9604a",
                                }[state]
                            )
                            if q is not None:
                                c.setAlphaF(0.4 + q * 0.6)
                            p.fillRect(rect, c)
                        if self.selection == (f, b):
                            p.fillRect(rect, QColor("#fa8b3888"))
                            stroke(p, "#dd7423", 2)
                            p.drawRect(rect)
            if mode == "Revision" and self.ref:
                stroke(p, "#dc684b", 1.6)
                for _, pts in elevation(self.ref):
                    p.drawPolyline(QPolygonF([pos(*v) for v in pts]))
            for layer, pts in plan(m, self.variant) if isplan else elevation(m):
                if source and layer == "Frames":
                    continue
                stroke(
                    p,
                    "#63ffde" if source else "#1e404a",
                    1.9
                    if layer == "Outline"
                    else 0.55
                    if layer in ("Frames", "Levels")
                    else 1.1,
                )
                p.drawPolyline(QPolygonF([pos(*v) for v in pts]))
            if source and m.matched:
                stroke(p, "#ffb45c", 1.2)
                for x, y, a, b, _ in m.observations.values():
                    p.drawRect(
                        QRectF(
                            pos((x - a / 2) * W, (1 - y - b / 2) * H),
                            pos((x + a / 2) * W, (1 - y + b / 2) * H),
                        )
                    )
            stroke(p, "#627176")
            p.drawLine(pos(0, 0) + QPointF(0, 20), pos(W, 0) + QPointF(0, 20))
            caption(p, center.x() - 30, base + 38, dimension(W, self.imperial))
            caption(p, left + W * k + 10, center.y(), dimension(Y, self.imperial))
        legend = {
            "Source": "AMBER  detections    /    MINT  fitted openings",
            "Plan": "CONCEPT ONLY    /    "
            + ("Single-loaded" if self.variant else "Double-loaded")
            + " corridor",
            "Evidence": "TEAL  observed    /    GREY  generated    /    AMBER  edited    /    RED  unresolved",
            "Revision": "CORAL  previous revision    /    INK  current geometry",
        }.get(mode, "")
        p.fillRect(0, 0, w, 34, QColor("#f4f5f3"))
        caption(
            p,
            16,
            22,
            legend
            or (
                "03   /   " + ("PERSPECTIVE" if self.perspective else "AXONOMETRIC")
                if mode == "Model"
                else "A-201   /   FRONT ELEVATION"
            ),
            size=11,
            bold=True,
        )
        caption(p, w - 70, 22, f"{self.zoom * 100:.0f}%")
