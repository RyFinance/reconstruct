from dataclasses import asdict, replace
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPolygonF
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .viewport import caption, qimage, stroke
from .vision import analyze, manual, photo


def number(v, lo=0, hi=1000, integer=False):
    n = QSpinBox() if integer else QDoubleSpinBox()
    if not integer:
        n.setDecimals(4)
        n.setSingleStep(0.05)
    n.setRange(lo, hi)
    n.setValue(v)
    n.setFocusPolicy(Qt.StrongFocus)
    n.setMinimumWidth(78)
    return n


def button(text, fn, primary=False):
    b = QPushButton(text)
    b.setAutoDefault(False)
    b.clicked.connect(lambda checked=False: fn())
    if primary:
        b.setObjectName("primary")
    return b


class Quad(QWidget):
    def __init__(self, image):
        super().__init__()
        self.img = qimage(image)
        self.setMinimumSize(560, 410)
        self.drag = None
        self.reset()

    def reset(self):
        w, h = self.img.width() - 1, self.img.height() - 1
        self.pts = [[0, 0], [w, 0], [w, h], [0, h]]
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        w, h = self.img.width(), self.img.height()
        self.k = min((self.width() - 44) / w, (self.height() - 44) / h)
        self.start = QPointF(
            (self.width() - w * self.k) / 2, (self.height() - h * self.k) / 2
        )
        p.drawImage(
            QRectF(self.start.x(), self.start.y(), w * self.k, h * self.k), self.img
        )
        self.nodes = [self.start + QPointF(x * self.k, y * self.k) for x, y in self.pts]
        stroke(p, "#ffad52", 2)
        p.drawPolygon(QPolygonF(self.nodes))
        p.setBrush(QColor("#ffad52"))
        for i, pt in enumerate(self.nodes):
            p.drawEllipse(pt, 10, 10)
            caption(p, pt.x() - 3, pt.y() + 4, str(i + 1), "#202429", 12, True)
        p.end()

    def mousePressEvent(self, e):
        self.drag = min(
            range(4), key=lambda i: (self.nodes[i] - e.position()).manhattanLength()
        )
        self.mouseMoveEvent(e)

    def mouseMoveEvent(self, e):
        if self.drag is None:
            return
        v = (e.position() - self.start) / self.k
        self.pts[self.drag] = [
            min(self.img.width() - 1, max(0, v.x())),
            min(self.img.height() - 1, max(0, v.y())),
        ]
        self.update()

    def mouseReleaseEvent(self, e):
        self.drag = None


class Capture(QDialog):
    def __init__(self, parent, path=None):
        super().__init__(parent)
        self.setWindowTitle("Select one planar façade")
        self.resize(980, 650)
        self.image, self.meta = (
            photo(Path(path)) if path else (parent.source, parent.model.metadata)
        )
        layout = QHBoxLayout(self)
        self.quad = Quad(self.image)
        if not path:
            self.quad.pts = list(parent.model.corners)
        layout.addWidget(self.quad, 1)
        col = QVBoxLayout()
        layout.addLayout(col)
        col.addWidget(QLabel("01     /     RECTIFY"))
        col.addWidget(
            QLabel(
                "Drag the four points to the edges\nof one flat façade. Include whole\nlevels from roof to grade."
            )
        )
        col.addWidget(button("Reset corners", self.quad.reset))
        col.addSpacing(18)
        col.addWidget(QLabel("02     /     SCALE"))
        col.addWidget(
            QLabel("Known dimensions of the crop.\nBoth give the best proportions.")
        )
        form = QFormLayout()
        self.fields = {}
        for key, high in [("Width", 1000), ("Height", 1000)]:
            n = number(
                parent.model.references.get(key.lower(), 0) if not path else 0, 0, high
            )
            n.setSpecialValueText("Estimate")
            form.addRow(key + "  (m)", n)
            self.fields[key] = n
        col.addLayout(form)
        col.addSpacing(18)
        self.manual = QCheckBox("Manual grid")
        col.addWidget(self.manual)
        grid = QWidget()
        f = QFormLayout(grid)
        self.rows = number(10, 1, 120, True)
        self.bays = number(6, 1, 80, True)
        f.addRow("Levels", self.rows)
        f.addRow("Bays", self.bays)
        self.manual.toggled.connect(grid.setEnabled)
        grid.setEnabled(False)
        col.addWidget(grid)
        col.addStretch()
        col.addWidget(
            QLabel(
                f"{self.meta['resolution']}   /   {self.meta['focal_mm']} mm\n{self.meta['camera']}\n{self.meta.get('depth', '')}"
            )
        )
        col.addWidget(button("Reconstruct façade", self.run, True))
        col.addWidget(button("Cancel", self.reject))

    def run(self):
        w, h = [n.value() or None for n in self.fields.values()]
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if self.manual.isChecked():
                self.model, self.flat = manual(
                    self.image,
                    self.quad.pts,
                    self.rows.value(),
                    self.bays.value(),
                    w,
                    h,
                )
            else:
                self.model, self.flat = analyze(
                    self.image, self.quad.pts, w, h, self.parent().model.rules
                )
            self.model.name = Path(self.meta["file"]).stem
            self.model.metadata = self.meta
            self.model.rules = replace(self.parent().model.rules)
            issues = self.model.violations()
            if issues:
                QApplication.restoreOverrideCursor()
                if (
                    QMessageBox.question(
                        self,
                        "Check scale",
                        next(iter(issues.values()))[0]
                        + "\nKeep these proportions in advisory mode? Cancel to recalibrate.",
                    )
                    != QMessageBox.Yes
                ):
                    return
                self.model.rules.strict = False
                self.model.rules.adaptive = False
            self.accept()
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Capture", str(exc))
        finally:
            if QApplication.overrideCursor():
                QApplication.restoreOverrideCursor()


class RuleEditor(QDialog):
    def __init__(self, parent, m):
        super().__init__(parent)
        self.setWindowTitle("Proportion rules")
        self.fields = {}
        layout = QFormLayout(self)
        layout.addRow(QLabel("PROJECT PRIORS     /     MINIMUM     –     MAXIMUM"))
        from PySide6.QtWidgets import QComboBox

        self.mode = QComboBox()
        self.mode.addItems(["Strict", "Adaptive", "Advisory"])
        self.mode.setCurrentText(
            "Adaptive"
            if m.rules.adaptive
            else "Strict"
            if m.rules.strict
            else "Advisory"
        )
        layout.addRow("Constraint mode", self.mode)
        for k, label in zip(
            list(asdict(m.rules))[1:],
            [
                "Floor height (m)",
                "Window width / height",
                "Door width / height",
                "Door height (m)",
                "Leaf thickness (mm)",
                "Height / thickness",
                "Width / thickness",
                "Balcony depth / floor height",
            ],
            strict=False,
        ):
            line = QHBoxLayout()
            self.fields[k] = [number(v, 0.001, 9999) for v in getattr(m.rules, k)]
            for n in self.fields[k]:
                line.addWidget(n)
            layout.addRow(label, line)
        layout.addRow(
            button("Cancel", self.reject), button("Apply rules", self.accept, True)
        )
