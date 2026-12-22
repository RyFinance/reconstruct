"""Photo selection and object workspaces."""

from copy import deepcopy
from pathlib import Path

import cv2 as cv
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import studies
from .dialogs import button, number
from .parts import COUNTS, DEFAULTS, PALETTES, UNITLESS, assembly
from .recognition import (
    classify,
    crop,
    detect,
    estimate,
    guess,
    mask_for,
    select_box,
    tower,
    trim_desk,
)
from .render import frame, geometry, iou, silhouette
from .viewport import caption, qimage


def label(text, header=False):
    widget = QLabel(text)
    if header:
        widget.setObjectName("heading")
    widget.setWordWrap(True)
    return widget


def selector(names, selected):
    field = QComboBox()
    field.addItems(list(names))
    field.setCurrentText(selected)
    return field


class Target(QLabel):
    point = Signal(int, int)
    stroke = Signal(list, int)
    box = Signal(tuple, tuple)

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(490, 420)
        self.setCursor(Qt.CrossCursor)
        self.setMouseTracking(True)
        self.brush = 0
        self.box_mode = False
        self.hover = None
        self.path = []

    def show_image(self, img):
        self.img = qimage(img)
        self.update()

    def paintEvent(self, e):
        if not hasattr(self, "img"):
            return
        w, h = self.img.width(), self.img.height()
        self.factor = min(self.width() / w, self.height() / h)
        self.offset = QPointF(
            (self.width() - w * self.factor) / 2, (self.height() - h * self.factor) / 2
        )
        p = QPainter(self)
        p.translate(self.offset)
        p.scale(self.factor, self.factor)
        p.drawImage(0, 0, self.img)
        if self.box_mode and self.path:
            p.setClipRect(self.img.rect())
            p.setPen(QPen(QColor("#50efbd"), 2 / self.factor, Qt.DashLine))
            p.drawRect(QRectF(self.path[0], self.path[-1]).normalized())
        elif self.brush:
            p.setClipRect(self.img.rect())
            p.setRenderHint(QPainter.Antialiasing)
            color = QColor("#50efbd" if self.brush > 0 else "#ff7958")
            if self.path:
                p.setPen(
                    QPen(
                        color, abs(self.brush), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin
                    )
                )
                p.setOpacity(0.65)
                if len(self.path) == 1:
                    p.drawPoint(self.path[0])
                else:
                    p.drawPolyline(self.path)
            if self.hover is not None:
                p.setOpacity(1)
                p.setPen(QPen(color, 1.5 / self.factor))
                radius = abs(self.brush) / 2
                p.drawEllipse(self.hover, radius, radius)
        p.end()

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        pos = (e.position() - self.offset) / self.factor
        if 0 <= pos.x() < self.img.width() and 0 <= pos.y() < self.img.height():
            if self.brush or self.box_mode:
                self.path = [pos]
                self.update()
            else:
                self.point.emit(int(pos.x()), int(pos.y()))

    def mouseMoveEvent(self, e):
        if self.brush or self.box_mode:
            self.hover = (e.position() - self.offset) / self.factor
            if self.path:
                self.path.append(self.hover)
            self.update()

    def leaveEvent(self, e):
        self.hover = None
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self.path:
            self.path.append((e.position() - self.offset) / self.factor)
            points = [(int(p.x()), int(p.y())) for p in self.path]
            self.path = []
            self.update()
            if self.box_mode:
                self.box.emit(points[0], points[-1])
            elif self.brush:
                self.stroke.emit(points, self.brush)


class Subject(QDialog):
    def __init__(self, parent, path):
        super().__init__(parent)
        self.setWindowTitle("Reconstruct    /    Choose subject")
        self.resize(960, 630)
        self.img, self.info, self.labels, self.ids, self.kind = detect(Path(path))
        self.original_mask = mask_for(self.ids)
        self.edited_mask = None
        self.strokes = []
        self.result_data = None
        row = QHBoxLayout(self)
        self.target = Target()
        self.target.point.connect(self.pick)
        self.target.stroke.connect(self.paint_mask)
        self.target.box.connect(self.box_mask)
        preview = QVBoxLayout()
        row.addLayout(preview, 1)
        tools = QHBoxLayout()
        preview.addLayout(tools)
        tools.addWidget(label("SELECTION", True))
        self.tool = selector(
            ["Pick object", "Box select", "Add", "Erase"], "Pick object"
        )
        self.tool.setToolTip(
            "Pick a subject, draw a box around it, or paint to correct its outline."
        )
        self.diameter = QSpinBox()
        self.diameter.setRange(2, 160)
        self.diameter.setValue(28)
        self.diameter.setSuffix(" px")
        self.diameter.setToolTip("Brush diameter in the working image")
        self.tool.currentIndexChanged.connect(self.update_preview)
        self.diameter.valueChanged.connect(self.set_brush)
        self.undo = button("Undo", self.undo_stroke)
        self.reset = button("Reset", self.reset_mask)
        QShortcut(QKeySequence.Undo, self, activated=self.undo_stroke)
        for control in (self.tool, self.diameter, self.undo, self.reset):
            tools.addWidget(control)
        tools.addStretch()
        preview.addWidget(self.target, 1)
        col = QVBoxLayout()
        row.addLayout(col)
        col.addWidget(label("01     /     SUBJECT", True))
        self.detected = label("")
        self.detected.setFixedWidth(235)
        col.addWidget(self.detected)
        self.choice = selector(
            ["Auto", "Façade", *[k for k in DEFAULTS if k != "Scan"]], "Auto"
        )
        self.choice.currentTextChanged.connect(self.update_preview)
        col.addWidget(self.choice)
        self.guidance = label("")
        self.guidance.setFixedWidth(235)
        col.addWidget(self.guidance)
        col.addWidget(label("02     /     IMAGE EVIDENCE", True))
        self.tags = label("")
        self.tags.setFixedWidth(235)
        col.addWidget(self.tags)
        col.addStretch()
        col.addWidget(label("Unscaled until calibrated • local processing"))
        col.addWidget(button("Reconstruct", self.run, True))
        col.addWidget(button("Set façade corners manually", self.manual))
        col.addWidget(button("Cancel", self.reject))
        self.update_preview()

    def set_brush(self):
        tool = self.tool.currentText() if self.tool.isEnabled() else ""
        self.target.box_mode = tool == "Box select"
        direction = {"Add": 1, "Erase": -1}.get(tool, 0)
        self.diameter.setEnabled(bool(direction))
        self.target.brush = direction * self.diameter.value()
        self.target.update()

    def paint_mask(self, points, brush):
        edited = self.mask.copy()
        cv.polylines(edited, [np.int32(points)], False, int(brush > 0), abs(brush))
        self.replace_mask(edited)

    def box_mask(self, start, end):
        try:
            self.replace_mask(select_box(self.img, start, end))
        except (ValueError, cv.error) as exc:
            QMessageBox.information(self, "Box select", str(exc))

    def replace_mask(self, edited):
        if not np.array_equal(edited, self.mask):
            self.strokes.append(self.edited_mask)
            self.strokes = self.strokes[-16:]
            self.edited_mask = edited
        self.update_preview()

    def undo_stroke(self):
        if self.strokes and self.tool.isEnabled():
            self.edited_mask = self.strokes.pop()
            self.update_preview()

    def automatic_mask(self):
        mask = self.original_mask.copy()
        if self.category() == "Desk":
            trim_desk(mask)
        return mask

    def reset_mask(self):
        self.edited_mask = None
        self.strokes.clear()
        self.update_preview()

    def manual(self):
        self.result_data = ("Manual",)
        self.accept()

    def pick(self, x, y):
        try:
            mask = mask_for(self.ids, (x, y))
            (a, b, w, h), _ = crop(mask)
            labs, _ = classify(self.img[b : b + h, a : a + w], False)
            self.kind = guess(labs, mask)
            self.labels = labs
            self.original_mask = mask
            self.choice.setCurrentIndex(0)
            self.reset_mask()
        except ValueError as exc:
            QMessageBox.information(self, "Select object", str(exc))

    def category(self):
        k = self.choice.currentText()
        return self.kind if k == "Auto" else k

    def update_preview(self):
        k = self.category()
        self.mask = (
            self.automatic_mask() if self.edited_mask is None else self.edited_mask
        )
        self.tool.setEnabled(k != "Interior")
        self.set_brush()
        self.undo.setEnabled(bool(self.strokes) and self.tool.isEnabled())
        self.reset.setEnabled(self.edited_mask is not None and self.tool.isEnabled())
        self.detected.setText("Automatic choice    /    " + self.kind)
        self.tags.setText(
            "\n".join(
                t.replace("_", " ").title()
                for t in sorted(self.labels, key=self.labels.get, reverse=True)[:5]
            )
            or "Geometry only"
        )
        image = self.img.copy()
        if k != "Interior" and (self.mask.any() or self.original_mask.any()):
            cv.copyTo(cv.convertScaleAbs(image, alpha=0.5), 1 - self.mask, image)
            cv.drawContours(
                image,
                cv.findContours(self.mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0],
                -1,
                (248, 174, 86),
                2,
            )
            cv.drawContours(
                image,
                cv.findContours(
                    np.uint8(
                        (self.ids > 0) & (self.original_mask == 0) & (self.mask == 0)
                    ),
                    cv.RETR_EXTERNAL,
                    cv.CHAIN_APPROX_SIMPLE,
                )[0],
                -1,
                (106, 210, 198),
                2,
            )
        self.target.show_image(image)
        if self.target.box_mode:
            self.guidance.setText(
                "Drag a box around the subject. Check the type above, then use Add or Erase to refine the outline."
            )
            return
        if self.target.brush:
            self.guidance.setText(
                "Paint over missing areas to add them to the object."
                if self.target.brush > 0
                else "Paint over background areas to remove them from the object."
            )
            return
        self.guidance.setText(
            {
                "Interior": "Open room concept. Dimensions and window placement require verification.",
                "Relief": "Open surface with generated depth from the silhouette. Hidden surfaces remain unknown.",
                "Façade": "Look for a repeated window grid. Use manual corners if the automatic boundary misses the wall.",
            }.get(
                k,
                "Click another foreground object to change the selection. Check the proposed type before fitting.",
            )
        )

    def run(self):
        k = self.category()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if k == "Façade":
                m, flat = tower(
                    self.img, self.mask, self.info, self.parent().model.rules
                )
                self.result_data = (k, m, flat)
            else:
                mask = (
                    self.original_mask.copy()
                    if self.edited_mask is None
                    else self.edited_mask.copy()
                )
                info = self.info.copy()
                if k != "Interior" and self.edited_mask is not None:
                    info["mask_edited"] = True
                s, scan = estimate(self.img, mask, k, info, self.labels)
                self.result_data = (k, s, mask, scan)
            self.accept()
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Review subject", str(exc))
        finally:
            if QApplication.overrideCursor():
                QApplication.restoreOverrideCursor()


def comparison(s, parts, image, mask):
    if image is None or "projection_scale" not in s.meta:
        return image, None
    (x, y, w, h), m = crop(mask)
    # Keep the original fitted scale after edits. Recentre the two silhouettes.
    from .render import rotation

    geom = geometry(parts)
    projected = geom[0] @ rotation(s.meta["yaw"], s.meta["tilt"]).T
    scale = s.meta["projection_scale"]
    # Include overshoot outside the source crop in the union.
    pad = np.maximum(
        0, np.ceil((np.ptp(projected[:, :2], axis=0) * scale - [w, h]) / 2)
    )
    factor = min(1, 1600 / max([w, h] + 2 * pad))
    pw, ph = np.maximum(1, np.rint(([w, h] + 2 * pad) * factor).astype(int))
    pred, _ = silhouette(
        geom, s.meta["yaw"], s.meta["tilt"], int(pw), int(ph), scale * factor
    )
    cw, ch = max(1, round(w * factor)), max(1, round(h * factor))
    px, py = (pw - cw) // 2, (ph - ch) // 2
    source_full = np.zeros_like(pred)
    source_full[py : py + ch, px : px + cw] = cv.resize(
        m, (cw, ch), interpolation=cv.INTER_NEAREST
    )
    score = iou(pred, source_full)
    pred = (
        cv.resize(
            np.uint8(pred[py : py + ch, px : px + cw]),
            (w, h),
            interpolation=cv.INTER_NEAREST,
        )
        > 0
    )
    source = m > 0
    out = image.copy()
    patch = out[y : y + h, x : x + w]
    patch[pred & ~source] = [233, 125, 69]
    patch[source & ~pred] = [68, 158, 208]
    cv.drawContours(
        patch,
        cv.findContours(
            pred.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )[0],
        -1,
        (125, 233, 191),
        2,
    )
    return out, score


class Canvas(QWidget):
    picked = Signal(str)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(410, 370)
        self.selected = ""
        self.mode = "Model"
        self.parts = []
        self.image = self.overlay = None
        self.fit()

    def fit(self):
        self.yaw, self.tilt, self.zoom, self.pan = 26.0, 18.0, 1.0, np.zeros(2)
        self.update()

    def mousePressEvent(self, e):
        self.start = self.last = e.position()

    def mouseMoveEvent(self, e):
        if not hasattr(self, "last") or not e.buttons():
            return
        delta = e.position() - self.last
        if self.mode in ("Model", "Evidence") and e.buttons() == Qt.LeftButton:
            self.yaw = (self.yaw - delta.x() * 0.42) % 360
            self.tilt = np.clip(self.tilt + delta.y() * 0.42, -89, 89)
        else:
            self.pan += [delta.x(), delta.y()]
        self.last = e.position()
        self.update()

    def mouseReleaseEvent(self, e):
        if (
            not hasattr(self, "start")
            or (self.start - e.position()).manhattanLength() > 4
        ):
            return
        x, y = int(e.position().x()), int(e.position().y())
        if self.mode not in ("Model", "Evidence", "Front") or not hasattr(self, "pick"):
            return
        if 0 <= x < self.width() and 0 <= y < self.height():
            i = self.pick[y * self.ss, x * self.ss]
            self.picked.emit(self.parts[i].name if 0 <= i < len(self.parts) else "")

    def wheelEvent(self, e):
        self.zoom = np.clip(self.zoom * 1.0015 ** e.angleDelta().y(), 0.2, 10)
        self.update()

    def paintEvent(self, e):
        if not self.parts:
            return
        w, h = self.width(), self.height()
        p = QPainter(self)
        try:
            p.fillRect(self.rect(), QColor("#e4e7e6"))
            if self.mode in ("Photo", "Fit error"):
                image = self.image if self.mode == "Photo" else self.overlay
                if image is None:
                    return
                scale = self.zoom * min(
                    (w - 32) / image.shape[1], (h - 80) / image.shape[0]
                )
                p.save()
                p.translate(
                    (w - image.shape[1] * scale) / 2 + self.pan[0],
                    (h - image.shape[0] * scale) / 2 + self.pan[1],
                )
                p.scale(scale, scale)
                p.drawImage(0, 0, qimage(image))
                p.restore()
            else:
                a, t = (0, 0) if self.mode == "Front" else (self.yaw, self.tilt)
                ss = self.ss = 2 if w * h < 960000 else 1
                image, self.pick = frame(
                    self.parts,
                    w * ss,
                    h * ss,
                    a,
                    t,
                    self.zoom,
                    self.pan * ss,
                    self.selected,
                    self.mode == "Evidence",
                )
                if ss > 1:
                    image = cv.resize(image, (w, h), interpolation=cv.INTER_AREA)
                p.drawImage(0, 0, qimage(image))
            p.fillRect(0, 0, w, 31, QColor("#f5f6f4"))
            title = {
                "Photo": "SOURCE    /    WORKING IMAGE",
                "Fit error": "BLUE   missed source     •     ORANGE   extra model     •     MINT   outline",
                "Front": "FRONT    /    PARALLEL",
                "Evidence": "GREEN  observed   •   GOLD  inferred   •   RUST  generated   •   PURPLE  edited",
            }.get(self.mode, "3D    /    ORBIT")
            caption(p, 12, 20, title, size=10, bold=True)
            caption(
                p,
                16,
                h - 13,
                self.selected
                or "Drag to orbit   /   Right drag to pan   /   Scroll to zoom",
            )
        finally:
            p.end()


class Editor(QMainWindow):
    def __init__(self, history, index, image, mask, scan, path=None):
        super().__init__()
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.resize(1240, 810)
        self.history, self.index, self.path = history, index, path
        self.dirty = path is None
        self.image, self.mask, self.scan = image, mask, scan
        self.canvas = Canvas()
        self.canvas.image = image
        self.canvas.picked.connect(self.select)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        bar.setContentsMargins(8, 5, 8, 3)
        bar.addWidget(label(" R  /  RECONSTRUCT ", True))
        self.views = selector(
            ["Model", "Front", "Evidence"]
            + (["Photo"] if image is not None else [])
            + (["Fit error"] if "projection_scale" in history[0].meta else []),
            "Model",
        )
        if history[0].kind == "Scan":
            self.canvas.yaw, self.canvas.tilt = 5, 3
        self.views.currentTextChanged.connect(self.change_view)
        bar.addWidget(self.views)
        bar.addWidget(button("Fit", self.canvas.fit))
        bar.addWidget(button("Undo", lambda: self.move(-1)))
        bar.addWidget(button("Redo", lambda: self.move(1)))
        self.versions = QComboBox()
        self.versions.activated.connect(self.goto)
        bar.addWidget(self.versions)
        bar.addStretch()
        bar.addWidget(button("Save", self.save))
        bar.addWidget(button("Save as", lambda: self.save(True)))
        formats = ["GLB", "OBJ", "STL", "PLY", "JSON"]
        if history[0].kind not in ("Scan", "Relief"):
            formats.extend(["STEP", "IFC"])
        self.formats = selector(formats, "GLB")
        bar.addWidget(self.formats)
        bar.addWidget(button("Export", self.export, True))
        layout.addLayout(bar)
        splitter = QSplitter()
        layout.addWidget(splitter, 1)
        left = QWidget()
        sidebar = QVBoxLayout(left)
        sidebar.setContentsMargins(6, 0, 6, 0)
        sidebar.addWidget(label(" COMPONENTS", True))
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.itemClicked.connect(
            lambda item: self.select(item.data(0, Qt.UserRole) or "")
        )
        sidebar.addWidget(self.tree, 1)
        self.detail = label("")
        sidebar.addWidget(self.detail)
        sidebar.addWidget(button("Change colour", self.paint_part))
        self.material = selector(PALETTES, "Oak")
        sidebar.addWidget(self.material)
        sidebar.addWidget(
            button(
                "Use material colour",
                lambda: self.paint_part(PALETTES[self.material.currentText()]),
            )
        )
        sidebar.addWidget(button("Hide selected part", self.hide_part))
        sidebar.addWidget(button("Restore hidden parts", self.restore))
        sidebar.addWidget(label(" VALIDATION", True))
        self.report = label("")
        sidebar.addWidget(self.report)
        sidebar.addSpacing(8)
        splitter.addWidget(left)
        splitter.addWidget(self.canvas)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setMinimumWidth(275)
        splitter.addWidget(self.scroll)
        splitter.setSizes([220, 735, 285])
        splitter.setChildrenCollapsible(False)
        for key, fn in [
            ("Ctrl+S", self.save),
            ("Ctrl+E", self.export),
            ("Ctrl+Z", lambda: self.move(-1)),
            ("Ctrl+Shift+Z", lambda: self.move(1)),
        ]:
            QShortcut(QKeySequence(key), self, activated=fn)
        self.goto(index)

    def change_view(self, v):
        self.canvas.mode = v
        self.canvas.fit()

    def select(self, name):
        part = next((q for q in self.canvas.parts if q.name == name), None)
        self.canvas.selected = name if part else ""
        self.detail.setText(
            (
                part.name
                + "   /   "
                + part.evidence
                + "\n"
                + " × ".join(f"{x:.1f}" for x in part.mesh.extents)
                + " mm"
            )
            if part
            else "Select a component in the model."
        )
        self.canvas.update()

    def move(self, step):
        if 0 <= self.index + step < len(self.history):
            self.goto(self.index + step)

    def goto(self, i):
        self.index = i
        self.s = s = self.history[i]
        self.setWindowTitle(
            s.name
            + "    /    "
            + s.kind
            + (" *" if self.dirty else "")
            + "    —    Reconstruct"
        )
        self.versions.clear()
        self.versions.addItems(
            [f"Revision {j + 1:02}" for j in range(len(self.history))]
        )
        self.versions.setCurrentIndex(i)
        from .render import project_colors

        parts = assembly(s, self.scan)
        self.canvas.overlay, fit = comparison(s, parts, self.image, self.mask)
        self.canvas.parts = project_colors(s, parts, self.image, self.mask)
        self.tree.clear()
        groups = {}
        for a in parts:
            if a.group not in groups:
                groups[a.group] = QTreeWidgetItem(self.tree, [a.group])
                groups[a.group].setExpanded(True)
            item = (
                groups[a.group]
                if a.group == a.name
                else QTreeWidgetItem(groups[a.group], [a.name])
            )
            item.setData(0, Qt.UserRole, a.name)
        self.select(self.canvas.selected)
        scale = (
            "Reference • " + ", ".join(s.references)
            if s.references
            else "Assumed physical scale"
        )
        if s.kind == "Scan":
            scale = s.meta.get("scale_note", "Imported scale")
        score = f"Outline overlap   {fit:.1%}\n" if fit is not None else ""
        if "reprojection" in s.meta:
            score += f"Reprojection   {s.meta['reprojection']:.2f} px\n"
        self.report.setText(
            score
            + scale
            + "\n"
            + s.meta.get(
                "guidance",
                {
                    "House": "Capture both sides to verify depth and roof. Openings are generated.",
                    "Interior": "Room shell inferred. Measure two walls and ceiling height.",
                    "Relief": "Open relief. Back and depth unresolved.",
                    "Bottle": "Assumes circular cross sections. Measure the diameter.",
                }.get(s.kind, "Capture a side view to verify depth and supports."),
            )
        )
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.addWidget(label(" PARAMETERS    /    mm", True))
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        layout.addLayout(form)
        self.fields = {}
        for k, v in s.params.items():
            title = k.replace("_", " ").title() + {
                "angle": " (°)",
                "taper": " (%)",
                "shoulder": " (%)",
            }.get(k, "")
            field = number(
                v, -15 if k == "angle" else 0, 32 if k in COUNTS else 1e6, k in COUNTS
            )
            field.setValue(v)
            self.fields[k] = field
            form.addRow(title, field)
        layout.addWidget(label(" CONSTRAINTS", True))
        self.mode = selector(["Strict", "Adaptive", "Advisory"], s.mode)
        layout.addWidget(self.mode)
        self.texture = QCheckBox("Project photo colours")
        self.texture.setChecked(s.textured)
        if "projection_scale" in s.meta:
            layout.addWidget(self.texture)
        layout.addWidget(button("Apply changes", self.apply, True))
        self.notes = label("\n".join(s.solve()) or "Within geometric limits")
        layout.addWidget(self.notes)
        keys = [k for k in s.params if k not in UNITLESS]
        if keys:
            layout.addWidget(label(" CALIBRATION    /    mm", True))
            self.reference = selector(keys, keys[0])
            layout.addWidget(self.reference)
            self.measurement = number(s.params[keys[0]], 0.01, 1e6)
            self.reference.currentTextChanged.connect(
                lambda key: self.measurement.setValue(s.params[key])
            )
            layout.addWidget(self.measurement)
            layout.addWidget(button("Scale to measurement", self.calibrate))
        layout.addStretch()
        self.scroll.setWidget(widget)
        dims = np.ptp(np.vstack([a.mesh.bounds for a in parts]), axis=0)
        self.statusBar().showMessage(
            f"  {s.kind}    /    {len(parts)} parts    /    "
            + " × ".join(f"{n:.1f}" for n in dims)
            + " mm    /    "
            + scale
        )

    def commit(self, s):
        try:
            changes = s.solve()
            assembly(s, self.scan)
            self.history.append(s)
            self.dirty = True
            self.goto(len(self.history) - 1)
            if changes:
                self.notes.setText(
                    ("Adjusted\n" if s.mode == "Adaptive" else "Suggestions\n")
                    + "\n".join(changes)
                )
        except ValueError as e:
            QMessageBox.warning(self, "Review dimensions", str(e))

    def apply(self):
        s = deepcopy(self.s)
        for k, n in self.fields.items():
            if abs(s.params[k] - n.value()) > 0.000051:
                s.params[k] = n.value()
                s.references.pop(k, None)
        s.mode = self.mode.currentText()
        s.textured = self.texture.isChecked()
        self.commit(s)

    def calibrate(self):
        s = deepcopy(self.s)
        s.calibrate(self.reference.currentText(), self.measurement.value())
        self.commit(s)

    def paint_part(self, color=None):
        if not self.canvas.selected:
            return
        preset = color is not None
        if color is None:
            c = QColorDialog.getColor(parent=self)
            if not c.isValid():
                return
            color = c.name()
        s = deepcopy(self.s)
        if preset:
            s.materials[self.canvas.selected] = self.material.currentText()
        else:
            s.materials.pop(self.canvas.selected, None)
        s.colors[self.canvas.selected] = color
        self.commit(s)

    def hide_part(self):
        if self.canvas.selected:
            s = deepcopy(self.s)
            s.hidden.append(self.canvas.selected)
            self.commit(s)

    def restore(self):
        s = deepcopy(self.s)
        s.hidden = []
        self.commit(s)

    def save(self, new=False):
        path = self.path
        if not path or new:
            target = QFileDialog.getSaveFileName(
                self, "Save study", self.s.name + ".recon", "Reconstruct (*.recon)"
            )[0]
            if not target:
                return False
            path = Path(target).with_suffix(".recon")
        try:
            studies.save(
                path, self.history, self.index, self.image, self.mask, self.scan
            )
            self.path = path
            self.dirty = False
            self.goto(self.index)
            return True
        except Exception as e:
            QMessageBox.warning(self, "Save", str(e))
        return False

    def export(self):
        ext = self.formats.currentText().lower()
        target = QFileDialog.getSaveFileName(
            self, "Export", self.s.name + "." + ext, ext.upper() + " (*." + ext + ")"
        )[0]
        if not target:
            return
        try:
            studies.export(
                self.s,
                self.scan,
                Path(target).with_suffix("." + ext),
                self.image,
                self.mask,
            )
            self.statusBar().showMessage("Exported    /    " + target)
        except Exception as e:
            QMessageBox.warning(self, "Export", str(e))

    def closeEvent(self, event):
        if self.dirty:
            box = QMessageBox
            a = box.question(
                self,
                "Reconstruct",
                "Save this study?",
                box.Save | box.Discard | box.Cancel,
            )
            if a == box.Cancel or (a == box.Save and not self.save()):
                event.ignore()
