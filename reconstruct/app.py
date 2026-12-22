import sys
from copy import deepcopy
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import draw, project
from .dialogs import Capture, RuleEditor, button, number
from .model import address, demo
from .solids import FINISHES
from .viewport import View, qimage

STYLE = """
QWidget { background:#262a2e; color:#e1e4e7; font:12px 'Helvetica Neue'; }
QMainWindow, QSplitter::handle, QMainWindow::separator { background:#15181b; }
QPushButton,QLineEdit,QComboBox,QAbstractSpinBox { background:#34393e; border:1px solid #42484e; padding:5px 8px; border-radius:3px; }
QAbstractSpinBox QLineEdit {border:0;padding:0;background:#34393e;}
QPushButton:hover {background:#444c51;}
QPushButton:pressed,QPushButton:checked {color:white;background:#53626c;border-color:#6a7d89;}
QPushButton:disabled {color:#727b81;}
QPushButton#primary {background:#f5af64;color:#191c1e; font-weight:600; border-color:#e7ac70;}
QPushButton#primary:hover {background:#ffc383;}
QLabel#heading,QDockWidget::title {background:#30353a;color:#bdc6cb; padding:7px; font: bold 11px 'Menlo';}
QTreeWidget,QListWidget,QScrollArea {border:0;}
QTreeWidget::item,QListWidget::item {height:25px;}
QTreeWidget::item:selected,QListWidget::item:selected {background:#43525b;color:white;}
QStatusBar {color:#c6ced1;}
QScrollBar:vertical {width:9px;background:#24282c;}
QScrollBar::handle:vertical {background:#4e565c; min-height:20px; border-radius:4px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
QToolTip {color:#202529;background:#f6f6f3;}
"""


def heading(s):
    label = QLabel(s)
    label.setObjectName("heading")
    return label


def combo(items, current=None):
    c = QComboBox()
    c.addItems(list(items))
    if current:
        c.setCurrentText(current)
    return c


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.resize(1350, 870)
        self.editors = []
        self.setMinimumSize(1060, 660)
        self.view = View()
        self.view.selected.connect(self.select)
        center = QWidget()
        col = QVBoxLayout(center)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        self.setCentralWidget(center)
        bar = QHBoxLayout()
        bar.setContentsMargins(9, 7, 9, 7)
        self.views = {}
        self.group = QButtonGroup(self)
        for name in ["Model", "Elevation", "Source", "Evidence", "Plan", "Revision"]:
            b = button(name, lambda n=name: self.mode(n))
            self.group.addButton(b)
            b.setCheckable(True)
            self.views[name] = b
            bar.addWidget(b)
        self.views["Model"].setChecked(True)
        bar.addStretch()
        self.switch = button("Perspective", self.toggle)
        bar.addWidget(self.switch)
        bar.addWidget(button("Fit", self.view.fit))
        col.addLayout(bar)
        col.addWidget(self.view, 1)
        self.command = QLineEdit()
        self.command.setPlaceholderText(
            "Command    /    floors 14    •    width 21    •    select 1 4    •    fit    •    help"
        )
        self.command.returnPressed.connect(self.execute)
        col.addWidget(self.command)
        title = QWidget()
        row = QHBoxLayout(title)
        row.setContentsMargins(12, 9, 12, 9)
        row.addWidget(heading(" R   /   RECONSTRUCT "))
        for name, fn in [
            ("Import photo", self.capture),
            ("Scan", self.scan),
            ("Open", self.open),
            ("Save", self.save),
            ("Save as", lambda: self.save(True)),
            ("Undo", lambda: self.move(-1)),
            ("Redo", lambda: self.move(1)),
            ("Rules", self.rules),
        ]:
            row.addWidget(button(name, fn, name == "Import photo"))
        self.reframe = button("Reframe", lambda: self.capture(True))
        row.addWidget(self.reframe)
        self.add_view = button("+ View", self.combine)
        row.addWidget(self.add_view)
        row.addStretch()
        self.units = combo(["Metric", "Imperial"])
        self.units.currentIndexChanged.connect(self.unit_change)
        row.addWidget(self.units)
        self.scale = combo(
            ["Auto", "50", "100", "150", "200", "250", "500", "1000", "2000"]
        )
        self.scale.setToolTip("Drawing scale denominator on A3")
        row.addWidget(self.scale)
        self.fmt = combo(["DXF", "PDF", "SVG", "GLB", "OBJ", "STL", "STEP", "IFC", "Dreambuilt JSON"])
        row.addWidget(self.fmt)
        row.addWidget(button("Export", self.export))
        self.setMenuWidget(title)
        left = QSplitter(Qt.Vertical)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.itemClicked.connect(self.choose)
        left.addWidget(self.tree)
        rev = QWidget()
        layout = QVBoxLayout(rev)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(heading(" PROJECT HISTORY"))
        self.list = QListWidget()
        self.list.itemClicked.connect(lambda it: self.goto(self.list.row(it)))
        layout.addWidget(self.list)
        layout.addWidget(button("Restore as new revision", self.restore))
        left.addWidget(rev)
        left.setSizes([550, 180])
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        for side, title, widget, width in [
            (Qt.LeftDockWidgetArea, " NAVIGATOR", left, 190),
            (Qt.RightDockWidgetArea, " PROPERTIES     /     m", self.scroll, 270),
        ]:
            dock = QDockWidget(title, self)
            dock.setFeatures(
                QDockWidget.DockWidgetFloatable | QDockWidget.DockWidgetMovable
            )
            dock.setWidget(widget)
            dock.setMinimumWidth(width)
            self.addDockWidget(side, dock)
        for key, fn in [
            ("Ctrl+O", self.open),
            ("Ctrl+I", self.capture),
            ("Ctrl+S", self.save),
            ("Ctrl+Z", lambda: self.move(-1)),
            ("Ctrl+Shift+Z", lambda: self.move(1)),
            ("Ctrl+E", self.export),
            ("Escape", lambda: self.select(-1, -1)),
        ]:
            QShortcut(QKeySequence(key), self, activated=fn)
        self.load_state([("Parametric demo", demo())], 0, None, None, None)

    def load_state(self, history, index, image, flat, path):
        self.path, self.dirty, self.history, self.source, self.flat = (
            path,
            False,
            history,
            image,
            flat,
        )
        self.view.flat = qimage(flat) if flat is not None else None
        self.reframe.setEnabled(image is not None)
        self.views["Source"].setEnabled(flat is not None)
        self.view.selection = None
        self.goto(index)
        self.mode("Source" if image is not None else "Model")

    def mode(self, name):
        self.view.mode = name
        self.views[name].setChecked(True)
        self.switch.setVisible(name in ("Plan", "Model"))
        self.switch.setText(
            ("Variant B" if not self.view.variant else "Variant A")
            if name == "Plan"
            else ("Parallel" if self.view.perspective else "Perspective")
        )
        self.view.fit()

    def toggle(self):
        if self.view.mode == "Plan":
            self.view.variant = 1 - self.view.variant
        else:
            self.view.perspective = not self.view.perspective
        self.mode(self.view.mode)

    def unit_change(self, i):
        self.view.imperial = bool(i)
        self.view.update()
        self.status()

    def execute(self):
        words = self.command.text().lower().split()
        self.command.clear()
        if not words:
            return
        cmd = words[0]
        try:
            if cmd == "select":
                f, b = map(int, words[1:])
                if not (1 <= f <= self.model.floors and 1 <= b <= self.model.bays):
                    raise ValueError("Cell outside grid")
                self.select(f - 1, b - 1)
            elif cmd in ("floors", "bays", "width", "depth", "storey"):
                m = deepcopy(self.model)
                setattr(m, cmd, (int if cmd in ("floors", "bays") else float)(words[1]))
                self.commit(m, cmd.title() + " " + words[1])
            elif cmd == "fit":
                self.view.fit()
            else:
                QMessageBox.information(
                    self,
                    "Commands",
                    "floors N  ·  bays N  ·  width m  ·  depth m  ·  storey m\nselect LEVEL BAY  ·  fit\n\nDrag to orbit, right drag to pan, wheel to zoom. Click an opening to edit. Escape returns to building properties.",
                )
        except Exception as e:
            self.warn(e)

    def status(self):
        m = self.model
        self.setWindowTitle(
            m.name + (" *" if self.dirty else "") + "   —   Reconstruct"
        )
        size = " × ".join(
            draw.dimension(v, self.view.imperial) for v in (m.width, m.depth, m.height)
        )
        self.statusBar().showMessage(
            f"  {m.name}    /    {size}    /    {m.floors} levels    /    {m.bays} bays    /    {draw.note(m)}    /    {len(m.violations())} warnings"
        )

    def goto(self, i):
        self.index = i
        self.model = self.view.model = m = self.history[i][1]
        self.view.ref = self.history[i - 1][1] if i else None
        self.add_view.setEnabled(m.matched and bool(m.observations))
        self.views["Revision"].setEnabled(bool(i))
        if not i and self.view.mode == "Revision":
            self.mode("Elevation")
        self.list.clear()
        for j, (name, _) in enumerate(self.history):
            self.list.addItem(f"  {j + 1:02d}    {name}")
        self.list.setCurrentRow(i)
        self.tree.clear()
        root = QTreeWidgetItem(self.tree, [m.name])
        root.setExpanded(True)
        QTreeWidgetItem(root, ["Façade   /   shared module"])
        for f in reversed(range(m.floors)):
            group = QTreeWidgetItem(
                root, [f"L{f + 1:02d}    /    {f * m.storey:.2f} m"]
            )
            for b in range(m.bays):
                item = QTreeWidgetItem(
                    group, [f"{b + 1:02d}    {m.at(f, b).kind.title()}"]
                )
                item.setData(0, Qt.UserRole, (f, b))
        sel = self.view.selection
        if sel and (sel[0] >= m.floors or sel[1] >= m.bays):
            self.view.selection = None
        self.properties()
        self.status()
        self.view.update()

    def move(self, d):
        if 0 <= self.index + d < len(self.history):
            self.goto(self.index + d)

    def restore(self):
        if self.index != len(self.history) - 1:
            self.commit(deepcopy(self.model), f"Restored {self.index + 1:02d}")

    def choose(self, item):
        self.select(*(item.data(0, Qt.UserRole) or (-1, -1)))

    def select(self, f, b):
        self.view.selection = (f, b) if f >= 0 else None
        self.properties()
        self.view.update()

    def commit(self, m, label):
        if self.model.width != m.width:
            m.references.pop("width", None)
        if self.model.height != m.height:
            m.references.pop("height", None)
        try:
            changes = m.adapt()
            m.validate()
        except ValueError as e:
            self.warn(e)
            return
        if self.index != len(self.history) - 1:
            label += f"  ← {self.index + 1:02d}"
        self.history.append((label, m))
        self.dirty = True
        self.goto(len(self.history) - 1)
        if changes:
            self.statusBar().showMessage(
                "Adaptive    /    " + "    •    ".join(changes[:5])
            )

    def properties(self):
        widget = QWidget()
        main = QVBoxLayout(widget)
        main.setSpacing(7)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(5)
        main.addLayout(form)
        m = self.model
        sel = self.view.selection
        fields = {}

        def field(key, label, v, lo=0, hi=1000, integer=False):
            fields[key] = number(v, lo, hi, integer)
            form.addRow(label, fields[key])

        if not sel:
            form.addRow(heading("01    MASSING"))
            name = QLineEdit(m.name)
            form.addRow("Study", name)
            field("floors", "Levels", m.floors, 1, 120, True)
            field("bays", "Bays", m.bays, 1, 80, True)
            field("width", "Width", m.width, 0.2)
            field("storey", "Floor height", m.storey, 0.3, 30)
            field("depth", "Depth • inferred", m.depth, 0.5, 500)
            finish = combo(FINISHES, m.finish)
            form.addRow("Finish", finish)
            form.addRow(heading("02    SHARED WINDOW"))
            v = m.module
        else:
            f, b = sel
            key = address(f, b)
            form.addRow(button("‹    Building properties", lambda: self.select(-1, -1)))
            form.addRow(heading("OPENING    /    " + key))
            state, q = m.evidence(f, b)
            form.addRow(
                QLabel(state + (f"   /   image fit {q:.2f}" if q is not None else ""))
            )
            v = m.at(f, b)
            kind = combo(["window", "door", "empty"], v.kind)
            form.addRow("Type", kind)
        field("w", "Width", v.w, 0.1)
        field("h", "Height", v.h, 0.1)
        field("sill", "Sill", v.sill)
        field("panes", "Pane columns", v.panes, 1, 10, True)
        field("transoms", "Crossbars", v.transoms, 0, 9, True)
        if sel:
            field("dx", "Offset X", v.dx, -1000)
            field("leaf", "Leaf (mm)", v.leaf * 1000, 5, 180)
            fields["leaf"].setEnabled(v.kind == "door")

            def change(k):
                fields["leaf"].setEnabled(k == "door")
                if k == "door":
                    fields["w"].setValue(0.9)
                    fields["h"].setValue(2.1)
                    fields["sill"].setValue(0)
                elif k == "window":
                    for attr in ("w", "h", "sill"):
                        fields[attr].setValue(getattr(m.module, attr))

            kind.currentTextChanged.connect(change)
        field("balcony", "Balcony depth", v.balcony, 0, 10)
        if not sel:
            field("balconies", "Every N bays", m.balconies, 0, 80, True)
            fields["balconies"].setSpecialValueText("All")
            infill = QCheckBox("Fill unresolved cells")
            infill.setChecked(m.infill)
            if m.source_grid:
                main.addWidget(infill)
        exception = QCheckBox(
            "Allow ratio exception" if sel else "Allow module exceptions"
        )
        exception.setChecked(v.exception)
        main.addWidget(exception)

        def apply():
            candidate = deepcopy(m)

            def val(k):
                return fields[k].value()

            part = deepcopy(v)
            for k in ("w", "h", "sill", "balcony", "panes", "transoms"):
                setattr(part, k, val(k))
            part.exception = exception.isChecked()
            if sel:
                part.kind = kind.currentText()
                part.dx = val("dx")
                part.leaf = val("leaf") / 1000
                candidate.edits[key] = part
            else:
                for attr in ("width", "storey", "depth", "floors", "bays", "balconies"):
                    setattr(candidate, attr, val(attr))
                candidate.name = name.text().strip() or "Study"
                candidate.finish = finish.currentText()
                candidate.module = part
                candidate.infill = infill.isChecked()
            self.commit(candidate, "Edit " + key if sel else "Building edit")

        main.addWidget(button("Apply changes", apply, True))
        if sel and key in m.edits:

            def reset():
                candidate = deepcopy(m)
                del candidate.edits[key]
                self.commit(candidate, "Reset " + key)

            main.addWidget(button("Reset instance", reset))
        warnings = m.violations()
        main.addWidget(
            heading(
                "PROPORTIONS    /    "
                + (
                    "ADAPTIVE"
                    if m.rules.adaptive
                    else "STRICT"
                    if m.rules.strict
                    else "ADVISORY"
                )
            )
        )
        text = "\n".join(
            k + "   " + ", ".join(msg) for k, msg in list(warnings.items())[:5]
        )
        info = QLabel(text or "Within project limits")
        info.setWordWrap(True)
        info.setStyleSheet("color:" + ("#fab478" if text else "#a9c8bd"))
        main.addWidget(info)
        hint = QLabel(
            "Drag to orbit • Right drag to pan\nScroll to zoom • Click to select"
            if not sel
            else "Esc returns to the shared module.\nAn edit overrides this whole cell."
        )
        hint.setStyleSheet("color:#a4adb4")
        main.addStretch()
        main.addWidget(hint)
        self.scroll.setWidget(widget)

    def warn(self, e):
        QMessageBox.warning(self, "Reconstruct", str(e))

    def rules(self):
        dlg = RuleEditor(self, self.model)
        if dlg.exec():
            m = deepcopy(self.model)
            m.rules.strict = dlg.mode.currentText() != "Advisory"
            m.rules.adaptive = dlg.mode.currentText() == "Adaptive"
            for key, vals in dlg.fields.items():
                setattr(m.rules, key, tuple(n.value() for n in vals))
            self.commit(m, "Proportion rules")

    def safe(self):
        if not self.dirty:
            return True
        box = QMessageBox
        result = box.question(
            self,
            "Save project",
            "Save your current revisions?",
            box.Save | box.Discard | box.Cancel,
        )
        return result == box.Discard or (result == box.Save and self.save())

    def combine(self):
        from .vision import combine

        path = QFileDialog.getOpenFileName(
            self,
            "Same wall from another angle",
            "",
            "Photographs (*.jpeg *.jpg *.png *.heic *.heif)",
        )[0]
        if not path:
            return
        try:
            dialog = Capture(self, path)
            dialog.setWindowTitle(
                "Match the same four façade corners • shared dimensions"
            )
            dialog.manual.hide()
            for key, v in [("Width", self.model.width), ("Height", self.model.height)]:
                dialog.fields[key].setValue(v)
                dialog.fields[key].setEnabled(False)
            if dialog.exec():
                m = combine(self.model, dialog.model)
                n = m.metadata["additional_views"][-1]["agreement"]
                self.commit(m, f"View • {n} agreements")
        except Exception as exc:
            self.warn(exc)

    def scan(self):
        from PySide6.QtWidgets import QInputDialog

        from .scan import import_scan

        files = QFileDialog.getOpenFileNames(
            self,
            "2–12 overlapping photos in order • one depth set, video or mesh",
            "",
            "Scan (*.rscan *.jpg *.jpeg *.png *.heic *.heif *.mp4 *.mov *.avi *.m4v *.ply *.glb *.obj *.stl)",
        )[0]
        if not files:
            return
        baseline = 0
        if len(files) >= 2:
            baseline, ok = QInputDialog.getDouble(
                self,
                "Camera separation",
                "Distance between the first two camera positions in mm (zero for relative scale)",
                0,
                0,
                1000000,
                2,
            )
            if not ok:
                return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            model, image, mesh = import_scan([Path(p) for p in files], baseline)
            self.show_study([model], 0, image, None, mesh)
        except Exception as exc:
            self.warn(exc)
        finally:
            QApplication.restoreOverrideCursor()

    def show_study(self, *args):
        from .workbench import Editor

        editor = Editor(*args)
        self.editors.append(editor)
        editor.destroyed.connect(
            lambda: self.editors.remove(editor) if editor in self.editors else None
        )
        editor.show()
        return editor

    def import_photo(self, path):
        from .workbench import Subject

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            dialog = Subject(self, path)
        finally:
            QApplication.restoreOverrideCursor()
        if not dialog.exec():
            return
        kind, *data = dialog.result_data
        if kind == "Manual":
            return self.capture(manual_path=path)
        if kind == "Façade":
            if not self.safe():
                return
            model, flat = data
            self.load_state(
                [("Automatic reconstruction", model)], 0, dialog.img, flat, None
            )
            self.dirty = True
            self.status()
            return
        model, mask, scan = data
        return self.show_study([model], 0, dialog.img, mask, scan)

    def capture(self, again=False, manual_path=None):
        path = manual_path
        if not again and not manual_path:
            path = QFileDialog.getOpenFileName(
                self,
                "Import photo",
                "",
                "Photographs (*.jpeg *.jpg *.png *.heic *.heif)",
            )[0]
            if not path:
                return
        try:
            if path and not manual_path:
                return self.import_photo(path)
            dialog = Capture(self, path)
            if dialog.exec() and self.safe():
                self.load_state(
                    [("Reconstruction", dialog.model)],
                    0,
                    dialog.image,
                    dialog.flat,
                    None,
                )
                self.dirty = True
                self.status()
        except Exception as exc:
            self.warn(exc)

    def save(self, new=False):
        path = self.path
        if not path or new:
            name = QFileDialog.getSaveFileName(
                self,
                "Save project",
                self.model.name + ".recon",
                "Reconstruct (*.recon)",
            )[0]
            if not name:
                return False
            path = Path(name).with_suffix(".recon")
        try:
            project.save(path, self.history, self.index, self.source, self.flat)
            self.path, self.dirty = path, False
            self.status()
            return True
        except Exception as e:
            self.warn(e)
        return False

    def open(self, path=None):
        if not path:
            path = QFileDialog.getOpenFileName(
                self, "Open project", "", "Reconstruct (*.recon)"
            )[0]
        if path:
            try:
                from zipfile import ZipFile

                from . import studies

                with ZipFile(path) as z:
                    is_study = "study.json" in z.namelist()
                if is_study:
                    return self.show_study(*studies.load(Path(path)), Path(path))
                if self.safe():
                    self.load_state(*project.load(Path(path)), Path(path))
            except Exception as e:
                self.warn(e)

    def export(self):
        ext = self.fmt.currentText().lower().split()[-1]
        name = QFileDialog.getSaveFileName(
            self,
            "Export",
            self.model.name + "." + ext,
            ext.upper() + " (*." + ext + ")",
        )[0]
        if not name:
            return
        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            draw.export(
                self.model,
                Path(name).with_suffix("." + ext),
                self.view.imperial,
                int(self.scale.currentText()) if self.scale.currentIndex() else 0,
            )
            self.statusBar().showMessage("Exported    /    " + name)
        except Exception as e:
            self.warn(e)
        finally:
            QApplication.restoreOverrideCursor()

    def closeEvent(self, e):
        if not self.safe():
            e.ignore()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Reconstruct")
    icon = Path.home() / "Applications/Reconstruct.app/Contents/Resources/Tower.icns"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = Window()
    window.show()
    if len(sys.argv) > 1 and sys.argv[1].endswith(".recon"):
        window.open(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
