"""Exercise production import, edit and export paths on user-supplied photographs."""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

from reconstruct import draw, project, studies
from reconstruct.app import STYLE, Window
from reconstruct.workbench import Subject


def gallery(files, out):
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    w = Window()
    w.show()
    out.mkdir(parents=True, exist_ok=True)
    report = []
    for file in files:
        dialog = Subject(w, file)
        dialog.show()
        app.processEvents()
        kind = dialog.kind
        name = out / (kind + "-" + file.stem)
        dialog.grab().save(str(name) + "-input.png")
        dialog.run()
        kind, *data = dialog.result_data
        path = name.with_suffix(".recon")
        if kind == "Façade":
            m, flat = data
            project.save(path, [("Automatic reconstruction", m)], 0, dialog.img, flat)
            w.open(path)
            w.mode("Model")
            app.processEvents()
            w.grab().save(str(name) + ".png")
            draw.export(w.model, name.with_suffix(".glb"))
            draw.export(w.model, name.with_suffix(".pdf"))
            report.append(
                dict(
                    kind=kind,
                    image=file.name,
                    rows=m.floors,
                    bays=m.bays,
                    cells=len(m.observations),
                )
            )
        else:
            s, mask, scan = data
            studies.save(path, [s], 0, dialog.img, mask, scan)
            editor = w.open(path)
            app.processEvents()
            editor.grab().save(str(name) + ".png")
            if editor.canvas.overlay is not None:
                editor.views.setCurrentText("Fit error")
                app.processEvents()
                editor.grab().save(str(name) + "-overlay.png")
            studies.export(editor.s, editor.scan, name.with_suffix(".glb"))
            report.append(
                dict(
                    kind=kind,
                    image=file.name,
                    parts=len(editor.canvas.parts),
                    initial=s.meta.get("initial_iou"),
                    fit=s.meta.get("fit_iou"),
                )
            )
            editor.close()
        print(report[-1], flush=True)
    (out / "results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    gallery([Path(f) for f in sys.argv[1:]], Path("out/gallery"))
