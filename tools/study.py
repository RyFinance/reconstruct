"""Generate a local demonstration from a full-frame planar photograph."""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

from reconstruct import draw, project
from reconstruct.app import STYLE, Window
from reconstruct.vision import analyze, photo


def run(path, out):
    app = QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    w = Window()
    w.show()
    out.mkdir(exist_ok=True, parents=True)
    img, info = photo(path)
    h, b = img.shape[:2]
    m, flat = analyze(img, [[0, 0], [b - 1, 0], [b - 1, h - 1], [0, h - 1]])
    m.metadata = info
    m.name = path.stem
    m.validate()
    target = out / (m.name + ".recon")
    project.save(target, [("Photo reconstruction", m)], 0, img, flat)
    w.open(target)
    for mode in ["Source", "Model", "Elevation", "Evidence", "Plan"]:
        w.mode(mode)
        app.processEvents()
        w.grab().save(str(out / (mode + ".png")))
    for ext in ["pdf", "dxf", "glb", "svg", "obj", "stl", "json"]:
        draw.export(w.model, target.with_suffix("." + ext))
    print(m.name, m.floors, m.bays, len(m.observations), m.module)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
