import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from xml.etree import ElementTree

import ezdxf
import numpy as np
import trimesh
from pypdf import PdfReader
from PySide6.QtWidgets import QApplication

from reconstruct.draw import export
from reconstruct.model import demo
from reconstruct.solids import boxes

app = QApplication.instance() or QApplication([])


def test_drawings(tmp_path):
    m = demo()
    for ext in ["pdf", "svg", "dxf"]:
        export(m, tmp_path / ("sheet." + ext))
    page = PdfReader(tmp_path / "sheet.pdf").pages[0]
    assert abs(float(page.mediabox.width) * 25.4 / 72 - 420) < 1
    assert (
        ElementTree.parse(tmp_path / "sheet.svg").getroot().attrib["viewBox"]
        == "0 0 4200 2970"
    )
    doc = ezdxf.readfile(tmp_path / "sheet.dxf")
    assert not doc.audit().errors and doc.units == 4
    assert sorted(d.get_measurement() for d in doc.modelspace().query("DIMENSION")) == [
        3000,
        21000,
        36000,
    ]


def test_solids(tmp_path):
    m = demo()
    m.floors = 3
    for v in boxes(m):
        assert min(v.size) > 0
    for ext, axes, scale in [
        ("obj", [0, 1, 2], 1),
        ("glb", [0, 2, 1], 1),
        ("stl", [0, 1, 2], 1000),
    ]:
        path = tmp_path / ("study." + ext)
        export(m, path)
        mesh = trimesh.load_scene(path, process=False)
        assert np.allclose(mesh.extents[axes], np.array([21, 13.22, 9]) * scale)
        assert all(g.volume > 0 for g in mesh.geometry.values())


def test_photo_history(tmp_path):
    from reconstruct import project
    from reconstruct.vision import analyze, combine
    from tests.test_engine import scene

    a, points = scene()
    b, other = scene(seed=22)
    m, flat = analyze(a, points, 18, 27)
    second, _ = analyze(b, other, 18, 27)
    merged = combine(m, second)
    assert merged.metadata["additional_views"][0]["agreement"] >= 50
    path = tmp_path / "wall.recon"
    project.save(path, [("Initial", m), ("Combined", merged)], 1, a, flat)
    history, i, raw, rect = project.load(path)
    assert i == 1 and np.array_equal(raw, a) and np.array_equal(rect, flat)
    assert history[1][1].matched and history[1][1].references == {
        "width": 18,
        "height": 27,
    }
    assert not history[0][1].metadata
