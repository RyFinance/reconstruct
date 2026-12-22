"""Shared drawing coordinates are metres, +Z up. Paper space is millimetres."""

import itertools
import json

from .model import address, divisions
from .solids import export_mesh


def elevation(m):
    def rect(layer, x, z, w, h):
        return layer, [(x, z), (x + w, z), (x + w, z + h), (x, z + h), (x, z)]

    yield rect("Outline", 0, 0, m.width, m.height)
    for i in range(1, m.floors):
        yield "Levels", [(0, i * m.storey), (m.width, i * m.storey)]
    for f, _b, v, x, z in m.cells():
        yield rect(v.kind.title(), x, z, v.w, v.h)
        t = min(0.055, v.w * 0.12, v.h * 0.12)
        if v.kind == "window":
            yield rect("Frames", x + t, z + t, v.w - 2 * t, v.h - 2 * t)
            cols, rows = divisions(v)
            for col in cols:
                yield "Frames", [(x + col, z + t), (x + col, z + v.h - t)]
            for row in rows:
                yield "Frames", [(x + t, z + row), (x + v.w - t, z + row)]
        else:
            yield "Frames", [(x, z), (x + v.w, z + v.h), (x, z + v.h)]
        if v.balcony:
            y = f * m.storey
            yield rect("Balcony", x, y, v.w, 1.065)
            yield "Balcony", [(x, y + 0.14), (x + v.w, y + 0.14)]


def plan(m, variant=0):
    w, d = m.width, m.depth
    yield "Outline", [(0, 0), (w, 0), (w, d), (0, d), (0, 0)]
    hall = min(2, d * 0.2)
    low = (d - hall) / 2 if not variant else d - hall
    yield "Levels", [(0, low), (w, low)]
    if not variant:
        yield "Levels", [(0, low + hall), (w, low + hall)]
    step = 2 if not variant else 3
    for i in range(step, m.bays, step):
        x = (m.x(i - 1) + m.x(i)) / 2
        yield "Frames", [(x, 0), (x, low)]
        if not variant:
            yield "Frames", [(x, low + hall), (x, d)]
    for f, _b, v, x, _z in m.cells():
        if f == min(1, m.floors - 1):
            yield v.kind.title(), [(x, 0), (x + v.w, 0)]


WEIGHTS = {
    "Outline": 0.50,
    "Levels": 0.13,
    "Window": 0.25,
    "Door": 0.35,
    "Frames": 0.13,
    "Balcony": 0.30,
    "Dimensions": 0.18,
}


def dimension(v, imperial=False):
    if not imperial:
        return f"{v:,.2f} m"
    feet, inches = divmod(round(v / 0.0254), 12)
    return f"{feet}' {inches}\""


def note(m):
    return (
        "Reference: " + ", ".join(f"{k} {v:.2f} m" for k, v in m.references.items())
        if m.references
        else "Assumed scale"
    ) + "   /   Concept only • not surveyed"


def dxf(m, path):
    import ezdxf

    doc = ezdxf.new("R2010", setup=True, units=ezdxf.units.MM)
    space = doc.modelspace()
    for layer, weight in WEIGHTS.items():
        doc.layers.add(layer, lineweight=round(100 * weight))
    for layer, pts in elevation(m):
        space.add_lwpolyline(
            [(1000 * x, 1000 * y) for x, y in pts], dxfattribs={"layer": layer}
        )
    w, h = m.width * 1000, m.height * 1000
    s = max(w, h) / 180
    for base, p1, p2, angle in [
        ((0, -6 * s), (0, 0), (w, 0), 0),
        ((-6 * s, 0), (0, 0), (0, h), 90),
        ((w + 6 * s, 0), (w, 0), (w, m.storey * 1000), 90),
    ]:
        space.add_linear_dim(
            base=base,
            p1=p1,
            p2=p2,
            angle=angle,
            dimstyle="EZDXF",
            override={"dimtxt": s, "dimasz": s * 0.8, "dimgap": s * 0.3, "dimdec": 0},
            dxfattribs={"layer": "Dimensions"},
        ).render()
    space.add_text(
        m.name + "  /  A-201   FRONT ELEVATION   /   mm", height=s * 1.6
    ).set_placement((0, h + s * 6))
    space.add_text(note(m), height=s).set_placement((0, -s * 12))
    doc.set_modelspace_vport(height=max(w, h) * 1.35, center=(w / 2, h / 2))
    doc.saveas(path)


def sheet(m, path, imperial=False, scale=0):
    from PySide6.QtCore import QMarginsF, QPointF, QRect, QSize
    from PySide6.QtGui import (
        QColor,
        QFont,
        QPageLayout,
        QPageSize,
        QPainter,
        QPdfWriter,
        QPen,
    )
    from PySide6.QtSvg import QSvgGenerator

    # A3 landscape at 10 painter units per millimetre.
    if path.suffix == ".pdf":
        device = QPdfWriter(str(path))
        device.setResolution(254)
        device.setPageLayout(
            QPageLayout(
                QPageSize(QPageSize.A3), QPageLayout.Landscape, QMarginsF(0, 0, 0, 0)
            )
        )
    else:
        device = QSvgGenerator()
        device.setFileName(str(path))
        device.setResolution(254)
        device.setSize(QSize(4200, 2970))
        device.setViewBox(QRect(0, 0, 4200, 2970))
    minimum = max(m.width * 1000 / 265, m.height * 1000 / 212)
    if not scale:
        scale = next(
            x
            for x in [
                25,
                50,
                75,
                100,
                150,
                200,
                250,
                300,
                400,
                500,
                750,
                1000,
                2000,
                5000,
                20000,
            ]
            if x >= minimum
        )
    if scale < minimum:
        raise ValueError(
            "Scale too large for A3. Use Auto or increase the denominator."
        )
    p = QPainter(device)
    if not p.isActive():
        raise OSError("Could not write sheet")

    def line(x, y, a, b, t=0.18, color="#242c30"):
        p.setPen(QPen(QColor(color), t * 10))
        p.drawLine(QPointF(x, y), QPointF(a, b))

    def label(x, y, text, size=32, bold=False):
        font = QFont("Helvetica Neue")
        font.setPixelSize(size)
        font.setBold(bold)
        p.setFont(font)
        p.setPen(QColor("#1f272a"))
        p.drawText(QPointF(x, y), text)

    try:
        p.fillRect(0, 0, 4200, 2970, QColor("white"))
        for y in (90, 2880):
            line(90, y, 4110, y, 0.45)
        for x in (90, 3220, 4110):
            line(x, 90, x, 2880, 0.45)
        label(180, 225, "01     /     FRONT ELEVATION", 40, True)
        label(180, 2780, note(m), 31)
        k = 10000 / scale
        left, base = 1590 - m.width * k / 2, 1440 + m.height * k / 2
        right, top = left + m.width * k, base - m.height * k
        for layer, pts in elevation(m):
            for (x, z), (a, b) in itertools.pairwise(pts):
                line(
                    left + x * k,
                    base - z * k,
                    left + a * k,
                    base - b * k,
                    WEIGHTS[layer],
                    "#969ea1" if layer == "Levels" else "#21292e",
                )
        for x in (left, right):
            line(x, base + 20, x, base + 130)
            line(x - 11, base + 111, x + 11, base + 89, 0.35)
        line(left, base + 100, right, base + 100)
        label((left + right) / 2 - 65, base + 83, dimension(m.width, imperial))
        for y in (top, base):
            line(right + 20, y, right + 130, y)
            line(right + 89, y + 11, right + 111, y - 11, 0.35)
        line(right + 100, top, right + 100, base)
        p.save()
        p.translate(right + 85, 1500)
        p.rotate(-90)
        label(0, 0, dimension(m.height, imperial))
        p.restore()
        for i in range(0, m.floors + 1, max(1, int(70 / (k * m.storey)))):
            y = base - i * m.storey * k
            line(left - 55, y, left - 10, y)
            label(left - 148, y + 9, f"L{i + 1:02d}" if i < m.floors else "RF", 24)
        label(3300, 225, "RECONSTRUCT", 54, True)
        label(3300, 304, "ARCHITECTURAL STUDY", 28)
        for y in [390, 820, 1530, 2370, 2630]:
            line(3220, y, 4110, y, 0.3)
        label(3300, 498, "PROJECT", 26)
        label(3300, 604, m.name[:24], 40, True)
        label(3300, 705, m.finish + "   /   " + str(m.floors) + " levels", 31)
        label(3300, 927, "TYPICAL MODULE", 28, True)
        for i, (key, v) in enumerate(
            [
                ("Floor", m.storey),
                ("Opening W", m.module.w),
                ("Opening H", m.module.h),
                ("Sill", m.module.sill),
            ]
        ):
            label(3300, 1050 + i * 110, key, 31)
            label(3750, 1050 + i * 110, dimension(v, imperial), 31)
        label(3300, 1640, "EVIDENCE", 28, True)
        from collections import Counter

        counts = Counter(
            m.evidence(f, b)[0] for f in range(m.floors) for b in range(m.bays)
        )
        for i, key in enumerate(["Observed", "Generated", "Edited", "Unresolved"]):
            label(3300, 1750 + i * 95, key, 31)
            label(3890, 1750 + i * 95, str(counts[key]), 31)
        label(3300, 2220, f"{len(m.violations())} proportion warnings", 30)
        label(3300, 2300, "Depth and returns inferred", 30)
        label(3300, 2475, "A3     /     1 : " + str(scale), 36, True)
        label(3300, 2564, "Concept elevation", 32)
        label(3300, 2800, "A-201", 88, True)
    finally:
        p.end()


def dreambuilt(m):
    levels = []
    for i in range(m.floors):
        levels.append(
            {
                "name": f"L{i + 1:02d}",
                "floor_z": i * m.storey / 0.3048,
                "ceiling": (m.storey - 0.25) / 0.3048,
                "floor_depth": 0.25 / 0.3048,
                "rooms": [],
                "openings": [],
            }
        )
    for f, b, v, x, _z in m.cells():
        levels[f]["openings"].append(
            {
                "kind": v.kind,
                "face": "S",
                "start": x / 0.3048,
                "width": v.w / 0.3048,
                "height": v.h / 0.3048,
                "sill": v.sill / 0.3048,
                "mark": address(f, b),
                "operation": "fixed" if v.kind == "window" else "swing",
            }
        )
    return {
        "name": m.name,
        "style": "modern",
        "levels": levels,
        "notes": [note(m), "Facade only. No rooms or roofs inferred."],
    }


def export(m, path, imperial=False, scale=0):
    m.validate()
    match path.suffix:
        case ".step" | ".ifc":
            from .exchange import ifc, step
            (step if path.suffix==".step" else ifc)(m,path)
        case ".dxf":
            dxf(m, path)
        case ".pdf" | ".svg":
            sheet(m, path, imperial, scale)
        case ".json":
            path.write_text(json.dumps(dreambuilt(m), indent=2))
        case ".obj" | ".stl" | ".glb":
            export_mesh(m, path)
        case _:
            raise ValueError("Unknown export format")
