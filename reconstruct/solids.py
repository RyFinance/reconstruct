"""Decompose the envelope into non-overlapping boxes, retaining actual openings."""

from dataclasses import dataclass

from .model import address, divisions

FINISHES = {
    "Limestone": "#dfd8c9",
    "Concrete": "#b9bdbd",
    "Terracotta": "#bd795e",
    "Slate": "#68747b",
}
MATERIALS = {
    "Glass": "#426374",
    "Trim": "#273338",
    "Slab": "#d5d5cf",
    "Door": "#915d41",
    "Rail": "#677e85",
    "Roof": "#858f92",
}


@dataclass(frozen=True)
class Box:
    owner: str
    part: str
    material: str
    pos: tuple
    size: tuple


def boxes(m):
    m.validate()
    W, D, H = m.width, m.depth, m.height
    # Backing volume and 180 mm façade layer. +Y points into building.
    yield Box("Mass", "Backing", "Wall", (0, 0.18, 0), (W, D - 0.18, H))
    rows = [[] for _ in range(m.floors)]
    for f, b, v, x, z in m.cells():
        rows[f].append((x, b, v, z))
    for f, row in enumerate(rows):
        floor = f * m.storey
        label = f"L{f + 1:02d}"
        last = 0
        for x, b, v, z in sorted(row):
            k = address(f, b)
            w, h = v.w, v.h
            yield Box(
                label, "Pier", "Wall", (last, 0, floor), (x - last, 0.18, m.storey)
            )
            if v.sill > 1e-7:
                yield Box(k, "Apron", "Wall", (x, 0, floor), (w, 0.18, v.sill))
            yield Box(
                k, "Head", "Wall", (x, 0, z + h), (w, 0.18, m.storey - h - v.sill)
            )
            last = x + w
            t = min(0.055, w * 0.12, h * 0.12)
            door = v.kind == "door"
            for side in [0, w - t]:
                yield Box(k, "Jamb", "Trim", (x + side, 0.045, z), (t, 0.135, h))
            for level in [h - t] if door else [0, h - t]:
                yield Box(
                    k, "Frame", "Trim", (x + t, 0.045, z + level), (w - 2 * t, 0.135, t)
                )
            if door:
                if v.leaf > 0.18:
                    raise ValueError("Leaf exceeds façade layer")
                yield Box(
                    k,
                    "Leaf",
                    "Door",
                    (x + t, 0.18 - v.leaf, z),
                    (w - 2 * t, v.leaf, h - t),
                )
            else:
                yield Box(
                    k,
                    "Pane",
                    "Glass",
                    (x + t, 0.142, z + t),
                    (w - 2 * t, 0.038, h - 2 * t),
                )
                cols, rows = divisions(v)
                for col in cols:
                    yield Box(
                        k,
                        "Mullion",
                        "Trim",
                        (x + col - 0.018, 0.072, z + t),
                        (0.036, 0.07, h - 2 * t),
                    )
                for row in rows:
                    yield Box(
                        k,
                        "Transom",
                        "Trim",
                        (x + t, 0.048, z + row - 0.018),
                        (w - 2 * t, 0.024, 0.036),
                    )
            if v.balcony:
                d = v.balcony
                yield Box(k, "Balcony", "Slab", (x, -d, floor), (w, d, 0.14))
                yield Box(
                    k, "Guard", "Rail", (x, -d, floor + 0.14), (w, min(0.045, d), 0.88)
                )
                yield Box(
                    k, "Cap", "Trim", (x, -d, floor + 1.02), (w, min(0.06, d), 0.045)
                )
        yield Box(label, "Pier", "Wall", (last, 0, floor), (W - last, 0.18, m.storey))


def colors(m):
    return {**MATERIALS, "Wall": FINISHES[m.finish]}


def export_mesh(m, path):
    import trimesh

    palette = colors(m)
    scene = trimesh.Scene()
    parents = set()
    shared = {}
    for i, p in enumerate(boxes(m)):
        if p.owner not in parents:
            scene.graph.update(frame_to=p.owner, frame_from=scene.graph.base_frame)
            parents.add(p.owner)
        key = f"{p.owner.replace(' · ', '-')}_{p.part}_{i}"
        signature = (p.material, tuple(round(s, 9) for s in p.size))
        if signature not in shared:
            mesh = trimesh.creation.box(extents=p.size)
            mesh.visual.vertex_colors = bytes_to_color(palette[p.material])
            geom = f"{p.part}_{len(shared)}"
            scene.geometry[geom] = mesh
            shared[signature] = geom
        scene.graph.update(
            frame_to=key,
            frame_from=p.owner,
            geometry=shared[signature],
            translation=[v + w / 2 for v, w in zip(p.pos, p.size, strict=True)],
        )
    if path.suffix == ".glb":
        scene.apply_transform(
            trimesh.transformations.rotation_matrix(-1.5707963267948966, [1, 0, 0])
        )
        scene.export(str(path))
    else:
        if path.suffix == ".stl":
            mesh = scene.to_mesh()
            mesh.apply_scale(1000)
            mesh.export(str(path))
        else:
            scene.export(str(path), include_color=True)


def bytes_to_color(hexcode):
    return [*bytes.fromhex(hexcode[1:]), 255]
