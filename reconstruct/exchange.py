"""Solid and BIM exchange. Open scans are never silently capped."""

from collections import defaultdict

from .model import Building
from .parts import assembly
from .solids import boxes


def components(model):
    if isinstance(model, Building):
        import trimesh as tm

        for p in boxes(model):
            mesh = tm.creation.box(p.size)
            mesh.apply_translation(
                [a + b / 2 for a, b in zip(p.pos, p.size, strict=True)]
            )
            mesh.apply_scale(1000)
            yield p.owner, p.part, p.material, mesh
    else:
        for p in assembly(model):
            yield p.name, p.group, model.materials.get(p.name, p.color), p.mesh


def solid(mesh, label):
    import numpy as np
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakePolygon,
        BRepBuilderAPI_MakeSolid,
        BRepBuilderAPI_Sewing,
    )
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeRevol
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt
    from OCP.TopoDS import TopoDS

    def face(points):
        wire = BRepBuilderAPI_MakePolygon()
        for pt in points:
            wire.Add(gp_Pnt(*pt))
        wire.Close()
        return BRepBuilderAPI_MakeFace(wire.Wire()).Face()

    if not mesh.is_volume:
        raise ValueError(f"{label} is not a closed solid")
    if np.isclose(mesh.volume, np.prod(mesh.extents), rtol=1e-9):
        return BRepPrimAPI_MakeBox(
            gp_Pnt(*mesh.bounds[0]), gp_Pnt(*mesh.bounds[1])
        ).Shape()
    if label in ("Vessel", "Closure"):
        # Every ring on the revolved model has one vertex on the positive X axis.
        meridian = mesh.vertices[
            (abs(mesh.vertices[:, 1]) < 1e-7) & (mesh.vertices[:, 0] >= 0)
        ]
        pts = sorted(
            meridian.tolist(),
            key=lambda p: (p[2], p[0] if p[2] == mesh.bounds[0, 2] else -p[0]),
        )
        return BRepPrimAPI_MakeRevol(
            face(pts), gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
        ).Shape()
    sewing = BRepBuilderAPI_Sewing(1e-6)
    for triangle in mesh.triangles:
        sewing.Add(face(triangle))
    sewing.Perform()
    return BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(sewing.SewedShape())).Solid()


def step(model, path):
    from OCP.BRep import BRep_Builder
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    from OCP.TopoDS import TopoDS_Compound

    builder = BRep_Builder()
    group = TopoDS_Compound()
    builder.MakeCompound(group)
    for name, _, _, mesh in components(model):
        item = solid(mesh, name)
        if not BRepCheck_Analyzer(item).IsValid():
            raise ValueError(f"Invalid solid {name}")
        builder.Add(group, item)
    writer = STEPControl_Writer()
    if (
        writer.Transfer(group, STEPControl_AsIs) != IFSelect_RetDone
        or writer.Write(str(path)) != IFSelect_RetDone
    ):
        raise ValueError("Open CASCADE could not write STEP")


def ifc(model, path):
    import ifcopenshell as ios
    from ifcopenshell.api import aggregate, context, geometry, pset, root, spatial, unit

    doc = ios.file(schema="IFC4")

    def create(cls, name):
        return root.create_entity(doc, ifc_class="Ifc" + cls, name=name)

    def child(parent, cls, name):
        obj = create(cls, name)
        aggregate.assign_object(doc, products=[obj], relating_object=parent)
        return obj

    project = create("Project", model.name + " • concept")
    unit.assign_unit(doc, units=[unit.add_si_unit(doc, unit_type="LENGTHUNIT")])
    parent = context.add_context(doc, context_type="Model")
    body = context.add_context(
        doc,
        context_type="Model",
        context_identifier="Body",
        target_view="MODEL_VIEW",
        parent=parent,
    )
    building = child(child(project, "Site", "Unsurveyed"), "Building", model.name)
    tower = isinstance(model, Building)
    n = model.floors if tower else int(model.params.get("levels", 1))
    step_height = (
        model.storey if tower else model.params.get("wall_height", 0) / 1000 / n
    )
    levels = [child(building, "BuildingStorey", f"L{i + 1:02}") for i in range(n)]
    for i, storey in enumerate(levels):
        storey.Elevation = i * step_height
    groups = defaultdict(list)
    for name, part, material, mesh in components(model):
        floor = 0
        evidence = "Inferred"
        if tower:
            if name.startswith("L"):
                floor = int(name.split()[0][1:]) - 1
            if part in ("Jamb", "Frame", "Pane", "Mullion", "Transom", "Leaf"):
                b = int(name.split()[-1]) - 1
                cls = "Door" if model.at(floor, b).kind == "door" else "Window"
                evidence = model.evidence(floor, b)[0]
            elif part == "Backing":
                cls = "BuildingElementProxy"
            elif part == "Balcony":
                cls = "Slab"
            elif part in ("Guard", "Cap"):
                cls = "Railing"
            else:
                cls = "Wall"
        else:
            cls = "FurnishingElement"
            if model.kind in ("House", "Interior"):
                cls = {
                    "Gable": "Roof",
                    "Entrance": "Door",
                    "Floor": "Slab",
                    "Porch deck": "Slab",
                    "Canopy": "Roof",
                }.get(name, "Wall")
                if name.startswith("Window"):
                    cls = "Window"
                if name.startswith("Sill"):
                    cls = "BuildingElementProxy"
                if name.startswith("Post"):
                    cls = "Column"
                floor = (
                    min(n - 1, max(0, int(mesh.bounds[0, 2] / 1000 / step_height)))
                    if step_height
                    else 0
                )
        groups[floor, name, cls, evidence].append((material, mesh))
    contained = defaultdict(list)
    for (i, name, cls, evidence), pieces in groups.items():
        obj = create(cls, name + " / " + cls)
        representation = geometry.add_mesh_representation(
            doc,
            context=body,
            vertices=[(m.vertices / 1000).tolist() for _, m in pieces],
            faces=[m.faces.tolist() for _, m in pieces],
        )
        geometry.assign_representation(doc, product=obj, representation=representation)
        properties = pset.add_pset(doc, product=obj, name="Reconstruct")
        pset.edit_pset(
            doc,
            pset=properties,
            properties={
                "Evidence": evidence,
                "Materials": ", ".join(sorted({m for m, _ in pieces})),
                "ConceptOnly": True,
            },
        )
        contained[i].append(obj)
    for i, items in contained.items():
        spatial.assign_container(doc, products=items, relating_structure=levels[i])
    doc.write(str(path))
