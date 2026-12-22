"""Portable study archives. Source and scan buffers shared between parameter revisions."""

import json
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import cv2 as cv
import numpy as np
import trimesh as tm

from .parts import Study, assembly
from .render import rgb


def save(path, history, index, image, mask, scan):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        with ZipFile(staging, "w", ZIP_DEFLATED) as z:
            z.writestr(
                "study.json",
                json.dumps(
                    {
                        "version": 1,
                        "history": [asdict(s) for s in history],
                        "index": index,
                    },
                    allow_nan=False,
                ),
            )
            if image is not None:
                z.writestr(
                    "image.png", cv.imencode(".png", image[:, :, ::-1])[1].tobytes()
                )
            if mask is not None:
                z.writestr("mask.png", cv.imencode(".png", mask)[1].tobytes())
            if scan is not None:
                for key, data in [
                    ("vertices", scan.vertices),
                    ("faces", scan.faces),
                    ("rgba", scan.visual.vertex_colors),
                ]:
                    buf = BytesIO()
                    np.save(buf, np.asarray(data), allow_pickle=False)
                    z.writestr(key, buf.getvalue())
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def load(path):
    with ZipFile(path) as z:
        if sum(f.file_size for f in z.infolist()) > 400_000_000:
            raise ValueError("Study too large")
        obj = json.loads(z.read("study.json"))
        if obj["version"] != 1:
            raise ValueError("Unsupported study version")
        history = [Study(**d) for d in obj["history"]]
        for s in history:
            s.solve()

        def read(key, mode=1):
            return cv.imdecode(np.frombuffer(z.read(key), np.uint8), mode)

        img = (
            read("image.png")[:, :, ::-1].copy()
            if "image.png" in z.namelist()
            else None
        )
        mask = read("mask.png", 0) if "mask.png" in z.namelist() else None
        mesh = None
        if "vertices" in z.namelist():
            v, f, c = [
                np.load(BytesIO(z.read(k)), allow_pickle=False)
                for k in ("vertices", "faces", "rgba")
            ]
            if (
                v.ndim != 2
                or v.shape[1] != 3
                or f.ndim != 2
                or f.shape[1] != 3
                or not np.isfinite(v).all()
                or f.min() < 0
                or f.max() >= len(v)
            ):
                raise ValueError("Invalid surface")
            mesh = tm.Trimesh(v, f, vertex_colors=c, process=False)
        assembly(history[obj["index"]], mesh)
        return history, obj["index"], img, mask, mesh


def export(s, scan, path, image=None, mask=None):
    from .render import project_colors

    if path.suffix in (".step", ".ifc"):
        from .exchange import ifc, step

        if s.kind in ("Scan", "Relief"):
            raise ValueError("Open surfaces need mesh export.")
        return (step if path.suffix == ".step" else ifc)(s, path)
    scene = tm.Scene()
    parts = project_colors(s, assembly(s, scan), image, mask)
    if path.suffix == ".json":
        path.write_text(
            json.dumps(
                {
                    "units": "mm",
                    "study": asdict(s),
                    "parts": [
                        {
                            "name": a.name,
                            "bounds": a.mesh.bounds.tolist(),
                            "group": a.group,
                            "evidence": a.evidence,
                            "color": a.color,
                        }
                        for a in parts
                    ],
                },
                indent=2,
            )
        )
        return
    for a in parts:
        mesh = a.mesh.copy()
        if path.suffix == ".glb" and hasattr(a, "uv"):
            from PIL import Image

            vertices = mesh.vertices[mesh.faces.ravel()]
            material = tm.visual.material.PBRMaterial(
                baseColorTexture=Image.fromarray(a.atlas),
                metallicFactor=0.0,
                roughnessFactor=0.72,
            )
            visual = tm.visual.TextureVisuals(uv=a.uv.reshape(-1, 2), material=material)
            mesh = tm.Trimesh(
                vertices,
                np.arange(len(vertices)).reshape(-1, 3),
                visual=visual,
                process=False,
            )
        if not mesh.visual.defined or a.evidence == "User-defined":
            mesh.visual.vertex_colors = rgb(a.color) + [255]
        if path.suffix == ".glb" and a.name in s.materials:
            preset = s.materials[a.name]
            material = tm.visual.material.PBRMaterial(
                name=preset,
                baseColorFactor=rgb(a.color) + [255],
                metallicFactor=0.85 if preset == "Steel" else 0.0,
                roughnessFactor={
                    "Glass": 0.12,
                    "Steel": 0.29,
                    "Plastic": 0.37,
                    "Ceramic": 0.32,
                }.get(preset, 0.68),
            )
            mesh.visual = tm.visual.TextureVisuals(material=material)
        if path.suffix in (".glb", ".obj"):
            mesh.apply_scale(0.001)
        scene.add_geometry(mesh, node_name=a.name, geom_name=a.name)
    if path.suffix == ".glb":
        scene.apply_transform(tm.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        scene.export(str(path))
    elif path.suffix in (".stl", ".ply"):
        scene.to_mesh().export(str(path))
    elif path.suffix == ".obj":
        scene.export(str(path), include_color=True)
    else:
        raise ValueError("Unknown mesh extension")
