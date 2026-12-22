"""Shared orthographic projection for fitting, picking and rendering."""

import ctypes as ct
import sys
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from .parts import EVIDENCE


@lru_cache(maxsize=1)
def _library():
    path = Path(sys.prefix) / "bin/reconstruct-raster-v2.dylib"
    return ct.CDLL(str(path)) if path.exists() else None


@lru_cache(maxsize=1)
def native():
    if _library() is None:
        return None
    fn = _library().render
    fn.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 8 + [ct.c_int] * 2
    fn.restype = None
    return fn


@lru_cache(maxsize=1)
def _coverage():
    # Older installations still have the full renderer.
    fn = getattr(_library(), "coverage", None)
    if fn is not None:
        fn.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 3
        fn.restype = None
    return fn


def rotation(yaw, tilt):
    a, t = np.deg2rad([yaw, tilt])
    x, y = np.cos(a), np.sin(a)
    b, c = np.cos(t), np.sin(t)
    return np.array([[x, y, 0], [y * c, -x * c, -b], [y * b, -x * b, c]])


def geometry(parts):
    vertices, faces, owners = [], [], []
    offset = 0
    for i, part in enumerate(parts):
        m = part.mesh
        vertices.append(m.vertices)
        faces.append(m.faces + offset)
        owners.append(np.full(len(m.faces), i, np.int32))
        offset += len(m.vertices)
    return np.vstack(vertices), np.int32(np.vstack(faces)), np.concatenate(owners)


def raster(
    points, faces, ids, colors, w, h, background=(228, 231, 230), uv=None, texture=None
):
    # OpenCV's packed fill avoids broadcasting a Python tuple over every pixel.
    out = np.empty((h, w, 3), np.uint8)
    cv.rectangle(out, (0, 0), (w - 1, h - 1), background, cv.FILLED)
    pick = np.full((h, w), -1, np.int32)
    pts = np.ascontiguousarray(points, np.float32)
    if not np.isfinite(pts).all():
        raise ValueError("Non-finite projection")
    fn = native()
    if fn:
        arrays = (
            pts,
            np.ascontiguousarray(faces, np.int32),
            np.ascontiguousarray(colors, np.uint8),
            np.ascontiguousarray(ids, np.int32),
            out,
            pick,
        )
        if (
            pts.shape != (len(pts), 3)
            or arrays[1].shape != (len(faces), 3)
            or arrays[2].shape != (len(faces), 3)
            or ids.shape != (len(faces),)
        ):
            raise ValueError("Inconsistent mesh buffers")
        params = (None, None, 0, 0)
        if texture is not None:
            tex = np.ascontiguousarray(texture, np.uint8)
            uv = np.ascontiguousarray(uv, np.float32)
            if (
                uv.shape != (len(faces), 3, 2)
                or tex.ndim != 3
                or tex.shape[-1] != 3
                or not np.isfinite(uv).all()
            ):
                raise ValueError("Invalid mapping")
            params = (uv.ctypes.data, tex.ctypes.data, tex.shape[1], tex.shape[0])
        fn(w, h, len(pts), len(faces), *(a.ctypes.data for a in arrays), *params)
    else:
        for k in np.argsort(pts[faces, 2].mean(1)):
            poly = np.int32(pts[faces[k], :2])
            cv.fillConvexPoly(out, poly, colors[k].tolist())
            cv.fillConvexPoly(pick, poly, int(ids[k]))
    return out, pick


def rgb(hexcode):
    return list(bytes.fromhex(hexcode[1:]))


def frame(
    parts, w, h, yaw=26, tilt=18, zoom=1, pan=(0, 0), selected="", evidence=False
):
    v, f, ids = geometry(parts)
    R = rotation(yaw, tilt)
    p = v @ R.T
    bounds = np.ptp(p, axis=0)
    k = zoom * 0.78 * min(w / max(bounds[0], 1e-6), h / max(bounds[1], 1e-6))
    p = (p - (p.min(0) + p.max(0)) / 2) * k
    p[:, :2] += np.array([w / 2, h / 2]) + pan
    colors = []
    texture = None
    coords = []
    for part in parts:
        m = part.mesh
        col = EVIDENCE[part.evidence] if evidence else part.color
        if part.name == selected:
            col = "#f7a754"
        if hasattr(part, "uv") and not evidence and selected != part.name and native():
            texture = part.atlas
            coords.append(part.uv)
            colors.append(np.full((len(m.faces), 3), 242))
            continue
        coords.append(None)
        if m.visual.defined and not (
            evidence or selected == part.name or part.evidence == "User-defined"
        ):
            colors.append(m.visual.face_colors[:, :3])
        else:
            colors.append(np.tile(rgb(col), (len(m.faces), 1)))
    normals = np.vstack([q.mesh.face_normals for q in parts]) @ R.T
    intensity = (
        0.62
        + 0.49 * np.clip(normals @ [-0.45, -0.72, 0.51], 0, 1)
        + 0.08 * np.abs(normals[:, 2])
    )
    lit = np.uint8(np.clip(np.vstack(colors) * intensity[:, None], 0, 255))
    image, pick = raster(
        p,
        f,
        ids,
        lit,
        w,
        h,
        uv=np.vstack(
            [
                uv
                if uv is not None
                else np.full((len(part.mesh.faces), 3, 2), -1, np.float32)
                for part, uv in zip(parts, coords, strict=True)
            ]
        )
        if texture is not None
        else None,
        texture=texture,
    )
    if selected:
        edges = cv.morphologyEx(
            (
                pick == next((i for i, q in enumerate(parts) if q.name == selected), -2)
            ).astype(np.uint8),
            cv.MORPH_GRADIENT,
            np.ones((3, 3), np.uint8),
        )
        image[edges > 0] = [175, 97, 27]
    return image, pick


def silhouette(geom, yaw, tilt, w, h, scale=None):
    v, f, ids = geom
    p = v @ rotation(yaw, tilt).T
    if scale is None:
        scale = min(w / max(1e-6, np.ptp(p[:, 0])), h / max(1e-6, np.ptp(p[:, 1])))
    p = (p - (p.min(0) + p.max(0)) / 2) * scale
    p[:, :2] += [w / 2, h / 2]
    fn = _coverage()
    if fn is None:
        _, idx = raster(p, f, ids, np.zeros((len(f), 3), np.uint8), w, h)
        return idx >= 0, float(scale)
    pts = np.ascontiguousarray(p, np.float32)
    faces = np.ascontiguousarray(f, np.int32)
    if (
        pts.shape != (len(p), 3)
        or faces.shape != (len(f), 3)
        or not np.isfinite(pts).all()
    ):
        raise ValueError("Invalid projection")
    mask = np.zeros((h, w), np.bool_)
    fn(w, h, len(pts), len(faces), pts.ctypes.data, faces.ctypes.data, mask.ctypes.data)
    return mask, float(scale)


def iou(a, b):
    return float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))


def project_colors(s, parts, image, mask):
    """Bake colour from visible, segmented samples. Other vertices keep their material."""
    if not s.textured or "projection_scale" not in s.meta or image is None:
        return parts
    x, y, w, h = s.meta["bbox"]
    R = rotation(s.meta["yaw"], s.meta["tilt"])
    geom = geometry(parts)
    v, f, owners = geom
    p = v @ R.T
    center = (p.min(0) + p.max(0)) / 2
    scale = s.meta["projection_scale"]
    p = (p - center) * scale
    p[:, :2] += [w / 2, h / 2]
    _, pick = raster(p, f, owners, np.zeros((len(f), 3), np.uint8), w, h)
    # Reserve a swatch for every part to keep unseen faces free of source detail.
    stride = max(8, w // max(1, len(parts)))
    atlas = np.zeros((h + 16, max(w, stride * len(parts)), 3), np.uint8)
    atlas[:h, :w] = image[y : y + h, x : x + w]
    atlas[:h, :w][mask[y : y + h, x : x + w] == 0] = rgb(s.meta["color"])
    for i, part in enumerate(parts):
        atlas[h:, i * stride : (i + 1) * stride] = rgb(part.color)
    for i, part in enumerate(parts):
        if part.name in s.colors:
            continue
        m = part.mesh
        for _ in range(2):
            if len(m.faces) > 900 or np.max(m.extents) * scale < 24:
                break
            m = m.subdivide()
        points = (m.vertices @ R.T - center) * scale
        uv = np.int32(np.floor(points[:, :2] + [w / 2, h / 2]))
        u = np.clip(uv[:, 0], 0, w - 1)
        v = np.clip(uv[:, 1], 0, h - 1)
        visible = (
            (pick[v, u] == i)
            & (mask[y + v, x + u] > 0)
            & (uv[:, 0] == u)
            & (uv[:, 1] == v)
        )
        # Avoid projecting a front label onto back faces of a closed part.
        normals = np.zeros_like(m.vertices)
        for col in range(3):
            np.add.at(normals, m.faces[:, col], m.face_normals)
        visible &= (normals @ R[2]) > 0.05
        colors = np.tile(np.uint8(rgb(part.color)), (len(points), 1))
        colors[visible] = image[y + v[visible], x + u[visible]]
        m.visual.vertex_colors = colors
        tri = points[m.faces]
        xy = tri[:, :, :2] + [w / 2, h / 2]
        cx, cy = np.int32(np.floor(xy.mean(1))).T
        good = (
            (cx >= 0) & (cy >= 0) & (cx < w) & (cy < h) & (m.face_normals @ R[2] > 0.08)
        )
        good &= pick[np.clip(cy, 0, h - 1), np.clip(cx, 0, w - 1)] == i
        xy = np.clip(xy, [0, 0], [w - 1, h - 1])
        xy[~good] = [(i + 0.5) * stride, h + 8]
        part.uv = xy / np.array(atlas.shape[1::-1])
        part.uv[:, :, 1] = 1 - part.uv[:, :, 1]
        part.atlas = atlas
        part.mesh = m
    return parts
