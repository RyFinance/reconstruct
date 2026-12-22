"""Planar rectification, repeated opening proposals and robust lattice estimation."""

import subprocess
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

from .model import Building, Rules, address, fit_module

register_heif_opener()


def photo(path):
    helper = Path(sys.prefix) / "bin/reconstruct-depth"
    depth = "Depth not checked"
    if helper.is_file():
        try:
            depth = subprocess.check_output(
                [helper, path], text=True, timeout=6
            ).strip()
        except (OSError, subprocess.SubprocessError):
            depth = "Depth unavailable"
    with Image.open(path) as im:
        info = im.getexif()
        exif = info.get_ifd(34665)
        metadata = {
            "file": path.name,
            "resolution": f"{im.width} × {im.height}",
            "orientation": info.get(274, 1),
            "focal_mm": str(exif.get(37386, "unknown")),
            "equivalent_mm": float(exif.get(41989, 0) or 0),
            "camera": str(info.get(272, "unknown")),
            "depth": depth,
        }
        im = ImageOps.exif_transpose(im)
        im.thumbnail((3200, 3200))
        return np.array(im.convert("RGB")), metadata


def rectify(image, points, aspect=None):
    p = np.float32(points)
    if (
        p.shape != (4, 2)
        or not cv.isContourConvex(p)
        or cv.contourArea(p, oriented=True) < 300
    ):
        raise ValueError(
            "Mark four corners clockwise from top left on one flat façade."
        )
    t, r, b, left = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    ratio = aspect or (t + b) / (left + r)
    if not 0.06 < ratio < 17 or min(t, r, b, left) < 15:
        raise ValueError("Select a larger, less oblique region.")
    w, h = np.rint(1800 * np.array([min(1, ratio), min(1, 1 / ratio)])).astype(int)
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    transform = cv.getPerspectiveTransform(p, dst)
    return cv.warpPerspective(image, transform, (int(w), int(h))), transform


def proposals(gray):
    h, w = gray.shape
    blur = cv.GaussianBlur(gray, (5, 5), 1)
    _, otsu = cv.threshold(blur, 0, 255, cv.THRESH_OTSU)
    masks = [
        otsu,
        cv.adaptiveThreshold(
            blur, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 61, 6
        ),
        cv.morphologyEx(
            cv.Canny(blur, 35, 100), cv.MORPH_CLOSE, np.ones((3, 3), np.uint8)
        ),
    ]
    for mask in masks:
        boxes = []
        for contour in cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, a, b = cv.boundingRect(contour)
            if not (
                max(9, w * 0.009) < a < w * 0.56
                and max(10, h * 0.006) < b < h * 0.6
                and 0.22 < a / b < 4.2
            ):
                continue
            fill = cv.contourArea(contour) / (a * b)
            if fill < 0.61:
                continue
            boxes.append((x + a / 2, y + b / 2, a, b, min(1.0, fill)))
        if len(boxes) >= 4:
            yield np.array(boxes[:10000])


def cluster(values, tol, min_support):
    groups = []
    for x in sorted(values):
        if not groups or x - groups[-1][0] > tol:
            groups.append([])
        groups[-1].append(x)
    return np.array(
        [
            (g[len(g) // 2] + g[(len(g) - 1) // 2]) / 2
            for g in groups
            if len(g) >= min_support
        ]
    )


def layout(boxes, shape):
    H, _W = shape
    a, b = np.median(boxes[:, 2:4], axis=0)
    ys = cluster(boxes[:, 1], 0.68 * b, 2)
    xs = cluster(boxes[:, 0], 0.65 * a, 2)
    if not (2 <= len(xs) <= 80 and 2 <= len(ys) <= 120):
        return
    # Keep axes supported by multiple distinct cells, reject sparse outlier rows.
    for iteration in range(2):
        # Sorted axis midpoints are 1D Voronoi boundaries. Assign every
        # observation in two batched binary searches.
        x, y, w, h, q = boxes.T
        i = np.searchsorted((ys[:-1] + ys[1:]) / 2, y)
        j = np.searchsorted((xs[:-1] + xs[1:]) / 2, x)
        error = abs(xs[j] - x) / a + abs(ys[i] - y) / b
        score = q / (1 + error)
        order = np.argsort(-score, kind="stable")
        valid = order[error[order] <= 0.75]
        _, first = np.unique((i * len(xs) + j)[valid], return_index=True)
        keep = valid[first]
        hits = np.zeros((len(ys), len(xs)))
        hits[i[keep], j[keep]] = 1
        if iteration == 0:
            xs = xs[hits.sum(0) >= max(2, 0.24 * hits.sum(0).max())]
            ys = ys[hits.sum(1) >= max(2, 0.24 * hits.sum(1).max())]
            if min(len(xs), len(ys)) < 2:
                return
    # Floor spacing is a hypothesis. Skip harmonics that create unsupported rows.
    if len(keep) < 4 or hits.mean() < 0.20:
        return
    cells = {(int(i[k]), int(j[k])): (x[k], y[k], w[k], h[k], score[k]) for k in keep}
    options = []
    for n in range(max(2, len(ys) - 2), min(120, len(ys) * 2 + 2) + 1):
        indices = np.floor(ys * n / H)
        residual = np.abs(ys * n / H - indices - 0.5)
        loss = (
            np.mean(residual)
            + 0.36 * (n - len(set(indices))) / n
            + 0.6 * (len(ys) - len(set(indices))) / len(ys)
        )
        options.append((loss, n))
    loss, n = min(options)
    if n * len(xs) > 3600 or min(np.diff(xs)) < 0.78 * a:
        return
    score = len(cells) * (a * b) ** 0.55 * hits.mean() / (1 + loss * 3)
    return score, n, xs, cells


def period(gray):
    """Vote for a macro-module across scanlines, discounting gradual illumination."""
    length = len(gray)
    strip = cv.resize(gray, (128, length)).astype(float)
    strip -= cv.GaussianBlur(strip, (1, 0), 18)
    spectrum = np.fft.rfft(strip, axis=0)
    corr = np.fft.irfft(abs(spectrum) ** 2, n=length, axis=0).mean(1)
    if corr[0] < 1:
        return None
    corr /= corr[0]
    peaks = [
        i
        for i in range(max(10, length // 120), length // 3 + 1)
        if corr[i] > 0.29 and corr[i] > max(corr[i - 1], corr[i + 1])
    ]
    if not peaks:
        return None
    best = max(corr[i] for i in peaks)
    peak = next(i for i in peaks if corr[i] >= 0.90 * best)
    return round(length / peak)


def subdivisions(gray, count):
    scan = cv.resize(gray, (128, len(gray))).astype(float)
    scan -= cv.GaussianBlur(scan, (1, 0), 18)
    power = (abs(np.fft.rfft(scan, axis=0)) ** 2).mean(1)
    i = int(np.argmax(power[count:])) + count
    multiple = round(i / count)
    return multiple if 2 <= multiple <= 6 and abs(i / count - multiple) < 0.2 else 1


def aggregate(cells, rows, cols, H, W):
    groups = {}
    for x, y, w, h, q in cells.values():
        k = (int(y * rows / H), int(x * cols / W))
        groups.setdefault(k, []).append((x, y, w, h, q))
    out = {}
    for (i, j), g in groups.items():
        x, y, w, h, q = np.array(g).T
        left = max((x - w / 2).min(), (j + 0.03) * W / cols)
        right = min((x + w / 2).max(), (j + 0.97) * W / cols)
        top = max((y - h / 2).min(), (i + 0.03) * H / rows)
        base = min((y + h / 2).max(), (i + 0.97) * H / rows)
        if right > left and base > top:
            out[i, j] = (
                (left + right) / 2,
                (top + base) / 2,
                right - left,
                base - top,
                q.mean() * 0.8,
            )
    return out


def analyze(image, points, width=None, height=None, rules=None, constrain=True):
    flat, _ = rectify(image, points, width / height if width and height else None)
    gray = cv.cvtColor(flat, cv.COLOR_RGB2GRAY)
    H, W = gray.shape
    hypotheses = []
    for pool in proposals(gray):
        sizes = np.log(pool[:, 2:4])
        keys, counts = np.unique(np.round(sizes / 0.28), axis=0, return_counts=True)
        for k in keys[counts.argsort()[-10:]]:
            subset = pool[np.max(abs(sizes - k * 0.28), axis=1) < 0.35]
            if len(subset) < 4:
                continue
            plan = layout(subset, gray.shape)
            if plan:
                hypotheses.append(plan)
    if not hypotheses:
        raise ValueError(
            "No reliable repeating grid. Crop to a flat wall with two or more rows and columns of openings, or use a manual grid."
        )
    _, n, xs, cells = max(hypotheses, key=lambda r: r[0])
    grouped = False
    if constrain:
        rows, cols = period(gray), period(gray.T)
        if rows and rows * 1.5 < n:
            grouped = True
            n = rows
            cols = cols if cols and cols * 1.5 < len(xs) else len(xs)
            xs = (np.arange(cols) + 0.5) * W / cols
            cells = aggregate(cells, n, cols, H, W)
            if not cells:
                raise ValueError("Unresolved grid. Try a tighter crop.")
    refs = {k: v for k, v in (("width", width), ("height", height)) if v}
    floor = (height or (width * H / W if width else 3 * n)) / n
    width = width or floor * n * W / H
    model = Building(
        name="Photo study",
        floors=n,
        bays=len(xs),
        width=width,
        storey=floor,
        depth=round(min(24, max(5, width * 0.52)), 2),
        centers=(xs / W).tolist(),
        source_grid=(n, len(xs)),
        corners=np.asarray(points).tolist(),
        rules=rules or Rules(),
    )
    mw, mh, sills = [], [], []
    for (_, j), (x, y, w, h, q) in cells.items():
        f = n - 1 - int(y * n / H)
        key = address(f, j)
        if key in model.observations and model.observations[key][-1] >= q:
            continue
        model.observations[key] = list(
            map(float, [x / W, y / H, w / W, h / H, round(min(0.94, q), 2)])
        )
    for _, y, w, h, _ in model.observations.values():
        mw.append(width * w)
        mh.append(model.height * h)
        sills.append((1 - (y * n) % 1) * floor - model.height * h / 2)
    space = min(min(np.diff(xs)), 2 * xs[0], 2 * (W - xs[-1])) * width / W
    model.references = refs
    # Partial groups set a lower bound on opening width. Prefer complete spans
    # when supported by several independent cells, never use a lone maximum.
    if grouped and len(mw) >= 20:
        full = np.quantile(mw, 0.9)
        mw = [v for v in mw if v >= full * 0.92]
    model.module = fit_module(mw, mh, sills, space, floor, model.rules, constrain)
    if grouped:
        model.module.panes = subdivisions(gray.T, len(xs))
        model.module.transoms = subdivisions(gray, n) - 1
    return model, flat


def manual(image, points, n, bays, width=None, height=None):
    flat, _ = rectify(image, points, width / height if width and height else None)
    aspect = flat.shape[1] / flat.shape[0]
    h = height or (width / aspect if width else 3 * n)
    model = Building(
        name="Manual study",
        width=width or aspect * h,
        storey=h / n,
        floors=n,
        bays=bays,
        corners=points,
    )
    model.module.w = model.pitch * 0.54
    model.module.h = model.storey * 0.55
    model.module.sill = model.storey * 0.22
    model.references = {k: v for k, v in (("width", width), ("height", height)) if v}
    return model, flat


def combine(base, other):
    """Fuse two estimates of the same manually registered wall in unit-square space."""
    from copy import deepcopy

    if not (
        base.matched
        and other.matched
        and base.source_grid
        and tuple(base.source_grid) == tuple(other.source_grid)
    ):
        raise ValueError(
            "The two views disagree on the grid. Match crop boundaries and check levels and bays."
        )
    out = deepcopy(base)
    overlap = base.observations.keys() & other.observations.keys()
    if len(overlap) < 4:
        raise ValueError("Need four or more common openings.")
    errors = []
    for key in overlap:
        x, y, w, h, q = base.observations[key]
        a, b, u, v, r = other.observations[key]
        errors.append(np.hypot((x - a) * base.bays, (y - b) * base.floors))
    if np.median(errors) > 0.2:
        raise ValueError("Alignment differs by more than 20% of a typical cell.")
    common = []
    for key, (x, y, w, h, q) in other.observations.items():
        if key not in overlap:
            out.observations[key] = [x, y, w, h, q * 0.8]
            continue
        a, b, u, v, r = base.observations[key]
        if np.hypot((x - a) * base.bays, (y - b) * base.floors) > 0.25:
            continue
        if abs(w - u) > 0.3 * u or abs(h - v) > 0.3 * v:
            continue
        avg = [
            (s * q + t * r) / max(q + r, 0.0001)
            for s, t in zip((x, y, w, h), (a, b, u, v), strict=False)
        ]
        out.observations[key] = [*avg, min(0.96, max(q, r) + 0.04)]
        common.append(avg)
    if len(common) < 4:
        raise ValueError("Too few agreeing opening sizes. Check your crop.")
    out.metadata.setdefault("additional_views", []).append(
        {
            "file": other.name,
            "corners": other.corners,
            "agreement": len(common),
            "median_cell_error": round(float(np.median(errors)), 4),
        }
    )
    return out
