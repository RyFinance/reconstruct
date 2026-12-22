"""Local instance selection and shape-specific parameter estimation."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2 as cv
import numpy as np
import trimesh as tm

from .parts import DEFAULTS, Study, assembly
from .render import geometry, iou, silhouette
from .vision import analyze, photo


def preview(image, size=1280):
    h, w = image.shape[:2]
    if max(w, h) <= size:
        return image.copy()
    s = size / max(w, h)
    return cv.resize(image, (round(w * s), round(h * s)), interpolation=cv.INTER_AREA)


def classify(img, instances=True):
    helper = Path(sys.prefix) / "bin/reconstruct-recognize"
    labels = {}
    ids = None
    if helper.exists():
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rgb.png"
            output = Path(tmp) / "objects.pgm"
            cv.imwrite(str(path), preview(img, 960)[:, :, ::-1])
            try:
                data = subprocess.check_output(
                    [helper, path] + ([output] if instances else []),
                    timeout=18,
                    stderr=subprocess.DEVNULL,
                )
                labels = json.loads(data)
                if output.exists():
                    ids = cv.resize(
                        cv.imread(str(output), 0),
                        img.shape[1::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
            except (OSError, subprocess.SubprocessError, ValueError, cv.error):
                pass
    if ids is None or ids.max() == 0:
        borders = np.concatenate(
            [img[:3].reshape(-1, 3), img[-3:].reshape(-1, 3), img[:, 0], img[:, -1]]
        )
        diff = np.linalg.norm(img.astype(float) - np.median(borders, axis=0), axis=2)
        fg = np.uint8(
            diff
            > max(
                22,
                np.median(np.linalg.norm(borders - np.median(borders, axis=0), axis=1))
                * 2,
            )
        )
        _, regions, stats, _ = cv.connectedComponentsWithStats(fg)
        ids = np.zeros_like(fg)
        for i in np.argsort(-stats[:, 4])[:15]:
            if i and 0.015 * fg.size < stats[i, 4] < 0.85 * fg.size:
                ids[regions == i] = ids.max() + 1
    return labels, ids


def mask_for(ids, point=None):
    if point is not None:
        pick = ids[point[1], point[0]]
        if not pick:
            raise ValueError("Click inside a highlighted foreground object.")
    elif ids.max():
        pick = np.argmax(np.bincount(ids.ravel())[1:]) + 1
    else:
        return np.zeros_like(ids)
    return np.uint8(ids == pick)


def select_box(image, start, end):
    """Segment a user-drawn rectangle, even when no instance was detected."""
    small = preview(image, 480)
    h, w = small.shape[:2]
    size = image.shape[1::-1]
    a, b = np.sort(np.clip([start, end], 0, size), axis=0)
    left, top = np.floor(a * [w, h] / size).astype(int)
    right, bottom = np.ceil(b * [w, h] / size).astype(int)
    rect = (left, top, right - left, bottom - top)
    if min(rect[2:]) < 8 or rect[2] * rect[3] == w * h:
        raise ValueError("Draw around the object and leave some background outside.")
    mask = np.zeros((h, w), np.uint8)
    cv.grabCut(small, mask, rect, None, None, 3, cv.GC_INIT_WITH_RECT)
    # Keep separate parts, but drop isolated flecks that would stretch the crop.
    count, ids, stats, _ = cv.connectedComponentsWithStats(mask & 1)
    if count < 2:
        raise ValueError("Try a tighter box or paint the object with Add.")
    areas = stats[:, cv.CC_STAT_AREA]
    areas[0] = 0
    selected = np.uint8(areas >= 0.02 * areas.max())[ids]
    result = cv.resize(selected, size, interpolation=cv.INTER_NEAREST)
    result[: a[1]] = result[b[1] :] = 0
    result[:, : a[0]] = result[:, b[0] :] = 0
    crop(result)
    return result


def trim_desk(mask):
    """Exclude a narrow monitor above the desktop from an automatic selection."""
    x, y, w, h = cv.boundingRect(mask)
    if min(w, h) < 12:
        return
    wide = np.flatnonzero(mask[y : y + h, x : x + w].mean(1) > 0.69)
    if len(wide) and 0.1 * h < wide[0] < 0.5 * h:
        mask[: y + int(wide[0])] = 0


def crop(mask):
    x, y, w, h = cv.boundingRect(mask)
    if min(w, h) < 12:
        raise ValueError(
            "No usable silhouette. Choose a closer, unobstructed photograph."
        )
    return (x, y, w, h), mask[y : y + h, x : x + w]


def guess(labels, mask):
    def score(*keys):
        return max(labels.get(k, 0) for k in keys)

    if score("bottle", "wine_bottle", "water_bottle") > 0.14:
        return "Bottle"
    if score("house_single", "house", "domicile", "cottage") > 0.22:
        return "House"
    if (
        score("interior_room", "living_room", "bedroom", "dining_room") > 0.48
        and score("desk") < 0.48
    ):
        return "Interior"
    if score("desk") > 0.32:
        return "Desk"
    if mask.any():
        (_, _, w, h), m = crop(mask)
        profile = m.mean(1)
        if (
            w / h > 1.15
            and profile[: h // 3].mean() > 0.55
            and profile[h * 2 // 3 :].mean() < 0.48
        ):
            return "Desk"
        if score("chair", "armchair", "stool") > 0.10:
            return "Chair"
        if score("table", "desk") > 0.10:
            return "Desk"
        if score("cupboard", "cabinet", "dresser", "wardrobe", "drawer") > 0.12:
            return "Cabinet"
        if (
            w / h < 0.58
            and profile[: h // 5].mean() < 0.52
            and profile[h // 2 :].mean() > 0.68
        ):
            return "Bottle"
        if score("skyscraper", "building", "apartment", "window") < 0.07:
            return "Relief"
    return "Façade"


def color(image, mask):
    """Exact median RGB from three small histograms, without gathering all pixels."""
    count = cv.countNonZero(mask)
    if not count:
        return "#a69987"
    ranks = [(count - 1) // 2, count // 2]
    channels = []
    for channel in range(3):
        hist = cv.calcHist([image], [channel], mask, [256], [0, 256])
        low, high = np.searchsorted(hist.cumsum(), ranks, side="right")
        channels.append((low + high) // 2)
    return "#" + bytes(channels).hex()


def facade_quad(img, mask):
    h, w = img.shape[:2]
    full = [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]
    if not mask.any() or mask.mean() > 0.94:
        return full
    # Use the convex outline only where corner support covers most of the mask.
    contour = max(
        cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0],
        key=cv.contourArea,
    )
    hull = cv.convexHull(contour)
    for eps in [0.015, 0.025, 0.045, 0.065]:
        q = cv.approxPolyDP(hull, cv.arcLength(hull, True) * eps, True).reshape(-1, 2)
        if len(q) == 4 and cv.contourArea(q) > 0.12 * w * h:
            q = np.roll(q, -np.argmin(q.sum(1)), axis=0)
            if cv.contourArea(q, oriented=True) < 0:
                q = q[[0, 3, 2, 1]]
            return q.tolist()
    return full


def tower(image, mask, info, rules=None):
    quad = facade_quad(image, mask)
    model, flat = analyze(image, quad, rules=rules)
    if len(model.observations) < max(5, 0.35 * model.floors * model.bays):
        raise ValueError(
            "Sparse grid. Try a closer crop, a different category or manual corners."
        )
    model.name = Path(info["file"]).stem
    model.metadata = info
    model.validate()
    return model, flat


def relief(img, mask):
    # A shallow, coloured bas-relief with computer-generated depth.
    (x, y, w, h), m = crop(mask)
    scale = min(1, 210 / max(w, h))
    W, H = max(5, round(w * scale)), max(5, round(h * scale))
    m = cv.resize(m, (W, H), interpolation=cv.INTER_NEAREST)
    img = cv.resize(img[y : y + h, x : x + w], (W, H))
    dist = cv.distanceTransform(np.pad(m, 1), cv.DIST_L2, 5)[1:-1, 1:-1]
    iy, ix = np.indices(m.shape)
    v = np.stack(
        [ix / (W - 1), -np.sqrt(dist / max(1, dist.max())), 1 - iy / (H - 1)], axis=-1
    ).reshape(-1, 3)
    ids = np.arange(m.size).reshape(m.shape)[:-1, :-1].ravel()
    faces = np.vstack([ids[:, None] + vtx for vtx in [[0, W, 1], [1, W, W + 1]]])
    faces = faces[m.ravel()[faces].all(1)]
    if len(faces) < 3:
        raise ValueError("Object is too small for a relief")
    mesh = tm.Trimesh(v, faces, vertex_colors=img.reshape(-1, 3), process=False)
    mesh.remove_unreferenced_vertices()
    return mesh


def fit(s, m):
    h, w = m.shape
    ratio = min(1, 210 / max(w, h))
    target = (
        cv.resize(
            m,
            (max(4, round(w * ratio)), max(4, round(h * ratio))),
            interpolation=cv.INTER_NEAREST,
        )
        > 0
    )
    h, w = target.shape
    model = geometry(assembly(s))

    def score(mesh, yaw, tilt):
        pred, k = silhouette(mesh, yaw, tilt, w, h)
        return iou(pred, target), yaw, tilt, k

    def refine_pose(mesh, pose, delta):
        # Search around the winner before changing dimensions to compensate for
        # camera angle. Off-axis legs and narrow slats are especially sensitive.
        _, yaw, tilt, _ = pose
        for dy in (-delta, 0, delta):
            for dt in (-delta, 0, delta):
                if dy or dt:
                    trial = score(mesh, yaw + dy, tilt + dt)
                    if trial[0] > pose[0]:
                        pose = trial
        return pose

    start = score(model, 0, 0)
    best = start
    if s.kind != "Bottle":
        for yaw in [0, -12, 12, -25, 25]:
            for tilt in [0, 8, 16, 24]:
                if yaw == tilt == 0:
                    continue
                trial = score(model, yaw, tilt)
                if trial[0] > best[0]:
                    best = trial
    # Coordinate search retains the current solution unless the mask fit improves.
    keys = {
        "Chair": ["width", "back_height", "leg_width", "thickness"],
        "Desk": ["width", "leg_width", "thickness"],
        "Bottle": ["diameter", "neck"],
        "Cabinet": ["width"],
        "House": ["width", "rise"],
    }[s.kind]
    if s.kind == "Chair":
        keys += ["back_width", "depth"]

    def search(model, best, adjust_yaw):
        if adjust_yaw:
            for delta in (5, 2, 1):
                best = refine_pose(model, best, delta)
        for step, delta in [(0.13, 3), (0.055, 1.5), (0.025, 0.75)]:
            for key in keys:
                keep = s.params.copy()
                winner = keep
                for factor in [1 - step, 1 + step]:
                    s.params = keep.copy()
                    s.params[key] *= factor
                    try:
                        s.solve()
                        if s.params == keep:
                            continue
                        candidate = geometry(assembly(s))
                        trial = score(candidate, best[1], best[2])
                    except ValueError:
                        continue
                    if trial[0] > best[0]:
                        best = trial
                        winner = s.params
                        model = candidate
                s.params = winner
            if s.kind != "Bottle":
                if adjust_yaw:
                    best = refine_pose(model, best, delta)
                else:
                    _, yaw, tilt, _ = best
                    for offset in (-4, -2, 2, 4):
                        trial = score(model, yaw, tilt + offset)
                        if trial[0] > best[0]:
                            best = trial
        return best, s.params, model

    # The same silhouette can be explained by a different pose or dimensions.
    # Keep the fixed-yaw search as a second candidate for ambiguous fits.
    original = s.params.copy()
    coarse = best
    best, params, fitted = search(model, coarse, s.kind != "Bottle")
    if s.kind != "Bottle" and best[0] < 0.93:
        s.params = original
        alternate, alt_params, alt_model = search(model, coarse, False)

        # A pixel at preview resolution can cover a gap between narrow slats.
        # Compare both fits on the actual mask at the scale the editor will use.
        def full_score(mesh, pose):
            _, yaw, tilt, scale = pose
            # Account for rounding of the downsampled frame on both sides.
            pad = int(np.ceil(0.5 / ratio))
            pred, _ = silhouette(
                mesh,
                yaw,
                tilt,
                m.shape[1] + 2 * pad,
                m.shape[0] + 2 * pad,
                scale / ratio,
            )
            return iou(pred, np.pad(m > 0, pad))

        if full_score(alt_model, alternate) > full_score(fitted, best):
            best, params = alternate, alt_params
    s.params = params
    s.meta.update(
        initial_iou=start[0],
        fit_iou=best[0],
        yaw=best[1],
        tilt=best[2],
        projection_scale=best[3] / ratio,
    )


def house_features(pixels, m, p, meta):
    """Strong horizontal bands and aligned dark openings on near-frontal gables."""
    gray = cv.cvtColor(pixels, cv.COLOR_RGB2GRAY)
    h, w = m.shape
    edges = cv.Canny(gray, 50, 140)
    lines = cv.HoughLinesP(
        edges,
        1,
        np.pi / 360,
        max(15, w // 14),
        minLineLength=0.5 * w,
        maxLineGap=0.07 * w,
    )
    if lines is not None:
        bands = [
            (y + v) / 2 / h
            for x, y, u, v in lines[:, 0]
            if abs(y - v) < 0.08 * h and min(x, u) < 0.28 * w and max(x, u) > 0.72 * w
        ]
        mids = [v for v in bands if 0.35 < v < 0.64]
        if len(mids) >= 3 and np.ptp(mids) > 0.04 and sum(v > 0.8 for v in bands) >= 3:
            p["porch"] = min(0.25 * p["width"], 1950)
    kernel = np.ones((max(3, h // 90), max(3, w // 130)), np.uint8)
    candidates = []
    for threshold in (65, 105):
        binary = cv.morphologyEx(np.uint8(gray < threshold), cv.MORPH_CLOSE, kernel)
        for ct in cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, a, b = cv.boundingRect(ct)
            if (
                not 0.027 < a / w < 0.18
                or not 0.09 < b / h < 0.33
                or not 0.19 < a / b < 1.45
            ):
                continue
            if (
                cv.contourArea(ct) / (a * b) < 0.56
                or m[y : y + b, x : x + a].mean() < 0.72
            ):
                continue
            u, v = (x + a / 2) / w, (y + b / 2) / h
            if not 0.23 < u < 0.77 or (y + b) / h > 0.97:
                continue
            if any(
                abs(u - i) < 0.055 and abs(v - j) < 0.09 for i, j, _, _ in candidates
            ):
                continue
            candidates.append([u, v, a / w, b / h])
    aligned = [
        c for c in candidates if sum(abs(c[1] - b[1]) < 0.085 for b in candidates) > 1
    ]
    if len(aligned) < 3:
        return
    door = max(aligned, key=lambda a: a[1] + a[3] / 2)
    if door[1] + door[3] / 2 < 0.72 or door[3] < 0.19:
        return
    # Only accept a doorway with support from adjacent windows.
    windows = [a for a in aligned if a is not door and abs(a[0] - door[0]) > 0.09]
    if len(windows) < 2:
        return
    low = min(c[1] - c[3] / 2 for c in windows)
    roofline = max(0.1, low - 0.035)
    span = 1.0
    if p["porch"] and meta["labels"].get("porch", 0) > 0.1:
        # The eave band can separate attic lights from the main floor.
        eave = float(np.median(mids))
        attic = [c for c in windows if c[1] + c[3] / 2 < eave]
        if len(attic) >= 2:
            roofline = eave
            span = float(
                np.clip(
                    np.median(m[int(0.31 * h) : int(0.39 * h)].mean(1)) * 1.25,
                    0.62,
                    0.86,
                )
            )
            p["levels"] = 1
            p["wall_height"] = max(
                2850.0, min(4300.0, p["door_height"] * (1 - eave) / door[3])
            )
            p["width"] = p["wall_height"] * span * w / h / (1 - eave)
            p["depth"] = p["width"] * 1.18
            meta["roof_color"] = "#756f68"
            windows = [c for c in windows if abs(c[0] - 0.5) + c[2] * 0.5 < span * 0.46]
    p["rise"] = p["wall_height"] * roofline / (1 - roofline)
    p["bays"] = max(2, sum(c[1] > 0.5 for c in windows) + 1)
    meta["layout"] = [p["levels"], p["bays"]]
    meta["openings"] = [
        [
            0.5 + (u - 0.5) / span,
            (v - roofline) / (1 - roofline),
            a / span,
            b / (1 - roofline),
            c is door,
        ]
        for c in windows + [door]
        for u, v, a, b in [c]
    ]
    meta["guidance"] = (
        "Review opening candidates. Levels and hidden depth are inferred. Changing the grid generates replacement openings."
    )


def estimate(img, mask, kind, info, labels):
    meta = {**info, "labels": labels}
    s = Study(kind, Path(info["file"]).stem, DEFAULTS[kind].copy(), meta)
    p = s.params
    if kind == "Interior":
        # The central wall is a hypothesis. Infer wall limits from converging room lines.
        h, w = img.shape[:2]
        lines = cv.HoughLinesP(
            cv.Canny(cv.cvtColor(img, cv.COLOR_RGB2GRAY), 60, 150),
            1,
            np.pi / 180,
            40,
            minLineLength=min(w, h) * 0.12,
            maxLineGap=12,
        )
        pts = []
        if lines is not None:
            for x1, y1, x2, y2 in lines[:, 0]:
                if abs(x2 - x1) < 15 or not 0.18 < abs((y2 - y1) / (x2 - x1)) < 2.8:
                    continue
                near = min(
                    [(x1, y1), (x2, y2)],
                    key=lambda xy: abs(xy[0] - w / 2) + abs(xy[1] - h / 2),
                )
                pts.append(near)
        if len(pts) >= 4:
            a, b = np.ptp(np.percentile(pts, [10, 90], axis=0), axis=0)
            p["width"] = float(np.clip(a / max(b, 1) * p["height"], 2400, 9500))
        meta["wall_line_count"] = len(pts)
        meta["color"] = color(img[: h // 2], np.ones((h // 2, w), np.uint8))
        s.solve()
        return s, None
    if kind == "Desk" and not meta.get("mask_edited"):
        trim_desk(mask)
    (x, y, w, h), m = crop(mask)
    pixels = img[y : y + h, x : x + w]
    meta["bbox"] = [x, y, w, h]
    meta["color"] = color(pixels, m)
    frac = m.mean(1)
    ratio = w / h
    if kind == "Bottle":
        edge = np.argmax(m, axis=1)
        radius = (w - edge - np.argmax(m[:, ::-1], axis=1)) / w
        crossing = np.flatnonzero(radius > 0.86)
        shoulder = float(
            np.clip(1 - (crossing[0] / h if len(crossing) else 0.3), 0.3, 0.83)
        )
        p.update(diameter=round(295 * ratio, 2), shoulder=shoulder * 100)
        p["neck"] = float(np.median(radius[h // 20 : h // 6]) * p["diameter"])
        s.profile = np.interp(
            np.linspace(h - 1, (1 - shoulder) * h, 60), np.arange(h), radius
        ).tolist()
        meta["cap_color"] = color(pixels[: max(1, h // 14)], m[: max(1, h // 14)])
    elif kind == "Chair":
        cuts = np.flatnonzero(
            (frac > 0.64) & (np.arange(h) > 0.32 * h) & (np.arange(h) < 0.78 * h)
        )
        seat = cuts[-1] / h if len(cuts) else 0.55
        p["back_height"] = float(np.clip(450 * seat / (1 - seat) * 0.78, 235, 660))
        p["width"] = float(np.clip(ratio * (450 + p["back_height"]), 300, 800))
        slats = np.count_nonzero(
            np.diff(np.pad(m[h // 6 : h // 3].astype(int), ((0, 0), (1, 1))), axis=1)
            == 1,
            axis=1,
        )
        p["slats"] = int(np.clip(np.median(slats), 1, 10))
        p["back_width"] = p["width"] * 0.86
        bands = []
        for part in (0.11, 0.36):
            row = m[int(h * part)]
            bounds = np.flatnonzero(np.diff(np.r_[0, row, 0])).reshape(-1, 2) / w
            if len(bounds) == p["slats"]:
                bands.append(bounds)
        if len(bands) == 2:
            upper, lower = bands
            # Endpoints stay inside the rail and converge toward the seat.
            hi = (upper.mean(1) - 0.5) / 0.86 + 0.5
            lo = (lower.mean(1) - 0.5) / 0.86 + 0.5
            sizes = np.diff(upper, axis=1).ravel() / 0.86
            if np.all(hi > sizes / 2) and np.all(hi < 1 - sizes / 2):
                meta["slat_profile"] = np.column_stack((lo, hi, sizes)).tolist()
        if "slat_profile" not in meta:
            # A broad panel can exceed the assumed rail width. Preserve the
            # observed fill instead of replacing it with a single thin post.
            n = p["slats"]
            fill = float(np.median(frac[h // 6 : h // 3]))
            if fill > 0.45:
                fraction = min(fill / 0.86, 1.0 if n == 1 else 0.9)
                meta["slat_profile"] = [
                    [(i + 0.5) / n, (i + 0.5) / n, fraction / n] for i in range(n)
                ]
        p["leg_width"] = float(
            np.clip(np.median(frac[h * 4 // 5 : h * 9 // 10]) * p["width"] / 2, 18, 65)
        )
    elif kind in ("Desk", "Cabinet"):
        p["width"] = float(np.clip(ratio * p["height"], 400, 3000))
        if kind == "Desk":
            p["pedestals"] = (
                2 if np.median(frac[int(0.65 * h) : int(0.9 * h)]) > 0.38 else 0
            )
    elif kind == "House":
        edge = np.flatnonzero(frac > 0.68)
        r = float(np.clip(edge[0] / h if len(edge) else 0.3, 0.12, 0.5))
        p["rise"] = p["wall_height"] * r / (1 - r)
        p["width"] = float(np.clip(ratio * (p["wall_height"] + p["rise"]), 4300, 22000))
        p["bays"] = max(2, round(p["width"] / 2800))
        meta["roof_color"] = color(pixels[: h // 4], m[: h // 4])
        meta["color"] = color(pixels[h // 2 :], m[h // 2 :])
        house_features(pixels, m, p, meta)
    elif kind == "Relief":
        p["width"] = 500 * ratio
        return s, relief(img, mask)
    s.solve()
    fit(s, m)
    return s, None


def detect(path):
    image, info = photo(path)
    img = preview(image)
    labels, ids = classify(img)
    mask = mask_for(ids)
    return img, info, labels, ids, guess(labels, mask)
