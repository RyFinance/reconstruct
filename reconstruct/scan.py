"""Local calibrated depth and two-view reconstruction in the first camera frame."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
import trimesh as tm

from .parts import Study
from .recognition import preview
from .vision import photo


def study(name, meta):
    return Study("Scan", name, {"scale": 1.0}, meta)


def surface(points, rgb, valid, step=3, jump=0.055):
    """Make an open surface, leaving invalid samples and depth jumps unbridged."""
    xyz = points[::step, ::step]
    good = valid[::step, ::step] & np.isfinite(xyz).all(2) & (xyz[:, :, 2] > 0)
    h, w = good.shape
    ids = np.arange(w * h).reshape(h, w)[:-1, :-1].ravel()
    faces = np.vstack([ids[:, None] + v for v in [[0, w, 1], [1, w, w + 1]]])
    faces = faces[good.ravel()[faces].all(1)]
    z = xyz[:, :, 2].ravel()[faces]
    faces = faces[np.ptp(z, axis=1) < z.min(1) * jump]
    occupied = np.zeros(h * w, np.uint8)
    occupied[faces] = 1
    _, labels, stats, _ = cv.connectedComponentsWithStats(occupied.reshape(h, w))
    keep = stats[:, cv.CC_STAT_AREA] >= max(6, occupied.sum() * 0.00045)
    faces = faces[keep[labels.ravel()[faces[:, 0]]]]
    if len(faces) < 50:
        raise ValueError(
            "Too little consistent surface. Capture more texture or a smaller angle change."
        )
    index, inverse = np.unique(faces.ravel(), return_inverse=True)
    v = xyz.reshape(-1, 3)[index]
    v = v[:, [0, 2, 1]] * [1, 1, -1]
    colors = rgb[::step, ::step].reshape(-1, 3)[index]
    return tm.Trimesh(v, inverse.reshape(-1, 3), vertex_colors=colors, process=False)


def depth_surface(depth, image, intrinsics):
    fx, fy, cx, cy = intrinsics
    if min(fx, fy) <= 0:
        raise ValueError("Invalid camera calibration")
    h, w = depth.shape
    y, x = np.indices((h, w))
    xyz = np.stack([(x - cx) * depth / fx, (y - cy) * depth / fy, depth], axis=2)
    return surface(
        xyz * 1000,
        cv.resize(image, (w, h)),
        (depth > 0.05) & (depth < 150),
        max(1, round(max(h, w) / 400)),
    )


def apple(path):
    helper = Path(sys.prefix) / "bin/reconstruct-depth"
    image, meta = photo(path)
    with TemporaryDirectory() as d:
        dest = Path(d) / "depth.bin"
        result = subprocess.check_output([helper, path, dest], timeout=20, text=True)
        if not dest.is_file():
            raise ValueError(
                "A calibrated, absolute Apple depth map is required. " + result
            )
        data = np.fromfile(dest, dtype="<f4")
    w, h = map(int, data[:2])
    mesh = depth_surface(data[6:].reshape(h, w), image, data[2:6])
    meta.update(
        metric_depth=True,
        scale_note="Apple absolute depth • approximate mm",
        guidance="Open depth surface. Inspect occlusion edges and missing samples.",
    )
    return study(path.stem, meta), image, mesh


def matches(a, b):
    detector = cv.SIFT_create(nfeatures=4600)
    k1, d1 = detector.detectAndCompute(a, None)
    k2, d2 = detector.detectAndCompute(b, None)
    if d1 is None or d2 is None or min(len(d1), len(d2)) < 25:
        raise ValueError("Too few image features.")
    pairs = cv.BFMatcher().knnMatch(d1, d2, k=2)
    good = [u for u, v in pairs if u.distance < 0.72 * v.distance]
    if len(good) < 30:
        raise ValueError(
            "Insufficient overlap or texture. Capture the same scene from slightly farther to one side."
        )
    return np.float64([k1[u.queryIdx].pt for u in good]), np.float64(
        [k2[u.trainIdx].pt for u in good]
    )


def camera_pose(a, b, K):
    x, y = matches(a, b)
    _, planar = cv.findHomography(x, y, cv.RANSAC, 1.8)
    if planar is not None and planar.mean() > 0.91:
        raise ValueError(
            "The images look planar or show only rotation. Move sideways to capture parallax."
        )
    E, mask = cv.findEssentialMat(x, y, K, method=cv.RANSAC, prob=0.999, threshold=0.95)
    if E is None:
        raise ValueError("No consistent camera motion")
    count, R, t, mask = cv.recoverPose(E, x, y, K, mask=mask)
    if count < 25 or count / len(x) < 0.25:
        raise ValueError("Not enough points in front of both cameras.")
    x, y = x[mask.ravel() > 0], y[mask.ravel() > 0]
    P = K @ np.eye(3, 4)
    Q = K @ np.column_stack((R, t))
    hom = cv.triangulatePoints(P, Q, x.T, y.T)

    def error(camera, px):
        projected = camera @ hom
        return np.linalg.norm((projected[:2] / projected[2]).T - px, axis=1)

    err = float(np.median((error(P, x) + error(Q, y)) / 2))
    if not np.isfinite(err) or err > 1.5:
        raise ValueError("Camera fit exceeds 1.5 px median error.")
    return R, t, x, y, err, (hom[:3] / hom[3]).T


def stereo(img1, img2, f35=0, baseline=0, tracks=None):
    if img1.shape != img2.shape:
        raise ValueError("Use images with matching dimensions, orientation and zoom.")
    h, w = img1.shape[:2]
    if min(w, h) < 150:
        raise ValueError("Use a larger image pair.")
    f = max(w, h) * f35 / 36 if f35 else 0.95 * max(w, h)
    K = np.float64([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    a, b = [cv.cvtColor(i, cv.COLOR_RGB2GRAY) for i in (img1, img2)]
    R, t, x, y, error, sparse = camera_pose(a, b, K)
    if abs(t[0, 0]) < 0.62:
        raise ValueError("Use a horizontal camera movement with fixed zoom.")
    R1, R2, P1, P2, Q, _, _ = cv.stereoRectify(
        K,
        None,
        K,
        None,
        (w, h),
        R,
        t * (baseline or 100),
        flags=cv.CALIB_ZERO_DISPARITY,
        alpha=0,
    )
    if not 0.25 * f < P1[0, 0] < 3 * f:
        raise ValueError(
            "Extreme rectification. Reduce rotation and keep the camera level."
        )

    def rectify(im, U, P):
        maps = cv.initUndistortRectifyMap(K, None, U, P, (w, h), cv.CV_32FC1)
        return cv.remap(im, *maps, cv.INTER_LINEAR)

    left, right = rectify(img1, R1, P1), rectify(img2, R2, P2)
    gray_left, r = [cv.cvtColor(i, cv.COLOR_RGB2GRAY) for i in (left, right)]
    u = cv.undistortPoints(x[:, None], K, None, R=R1, P=P1)[:, 0]
    v = cv.undistortPoints(y[:, None], K, None, R=R2, P=P2)[:, 0]
    if np.median(abs(u[:, 1] - v[:, 1])) > 1.25:
        raise ValueError("Rectified features disagree vertically.")
    disparities = u[:, 0] - v[:, 0]
    if np.median(abs(disparities)) < 3:
        raise ValueError("Insufficient stereo separation.")
    n = min(
        (w // 48) * 16,
        max(
            32, int(np.ceil((np.percentile(abs(disparities), 98) * 1.35 + 8) / 16)) * 16
        ),
    )

    def match(a, b, sign):
        offset = 0 if sign > 0 else -n
        obj = cv.StereoSGBM_create(
            minDisparity=offset,
            numDisparities=n,
            blockSize=5,
            P1=200,
            P2=800,
            disp12MaxDiff=1,
            uniquenessRatio=9,
            speckleWindowSize=65,
            speckleRange=2,
            mode=cv.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        d = obj.compute(a, b).astype(np.float32) / 16
        d[d < offset] = 0
        return d

    sign = np.sign(np.median(disparities))
    d = match(gray_left, r, sign)
    reverse = match(r, gray_left, -sign)
    cols = np.rint(np.arange(w) - d).astype(int)
    valid = (
        (np.abs(d) > 2)
        & (cols >= 0)
        & (cols < w)
        & (np.abs(d + reverse[np.arange(h)[:, None], np.clip(cols, 0, w - 1)]) < 1.25)
    )
    xyz = cv.reprojectImageTo3D(d, Q)
    valid &= (xyz[:, :, 2] > 0) & np.isfinite(xyz).all(2)
    # Tiny disparities produce isolated fragments many metres behind the scene.
    # Keep the supported depth band, with margin for foreground and background.
    reliable = np.abs(disparities)
    valid &= (abs(d) > 0.55 * np.percentile(reliable, 2)) & (
        abs(d) < 1.65 * np.percentile(reliable, 98)
    )
    if valid.mean() < 0.04:
        raise ValueError("Less than 4% of pixels agree between the views.")
    mesh = surface(xyz, left, valid, max(2, round(w / 340)))
    if tracks is not None:
        tracks.update(
            R=R, t=t.ravel(), unrectify=R1.T, first=x, second=y, points=sparse
        )
    meta = {
        "reprojection": error,
        "matched_features": len(x),
        "consistent_pixels": float(valid.mean()),
        "rotation": R.tolist(),
        "translation_direction": t.ravel().tolist(),
        "baseline_mm": baseline,
        "focal_pixels": f,
        "scale_note": f"{baseline:g} mm baseline • estimated depth"
        if baseline
        else "Relative depth • assumed 100 mm baseline",
        "guidance": f"{len(x)} triangulated matches • {valid.mean():.0%} stereo pixel agreement. Open visible surface. "
        + ("EXIF focal estimate." if f35 else "Assumed focal length."),
    }
    return mesh, left, meta


def frames(path):
    video = cv.VideoCapture(str(path))
    candidates = []
    try:
        total = int(video.get(cv.CAP_PROP_FRAME_COUNT))
        if total < 5:
            raise ValueError("Cannot read enough frames.")
        for i in np.linspace(0, total - 1, min(total, 22), dtype=int):
            video.set(cv.CAP_PROP_POS_FRAMES, int(i))
            ok, img = video.read()
            if ok:
                image = preview(cv.cvtColor(img, cv.COLOR_BGR2RGB), 1100)
                quality = cv.Laplacian(
                    cv.cvtColor(image, cv.COLOR_RGB2GRAY), cv.CV_32F
                ).var()
                candidates.append((int(i), float(quality), image))
    finally:
        video.release()
    if len(candidates) < 3:
        raise ValueError("Insufficient video coverage.")
    best = sorted(candidates, key=lambda p: -p[1])[:14]
    selected = []
    for group in np.array_split(np.arange(len(candidates)), min(7, len(candidates))):
        selected.append(max([candidates[i] for i in group], key=lambda c: c[1]))
    try:
        mesh, img, meta = sequence([c[2] for c in selected], partial=True)
        meta["video_frames"] = [selected[i][0] for i in meta["view_indices"]]
        return study(path.stem, meta), img, mesh
    except ValueError:
        pass
    pairs = [
        (abs(abs(i - j) / total - 0.14), i, j, a, b)
        for i, _, a in best
        for j, _, b in best
        if i < j
    ]
    for _, i, j, a, b in sorted(pairs, key=lambda p: p[0])[:10]:
        try:
            mesh, img, meta = stereo(a, b)
            meta.update(video_frames=[i, j])
            return study(path.stem, meta), img, mesh
        except (ValueError, cv.error):
            continue
    raise ValueError(
        "No compatible stereo pair. Try a slow sideways pass at fixed zoom."
    )


def import_scan(paths, baseline=0):
    path = paths[0]
    ext = path.suffix.lower()
    if 2 < len(paths) <= 12:
        images = []
        for file in paths:
            frame, info = photo(file)
            if not images:
                focal = info["equivalent_mm"]
            images.append(preview(frame, 1100))
        mesh, img, meta = sequence(images, focal, baseline)
        meta["sources"] = [file.name for file in paths]
        return study(path.stem, meta), img, mesh
    if len(paths) == 2:
        a, info = photo(path)
        b, _ = photo(paths[1])
        mesh, img, meta = stereo(
            preview(a, 1280), preview(b, 1280), info["equivalent_mm"], baseline
        )
        return study(path.stem, meta), img, mesh
    if len(paths) != 1:
        raise ValueError(
            "Select one video, surface, depth photo or 2–12 overlapping photos."
        )
    if ext == ".rscan":
        return capture_set(path)
    if ext in (".mov", ".mp4", ".m4v", ".avi"):
        return frames(path)
    if ext in (".obj", ".stl", ".ply", ".glb"):
        mesh = tm.load_scene(path, allow_remote=False).to_mesh()
        if not len(mesh.faces):
            raise ValueError("This input has no triangles. A surface mesh is required.")
        if len(mesh.faces) > 1200000:
            raise ValueError("Reduce the input to 1.2 million triangles.")
        if ext == ".glb":
            mesh.apply_transform(
                tm.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
            )
        if ext in (".glb", ".obj"):
            mesh.apply_scale(1000)
        if not np.isfinite(mesh.vertices).all():
            raise ValueError("Invalid vertices")
        return (
            study(
                path.stem,
                {
                    "scale_note": "Imported • OBJ/GLB metres, STL/PLY mm",
                    "guidance": "Confirm source units before use.",
                },
            ),
            None,
            mesh,
        )
    return apple(path)


def capture_set(path):
    import base64
    import json

    if path.stat().st_size > 200_000_000:
        raise ValueError("Capture set too large")
    data = json.loads(path.read_bytes())
    if data["version"] != 1 or not 1 <= len(data["frames"]) <= 16:
        raise ValueError("Unknown or empty capture")
    meshes = []
    for sample in data["frames"]:
        w, h = sample["width"], sample["height"]
        if not (1 < w <= 2048 and 1 < h <= 2048):
            raise ValueError("Invalid depth dimensions")

        def unpack(key, dtype, sample=sample, h=h, w=w):
            return np.frombuffer(
                base64.b64decode(sample[key], validate=True), dtype
            ).reshape(h, w)

        rgb = cv.imdecode(
            np.frombuffer(base64.b64decode(sample["jpeg"], validate=True), np.uint8),
            cv.IMREAD_COLOR,
        )
        if rgb is None:
            raise ValueError("Missing camera image")
        image = cv.cvtColor(rgb, cv.COLOR_BGR2RGB)
        if not meshes:
            source = preview(image)
        depth = unpack("metres", "<f4").copy()
        depth[unpack("confidence", "u1") < 1] = np.nan
        mesh = depth_surface(depth, image, sample["intrinsics"])
        pose = np.array(sample["transform"], dtype=float).reshape(4, 4)
        if (
            not np.isfinite(pose).all()
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=0.002)
            or not np.allclose(pose[3], [0, 0, 0, 1])
        ):
            raise ValueError("Invalid camera pose")
        pose[:3, 3] *= 1000
        # Camera coordinates here are +X right, +Y forward, +Z up. ARKit
        # uses +X right, +Y up, -Z forward. Conjugate the full camera pose.
        to_ar = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
        mesh.apply_transform(to_ar.T @ pose @ to_ar)
        meshes.append(mesh)
    merged = tm.util.concatenate(meshes)
    meta = {
        "metric_depth": True,
        "scale_note": "ARKit • approximate metric depth",
        "guidance": f"{len(meshes)} registered depth frames. Overlapping surfaces are retained. Check tracking drift.",
    }
    return study(path.stem, meta), source, merged


def sequence(images, f35=0, baseline=0, partial=False):
    """Register consecutive stereo surfaces using shared three-view feature tracks."""
    # +Y forward and +Z up in the model. +Z forward and +Y down in vision.
    conversion = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    previous = {}
    to_world = np.eye(3)
    origin = np.zeros(3)
    meshes = []
    errors = []
    accepted = [0]
    for i in range(1, len(images)):
        tr = {}
        try:
            mesh, _, pair = stereo(images[accepted[-1]], images[i], f35, 1, tr)
            if previous:
                common = [
                    (previous[tuple(pt)], pos)
                    for pt, pos in zip(tr["first"], tr["points"], strict=True)
                    if tuple(pt) in previous
                ]
                if len(common) < 18:
                    raise ValueError("Too few features tracked across three views.")
                old, new = np.array(common).transpose(1, 0, 2)
                ratios = old[:, 2] / new[:, 2]
                scale = float(np.median(ratios))
                spread = np.median(abs(ratios / scale - 1))
                if not np.isfinite(scale) or scale <= 0 or not spread < 0.09:
                    raise ValueError(
                        "Depth estimates disagree across views. Reduce camera motion."
                    )
            else:
                scale = baseline or 100.0
                meta = pair
        except (ValueError, cv.error):
            if partial:
                continue
            raise
        transform = np.eye(4)
        transform[:3, :3] = (
            conversion @ to_world @ tr["unrectify"] @ conversion.T * scale
        )
        transform[:3, 3] = conversion @ origin
        mesh.apply_transform(transform)
        meshes.append(mesh)
        errors.append(pair["reprojection"])
        accepted.append(i)
        to_world = to_world @ tr["R"].T
        origin = origin - to_world @ tr["t"] * scale
        second = (tr["points"] @ tr["R"].T + tr["t"]) * scale
        previous = {
            tuple(pt): point for pt, point in zip(tr["second"], second, strict=True)
        }
    if not meshes:
        raise ValueError("No view pair had consistent parallax.")
    meta.update(
        baseline_mm=baseline,
        view_indices=accepted,
        reprojection=float(np.median(errors)),
        scale_note=f"Initial baseline {baseline:g} mm"
        if baseline
        else "Relative depth • assumed 100 mm initial baseline",
        guidance=f"{len(accepted)} of {len(images)} views registered. Overlaps retained. Check for drift and missing surfaces.",
    )
    return tm.util.concatenate(meshes), images[0], meta
