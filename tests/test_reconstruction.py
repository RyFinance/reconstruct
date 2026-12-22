"""Geometry and recovery checks independent of Vision model versions."""

from copy import deepcopy

import cv2 as cv
import numpy as np
import pytest
import trimesh as tm

from reconstruct import studies
from reconstruct.model import address, demo
from reconstruct.parts import DEFAULTS, Study, assembly
from reconstruct.recognition import estimate, guess
from reconstruct.render import frame
from reconstruct.scan import depth_surface, stereo


@pytest.mark.parametrize(
    "kind", ["Chair", "Desk", "House", "Bottle", "Cabinet", "Interior"]
)
def test_closed_parts_and_exchange(kind, tmp_path):
    s = Study(kind, kind, DEFAULTS[kind].copy())
    s.solve()
    parts = assembly(s)
    assert all(a.mesh.is_volume for a in parts)
    path = tmp_path / "geometry.glb"
    studies.export(s, None, path)
    imported = tm.load_scene(path)
    assert len(imported.geometry) == len(parts)
    expected = np.ptp(np.vstack([a.mesh.bounds for a in parts]), axis=0)
    assert np.allclose(imported.extents[[0, 2, 1]] * 1000, expected, atol=0.01)
    img, pick = frame(parts, 500, 400)
    assert (pick >= 0).sum() > 2000 and pick.max() < len(parts)


def test_supports_and_edit_modes():
    s = Study("Chair", "Test", {**DEFAULTS["Chair"], "thickness": 175}, mode="Strict")
    with pytest.raises(ValueError):
        s.solve()
    s.mode = "Advisory"
    assert s.solve() and s.params["thickness"] == 175
    s.mode = "Adaptive"
    assert s.solve() and s.params["thickness"] < 100
    s.calibrate("width", 512)
    m = assembly(s)
    for part in m:
        if part.group == "Legs":
            assert np.allclose(part.mesh.bounds[:, 2], [0, m[0].mesh.bounds[0, 2]])
    assert np.isclose(m[0].mesh.extents[0], 512)


def test_door_thickness_intersection():
    m = demo()
    m.rules.adaptive = True
    door = m.edits[address(0, 3)]
    door.leaf = 0.14
    m.adapt()
    assert door.leaf == pytest.approx(0.065) and not m.validate()
    m.references["height"] = m.height
    m.rules.storey = (3.3, 4.0)
    m.adapt()
    assert m.height == m.references["height"]


def test_bottle_profile_and_archive(tmp_path):
    img = np.full((460, 260, 3), 245, np.uint8)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv.rectangle(mask, (65, 141), (195, 420), 1, -1)
    cv.rectangle(mask, (107, 20), (153, 150), 1, -1)
    img[mask > 0] = [90, 120, 75]
    assert guess({}, mask) == "Bottle"
    s, _ = estimate(img, mask, "Bottle", {"file": "example.jpg"}, {})
    assert s.meta["fit_iou"] >= s.meta["initial_iou"]
    changed = deepcopy(s)
    changed.calibrate("height", 340)
    changed.textured = True
    changed.colors["Closure"] = "#dddddd"
    changed.materials["Closure"] = "Steel"
    path = tmp_path / "study.recon"
    studies.save(path, [s, changed], 1, img, mask, None)
    versions, index, image, restored, _ = studies.load(path)
    assert versions[index].params["height"] == pytest.approx(340)
    assert versions[0].params["height"] != 340 and np.array_equal(restored, mask)
    mesh = tmp_path / "bottle.glb"
    studies.export(versions[index], None, mesh, image, restored)
    glb = tm.load_scene(mesh)
    assert glb.geometry["Vessel"].visual.material.baseColorTexture is not None
    assert glb.geometry["Closure"].visual.material.metallicFactor == pytest.approx(0.85)


def test_depth_preserves_gaps_and_scale():
    depth = np.full((90, 120), 2.0)
    depth[:, 60:] = 4.0
    depth[20:40, 20:40] = np.nan
    mesh = depth_surface(depth, np.zeros((90, 120, 3), np.uint8), [100, 100, 60, 45])
    assert np.allclose(mesh.bounds[:, 1], [2000, 4000])
    assert np.ptp(mesh.triangles[:, :, 1], axis=1).max() == 0
    assert np.isfinite(mesh.vertices).all()


def test_two_depths_and_rotation_rejection():
    rng = np.random.default_rng(519)
    left = rng.integers(0, 255, (480, 720, 3), dtype=np.uint8)
    left = cv.GaussianBlur(left, (5, 5), 1)
    right = np.zeros_like(left)
    for i, shift in enumerate([20, 40]):
        sl = slice(240 * i, 240 * (i + 1))
        right[sl, :-shift] = left[sl, shift:]
    mesh, _, meta = stereo(left, right, 36, 100)
    assert meta["matched_features"] > 60 and meta["reprojection"] < 1
    # f=720 pixels, baseline=100 mm, disparity 20 and 40 px
    assert np.allclose(
        np.percentile(mesh.vertices[:, 1], [20, 80]), [1800, 3600], rtol=0.07
    )
    with pytest.raises(ValueError):
        stereo(left, left, 36, 100)


def test_registered_arkit_frames(tmp_path):
    import base64
    import json

    from reconstruct.scan import import_scan

    def packed(arr):
        return base64.b64encode(arr.tobytes()).decode()

    image = np.full((32, 40, 3), 128, np.uint8)
    frame = dict(
        width=40,
        height=32,
        intrinsics=[60, 60, 20, 16],
        metres=packed(np.full((32, 40), 2, "<f4")),
        confidence=packed(np.full((32, 40), 2, np.uint8)),
        jpeg=packed(cv.imencode(".jpg", image)[1]),
        transform=np.eye(4).ravel().tolist(),
    )
    second = deepcopy(frame)
    second["transform"][3] = 0.25
    second["transform"][7] = 0.1
    second["transform"][11] = -0.5
    path = tmp_path / "room.rscan"
    path.write_text(json.dumps(dict(version=1, frames=[frame, second])))
    study, image, mesh = import_scan([path])
    assert study.meta["metric_depth"] and len(mesh.faces) == 2 * 31 * 39 * 2
    a, b = np.split(mesh.vertices, 2)
    assert np.allclose(b - a, [250, 500, 100])
    assert np.allclose(mesh.bounds[:, 1], [2000, 2500])
    studies.save(tmp_path / "room.recon", [study], 0, image, None, mesh)
    restored = studies.load(tmp_path / "room.recon")[-1]
    assert np.array_equal(restored.vertices, mesh.vertices)
