"""Projection, pose recovery and photo corrections."""

import os

import cv2 as cv
import numpy as np
import pytest

from reconstruct import recognition, render
from reconstruct.parts import DEFAULTS, Study, assembly


def test_pose_between_coarse_angles():
    def desk():
        return Study("Desk", "test", DEFAULTS["Desk"].copy())

    geom = render.geometry(assembly(desk()))
    target, _ = render.silhouette(geom, -17, 13, 640, 480)
    _, mask = recognition.crop(np.uint8(target))
    s = desk()
    recognition.fit(s, mask)
    assert s.meta["fit_iou"] > 0.88
    assert abs(s.meta["yaw"] - (-17)) < 4
    assert abs(s.meta["tilt"] - 13) < 4


@pytest.mark.parametrize("kind", ["Chair", "House", "Bottle"])
def test_coverage_matches_full_renderer(kind, monkeypatch):
    if render._coverage() is None:
        pytest.skip("requires current native rasterizer")
    study = Study(kind, kind, DEFAULTS[kind].copy())
    geom = render.geometry(assembly(study))
    fast, k = render.silhouette(geom, -31, 12, 271, 295)
    monkeypatch.setattr(render, "_coverage", lambda: None)
    full, _ = render.silhouette(geom, -31, 12, 271, 295, k)
    assert fast.any() and np.array_equal(fast, full)


def test_color_excludes_background_and_averages_middle_pair():
    image = np.array([[[1, 100, 200], [15, 77, 40], [250, 250, 250]]], np.uint8)
    assert recognition.color(image, np.uint8([[1, 1, 0]])) == "#085878"


def test_broad_chair_back_is_not_a_thin_post():
    mask = np.zeros((400, 200), np.uint8)
    mask[:210, :] = 1
    mask[210:, 10:30] = mask[210:, 170:190] = 1
    s, _ = recognition.estimate(
        np.zeros((400, 200, 3), np.uint8), mask, "Chair", {"file": "panel.jpg"}, {}
    )
    assert s.params["slats"] == 1
    assert s.meta["slat_profile"] == [[0.5, 0.5, 1.0]]
    back = next(part for part in assembly(s) if part.name == "Back slat 1")
    assert back.mesh.extents[0] == pytest.approx(s.params["back_width"])


def test_box_select_reverse_drag_and_clipping():
    image = np.zeros((420, 600, 3), np.uint8)
    image[100:320, 180:460] = (40, 150, 210)
    image[100:320, 510:560] = (40, 150, 210)
    result = recognition.select_box(image, (490, 370), (-5, 30))
    assert result.shape == image.shape[:2]
    assert result[110:310, 190:450].all()
    assert not result[:, 490:].any()
    with pytest.raises(ValueError):
        recognition.select_box(image, (0, 0), (600, 420))
    with pytest.raises(ValueError):
        recognition.select_box(image, (5, 5), (5, 6))


def test_edited_mask_keeps_user_selected_desk_top():
    mask = np.zeros((220, 260), np.uint8)
    mask[10:70, 90:140] = 1
    mask[70:90, 10:250] = 1
    mask[90:200, 20:40] = mask[90:200, 210:230] = 1
    automatic = mask.copy()
    recognition.trim_desk(automatic)
    assert not automatic[:70].any()
    assert np.array_equal(automatic[70:], mask[70:])
    s, _ = recognition.estimate(
        np.zeros((220, 260, 3), np.uint8),
        mask,
        "Desk",
        {"file": "desk.jpg", "mask_edited": True},
        {},
    )
    assert s.meta["bbox"] == [10, 10, 240, 190]


def test_mask_tools_on_letterboxed_image(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from reconstruct import workbench

    app = QApplication.instance() or QApplication([])
    image = np.zeros((180, 600, 3), np.uint8)
    ids = np.zeros(image.shape[:2], np.uint8)
    cv.rectangle(ids, (170, 20), (430, 160), 1, -1)
    monkeypatch.setattr(
        workbench,
        "detect",
        lambda path: (image, {"file": "box.png"}, {}, ids, "Cabinet"),
    )
    dialog = workbench.Subject(None, "box.png")
    dialog.show()
    app.processEvents()
    target = dialog.target
    before = dialog.mask.copy()
    dialog.tool.setCurrentText("Erase")
    QTest.mouseClick(target, Qt.LeftButton, pos=QPoint(20, 5))
    assert np.array_equal(dialog.mask, before)
    middle = target.rect().center()
    QTest.mousePress(target, Qt.LeftButton, pos=middle - QPoint(90, 0))
    QTest.mouseMove(target, middle)
    app.processEvents()
    QTest.mouseRelease(target, Qt.LeftButton, pos=middle + QPoint(90, 0))
    assert not dialog.mask[90, 250:350].any()
    dialog.undo.click()
    assert np.array_equal(dialog.mask, before)
    dialog.tool.setCurrentText("Add")
    QTest.mouseClick(target, Qt.LeftButton, pos=QPoint(45, middle.y()))
    assert dialog.mask.sum() > before.sum()
    dialog.reset.click()
    assert np.array_equal(dialog.mask, before)
    dialog.tool.setCurrentText("Box select")
    monkeypatch.setattr(workbench, "select_box", lambda *args: 1 - before)
    QTest.mousePress(target, Qt.LeftButton, pos=middle - QPoint(90, 10))
    QTest.mouseRelease(target, Qt.LeftButton, pos=middle + QPoint(90, 10))
    assert np.array_equal(dialog.mask, 1 - before)
    dialog.undo.click()
    assert np.array_equal(dialog.mask, before)
    for i in range(17):
        dialog.paint_mask([(180 + i * 10, 80), (180 + i * 10, 120)], -2)
    for _ in range(16):
        dialog.undo.click()
    assert not dialog.mask[100, 180] and dialog.reset.isEnabled()
    dialog.reset.click()
    assert np.array_equal(dialog.mask, before)
    dialog.reject()
