from dataclasses import replace

import cv2 as cv
import numpy as np
import pytest

from reconstruct.model import address, demo
from reconstruct.vision import analyze, rectify


def scene(rows=9, cols=6, seed=0, noise=6):
    # Independent ground truth: 3 m square bays, a dark punched opening per bay
    rng = np.random.default_rng(seed)
    w, h = cols * 100, rows * 100
    img = np.full((h, w, 3), 210, np.uint8)
    for i in range(rows):
        for j in range(cols):
            if (i, j) == (2, 1):
                continue
            x = j * 100 + 25 + int(rng.integers(-2, 3))
            y = i * 100 + 20 + int(rng.integers(-2, 3))
            img[y : y + 55, x : x + 50] = [40, 55, 65]
    corners = np.float32([[135, 55], [w + 10, 80], [w + 105, h + 45], [35, h + 90]])
    matrix = cv.getPerspectiveTransform(
        np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]), corners
    )
    photo = cv.warpPerspective(img, matrix, (w + 150, h + 125))
    return np.clip(photo + rng.normal(0, noise, photo.shape), 0, 255).astype(
        "uint8"
    ), corners


@pytest.mark.parametrize("rows,cols", [(9, 6), (14, 5), (4, 10)])
def test_reconstruct(rows, cols):
    image, corners = scene(rows, cols)
    model, _ = analyze(image, corners, cols * 3, rows * 3)
    assert (model.floors, model.bays) == (rows, cols)
    assert len(model.observations) == rows * cols - 1
    assert model.at(rows - 3, 1).kind == "empty"
    assert abs(model.module.w - 1.5) < 0.08 and abs(model.module.h - 1.65) < 0.08
    assert not model.validate()


def test_rules():
    b = demo()
    k = address(0, 3)
    b.edits[k] = replace(b.edits[k], w=0.90, h=2.1, leaf=0.05)
    assert not b.validate()
    b.edits[k].leaf = 2.1 / 18
    with pytest.raises(ValueError, match="Height / thickness"):
        b.validate()
    b.edits[k].exception = True
    assert k in b.validate()
    b.edits[k].dx = 2.8
    with pytest.raises(ValueError, match="overlap"):
        b.validate()


def test_no_signal():
    with pytest.raises(ValueError, match="No reliable"):
        analyze(
            np.zeros((300, 300, 3), np.uint8), [[0, 0], [299, 0], [299, 299], [0, 299]]
        )
    with pytest.raises(ValueError):
        rectify(
            np.zeros((300, 300, 3), np.uint8), [[0, 0], [299, 299], [299, 0], [0, 299]]
        )
