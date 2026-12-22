"""Compare fit time and silhouette overlap on saved masks and synthetic poses.

Run python -m tools.fit_benchmark [study.recon ...] from the repository root.
Photo timings exclude segmentation, loading, validation rendering and export.
"""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2 as cv
import numpy as np

from reconstruct import studies
from reconstruct.parts import DEFAULTS, Study, assembly
from reconstruct.recognition import crop, estimate, fit
from reconstruct.render import geometry, iou, native, silhouette


def evaluate(run, target, repeats):
    times = []
    for _ in range(repeats + 1):
        start = perf_counter()
        s = run()
        times.append(1000 * (perf_counter() - start))
    h, w = target.shape
    mesh = geometry(assembly(s))
    # Pad the frame so overhanging predictions count against overlap.
    pred, _ = silhouette(
        mesh, s.meta["yaw"], s.meta["tilt"], w + 32, h + 32, s.meta["projection_scale"]
    )
    return median(times[1:]), iou(pred, np.pad(target > 0, 16))


def saved(path, repeats):
    history, index, image, mask, _ = studies.load(path)
    sample = history[index]
    if "projection_scale" not in sample.meta or mask is None:
        raise ValueError(f"{path.name} does not contain a fitted object mask")
    _, target = crop(mask)

    def run():
        info = {"file": path.name, "mask_edited": sample.meta.get("mask_edited", False)}
        return estimate(
            image, mask.copy(), sample.kind, info, sample.meta.get("labels", {})
        )[0]

    return evaluate(run, target, repeats)


def generated(kind, yaw, tilt, repeats):
    # Keep dimensions known at initialization to isolate pose recovery.
    def create():
        return Study(kind, "fixture", DEFAULTS[kind].copy())

    mesh = geometry(assembly(create()))
    canvas, _ = silhouette(mesh, yaw, tilt, 720, 720)
    _, target = crop(np.uint8(canvas))

    def run():
        study = create()
        fit(study, target)
        return study

    return evaluate(run, target, repeats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", nargs="*", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    print("Raster:", "native" if native() else "OpenCV", cv.__version__)
    for path in args.studies:
        ms, overlap = saved(path, args.repeats)
        print(f"{path.name:28s} {ms:7.2f} ms  {overlap:.2%}")
    for kind in ("Chair", "Desk", "House", "Cabinet"):
        cases = [
            generated(kind, yaw, tilt, args.repeats)
            for yaw, tilt in ((-19, 13), (7, 21), (31, 5), (-6, 3))
        ]
        print(
            f"{kind:12s} synthetic poses  {np.mean(cases, axis=0)[0]:7.2f} ms  "
            f"{np.mean(cases, axis=0)[1]:.2%}"
        )
