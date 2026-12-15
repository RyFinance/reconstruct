"""Run from the project root with python -m tools.benchmark."""

import json
import resource
import sys
import time
from pathlib import Path
from statistics import mean

import numpy as np

from reconstruct.model import address
from reconstruct.solids import boxes
from reconstruct.vision import analyze, photo
from tests.test_engine import scene


# Separate from the development fixtures. Do not tune against this split.
def run():
    output = []
    for rows, cols, seed, sigma in [
        (7, 5, 709, 12),
        (12, 8, 711, 18),
        (6, 11, 719, 23),
        (15, 7, 727, 26),
    ]:
        img, points = scene(rows, cols, seed, sigma)
        expected = {address(i, j) for i in range(rows) for j in range(cols)} - {
            address(rows - 3, 1)
        }
        for constraints in (False, True):
            start = time.perf_counter()
            m, _ = analyze(img, points, cols * 3, rows * 3, constrain=constraints)
            ms = (time.perf_counter() - start) * 1000
            observed = set(m.observations)
            errors = []
            for f, b, v, x, z in m.cells():
                errors.append(
                    np.hypot(x + v.w / 2 - 3 * (b + 0.5), z + v.h / 2 - 3 * (f + 0.525))
                )
            output.append(
                {
                    "case": seed,
                    "constraints": constraints,
                    "grid": [m.floors, m.bays],
                    "floor_count_correct": rows == m.floors,
                    "precision": len(expected & observed) / len(observed),
                    "recall": len(expected & observed) / len(expected),
                    "center_error_mm": round(float(mean(errors)) * 1000, 2),
                    "size_mae_mm": round(
                        500 * (abs(m.module.w - 1.5) + abs(m.module.h - 1.65)), 2
                    ),
                    "boxes_positive": all(min(box.size) > 0 for box in boxes(m)),
                    "ms": round(ms, 1),
                }
            )
    if len(sys.argv) > 1:
        img, _ = photo(Path(sys.argv[1]))
        h, w = img.shape[:2]
        for prior in [False, True]:
            start = time.perf_counter()
            m, _ = analyze(
                img, [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], constrain=prior
            )
            output.append(
                {
                    "case": "uncalibrated photo",
                    "constraints": prior,
                    "grid": [m.floors, m.bays],
                    "detections": len(m.observations),
                    "ms": round((time.perf_counter() - start) * 1000, 1),
                }
            )
    print(
        json.dumps(
            {
                "cases": output,
                "peak_RSS_MiB": round(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    / (1024**2 if sys.platform == "darwin" else 1024),
                    1,
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    run()
