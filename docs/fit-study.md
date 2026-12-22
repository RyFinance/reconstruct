# Fitting a model to a photograph

The fitter estimates an orthographic view and adjusts a small set of dimensions. It starts with a coarse angle grid, refines yaw and tilt, and alternates smaller pose and dimension changes. For difficult fits below 93% preview overlap, it also tries holding the initial yaw fixed. It chooses between the two candidates at the working mask resolution so gaps between slats count. Bottles use a rotational profile and skip the pose search.

The native renderer now draws just triangle coverage during fitting. OpenCV and older native installations can still use the full rendering path. Box selection uses GrabCut on an image up to 480 pixels on its long side. Brush corrections use the working photo resolution.

## Measurements

The baseline was commit `9d02100`. Both versions used the native macOS renderer and OpenCV 4.14.0 on the same machine. Each row measures a saved selection with the same type and labels. Timings are the median of five estimates after one warm-up. They exclude photo decoding, foreground detection, user edits, the final comparison render and export.

Overlap is the intersection divided by the union of the projected model and selected foreground. Both are centred on the same padded canvas at the working mask resolution. The preview uses a smaller mask during search, so its stored score can differ from this measurement.

| Photo | Before, ms | After, ms | Before overlap | After overlap |
| --- | ---: | ---: | ---: | ---: |
| Bottle | 29.87 | 17.90 | 95.27% | 95.27% |
| Slatted chair | 51.97 | 27.62 | 81.15% | 81.15% |
| Desk with monitor | 52.43 | 24.66 | 76.84% | 81.08% |
| House | 88.46 | 53.02 | 82.54% | 87.98% |

The four medians sum to 222.73 ms before and 123.20 ms after, a 44.7% reduction for this mix. The full app also spends time finding the subject, loading files and building its interface.

Five more photos exposed limits of the default shapes. For two of them the detector selected the wrong subject. A box was drawn around each chair and the type set manually. Both versions received the same corrected masks for the comparison. A broad backrest previously became a thin post when the slat measurements failed. The fallback now estimates how much of the backrest is filled from the upper portion of the mask.

| Additional photo | Before overlap | After overlap |
| --- | ---: | ---: |
| Ornate table | 53.13% | 53.19% |
| Chair with solid back | 39.77% | 78.42% |
| Second ornate table | 68.94% | 68.94% |
| Carved chair, box selected | 54.63% | 64.82% |
| Office chair, box selected | 43.08% | 57.00% |

The selection itself can be wrong, especially in a crowded room. Even a close match can hide incorrect depth or a guessed part layout. A table with carved edges or a swivel chair with arms remains difficult for the rectangular desk and chair models. These images informed development. They cannot establish accuracy on unseen photos or the correctness of physical dimensions.

## Repeating the test

Run the built-in fixtures from the repository root. Append one or more saved object studies to measure your own photos. The local photos and archives used here are excluded from the repository.

```sh
.venv/bin/python -m tools.fit_benchmark
.venv/bin/python -m tools.fit_benchmark /path/to/chair.recon /path/to/desk.recon
```

The built-in fixtures render four angles per model with default dimensions. They start fitting from those same dimensions to isolate camera recovery. The renderer creates both target and prediction, so this is a controlled regression check. Mean overlap across the four poses was as follows.

| Model | Before | After |
| --- | ---: | ---: |
| Chair | 71.44% | 94.47% |
| Desk | 65.56% | 96.66% |
| House | 95.42% | 98.75% |
| Cabinet | 98.24% | 99.61% |
