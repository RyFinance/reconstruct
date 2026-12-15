# Reconstruct

Reconstruct turns a photograph of a flat building façade into editable levels, bays, window modules and a 3D concept mass. The macOS desktop app runs locally. It needs no account, network service or AI model at runtime.

![Rio façade model in the Reconstruct editor](docs/Model.png)

## Start on Apple Silicon

Install the Apple command line tools and [uv](https://docs.astral.sh/uv/). From the repository root run

```sh
uv sync --frozen --python 3.12
.venv/bin/python tools/install.py
open ~/Applications/Reconstruct.app
```

The launcher uses this checkout and its environment. Rerun the installer after moving the folder. To run without the Swift depth helper use `uv run python -m reconstruct.app`. Tested on arm64 macOS 26.3.1 with Python 3.12. The launcher is local and unsigned.

## First reconstruction

1. Choose **Import photo** for a JPEG, PNG or HEIC. Drag the corner markers clockwise from the upper left around one flat façade. Include whole rows and keep the four corners on the same plane.
2. Enter the measured **width and height of the crop** when known. With a single measurement the app estimates the other axis from projected edge lengths. With neither, it assumes 3 m per floor. A perspective warp alone cannot recover true aspect ratio or metric scale. If detection fails, select Manual grid and specify levels and bays.
3. Compare the rectified photo with the fit in **Source**. Amber outlines show candidates and mint outlines show model geometry. An observed cell means there is image support at that address. Its score reflects rectangularity and alignment. It is not a calibrated probability or a measurement. In **Evidence**, missing detections stay unresolved until explicitly filled. Grid changes break correspondence and generated cells are labelled accordingly.
4. **+ View** accepts another image of the same wall with the same four boundaries. It checks the two grids and median alignment, reconciles compatible boxes and fills missing observations. It retains the primary module and stores secondary observations through their fused values and agreement summary. It cannot recover hidden faces or triangulate depth. **Reframe** begins a separate reconstruction from the primary photograph. Save the original project first.
5. Drag the model to orbit, right drag to pan and scroll to zoom. Change the shared window, repeated balconies, material or building properties and press **Apply changes**. Click a window or choose a navigator entry to make an individual override, including a door or empty cell. Escape returns to building settings. Commands include `floors 14`, `select 1 4`, `width 21` and `fit`. Edits use metres except leaf thickness in mm. Imperial switches display dimensions in the viewport, status and paper sheets.
6. **Plan** offers two speculative corridor layouts. **Revision** overlays the previous saved edit in coral. Select a history row to inspect it or restore it as a new revision. **Save** writes a portable .recon archive containing the working image, rectification, parameters and revision history. It includes photo information. Keep your original full-resolution photo separately.
7. Export an A3 elevation as PDF or SVG at a selected scale, or a layered model-space DXF in millimetres. GLB uses metres and shared meshes, OBJ uses metres, STL uses millimetres. The mesh parts are individual closed boxes with shared boundaries. STL is not a boolean-unioned print solid. Dreambuilt JSON transfers front openings and levels in feet with empty room lists.

![Aligned input and fitted openings](docs/Source.png)

The sample image is [Wilfredor's Rio de Janeiro tower façade](https://commons.wikimedia.org/wiki/File:Facade_of_a_tower_block_in_downtown_Rio_de_Janeiro,_Rio_de_Janeiro.jpg), CC0. The crop shows only part of the tower. The example models the visible area, assumes a flat roof and rectangular mass, and leaves one unsupported bay empty.

## Proportions and limits

**Rules** sets project intervals. The prototype defaults are design priors, not code requirements. Strict mode blocks violations with the offending quantity and range. A component exception or advisory mode preserves unusual geometry and reports it. Invalid geometry, overlapping openings and out-of-bounds edits remain blocked.

For example a 900 × 2100 mm door with a 50 mm leaf has width/thickness 18 and height/thickness 42. Both pass. A 117 mm leaf has height/thickness near 18 and fails both that check and the 30–65 mm thickness range. Thickness is a parameter in the exported solid. A frontal photo cannot establish it.

The detector targets repeated rectilinear openings. Glare, shadow, pane subdivisions, curtains, inconsistent spacing, trees and strong lens distortion can confuse it. The app does not classify entrances or balconies automatically. Depth, material, roof, hidden faces and interiors require review. The concept output is unsuitable for surveying, construction or structural decisions.

## Reproduce

```sh
uv run python -m pytest -q
uv run ruff check
uv run python -m tools.benchmark
uv run python -m tools.study /path/to/Rio.jpg out
```

For the photo comparison append a full-frame photo path to the benchmark command. See [methods and evidence](docs/methods.md) and [raw measurements](docs/benchmark.json). The project is MIT licensed. Dependencies retain their respective licenses.
