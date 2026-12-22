# Reconstruct

Reconstruct turns photos into editable 3D concepts on macOS. Fit a chair, desk, cabinet, bottle or house to its outline, or turn a flat façade into levels, bays and window modules. The desktop app processes photos locally.

![Rio façade model in the Reconstruct editor](docs/Model.png)

## Start on Apple Silicon

Install the Apple command line tools and [uv](https://docs.astral.sh/uv/). From the repository root run

```sh
uv sync --frozen --python 3.12
.venv/bin/python tools/install.py
open ~/Applications/Reconstruct.app
```

The launcher uses this checkout and its environment. Rerun the installer after moving the folder. To run without the Swift depth helper use `uv run python -m reconstruct.app`. Tested on arm64 macOS 26.3.1 with Python 3.12. The launcher is local and unsigned.

## Fit an object

1. Choose **Import photo** and check the orange outline and the subject type. Use **Pick object** to switch between detected subjects. Select a type yourself if the automatic choice is wrong.
2. If detection missed your subject, choose **Box select** and drag a rectangle around it. Leave some background outside the rectangle. Check the subject type again, especially in busy scenes. Box selection changes the outline and keeps the current type.
3. Use **Add** to paint in missing parts and **Erase** to remove background. Set the brush diameter in working-image pixels. **Undo** or ⌘Z reverses up to 16 changes. **Reset** restores the automatic selection for the current subject. The source photo stays untouched.
4. Click **Reconstruct**, then open **Fit error**. Blue shows selected pixels the model missed, orange shows excess model area and mint traces the projected outline. Compare the gaps between legs or slats as well as the outer edges.
5. Adjust the parts and use **Scale to measurement** with a known dimension. Save a **.recon** study to retain the working image, selection and model. Export a GLB for a 3D viewer.

A single silhouette leaves the physical scale, depth and hidden parts uncertain. Curved furniture and ornate details are approximated by the available parts. **Relief** generates a shallow surface for other shapes. **Interior** uses the full image as a room reference and disables the selection tools.

## Reconstruct a façade

1. Choose **Import photo** for a JPEG, PNG or HEIC. Try **Façade** and **Reconstruct** for automatic fitting. For a precise crop choose **Set façade corners manually** instead. Drag the corner markers clockwise from the upper left around one flat façade. Include whole rows and keep the four corners on the same plane.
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
uv run python -m tools.fit_benchmark
uv run python -m tools.benchmark
uv run python -m tools.study /path/to/Rio.jpg out
```

For object fitting, pass saved object studies to `tools.fit_benchmark`. See the [fit measurements and limitations](docs/fit-study.md). To rebuild the native renderer after updating, rerun `.venv/bin/python tools/install.py` and reopen the app.

For the façade comparison append a full-frame photo path to `tools.benchmark`. See [methods and evidence](docs/methods.md) and [raw measurements](docs/benchmark.json). The project is MIT licensed. Dependencies retain their respective licenses.
