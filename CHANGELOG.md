# Changelog

## 1.4.0

- **Drop shadow** (`--shadow 0-1`, GUI slider with live preview). Works on white, colour,
  image and transparent backgrounds.
- **Export finishing**: `--trim` (crop to the subject plus padding), `--square`, and
  `--max-size PX`, also in the GUI Output section and in batch runs. Added canvas is filled
  with the background colour (transparent for cut-outs).
- The new options are remembered between sessions.
- **Fixed:** a transparent background choice was not remembered between sessions (it came
  back as black).

## 1.3.0

- **Standalone apps**: `packaging/build.py` builds a Python-free app with PyInstaller
  (lite or `--ai`), and `.github/workflows/release.yml` builds Windows, macOS and Linux on a
  `v*` tag and publishes them. The frozen app has a `--selftest` check.
- **Settings are remembered** between sessions (background, colour/image, engine, model,
  edge sliders, soft edges, tool, brush, tolerance, snap, glow) in a small validated JSON
  file; damaged files or bad values fall back to defaults.
- **Dialogs open in the last-used folder** (open, save, batch, background image).
- **App icon**, drawn in code (`back2black.icon`), used for the window and the builds.

## 1.2.0

- **Soft edges for hair, fur and glass** (`--soft-edges`, GUI checkbox; optional `pymatting`,
  install with the `soft` extra). Solves real partial transparency around the outline instead
  of a hard, feathered edge. About 4 s for a 12 MP photo.
- First use compiles the matting code once (up to ~30 s, cached afterwards). The GUI prepares
  it in the background as soon as the box is ticked; the CLI prints a note.
- **Saving now runs in the background**, so the window never freezes on large images.
- Save is ignored while another operation is running.

## 1.1.0

Better detection, and tools to guide it.

- **AI engine is now the default when installed** (`--engine auto`). Choose the model with
  `--model` (`u2net`, `isnet-general-use`, `u2netp`, `silueta`). Falls back to the classic
  engine if the model cannot be loaded.
- **Much better classic engine.** It now tries three strategies (border colour, frame
  rectangle, saliency) and keeps the cut-out whose outline best follows real edges. On real
  photos with busy backgrounds the old method found 0% of the subject.
- **Magic wand tool.** Click to add a region, right-click to remove it. The region stops at
  detected edges and is previewed under the cursor with a glowing outline.
- **Edge glow.** A cyan "flashlight" lights up the detected edges around the cursor so you
  can see exactly where the wand and snapping brush will stop (`E` toggles it).
- **Box tool.** Drag a rectangle around the subject and GrabCut isolates it.
- **Refine.** Everything you mark with KEEP / ERASE / WAND becomes a firm hint, and REFINE
  re-runs detection around them. Recovers even from a completely wrong starting mask.
- **Edge halo removal** (on by default, `--no-clean` to disable): replaces edge pixels that
  still carry the old background colour with nearby subject colours.
- Edges of classic cut-outs are snapped to real image edges with a guided filter.
- Snapping and the glow use a scale-aware edge map, so 12 MP photos look as clean as small ones.
- Compact sidebar; keyboard shortcuts `K X W B` select tools.
- Fixed: a failed detection never showed its error and left the app stuck on "detecting".
- Keyboard shortcuts no longer fire while typing in file dialogs.

## 1.0.0

First public release.

- Subject detection with OpenCV GrabCut (no downloads) or the optional rembg AI engine.
- Background options: black, white, transparent PNG, any `#hex` colour, or any image.
- Edge controls: feather, grow/shrink.
- Dark industrial Tkinter GUI with live preview, checkerboard for transparency.
- Touch-up brush (keep / erase) with 15-step undo.
- Edge-snapping brush: stays inside the colour region under the cursor and stops at image edges.
- Zoom (wheel) and pan (Shift-drag / middle mouse), fit and 100% views.
- Hold-to-compare with the original (Space).
- Batch processing of whole folders, from the GUI or the command line.
- Drag and drop of files and folders (optional `tkinterdnd2`).
- EXIF orientation is honoured, so phone photos come out upright.
