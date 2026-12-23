# Changelog

## 1.4.3

Small clean-ups from the release-candidate review; no new features.

- A GUI batch now reports images that used the classic engine because the AI model could not
  run (status line and summary), as the command line already did.
- Two threads decoding the same background image at once no longer count its size twice in the
  cache budget.
- A detection waiting behind a running one is skipped if it was superseded in the meantime.
- Test housekeeping: the CLI soft-edges test now skips when pymatting is not installed, and
  the case-collision test skips on case-insensitive filesystems (it failed on Windows, where
  `Photo.jpg` and `photo.jpg` are one file; the application itself was right).

## 1.4.2

From the re-review of 1.4.1.

- A failing, unrelated callback no longer clears the state of a running save or batch.
- Opening a file that cannot be decoded no longer throws away the pending detection of the
  image that is open: the new file is decoded first.
- Only one heavy computation runs at a time, so a cancelled detection cannot pile up beside the
  next one.
- Undo history is a hard limit: large steps are kept compressed, and nothing stays that cannot
  fit. Background-image caching is limited by bytes and never caches solid colours.
- All forms of existing transparency are recognised (alpha, palette, and single-colour
  transparency of RGB and grey PNGs), rotated with the picture, and RGBA images passed
  straight to the library keep their transparency.
- Explicit `--engine ai` / `--soft-edges` without the optional package is now an error (as
  documented); Auto still falls back. Batch runs report per-file fallbacks.
- Output-name collisions are decided case-insensitively on every system.
- The preview renders a wider area than the visible one, so shadows and edge effects from
  parts outside the view match the export (the margin is capped at about 500 preview pixels).
- Release checks: the AI self-test now runs the matting solve on a known soft-edged picture,
  and the extracted archive is also started as a real window (`--selftest-gui`). The exact
  tested package versions are saved in `packaging/tested-environment-linux.txt`; the
  constraints file is described as ranges.

## 1.4.1 (hardening)

From an independent review of 1.4.0. Each fix has a regression test.

- **Opening another image while detection or refine is running** no longer lets the old
  result land on the new image (a 20x20 photo could end up with a 10x10 mask). Detect/refine
  are cancelled on open; save and batch are not interrupted (opening is refused meanwhile);
  undo is blocked while a job runs.
- **Batch outputs:** `a.jpg` and `a.png` no longer overwrite each other, outputs can never
  replace an input file, and the count reports only files actually written.
  `--keep-existing` keeps earlier results.
- **Transparent PNGs no longer carry the old background's colours** in fully transparent
  pixels.
- **Failures can no longer hang the app:** an unusable batch output folder, a failing
  callback or a failing soft-edge warm-up leave the interface responsive; errors are shown.
- Files are written atomically; the CLI and the save dialog refuse to replace the original.
  Closing during a save or batch asks first.
- The status line says which engine really ran (and why a fallback happened); soft edges
  without pymatting is an error instead of being silently ignored.
- Replacing a background image file is noticed (no stale cache).
- Images with their own transparency keep it.
- Trim / square padding with an image background shows the background, not smeared subject.
- Preview: drop shadow and image backgrounds now match the export when zoomed or panned.
- Undo history is limited by memory (160 MB) as well as count.
- Empty or whole-image detections are flagged instead of reported as OK.
- Options are range-checked (NaN, infinity, negative sizes, unknown models are rejected).
- Release builds: archives keep symlinks and permissions, are verified after extraction
  (`packaging/verify_archive.py`), and use pinned build dependencies. The AI self-test now
  checks capabilities instead of judging a synthetic rectangle.

Known limits: wand and edge preparation still run on the interface thread (about 0.2 s on
12 MP); very large photos were not profiled; the sidebar is not scrollable on small screens.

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
