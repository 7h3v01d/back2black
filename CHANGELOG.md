# Changelog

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
