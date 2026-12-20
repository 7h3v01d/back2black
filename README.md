# back2Black

Cut the subject out of any photo and swap the background: **black, white, any colour, any image, or a transparent PNG**.
Includes a dark industrial desktop app with a smart touch-up brush, and a command line for scripts and batch jobs.

![back2Black GUI](docs/screenshot.png)

## Features

- **Subject detection** with OpenCV GrabCut (no model download), or the optional **rembg / U2-Net** AI engine for hair, fur and busy scenes.
- **Backgrounds:** black, white, transparent PNG, any `#hex` colour, or a picture (cover-fitted and centre-cropped).
- **Edge controls:** feather and grow/shrink, with a live preview.
- **Touch-up brush:** keep or erase pixels at full resolution, 15-step undo.
- **Edge-snapping brush:** paints only the colour region under the cursor and stops at image edges, so sloppy strokes don't spill over a boundary.
- **Zoom and pan** for pixel-level work, hold-to-compare with the original.
- **Batch mode:** process a whole folder from the GUI or the command line.
- **Drag and drop** files or folders onto the window (optional dependency).
- Phone photos come out upright (EXIF orientation is honoured).

## Install

Requires Python 3.9+ with Tkinter (included with the python.org installers for Windows and macOS).

```bash
git clone <your repository url>
cd back2Black
pip install .
```

Optional extras:

```bash
pip install ".[ai]"    # rembg AI engine (downloads a ~170 MB model on first use)
pip install ".[dnd]"   # drag and drop onto the window
```

On Debian/Ubuntu, Tkinter is a separate package: `sudo apt install python3-tk`.

## Use

**GUI**

```bash
back2black-gui          # or: back2black   (no arguments)   or: python -m back2black
```

**Command line**

```bash
back2black photo.jpg --bg white                      # -> photo_white.png
back2black photo.jpg --bg transparent -o cutout.png
back2black photo.jpg --bg "#ff7a00"                  # solid colour
back2black photo.jpg --bg sky.jpg                    # picture background
back2black ./photos --bg black                       # whole folder -> ./photos/back2black_out/
back2black photo.jpg --engine ai --feather 2 --shift -1
```

| Option | Meaning |
|---|---|
| `--bg` | `black`, `white`, `transparent`, a `#hex` colour, or a path to an image (default `black`) |
| `--engine` | `auto` (GrabCut, default) or `ai` (needs the `ai` extra) |
| `--feather` | Edge softness in pixels (default `1.2`) |
| `--shift` | Grow (`+`) or shrink (`-`) the cut-out edge in pixels |
| `-o, --output` | Output file, or output folder when the input is a folder |

Passing a folder processes every `png / jpg / jpeg / webp / bmp / tif / tiff` in it (not recursive).

## GUI controls

| Action | Control |
|---|---|
| Keep pixels / erase pixels | Left mouse / right mouse |
| Zoom | Mouse wheel (zooms at the cursor) |
| Pan | Shift + left-drag, or middle mouse |
| Fit / 100% | `0` / `1` |
| Compare with original | Hold `Space` |
| Toggle edge snapping | `S` |
| Undo | `Ctrl+Z` |

**Snap tolerance** controls how different a colour can be and still count as the same region.
Raise it for shaded or textured areas, lower it when subject and background are close in colour.
Soft shadows, hair and fur have no crisp edge to snap to; switch snapping off (`S`) or use the AI engine for those.

## How it works

1. **Detect:** GrabCut is seeded from the colour of the image border, with an automatic fallback to colour distance if it fails. Specks are removed, pin-holes are filled and real holes (handles, gaps) are kept. Or the AI engine produces the mask.
2. **Refine:** the mask edge is grown or shrunk, then feathered into an alpha channel.
3. **Compose:** the subject is pasted over the chosen background, or the alpha channel is saved as a transparent PNG.
4. **Snap brush:** the image is converted to Lab colour and an edge map is built once. Each dab floods the pixels inside the brush circle that match the locked colour and are connected to the cursor without crossing an edge.

## Use as a library

```python
from back2black.engine import load_image, process

img = load_image("photo.jpg")
process(img, bg="transparent", feather=1.5).save("cutout.png")
```

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest                      # GUI tests run when a display is available, otherwise they skip
xvfb-run -a pytest          # Linux without a display
```

```
src/back2black/
  engine.py   detection, refinement, backgrounds, batch (no GUI imports)
  snap.py     edge-snapping brush helpers
  gui.py      Tkinter application
  cli.py      command line interface
tests/        pytest suite
```

### Standalone app (optional, not covered by CI)

```bash
pip install pyinstaller
pyinstaller --noconsole --onefile --name back2Black packaging/pyinstaller_entry.py
```

## License

[MIT](LICENSE)
