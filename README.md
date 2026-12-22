# back2Black

Cut the subject out of a photo and swap the background: **black, white, any colour, any image, or a transparent PNG**.
Includes a dark industrial desktop app with a smart touch-up brush, and a command line for scripts and batch jobs.
Detection is automatic but not perfect: check the preview, and use the wand, box and brush tools on difficult photos.

![back2Black GUI](docs/screenshot.png)

## Features

- **Subject detection**
  - **AI engine** (rembg / U2-Net family): the best results, and used automatically when installed.
  - **Classic engine** (OpenCV GrabCut): no download. It tries several strategies and keeps the one whose outline follows real edges.
- **Backgrounds:** black, white, transparent PNG, any `#hex` colour, or a picture (cover-fitted and centre-cropped).
- **Clean edges:** edge-halo removal (no fringe of the old background), feather, grow/shrink.
- **Finishing:** drop shadow, trim to subject, square canvas and a maximum size, for product shots and avatars.
- **Soft edges for hair and fur:** solves real partial transparency from the photo (optional `pymatting`).
- **Tools to guide detection when it picks the wrong thing**
  - **Magic wand:** click a region to add it, right-click to remove it. It stops at image edges.
  - **Edge glow:** detected edges light up around the cursor, so you can see where the wand and brush will stop.
  - **Box:** drag a rectangle around the subject.
  - **Keep / Erase brush**, optionally snapping to edges.
  - **Refine:** re-runs detection around everything you marked, even from a completely wrong start.
- **Zoom and pan**, hold-to-compare with the original, 10-step undo.
- **Batch mode** for whole folders, from the GUI or the command line.
- **Drag and drop** files or folders onto the window (optional dependency).
- Phone photos come out upright (EXIF orientation is honoured).

### Engines compared

Original, classic engine, AI engine (sample photos from scikit-image's data set):

![Original, classic and AI cut-outs](docs/engines.png)

The classic engine is a capable fallback for clear subjects (the cup) but struggles with busy scenes (the cat, the astronaut's helmet).
Install the AI extra for reliable results, or use the wand, box and refine tools to steer the classic engine.

### Soft edges (hair, fur, glass)

A hard cut-out cannot represent a single strand of hair. **Soft edges** looks at the photo's own colours around the outline and solves a proper alpha channel there. Plain AI cut-out on the left, with soft edges on the right (on white):

![Hard vs soft edges](docs/soft_edges.png)

It is applied when you save or batch-process (about 4 s for a 12 MP photo). The first ever run compiles the matting code once, which takes up to about 30 s; after that it is cached on disk. In the GUI, ticking the box starts that one-off preparation in the background.

## Install

Requires Python 3.9+ with Tkinter (included with the python.org installers for Windows and macOS).

```bash
git clone <your repository url>
cd back2Black
pip install ".[all]"        # recommended: AI engine + soft edges + drag and drop
```

Or choose the pieces you want:

```bash
pip install .               # classic engine only
pip install ".[ai]"         # + rembg AI engine (downloads a ~170 MB model on first use)
pip install ".[soft]"       # + soft edges for hair and fur (pymatting)
pip install ".[dnd]"        # + drag and drop onto the window
```

On Debian/Ubuntu, Tkinter is a separate package: `sudo apt install python3-tk`.

### No Python? Download the app

Each [release](../../releases) has zips for Windows, macOS and Linux: unzip and run
`back2Black`. **`lite`** is small and uses the classic engine; **`ai`** adds the AI engine and
soft edges (about 300 MB, and it downloads a ~170 MB model on first use). The builds are not
code-signed, so Windows SmartScreen or macOS Gatekeeper will warn the first time (Windows:
More info, Run anyway; macOS: right-click, Open).

### Files, overwriting and privacy

- **Nothing is written over your originals.** Output names get a background tag
  (`photo_white.png`). In a folder, two inputs with the same name but different extensions
  (`a.jpg`, `a.png`) become `a_jpg_white.png` and `a_png_white.png`; an output is never
  allowed to replace an input file. Re-running a batch replaces the previous results unless
  you pass `--keep-existing`, which adds a number instead. Files are written to a temporary
  name and moved into place, so an interrupted save cannot leave a damaged result.
- **Transparent PNGs** contain no colour data in fully transparent pixels. Cutting out a
  background is still an edit, not secure redaction: semi-transparent edge pixels keep some
  of the original picture.
- **Images that already have transparency** keep it: files with an alpha channel, palette
  transparency or single-colour transparency (PNG, WebP, TIFF), and RGBA images given to the
  library. The result is limited to what the original showed. The live preview matches the
  export, including shadows cast from parts of the picture that are off screen (up to about
  500 preview pixels away); trim, square and max size apply when saving. With an image
  background, trim or square show more of that background around the subject (the picture is
  fitted to the new canvas).
- **Offline use:** the classic engine and the lite app work fully offline. The AI engine needs
  its model, which is downloaded on first use.
- **Explicit choices are strict, Auto is forgiving.** `--engine ai` without rembg, or
  `--soft-edges` without pymatting, stops with an error and writes nothing. `--engine auto`
  falls back to the classic engine when the AI model cannot run and says so: in the status line,
  on the command line, and per file in a batch summary.

### Remembered settings

The GUI remembers its options (background, engine, sliders, tool, last folder) between
sessions in `settings.json`: `%APPDATA%\back2Black` on Windows,
`~/Library/Application Support/back2Black` on macOS, `~/.config/back2black` on Linux.
Delete the file to reset. Set `BACK2BLACK_CONFIG_DIR` to use another folder.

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
back2black photo.jpg --engine ai --model isnet-general-use --feather 2
back2black portrait.jpg --bg transparent --soft-edges   # hair and fur detail
```

| Option | Meaning |
|---|---|
| `--bg` | `black`, `white`, `transparent`, a `#hex` colour, or a path to an image (default `black`) |
| `--engine` | `auto` (AI if installed, otherwise classic; default), `ai`, or `classic` |
| `--model` | AI model: `u2net` (default), `isnet-general-use`, `u2netp` (small, fast), `silueta` |
| `--feather` | Edge softness in pixels (default `1.2`) |
| `--shift` | Grow (`+`) or shrink (`-`) the cut-out edge in pixels |
| `--soft-edges` | Solve hair / fur transparency from the photo (needs the `soft` extra; ignores `--feather`) |
| `--no-clean` | Skip edge-halo removal |
| `--shadow` | Soft drop shadow, strength `0`-`1` (default `0` = off). Visible on light, colour, image and transparent backgrounds |
| `--trim` | Crop to the subject, plus 5% padding |
| `--square` | Pad the result to a square (filled with the background colour, or transparent) |
| `--max-size` | Shrink so the longest side is at most this many pixels |
| `-o, --output` | Output file, or output folder when the input is a folder |

Passing a folder processes every `png / jpg / jpeg / webp / bmp / tif / tiff` in it (not recursive).

## GUI controls

![back2Black GUI with the wand and edge glow](docs/screenshot.png)

*The wand previews the region it would select (green outline) while the cyan glow shows the detected edges around the cursor.*

| Action | Control |
|---|---|
| Add to subject / remove from subject | Left mouse / right mouse |
| Tools: keep, erase, wand, box | `K`, `X`, `W`, `B` (or the Tools radio buttons) |
| Toggle edge snapping / edge glow | `S` / `E` |
| Zoom | Mouse wheel (zooms at the cursor) |
| Pan | Shift + left-drag, or middle mouse |
| Fit / 100% | `0` / `1` |
| Compare with original | Hold `Space` |
| Drop shadow, trim, square, max size | **Output** section (shadow shows in the preview; the rest apply when saving) |
| Undo | `Ctrl+Z` |

**A typical workflow when detection picks the wrong thing**

1. Try the other engine or model, or press **Re-detect**.
2. Hover with the **wand**: the glowing edges and the green region preview show what a click would select. Click regions that belong to the subject; right-click regions that don't. Adjust **Tolerance** if the region is too small or leaks.
3. Or drag a **box** around the subject and let GrabCut find its outline.
4. Mark a few more areas with **keep** / **erase** and press **Refine**. Everything you marked is treated as certain, and the rest is re-computed around it.
5. Finish edges with the snapping brush, tick **Soft edges** for hair and fur, add a **drop shadow** or **trim / square / max size** if you want them, then **Save PNG**.

**Tolerance** controls how different a colour can be and still count as the same region, for both the wand and the snapping brush.
Raise it for shaded or textured areas, lower it when subject and background are close in colour.
Soft shadows, hair and fur have no crisp edge to snap to; switch snapping off (`S`) or use the AI engine for those.

## How it works

1. **Detect:** the AI engine produces the mask, or the classic engine runs GrabCut three ways (assuming the border colour is background, assuming the subject sits inside the frame, or seeding from what stands out in colour near the centre). It keeps the candidate whose outline best follows real image edges, then snaps that outline to the photo with a guided filter.
2. **Refine:** the mask edge is grown or shrunk, then feathered into an alpha channel. With soft edges, a band around the outline is instead solved with closed-form matting against the photo's colours.
3. **Compose:** edge pixels that still carry the old background colour are replaced with nearby subject colours (no halo), then the subject is pasted over the chosen background or saved as a transparent PNG.
4. **Wand and snap brush:** the image is converted to Lab colour and a scale-aware edge map is built once. The wand floods every pixel of similar colour connected to the click without crossing an edge; each brush dab does the same inside the brush circle.
5. **Refine button:** the pixels you marked become hard constraints for another GrabCut pass, started both from the current mask and from your marks alone, keeping whichever gives the better outline.

## Use as a library

```python
from back2black.engine import load_image, process

img = load_image("photo.jpg")
process(img, bg="transparent", engine="auto", feather=1.5).save("cutout.png")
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
  detect.py   AI + classic detection, hint-guided refinement
  matting.py  edge snapping (guided filter), halo removal, hair/fur matting
  engine.py   alpha, backgrounds, batch processing (no GUI imports)
  snap.py     wand, snapping brush, glow overlays
  gui.py      Tkinter application
  cli.py      command line interface
tests/        pytest suite
```

### Standalone app

```bash
pip install pyinstaller ".[dnd]"            # add ".[all]" for the AI build
python packaging/build.py                   # lite build  -> dist/back2Black-<version>-<os>.zip
python packaging/build.py --ai              # with AI engine and soft edges (large)
dist/back2Black/back2Black --selftest       # headless check of the frozen app (--selftest-ai for AI)
```

PyInstaller cannot cross-compile, so build on the OS you are targeting. Pushing a tag such as
`v1.3.0` runs `.github/workflows/release.yml`, which builds Windows, macOS and Linux (lite and
AI), runs the self-test on each, and attaches the zips to a GitHub release.
`packaging/make_icon.py` regenerates the icon files from `back2black/icon.py`.

## License

[MIT](LICENSE)
