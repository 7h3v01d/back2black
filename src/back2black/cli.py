"""Command line interface: single images, whole folders, or launch the GUI."""
import argparse
import sys
from pathlib import Path

from .engine import (
    AI_MODELS,
    DEFAULT_MODEL,
    ENGINES,
    bg_tag,
    load_image,
    process,
    process_folder,
    rembg_available,
    soft_edges_available,
    validate_bg,
)


def _bg_arg(value):
    try:
        return validate_bg(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))


def main(argv=None):
    ap = argparse.ArgumentParser(description="back2Black - background swapper")
    ap.add_argument("path", nargs="?", help="image or folder of images (omit to launch the GUI)")
    ap.add_argument("--bg", type=_bg_arg, default="black",
                    help="black | white | transparent | #hex colour (e.g. #ff7a00) "
                         "| path to an image")
    ap.add_argument("--engine", choices=ENGINES, default="auto",
                    help="auto = AI when installed, else classic (default); "
                         "ai = rembg neural model; classic = OpenCV GrabCut")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="AI model: " + ", ".join(AI_MODELS) + " (default %(default)s)")
    ap.add_argument("--soft-edges", action="store_true",
                    help="solve hair / fur / fine-edge transparency from the photo "
                         "(needs: pip install pymatting)")
    ap.add_argument("--no-clean", action="store_true",
                    help="keep the original edge colours (skip edge-halo removal)")
    ap.add_argument("--shadow", type=float, default=0.0, metavar="0-1",
                    help="soft drop shadow strength (0 = off); shows on light, colour, image "
                         "and transparent backgrounds")
    ap.add_argument("--trim", action="store_true",
                    help="crop to the subject (plus a little padding)")
    ap.add_argument("--square", action="store_true", help="pad the result to a square")
    ap.add_argument("--max-size", type=int, default=0, metavar="PX",
                    help="shrink so the longest side is at most PX")
    ap.add_argument("--feather", type=float, default=1.2)
    ap.add_argument("--shift", type=int, default=0, help="grow(+)/shrink(-) edge in px")
    ap.add_argument("-o", "--output", help="output file (or output folder in batch mode)")
    a = ap.parse_args(argv)

    if not a.path:
        from .gui import run_gui
        run_gui()
        return 0
    if a.engine == "ai" and not rembg_available():
        print('note: rembg not installed (pip install "back2black[ai]"); using the classic '
              "engine", file=sys.stderr)
    elif a.engine == "auto" and not rembg_available():
        print('tip: install the AI engine for much better results: pip install "back2black[ai]"',
              file=sys.stderr)

    if a.soft_edges and not soft_edges_available():
        print('note: pymatting not installed (pip install "back2black[soft]"); '
              "soft edges skipped", file=sys.stderr)
    elif a.soft_edges:
        print("note: the first soft-edges run compiles the matting code (up to ~30 s); "
              "later runs are fast", file=sys.stderr)
    if not 0 <= a.shadow <= 1:
        ap.error("--shadow must be between 0 and 1")
    if a.max_size < 0:
        ap.error("--max-size must be positive")
    fx = dict(shadow=a.shadow, trim=a.trim, square=a.square, max_side=a.max_size)
    src = Path(a.path)
    if src.is_dir():
        done, fails, outdir = process_folder(
            src, a.output, a.bg, a.engine, a.feather, a.shift,
            progress=lambda i, n, name: print(f"[{i}/{n}] {name}"),
            model=a.model, clean=not a.no_clean, soft=a.soft_edges, fx=fx)
        print(f"{done} saved to {outdir}")
        for n, e in fails:
            print(f"FAILED {n}: {e}", file=sys.stderr)
        return 1 if fails else 0

    out = process(load_image(src), a.bg, a.engine, a.feather, a.shift,
                  model=a.model, clean=not a.no_clean, soft=a.soft_edges, fx=fx)
    dst = Path(a.output) if a.output else src.with_name(f"{src.stem}_{bg_tag(a.bg)}.png")
    out.save(dst, "PNG")
    print(f"saved {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
