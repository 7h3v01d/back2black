"""Command line interface: single images, whole folders, or launch the GUI."""
import argparse
import sys
from pathlib import Path

from .engine import (
    bg_tag,
    load_image,
    process,
    process_folder,
    rembg_available,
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
    ap.add_argument("--engine", choices=["auto", "ai"], default="auto")
    ap.add_argument("--feather", type=float, default=1.2)
    ap.add_argument("--shift", type=int, default=0, help="grow(+)/shrink(-) edge in px")
    ap.add_argument("-o", "--output", help="output file (or output folder in batch mode)")
    a = ap.parse_args(argv)

    if not a.path:
        from .gui import run_gui
        run_gui()
        return 0
    if a.engine == "ai" and not rembg_available():
        print("note: rembg not installed, falling back to the auto engine", file=sys.stderr)

    src = Path(a.path)
    if src.is_dir():
        done, fails, outdir = process_folder(
            src, a.output, a.bg, a.engine, a.feather, a.shift,
            progress=lambda i, n, name: print(f"[{i}/{n}] {name}"))
        print(f"{done} saved to {outdir}")
        for n, e in fails:
            print(f"FAILED {n}: {e}", file=sys.stderr)
        return 1 if fails else 0

    out = process(load_image(src), a.bg, a.engine, a.feather, a.shift)
    dst = Path(a.output) if a.output else src.with_name(f"{src.stem}_{bg_tag(a.bg)}.png")
    out.save(dst, "PNG")
    print(f"saved {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
