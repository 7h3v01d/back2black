"""Command line interface: single images, whole folders, or launch the GUI."""
import argparse
import math
import os
import sys
from pathlib import Path

from .engine import (
    AI_MODELS,
    DEFAULT_MODEL,
    ENGINES,
    bg_tag,
    detect_mask_info,
    load_image_alpha,
    process,
    process_folder,
    rembg_available,
    save_png,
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
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=AI_MODELS, metavar="MODEL",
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
    ap.add_argument("--keep-existing", action="store_true",
                    help="never replace an existing output file (a number is added instead)")
    ap.add_argument("-o", "--output", help="output file (or output folder in batch mode)")
    a = ap.parse_args(argv)

    if not a.path:
        from .gui import run_gui
        run_gui()
        return 0
    # Explicit requests are strict; --engine auto falls back and says so.
    if a.engine == "ai" and not rembg_available():
        print('error: --engine ai needs rembg: pip install "back2black[ai]" '
              "(or use --engine auto / classic)", file=sys.stderr)
        return 2
    if a.soft_edges and not soft_edges_available():
        print('error: --soft-edges needs pymatting: pip install "back2black[soft]"',
              file=sys.stderr)
        return 2
    if a.engine == "auto" and not rembg_available():
        print('tip: install the AI engine for much better results: pip install "back2black[ai]"',
              file=sys.stderr)

    if a.soft_edges:
        print("note: the first soft-edges run compiles the matting code (up to ~30 s); "
              "later runs are fast", file=sys.stderr)
    for name, val, lo, hi in (("--shadow", a.shadow, 0, 1), ("--feather", a.feather, 0, 64),
                              ("--shift", a.shift, -64, 64), ("--max-size", a.max_size, 0, 65535)):
        if not (isinstance(val, (int, float)) and math.isfinite(val) and lo <= val <= hi):
            ap.error(f"{name} must be between {lo} and {hi}")
    fx = dict(shadow=a.shadow, trim=a.trim, square=a.square, max_side=a.max_size)
    soft = a.soft_edges
    src = Path(a.path)
    try:
        if src.is_dir():
            return _run_folder(a, src, soft, fx)
        return _run_file(a, src, soft, fx)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _run_folder(a, src, soft, fx):
    notes = []
    done, fails, outdir = process_folder(
        src, a.output, a.bg, a.engine, a.feather, a.shift,
        progress=lambda i, n, name: print(f"[{i}/{n}] {name}"),
        model=a.model, clean=not a.no_clean, soft=soft, fx=fx,
        overwrite=not a.keep_existing, warnings=notes)
    print(f"{done} saved to {outdir}")
    for n, note in notes:
        print(f"note {n}: {note}", file=sys.stderr)
    for n, e in fails:
        print(f"FAILED {n}: {e}", file=sys.stderr)
    return 1 if fails else 0


def _run_file(a, src, soft, fx):
    dst = Path(a.output) if a.output else src.with_name(f"{src.stem}_{bg_tag(a.bg)}.png")
    if dst.exists() and os.path.samefile(dst, src):
        raise ValueError(f"the output would replace the original image: {src}")
    if dst.exists() and a.keep_existing:
        n = 2
        while dst.with_name(f"{dst.stem}_{n}{dst.suffix}").exists():
            n += 1
        dst = dst.with_name(f"{dst.stem}_{n}{dst.suffix}")
    rgb, src_alpha = load_image_alpha(src)
    mask, info = detect_mask_info(rgb, a.engine, a.model)
    if info["note"]:                                # Auto had to fall back
        print(f"note: {info['note']}", file=sys.stderr)
    out = process(rgb, a.bg, a.engine, a.feather, a.shift, mask=mask,
                  clean=not a.no_clean, soft=soft, fx=fx, src_alpha=src_alpha)
    save_png(out, dst)
    print(f"saved {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
