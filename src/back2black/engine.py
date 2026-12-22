"""Image engine: subject detection, edge refinement and background compositing.

Pure image processing: no GUI imports, safe to use from scripts and servers.
"""
import functools
import math
import os
import uuid
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageFilter, ImageOps

from .detect import (  # noqa: F401  (re-exported: public API)
    AI_MODELS,
    DEFAULT_MODEL,
    ENGINES,
    detect_mask,
    detect_mask_info,
    refine_with_hints,
    rembg_available,
)
from .matting import decontaminate, matte_alpha, soft_edges_available

BG_COLORS = {"black": (0, 0, 0), "white": (255, 255, 255)}
IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
OUT_DIRNAME = "back2black_out"


def load_image(path) -> Image.Image:
    """Open an image, honour EXIF rotation (phone photos), return RGB."""
    return load_image_alpha(path)[0]


def load_image_alpha(path):
    """Open an image like `load_image`, but also return its own transparency.

    Returns ``(rgb, alpha)``; ``alpha`` is an "L" image, or None when the file is fully
    opaque. The final cut-out is limited to what the original already showed.
    """
    img = ImageOps.exif_transpose(Image.open(path))
    alpha = None
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        a = img.convert("RGBA").getchannel("A")
        if a.getextrema()[0] < 255:
            alpha = a
    return img.convert("RGB"), alpha


def _bounded(value, name, lo, hi, kind=float):
    """Reject NaN / infinity / out-of-range option values with a clear message."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number") from None
    if not math.isfinite(v) or not lo <= v <= hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return kind(round(v)) if kind is int else v


def refine_alpha(mask: np.ndarray, feather: float = 1.2, shift: int = 0) -> Image.Image:
    """Grow/shrink the edge by `shift` px, then soften by `feather` px."""
    m = mask.copy()
    if shift:
        r = abs(int(shift))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        m = cv2.dilate(m, k) if shift > 0 else cv2.erode(m, k)
    if feather > 0:
        m = cv2.GaussianBlur(m, (0, 0), float(feather))
    return Image.fromarray(m)


def parse_color(text: str):
    t = text.strip().lstrip("#")
    if len(t) == 3:
        t = "".join(ch * 2 for ch in t)
    try:
        if len(t) != 6:
            raise ValueError
        return tuple(int(t[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        raise ValueError(f"bad colour '{text}' (use #rgb or #rrggbb)") from None


def validate_bg(spec: str) -> str:
    """Background spec: black | white | transparent | #hex colour | image path."""
    if spec in BG_COLORS or spec == "transparent":
        return spec
    if spec.startswith("#"):
        parse_color(spec)
        return spec
    if Path(spec).is_file():
        return spec
    raise ValueError("background must be black, white, transparent, a #hex colour "
                     f"or the path to an image: {spec}")


def bg_tag(spec: str) -> str:
    """Short label used in output file names."""
    if spec in BG_COLORS or spec == "transparent":
        return spec
    return spec.lstrip("#").lower() if spec.startswith("#") else "custom"


def _bg_stamp(spec: str):
    """Changes whenever a background image file is replaced or edited."""
    if spec in BG_COLORS or spec.startswith("#"):
        return None
    st = os.stat(spec)
    return (st.st_mtime_ns, st.st_size)


@functools.lru_cache(maxsize=3)
def _cached_bg(spec: str, size: tuple, stamp) -> Image.Image:
    if spec in BG_COLORS:
        return Image.new("RGB", size, BG_COLORS[spec])
    if spec.startswith("#"):
        return Image.new("RGB", size, parse_color(spec))
    return ImageOps.fit(load_image(spec), size, Image.LANCZOS)   # cover + centre crop


def background_image(spec: str, size) -> Image.Image:
    return _cached_bg(spec, tuple(size), _bg_stamp(spec)).copy()


def background_view(spec: str, full_size, box, out_size) -> Image.Image:
    """The part `box` of the background as laid out for a `full_size` picture, resized to
    `out_size`. Lets a zoomed preview show the background exactly where the export puts it."""
    full = _cached_bg(spec, tuple(full_size), _bg_stamp(spec))
    return full.crop(box).resize(tuple(out_size), Image.BILINEAR)


def make_alpha(img: Image.Image, mask: np.ndarray, feather: float = 1.2, shift: int = 0,
               soft: bool = False) -> Image.Image:
    """Final alpha channel. soft=True solves hair / fur detail from the photo (needs pymatting)
    and skips feathering, which would blur the fine strands; otherwise the hard mask edge is
    feathered. Raises RuntimeError if soft edges are asked for but pymatting is missing."""
    feather = _bounded(feather, "feather", 0, 64)
    shift = _bounded(shift, "shift", -64, 64, int)
    if soft:
        if not soft_edges_available():
            raise RuntimeError('soft edges need pymatting: pip install "back2black[soft]"')
        base = np.array(refine_alpha(mask, 0, shift))
        return Image.fromarray(matte_alpha(np.array(img.convert("RGB")), base))
    return refine_alpha(mask, feather, shift)


MAX_SIDES = (0, 512, 1024, 2048, 4096)      # 0 = keep the original size
PAD_FRAC = 0.05                              # breathing room added by trim / square


def _shadow_alpha(alpha: Image.Image, opacity: float, ref_side=None) -> Image.Image:
    """Soft drop shadow (down and slightly right) from the subject's alpha channel.
    `ref_side` = long side of the whole picture (a zoomed preview passes the scaled full
    size so the shadow looks the same as in the export)."""
    w, h = alpha.size
    side = ref_side or max(w, h)
    dx, dy = round(side * 0.012), round(side * 0.02)
    sh = Image.new("L", (w, h), 0)
    sh.paste(alpha, (dx, dy))
    sh = sh.filter(ImageFilter.GaussianBlur(max(1.0, side * 0.015)))
    k = max(0.0, min(1.0, opacity))
    return sh.point([round(v * k) for v in range(256)])


def _layout(region: Image.Image, trim=False, square=False, pad=PAD_FRAC):
    """Canvas rectangle (left, top, right, bottom) in picture coordinates, possibly reaching
    beyond the picture: the subject plus padding when trimming, then widened to a square."""
    x0, y0 = 0, 0
    x1, y1 = region.size
    if trim:
        bbox = region.point([255 if v > 8 else 0 for v in range(256)]).getbbox()
        if bbox:
            bx0, by0, bx1, by1 = bbox
            m = round(max(bx1 - bx0, by1 - by0) * pad)
            x0, y0, x1, y1 = bx0 - m, by0 - m, bx1 + m, by1 + m
    w, h = x1 - x0, y1 - y0
    if square and w != h:
        n = max(w, h)
        x0 -= (n - w) // 2
        y0 -= (n - h) // 2
        x1, y1 = x0 + n, y0 + n
    return x0, y0, x1, y1


def _zero_hidden_rgb(img: Image.Image) -> Image.Image:
    """Fully transparent pixels must not carry the old background's colours."""
    arr = np.array(img)
    arr[arr[..., 3] == 0, :3] = 0
    return Image.fromarray(arr)


def compose(img: Image.Image, alpha: Image.Image, bg: str, clean: bool = True,
            shadow: float = 0.0, trim: bool = False, square: bool = False,
            max_side: int = 0, shadow_side=None, bg_layer=None) -> Image.Image:
    """Paste `img` over background `bg` through `alpha`.

    clean=True replaces edge colours that still contain the old background (the light or
    dark fringe) with nearby subject colours. shadow (0-1) adds a soft drop shadow; trim and
    square change the canvas (extra canvas shows the real background; transparent stays
    transparent) and max_side shrinks the result. Transparent results never keep hidden
    colour in fully transparent pixels.

    `shadow_side` and `bg_layer` let a zoomed preview match the export: the full picture's
    scaled long side, and a ready-made background image (same size as the result).
    """
    shadow = _bounded(shadow, "shadow", 0, 1)
    max_side = _bounded(max_side, "max_side", 0, 65535, int)
    rgb = img.convert("RGB")
    if clean:
        rgb = Image.fromarray(decontaminate(np.array(rgb), np.array(alpha)))
    sh = _shadow_alpha(alpha, shadow, shadow_side) if shadow > 0 else None
    region = ImageChops.lighter(alpha, sh) if sh is not None else alpha
    x0, y0, x1, y1 = _layout(region, trim, square)
    cw, ch = x1 - x0, y1 - y0
    if (x0, y0, x1, y1) != (0, 0, *region.size):          # new canvas: place the layers on it
        def place(layer, mode):
            canvas = Image.new(mode, (cw, ch), 0 if mode == "L" else (0, 0, 0))
            canvas.paste(layer, (-x0, -y0))
            return canvas
        rgb, alpha = place(rgb, "RGB"), place(alpha, "L")
        sh = place(sh, "L") if sh is not None else None
    transparent = bg == "transparent"
    if transparent:
        out = rgb.convert("RGBA")
        out.putalpha(alpha)
        if sh is not None:
            base = Image.new("RGBA", out.size, (0, 0, 0, 0))
            base.putalpha(sh)
            out = Image.alpha_composite(base, out)
    else:
        out = bg_layer.copy() if bg_layer is not None else background_image(bg, (cw, ch))
        if sh is not None:
            out.paste((0, 0, 0), mask=sh)
        out.paste(rgb, mask=alpha)
    if max_side and max(out.size) > max_side:
        k = max_side / max(out.size)
        out = out.resize((max(1, round(out.width * k)), max(1, round(out.height * k))),
                         Image.LANCZOS)
    return _zero_hidden_rgb(out) if transparent else out


def process(img: Image.Image, bg="black", engine="auto", feather=1.2, shift=0,
            mask=None, model=DEFAULT_MODEL, clean=True, soft=False, fx=None,
            src_alpha=None) -> Image.Image:
    """`fx` = optional dict of compose() extras: shadow, trim, square, max_side.
    `src_alpha` = the image's own transparency (see `load_image_alpha`), kept in the result."""
    if mask is None:
        mask = detect_mask(img, engine, model)
    alpha = make_alpha(img, mask, feather, shift, soft)
    if src_alpha is not None:
        alpha = ImageChops.multiply(alpha, src_alpha)
    return compose(img, alpha, bg, clean, **(fx or {}))


def list_images(folder: Path):
    return sorted(p for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() in IMG_EXT)


def save_png(img: Image.Image, dst) -> Path:
    """Write `img` as PNG without ever leaving a half-written or damaged `dst`: the data goes
    to a temporary file beside it, which then replaces `dst` in one step."""
    dst = Path(dst)
    tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        img.save(tmp, "PNG")
        os.replace(tmp, dst)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return dst


def _same_file(a, b) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def plan_outputs(files, outdir, tag, overwrite=True):
    """Output path for each input, decided up front.

    Two inputs with the same name but different extensions (``a.jpg`` / ``a.png``, or names
    that differ only in case) get the extension in the output name; no output ever replaces
    an input file; with overwrite=False existing files are kept and a number is added.
    Returns ``{input path: output path}``.
    """
    outdir = Path(outdir)
    count = Counter(p.stem.lower() for p in files)
    sources = {os.path.normcase(str(p.resolve())) for p in files}
    used, plan = set(), {}
    for p in files:
        stem = p.stem if count[p.stem.lower()] == 1 else f"{p.stem}_{p.suffix.lstrip('.').lower()}"
        n, name = 1, f"{stem}_{tag}.png"
        while True:
            dst = outdir / name
            key = os.path.normcase(str(dst.resolve()))
            if key not in used and key not in sources and (overwrite or not dst.exists()):
                break
            n += 1
            name = f"{stem}_{tag}_{n}.png"
        used.add(key)
        plan[p] = dst
    return plan


def process_folder(folder, outdir=None, bg="black", engine="auto", feather=1.2,
                   shift=0, progress=None, model=DEFAULT_MODEL, clean=True, soft=False,
                   fx=None, overwrite=True):
    """Process every image in `folder` (non-recursive). Returns (done, failures, outdir).

    `done` counts only files that were completely written. Raises OSError if the output
    folder cannot be created."""
    validate_bg(bg)
    folder = Path(folder)
    outdir = Path(outdir) if outdir else folder / OUT_DIRNAME
    outdir.mkdir(parents=True, exist_ok=True)
    files = list_images(folder)
    plan = plan_outputs(files, outdir, bg_tag(bg), overwrite)
    done, failures = 0, []
    for i, p in enumerate(files, 1):
        if progress:
            progress(i, len(files), p.name)
        try:
            rgb, src_alpha = load_image_alpha(p)
            out = process(rgb, bg, engine, feather, shift, model=model, clean=clean,
                          soft=soft, fx=fx, src_alpha=src_alpha)
            save_png(out, plan[p])
            done += 1
        except Exception as e:  # keep going; report at the end
            failures.append((p.name, str(e)))
    return done, failures, outdir
