"""Image engine: subject detection, edge refinement and background compositing.

Pure image processing: no GUI imports, safe to use from scripts and servers.
"""
import functools
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageFilter, ImageOps

from .detect import (  # noqa: F401  (re-exported: public API)
    AI_MODELS,
    DEFAULT_MODEL,
    ENGINES,
    detect_mask,
    refine_with_hints,
    rembg_available,
)
from .matting import decontaminate, matte_alpha, soft_edges_available

BG_COLORS = {"black": (0, 0, 0), "white": (255, 255, 255)}
IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
OUT_DIRNAME = "back2black_out"


def load_image(path) -> Image.Image:
    """Open an image, honour EXIF rotation (phone photos), return RGB."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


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


@functools.lru_cache(maxsize=4)
def _cached_bg(spec: str, size: tuple) -> Image.Image:
    if spec in BG_COLORS:
        return Image.new("RGB", size, BG_COLORS[spec])
    if spec.startswith("#"):
        return Image.new("RGB", size, parse_color(spec))
    return ImageOps.fit(load_image(spec), size, Image.LANCZOS)   # cover + centre crop


def background_image(spec: str, size) -> Image.Image:
    return _cached_bg(spec, tuple(size)).copy()


def make_alpha(img: Image.Image, mask: np.ndarray, feather: float = 1.2, shift: int = 0,
               soft: bool = False) -> Image.Image:
    """Final alpha channel. soft=True solves hair / fur detail from the photo (needs pymatting)
    and skips feathering, which would blur the fine strands; otherwise the hard mask edge is
    feathered."""
    if soft and soft_edges_available():
        base = np.array(refine_alpha(mask, 0, shift))
        return Image.fromarray(matte_alpha(np.array(img.convert("RGB")), base))
    return refine_alpha(mask, feather, shift)


MAX_SIDES = (0, 512, 1024, 2048, 4096)      # 0 = keep the original size
PAD_FRAC = 0.05                              # breathing room added by trim / square


def _shadow_alpha(alpha: Image.Image, opacity: float) -> Image.Image:
    """Soft drop shadow (down and slightly right) from the subject's alpha channel."""
    w, h = alpha.size
    side = max(w, h)
    dx, dy = round(side * 0.012), round(side * 0.02)
    sh = Image.new("L", (w, h), 0)
    sh.paste(alpha, (dx, dy))
    sh = sh.filter(ImageFilter.GaussianBlur(max(1.0, side * 0.015)))
    k = max(0.0, min(1.0, opacity))
    return sh.point([round(v * k) for v in range(256)])


def _fill_for(bg: str):
    """Colour for canvas added around the picture; None = repeat the border pixels (image
    backgrounds)."""
    if bg == "transparent":
        return (0, 0, 0, 0)
    if bg in BG_COLORS:
        return BG_COLORS[bg]
    return parse_color(bg) if bg.startswith("#") else None


def _extend(img: Image.Image, box, fill) -> Image.Image:
    """Crop to `box` (left, top, right, bottom); parts outside the image get `fill`."""
    x0, y0, x1, y1 = box
    w, h = img.size
    inner = img.crop((max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)))
    pads = ((max(0, -y0), max(0, y1 - h)), (max(0, -x0), max(0, x1 - w)), (0, 0))
    if not any(p for pair in pads for p in pair):
        return inner
    arr = np.asarray(inner)
    if fill is None:
        return Image.fromarray(np.pad(arr, pads, mode="edge"))
    out = Image.new(img.mode, (x1 - x0, y1 - y0), fill)
    out.paste(inner, (max(0, -x0), max(0, -y0)))
    return out


def finish(out: Image.Image, region: Image.Image, trim=False, square=False, max_side=0,
           pad=PAD_FRAC, fill=None) -> Image.Image:
    """Export touches: crop to the subject (+ padding), pad to a square, limit the size.
    `region` is the L mask of everything that must stay visible (subject and shadow)."""
    if trim:
        bbox = region.point([255 if v > 8 else 0 for v in range(256)]).getbbox()
        if bbox:
            x0, y0, x1, y1 = bbox
            m = round(max(x1 - x0, y1 - y0) * pad)
            out = _extend(out, (x0 - m, y0 - m, x1 + m, y1 + m), fill)
    if square and out.width != out.height:
        n = max(out.size)
        x0, y0 = -((n - out.width) // 2), -((n - out.height) // 2)
        out = _extend(out, (x0, y0, x0 + n, y0 + n), fill)
    if max_side and max(out.size) > max_side:
        k = max_side / max(out.size)
        out = out.resize((max(1, round(out.width * k)), max(1, round(out.height * k))),
                         Image.LANCZOS)
    return out


def compose(img: Image.Image, alpha: Image.Image, bg: str, clean: bool = True,
            shadow: float = 0.0, trim: bool = False, square: bool = False,
            max_side: int = 0) -> Image.Image:
    """Paste `img` over background `bg` through `alpha`.

    clean=True replaces edge colours that still contain the old background (the light or
    dark fringe) with nearby subject colours. shadow (0-1) adds a soft drop shadow; trim,
    square and max_side are applied last (see `finish`).
    """
    rgb = img.convert("RGB")
    if clean:
        rgb = Image.fromarray(decontaminate(np.array(rgb), np.array(alpha)))
    sh = _shadow_alpha(alpha, shadow) if shadow > 0 else None
    region = ImageChops.lighter(alpha, sh) if sh is not None else alpha
    if bg == "transparent":
        subject = rgb.convert("RGBA")
        subject.putalpha(alpha)
        if sh is not None:
            base = Image.new("RGBA", rgb.size, (0, 0, 0, 0))
            base.putalpha(sh)
            subject = Image.alpha_composite(base, subject)
        out = subject
    else:
        out = background_image(bg, rgb.size)
        if sh is not None:
            out.paste((0, 0, 0), mask=sh)
        out.paste(rgb, mask=alpha)
    if trim or square or max_side:
        out = finish(out, region, trim, square, max_side, fill=_fill_for(bg))
    return out


def process(img: Image.Image, bg="black", engine="auto", feather=1.2, shift=0,
            mask=None, model=DEFAULT_MODEL, clean=True, soft=False, fx=None) -> Image.Image:
    """`fx` = optional dict of compose() extras: shadow, trim, square, max_side."""
    if mask is None:
        mask = detect_mask(img, engine, model)
    return compose(img, make_alpha(img, mask, feather, shift, soft), bg, clean, **(fx or {}))


def list_images(folder: Path):
    return sorted(p for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() in IMG_EXT)


def process_folder(folder, outdir=None, bg="black", engine="auto", feather=1.2,
                   shift=0, progress=None, model=DEFAULT_MODEL, clean=True, soft=False,
                   fx=None):
    """Process every image in `folder` (non-recursive). Returns (done, failures)."""
    validate_bg(bg)
    folder = Path(folder)
    outdir = Path(outdir) if outdir else folder / OUT_DIRNAME
    outdir.mkdir(parents=True, exist_ok=True)
    files = list_images(folder)
    done, failures = 0, []
    for i, p in enumerate(files, 1):
        if progress:
            progress(i, len(files), p.name)
        try:
            out = process(load_image(p), bg, engine, feather, shift, model=model, clean=clean,
                          soft=soft, fx=fx)
            out.save(outdir / f"{p.stem}_{bg_tag(bg)}.png", "PNG")
            done += 1
        except Exception as e:  # keep going; report at the end
            failures.append((p.name, str(e)))
    return done, failures, outdir
