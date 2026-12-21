"""Image engine: subject detection, edge refinement and background compositing.

Pure image processing: no GUI imports, safe to use from scripts and servers.
"""
import functools
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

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


def compose(img: Image.Image, alpha: Image.Image, bg: str, clean: bool = True) -> Image.Image:
    """Paste `img` over background `bg` through `alpha`.

    clean=True replaces edge colours that still contain the old background (the light or
    dark fringe) with nearby subject colours.
    """
    rgb = img.convert("RGB")
    if clean:
        rgb = Image.fromarray(decontaminate(np.array(rgb), np.array(alpha)))
    if bg == "transparent":
        out = rgb.copy()
        out.putalpha(alpha)
        return out
    base = background_image(bg, rgb.size)
    base.paste(rgb, mask=alpha)
    return base


def process(img: Image.Image, bg="black", engine="auto", feather=1.2, shift=0,
            mask=None, model=DEFAULT_MODEL, clean=True, soft=False) -> Image.Image:
    if mask is None:
        mask = detect_mask(img, engine, model)
    return compose(img, make_alpha(img, mask, feather, shift, soft), bg, clean)


def list_images(folder: Path):
    return sorted(p for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() in IMG_EXT)


def process_folder(folder, outdir=None, bg="black", engine="auto", feather=1.2,
                   shift=0, progress=None, model=DEFAULT_MODEL, clean=True, soft=False):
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
                          soft=soft)
            out.save(outdir / f"{p.stem}_{bg_tag(bg)}.png", "PNG")
            done += 1
        except Exception as e:  # keep going; report at the end
            failures.append((p.name, str(e)))
    return done, failures, outdir
