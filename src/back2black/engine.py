"""Image engine: subject detection, edge refinement and background compositing.

Pure image processing: no GUI imports, safe to use from scripts and servers.
"""
import functools
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

BG_COLORS = {"black": (0, 0, 0), "white": (255, 255, 255)}
IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
OUT_DIRNAME = "back2black_out"


def load_image(path) -> Image.Image:
    """Open an image, honour EXIF rotation (phone photos), return RGB."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def rembg_available() -> bool:
    try:
        import rembg  # noqa: F401
        return True
    except Exception:
        return False


_SESSION = None


def _ai_mask(img: Image.Image) -> np.ndarray:
    global _SESSION
    from rembg import new_session, remove
    if _SESSION is None:
        _SESSION = new_session("u2net")
    out = remove(img.convert("RGB"), session=_SESSION)
    return np.ascontiguousarray(np.array(out.split()[-1]))


def _keep_main_blobs(fg: np.ndarray) -> np.ndarray:
    """Drop specks; fill tiny pin-holes; keep real holes (handles, gaps)."""
    h, w = fg.shape
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = np.where(areas >= areas.max() * 0.05)[0] + 1
        fg = np.where(np.isin(lab, keep), 255, 0).astype(np.uint8)

    inv = cv2.bitwise_not(fg)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touches = x == 0 or y == 0 or x + bw == w or y + bh == h
        if not touches and area < h * w * 0.001:
            fg[lab == i] = 255
    return fg


def _grabcut_mask(img: Image.Image) -> np.ndarray:
    rgb = np.array(img.convert("RGB"))
    H, W = rgb.shape[:2]
    scale = min(1.0, 800 / max(H, W))
    small = cv2.resize(rgb, (max(8, int(W * scale)), max(8, int(H * scale))),
                       interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    b = max(2, int(min(sh, sw) * 0.03))

    border = np.concatenate([
        small[:b].reshape(-1, 3), small[-b:].reshape(-1, 3),
        small[:, :b].reshape(-1, 3), small[:, -b:].reshape(-1, 3),
    ]).astype(np.float32)
    med = np.median(border, axis=0)
    spread = np.linalg.norm(border - med, axis=1)
    tol = max(18.0, float(np.percentile(spread, 90)) * 1.5)
    dist = np.linalg.norm(small.astype(np.float32) - med, axis=2)

    mask = np.full((sh, sw), cv2.GC_PR_FGD, np.uint8)
    mask[dist < tol] = cv2.GC_PR_BGD
    mask[:b, :] = cv2.GC_BGD
    mask[-b:, :] = cv2.GC_BGD
    mask[:, :b] = cv2.GC_BGD
    mask[:, -b:] = cv2.GC_BGD

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), mask, None,
                    bgd, fgd, 6, cv2.GC_INIT_WITH_MASK)
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
                      255, 0).astype(np.uint8)
    except cv2.error:
        fg = np.zeros((sh, sw), np.uint8)

    frac = fg.mean() / 255.0
    if frac < 0.01 or frac > 0.98:          # GrabCut failed -> colour distance
        fg = np.where(dist > tol, 255, 0).astype(np.uint8)

    fg = _keep_main_blobs(fg)
    return np.ascontiguousarray(cv2.resize(fg, (W, H), interpolation=cv2.INTER_LINEAR))


def detect_mask(img: Image.Image, engine: str = "auto") -> np.ndarray:
    """Hard subject mask (uint8 0..255) at full image resolution."""
    if engine == "ai" and rembg_available():
        return _ai_mask(img)
    return _grabcut_mask(img)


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


def compose(img: Image.Image, alpha: Image.Image, bg: str) -> Image.Image:
    rgb = img.convert("RGB")
    if bg == "transparent":
        out = rgb.copy()
        out.putalpha(alpha)
        return out
    base = background_image(bg, rgb.size)
    base.paste(rgb, mask=alpha)
    return base


def process(img: Image.Image, bg="black", engine="auto", feather=1.2, shift=0,
            mask=None) -> Image.Image:
    if mask is None:
        mask = detect_mask(img, engine)
    return compose(img, refine_alpha(mask, feather, shift), bg)


def list_images(folder: Path):
    return sorted(p for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() in IMG_EXT)


def process_folder(folder, outdir=None, bg="black", engine="auto", feather=1.2,
                   shift=0, progress=None):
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
            out = process(load_image(p), bg, engine, feather, shift)
            out.save(outdir / f"{p.stem}_{bg_tag(bg)}.png", "PNG")
            done += 1
        except Exception as e:  # keep going; report at the end
            failures.append((p.name, str(e)))
    return done, failures, outdir
