"""Subject detection.

Engines
-------
ai       rembg (U2-Net family): best quality, needs ``pip install "back2black[ai]"``.
classic  OpenCV GrabCut. Tries several strategies and keeps the one whose outline best
         follows real edges in the photo. No downloads.
auto     ai when rembg is installed, otherwise classic.
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image

from .matting import refine_edges

ENGINES = ("auto", "ai", "classic")
AI_MODELS = ("u2net", "isnet-general-use", "u2netp", "silueta")
DEFAULT_MODEL = "u2net"
WORK_SIDE = 480          # long side used by the classic engine (speed / quality balance)

_SESSIONS = {}


def rembg_available() -> bool:
    try:
        import rembg  # noqa: F401
        return True
    except Exception:
        return False


def resolved_engine(engine: str) -> str:
    """The engine that `detect_mask` will actually use: 'ai' or 'classic'."""
    return "ai" if engine != "classic" and rembg_available() else "classic"


def ai_mask(img: Image.Image, model: str = DEFAULT_MODEL) -> np.ndarray:
    from rembg import new_session, remove
    if model not in _SESSIONS:
        _SESSIONS[model] = new_session(model)
    out = remove(img.convert("RGB"), session=_SESSIONS[model])
    return np.ascontiguousarray(np.array(out.split()[-1]))


# --------------------------------------------------------------------------
# classic engine
# --------------------------------------------------------------------------
def keep_main_blobs(fg: np.ndarray) -> np.ndarray:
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


def _work_copy(rgb: np.ndarray, side: int, upscale: bool = False):
    """Copy of `rgb` whose long side is `side` px (never enlarged unless upscale=True)."""
    h, w = rgb.shape[:2]
    s = side / max(h, w)
    if s >= 1.0 and not upscale:
        return rgb, 1.0
    small = cv2.resize(rgb, (max(8, round(w * s)), max(8, round(h * s))),
                       interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return small, s


def _grabcut(small: np.ndarray, mask: np.ndarray, iters: int = 5, rect=None):
    """Run GrabCut; return a 0/255 foreground mask or None if OpenCV refuses."""
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    try:
        if rect is not None:
            cv2.grabCut(bgr, mask, rect, bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
        else:
            cv2.grabCut(bgr, mask, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    return np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)


def _cand_border(small: np.ndarray):
    """Assume the background is whatever colour the image border is."""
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
    mask[:b, :] = mask[-b:, :] = cv2.GC_BGD
    mask[:, :b] = mask[:, -b:] = cv2.GC_BGD
    fg = _grabcut(small, mask, iters=6)
    frac = 0.0 if fg is None else fg.mean() / 255.0
    if fg is None or frac < 0.01 or frac > 0.98:        # GrabCut failed -> colour distance
        fg = np.where(dist > tol, 255, 0).astype(np.uint8)
    return fg


def _cand_rect(small: np.ndarray):
    """Assume the subject sits somewhere inside a slightly shrunken frame."""
    h, w = small.shape[:2]
    m = max(2, int(min(h, w) * 0.06))
    return _grabcut(small, np.zeros((h, w), np.uint8), rect=(m, m, w - 2 * m, h - 2 * m))


def _saliency(small: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    blur = cv2.GaussianBlur(lab, (0, 0), 2.5)
    sal = np.linalg.norm(blur - lab.reshape(-1, 3).mean(axis=0), axis=2)
    h, w = sal.shape
    yy, xx = np.mgrid[0:h, 0:w]
    centre = np.exp(-(((xx - w / 2) / (0.45 * w)) ** 2 + ((yy - h / 2) / (0.45 * h)) ** 2))
    sal = sal * (0.4 + 0.6 * centre)
    return sal / (sal.max() + 1e-6)


def _cand_saliency(small: np.ndarray):
    """Assume the subject is the part that stands out in colour, near the centre."""
    sal = _saliency(small)
    h, w = sal.shape
    t, _ = cv2.threshold((sal * 255).astype(np.uint8), 0, 255,
                         cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    mask[sal * 255 > t] = cv2.GC_PR_FGD
    mask[sal > 0.75] = cv2.GC_FGD
    b = max(2, int(min(h, w) * 0.03))
    mask[:b] = mask[-b:] = cv2.GC_BGD
    mask[:, :b] = mask[:, -b:] = cv2.GC_BGD
    return _grabcut(small, mask)


def _score(small: np.ndarray, fg: np.ndarray) -> float:
    """How plausible is this cut-out? Reward outlines that follow real image edges."""
    frac = (fg > 0).mean()
    if frac < 0.02 or frac > 0.92:
        return -1.0
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (0, 0), 1.0)
    edges = cv2.dilate(cv2.Canny(gray, 40, 110), np.ones((5, 5), np.uint8))
    outline = (fg > 0) & ~(cv2.erode(fg, np.ones((3, 3), np.uint8)) > 0)
    align = float((edges[outline] > 0).mean()) if outline.any() else 0.0
    border = float((np.concatenate([fg[0], fg[-1], fg[:, 0], fg[:, -1]]) > 0).mean())
    return align - 0.35 * border + 0.3 * min(float(frac), 0.5)


def classic_mask(img: Image.Image) -> np.ndarray:
    rgb = np.array(img.convert("RGB"))
    h, w = rgb.shape[:2]
    small, s = _work_copy(rgb, WORK_SIDE, upscale=True)   # same scale -> same behaviour

    def run(cand):
        fg = cand(small)
        if fg is None:
            return None
        fg = keep_main_blobs(fg)
        return _score(small, fg), fg

    with ThreadPoolExecutor(max_workers=3) as pool:       # OpenCV releases the GIL
        results = list(pool.map(run, (_cand_rect, _cand_saliency, _cand_border)))
    best, best_score = None, -9.0
    for res in results:
        if res is not None and res[0] > best_score:
            best_score, best = res
    if best is None:                       # nothing worked: assume a centred subject
        best = np.zeros(small.shape[:2], np.uint8)
        sh, sw = best.shape
        cv2.ellipse(best, (sw // 2, sh // 2), (int(sw * 0.38), int(sh * 0.38)), 0, 0, 360, 255, -1)

    up = cv2.resize(best, (w, h), interpolation=cv2.INTER_LINEAR)
    radius = max(3, int(1.5 / min(s, 1.0)) + 2)
    return refine_edges(rgb, np.ascontiguousarray(up), radius=radius)


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def detect_mask_info(img: Image.Image, engine: str = "auto", model: str = DEFAULT_MODEL):
    """Like `detect_mask`, but also says what really happened.

    Returns ``(mask, info)`` with ``info = {"engine": "ai" | "classic", "model": str | None,
    "note": str}``. Asking for ``"ai"`` explicitly is strict: without rembg, or if the model
    cannot run, an error is raised. ``"auto"`` is permissive: it falls back to the classic
    engine and says why in ``note``.
    """
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}")
    if model not in AI_MODELS:
        raise ValueError(f"model must be one of {AI_MODELS}")
    note = ""
    if engine != "classic":
        if not rembg_available():
            if engine == "ai":
                raise RuntimeError('the AI engine needs rembg: pip install "back2black[ai]"')
        else:
            try:
                return ai_mask(img, model), {"engine": "ai", "model": model, "note": ""}
            except Exception as exc:
                if engine == "ai":
                    raise
                # auto: model unavailable (offline first run?) -> fall back to classic
                note = f"AI model failed ({type(exc).__name__}): used classic"
    return classic_mask(img), {"engine": "classic", "model": None, "note": note}


def detect_mask(img: Image.Image, engine: str = "auto", model: str = DEFAULT_MODEL) -> np.ndarray:
    """Subject mask (uint8 0..255) at full image resolution."""
    return detect_mask_info(img, engine, model)[0]


def _cover(flag: np.ndarray, size) -> np.ndarray:
    """Downscale a boolean map without losing thin strokes."""
    return cv2.resize(flag.astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA) > 0


def refine_with_hints(img: Image.Image, mask, hints: np.ndarray, rect=None, iters: int = 4):
    """Re-run GrabCut using what the user has marked.

    hints : uint8 map, 1 = definitely subject, 2 = definitely background.
    mask  : current mask used as the starting guess (None = unknown, use `rect`).
    rect  : (x0, y0, x1, y1) in image pixels; everything outside is background.
    Returns a new full-resolution mask, or the old one if GrabCut cannot run.
    """
    rgb = np.array(img.convert("RGB"))
    h, w = rgb.shape[:2]
    small, s = _work_copy(rgb, 800)
    sh, sw = small.shape[:2]
    size = (sw, sh)

    prior = _cover(mask > 127, size) if mask is not None else None
    inside = np.zeros((sh, sw), bool)
    inside[:] = True
    if rect is not None:
        x0, y0, x1, y1 = (int(round(v * s)) for v in rect)
        inside[:] = False
        inside[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    fg_hint, bg_hint = _cover(hints == 1, size), _cover(hints == 2, size)

    def build(from_prior: bool) -> np.ndarray:
        if from_prior and prior is not None:
            gc = np.where(prior, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        elif from_prior:                         # box tool: assume subject fills the box
            gc = np.full((sh, sw), cv2.GC_PR_FGD, np.uint8)
        else:                                    # trust only what the user marked
            gc = np.full((sh, sw), cv2.GC_PR_BGD, np.uint8)
        gc[~inside] = cv2.GC_BGD
        gc[fg_hint] = cv2.GC_FGD
        gc[bg_hint] = cv2.GC_BGD
        return gc

    def run(from_prior: bool):
        gc = build(from_prior)
        has_fg = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).any()
        has_bg = ((gc == cv2.GC_BGD) | (gc == cv2.GC_PR_BGD)).any()
        if not (has_fg and has_bg):
            return None
        fg_ = _grabcut(small, gc, iters=iters)
        return None if fg_ is None else (_score(small, fg_), fg_)

    # A wrong starting mask can poison GrabCut's colour models, so when the user has marked
    # subject areas we also try starting from the marks alone and keep the better outline.
    starts = [True] + ([False] if prior is not None and fg_hint.any() else [])
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [r for r in pool.map(run, starts) if r is not None]
    fg = max(results, key=lambda r: r[0])[1] if results else None
    if fg is None:
        return mask if mask is not None else np.zeros((h, w), np.uint8)

    fg = keep_main_blobs(fg) if not (hints > 0).any() else fg
    up = fg if s >= 1.0 else cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)
    up = np.ascontiguousarray(up)
    up[hints == 1] = 255
    up[hints == 2] = 0
    out = refine_edges(rgb, up, radius=max(3, int(1.5 / s) + 2))
    out[hints == 1] = 255
    out[hints == 2] = 0
    return out
