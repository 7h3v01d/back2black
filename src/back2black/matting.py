"""Edge quality: guided-filter edge snapping and background colour decontamination."""
import cv2
import numpy as np


def _box(a, r):
    return cv2.boxFilter(a, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REPLICATE)


def guided_filter(guide: np.ndarray, src: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Edge-preserving smoothing of `src` steered by `guide` (both float32, 0..1)."""
    mean_i, mean_p = _box(guide, r), _box(src, r)
    cov_ip = _box(guide * src, r) - mean_i * mean_p
    var_i = _box(guide * guide, r) - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return _box(a, r) * guide + _box(b, r)


def refine_edges(rgb: np.ndarray, mask: np.ndarray, radius=None, eps: float = 1e-3) -> np.ndarray:
    """Snap the outline of `mask` to real edges in the photo and keep fine, soft detail.

    Only a thin band around the existing outline is touched; everything else is unchanged.
    """
    h, w = mask.shape
    r = int(radius) if radius else max(3, int(max(h, w) * 0.004))
    guide = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    p = mask.astype(np.float32) / 255.0
    q = np.clip(guided_filter(guide, p, r, eps), 0.0, 1.0)
    hard = (mask > 127).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    band = cv2.dilate(hard, k) != cv2.erode(hard, k)
    out = np.where(band, q, p)
    return np.ascontiguousarray((out * 255.0 + 0.5).astype(np.uint8))


def decontaminate(rgb: np.ndarray, alpha: np.ndarray, sigma: float = 2.5) -> np.ndarray:
    """Replace edge colours (a blend of subject and old background) with nearby subject colours.

    Removes the light or dark fringe that shows when the old background was very
    different from the new one. Pixels well inside the subject are left untouched.
    """
    solid = (alpha >= 250).astype(np.uint8)
    core = cv2.erode(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    band = (alpha > 0) & (core == 0)
    if not core.any() or not band.any():
        return rgb
    c = core.astype(np.float32)
    num = cv2.GaussianBlur(rgb.astype(np.float32) * c[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(c, (0, 0), sigma)
    fix = band & (den > 0.02)
    out = rgb.copy()
    out[fix] = np.clip(num[fix] / den[fix][:, None], 0, 255).astype(np.uint8)
    return out


def soft_edges_available() -> bool:
    """True when the optional `pymatting` package (hair / fur matting) is installed."""
    try:
        import pymatting  # noqa: F401
        return True
    except Exception:
        return False


def warm_up_soft_edges() -> None:
    """Trigger pymatting's one-time compilation (~30 s on first use, cached on disk afterwards)
    on a tiny image, so a later real call is fast."""
    rgb = np.zeros((96, 96, 3), np.uint8)
    rgb[:, 48:] = 200
    mask = np.zeros((96, 96), np.uint8)
    mask[24:72, 24:72] = 255
    matte_alpha(rgb, mask)


def matte_alpha(rgb: np.ndarray, mask: np.ndarray, max_side: int = 1400,
                band_frac: float = 0.016, max_unknown: int = 700_000) -> np.ndarray:
    """Soft alpha with real hair / fur / glass detail from a hard mask (closed-form matting).

    Pixels well inside / outside the mask stay certain; only a band around the outline is
    solved from the photo's own colours. Works on a down-scaled copy and scales the result back.
    """
    from pymatting import estimate_alpha_cf

    h, w = mask.shape
    hard_full = mask > 127
    if not hard_full.any() or hard_full.all():
        return mask

    def trimap_at(side):
        s = min(1.0, side / max(h, w))
        size = (max(8, round(w * s)), max(8, round(h * s)))
        img = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA) if s < 1 else rgb
        m = cv2.resize(mask, size, interpolation=cv2.INTER_AREA) if s < 1 else mask
        hard = (m > 127).astype(np.uint8)
        k = max(3, int(band_frac * max(size)))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        tri = np.full(hard.shape, 0.5, np.float64)
        tri[cv2.erode(hard, ker) > 0] = 1.0
        tri[cv2.dilate(hard, ker) == 0] = 0.0
        return img, tri, size

    side = max_side
    img, tri, size = trimap_at(side)
    unknown = int((tri == 0.5).sum())
    if unknown > max_unknown:                      # keep the solve fast on huge outlines
        side = max(500, int(side * (max_unknown / unknown) ** 0.5))
        img, tri, size = trimap_at(side)
    if not (tri == 1.0).any() or not (tri == 0.0).any():
        return mask

    alpha = np.clip(estimate_alpha_cf(img.astype(np.float64) / 255.0, tri), 0.0, 1.0)
    if size != (w, h):
        alpha = cv2.resize(alpha.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray((np.clip(alpha, 0, 1) * 255.0 + 0.5).astype(np.uint8))
