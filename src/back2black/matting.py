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
