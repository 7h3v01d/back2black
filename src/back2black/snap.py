"""Selection helpers: edge-snapping brush, magic wand and the glowing overlays.

The brush and the wand only take pixels that share the colour under the cursor and are
connected to it without crossing a detected image edge.
"""
import cv2
import numpy as np
from PIL import Image


def prepare_snap(img: Image.Image):
    """One-off per image: smoothed Lab colours + an edge map (scale-aware, so a 12 MP photo
    gives the same clean outlines as a small one)."""
    rgb = np.array(img.convert("RGB"))
    lab = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB), (0, 0), 1.2)
    sigma = 1.0 + max(rgb.shape[:2]) / 2000.0
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), sigma)
    v = float(np.median(gray))
    lo = int(np.clip(0.66 * v, 20, 80))
    hi = int(np.clip(1.33 * v, 60, 200))
    edges = cv2.Canny(gray, lo, hi)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    return lab, edges


def sample_ref(lab, edges, cx, cy, r):
    """Mean Lab colour around (cx, cy); the colour a stroke 'locks onto'."""
    H, W = edges.shape
    if not (0 <= cx < W and 0 <= cy < H):
        return None
    rr = max(2, int(r * 0.25))
    x0, y0, x1, y1 = max(0, cx - rr), max(0, cy - rr), min(W, cx + rr + 1), min(H, cy + rr + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= rr * rr
    patch = lab[y0:y1, x0:x1].astype(np.float32)
    ok = disc & (edges[y0:y1, x0:x1] == 0)
    sel = patch[ok] if ok.any() else patch[disc]
    return sel.mean(axis=0)


def snap_region(lab, edges, cx, cy, r, ref, tol):
    """Pixels inside the brush disc that belong to the same colour region as `ref`
    and are connected to the brush centre without crossing an image edge.
    Returns (x0, y0, bool_patch, mean_lab) or None."""
    H, W = edges.shape
    x0, y0 = max(0, cx - r), max(0, cy - r)
    x1, y1 = min(W, cx + r + 1), min(H, cy + r + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    patch = lab[y0:y1, x0:x1].astype(np.float32)
    bar = edges[y0:y1, x0:x1] > 0
    yy, xx = np.ogrid[y0:y1, x0:x1]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    disc = d2 <= r * r
    cand = (np.sqrt(((patch - ref) ** 2).sum(axis=2)) < tol) & ~bar
    seeds = cand & (d2 <= max(2.0, r * 0.5) ** 2)
    if not seeds.any():
        return None
    _, cc = cv2.connectedComponents(cand.astype(np.uint8), connectivity=4)
    ids = np.unique(cc[seeds])
    region = np.isin(cc, ids[ids > 0]) & disc
    # thin edge pixels touching the region belong to it, so cut-outs reach the true boundary
    grow = cv2.dilate(region.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    region |= grow & bar & disc
    inner = region & ~bar
    mean = patch[inner].mean(axis=0) if inner.any() else ref
    return x0, y0, region, mean


def wand_region(lab, edges, x, y, tol):
    """Magic wand: every pixel connected to (x, y) whose colour is within `tol` of the seed
    and that can be reached without crossing an edge. Returns a 0/255 uint8 map or None."""
    H, W = edges.shape
    if not (0 <= x < W and 0 <= y < H):
        return None
    if edges[y, x]:                                   # clicked on an edge line: nudge off it
        best = None
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and not edges[yy, xx]:
                    d = dx * dx + dy * dy
                    if best is None or d < best[0]:
                        best = (d, xx, yy)
        if best is None:
            return None
        _, x, y = best
    fill = np.zeros((H + 2, W + 2), np.uint8)
    fill[1:-1, 1:-1] = edges > 0                      # edges are walls (value 1)
    t = int(tol)
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8)
    cv2.floodFill(lab, fill, (int(x), int(y)), (0, 0, 0), (t, t, t), (t, t, t), flags)
    region = (fill[1:-1, 1:-1] == 255).astype(np.uint8) * 255
    grow = cv2.dilate(region, np.ones((3, 3), np.uint8))
    region[(grow > 0) & (edges > 0)] = 255            # claim the edge line itself
    return region


def scaled_edges(edges, box, size, scale):
    """Edge map cropped to `box` (x0, y0, x1, y1) and resized to `size` for display,
    keeping thin lines visible when zoomed out."""
    x0, y0, x1, y1 = box
    crop = edges[y0:y1, x0:x1]
    if crop.size == 0:
        return np.zeros((size[1], size[0]), np.uint8)
    if scale < 1.0:
        k = int(np.ceil(1.0 / scale))
        crop = cv2.dilate(crop, np.ones((k, k), np.uint8))
    return cv2.resize(crop, size, interpolation=cv2.INTER_NEAREST)


def region_overlay(region, color=(0, 255, 160), fill=55):
    """RGBA overlay for a display-sized region: tinted fill plus a glowing outline."""
    r = (region > 0).astype(np.uint8)
    outline = r - cv2.erode(r, np.ones((3, 3), np.uint8))
    glow = cv2.GaussianBlur(outline.astype(np.float32), (0, 0), 3.0)
    alpha = np.clip(r * fill + glow * 420 + outline * 255, 0, 255)
    out = np.zeros(r.shape + (4,), np.uint8)
    out[..., :3] = color
    out[..., 3] = alpha.astype(np.uint8)
    return out


def edge_glow_overlay(edge_disp, cx, cy, radius, color=(0, 225, 255)):
    """RGBA 'flashlight': detected edges glow around (cx, cy), fading out with distance."""
    h, w = edge_disp.shape
    yy, xx = np.mgrid[0:h, 0:w]
    fall = np.clip(1.0 - np.hypot(xx - cx, yy - cy) / float(radius), 0.0, 1.0) ** 1.2
    e = (edge_disp > 0).astype(np.float32)
    glow = cv2.GaussianBlur(e, (0, 0), 2.5) * 1.8 + e
    out = np.zeros((h, w, 4), np.uint8)
    out[..., :3] = color
    out[..., 3] = np.clip(glow * fall * 255, 0, 255).astype(np.uint8)
    return out
