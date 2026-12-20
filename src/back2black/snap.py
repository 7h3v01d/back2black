"""Helpers for the edge-snapping touch-up brush.

The brush paints only pixels that share the colour under the cursor and are
connected to it without crossing a detected image edge.
"""
import cv2
import numpy as np
from PIL import Image


def prepare_snap(img: Image.Image):
    """One-off per image: Lab colours + an edge map used by the snapping brush."""
    rgb = np.array(img.convert("RGB"))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 1.0)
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
