import cv2
import numpy as np
from PIL import Image

from back2black import engine, matting


def test_decontaminate_removes_background_fringe():
    n, r, ss = 300, 90, 4
    big = np.full((n * ss, n * ss, 3), 255, np.uint8)               # white studio background
    cv2.circle(big, (n * ss // 2, n * ss // 2), r * ss, (200, 30, 30), -1)
    img = Image.fromarray(cv2.resize(big, (n, n), interpolation=cv2.INTER_AREA))
    mask = np.zeros((n, n), np.uint8)
    cv2.circle(mask, (n // 2, n // 2), r, 255, -1)
    yy, xx = np.mgrid[0:n, 0:n]
    ring = (np.hypot(xx - n / 2 + .5, yy - n / 2 + .5) > r - 2.5) & (
        np.hypot(xx - n / 2 + .5, yy - n / 2 + .5) < r + 1.5)
    alpha = engine.refine_alpha(mask, 1.0, 0)

    def edge_error(clean):
        out = np.array(engine.compose(img, alpha, "transparent", clean))
        sel = ring & (out[..., 3] > 80)
        return np.abs(out[..., :3][sel].astype(float) - [200, 30, 30]).mean()

    assert edge_error(False) > 20
    assert edge_error(True) < 3


def test_decontaminate_leaves_interior_untouched(scene_image, scene):
    rgb = np.array(scene_image)
    alpha = np.array(engine.refine_alpha(scene[1], 1.0, 0))
    out = matting.decontaminate(rgb, alpha)
    inside = cv2.erode((alpha > 250).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    assert (out[inside] == rgb[inside]).all()


def test_decontaminate_noop_without_subject(scene_image):
    rgb = np.array(scene_image)
    assert matting.decontaminate(rgb, np.zeros(rgb.shape[:2], np.uint8)) is rgb


def test_refine_edges_snaps_a_sloppy_outline(scene, scene_image):
    truth = scene[1]
    sloppy = cv2.dilate(truth, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))  # 3 px off
    out = matting.refine_edges(np.array(scene_image), sloppy, radius=8)

    def iou(a):
        a = a > 127
        t = truth > 127
        return (a & t).sum() / (a | t).sum()

    assert iou(sloppy) < 0.92 < 0.97 < iou(out)
