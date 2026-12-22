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


def _defocused_edge_scene(n=240, r=70, blur=4.0):
    """A disc with an out-of-focus edge: the true alpha is a soft ramp, not a hard step."""
    rng = np.random.default_rng(7)
    hard = np.zeros((n, n), np.float32)
    cv2.circle(hard, (n // 2, n // 2), r, 1.0, -1)
    alpha = cv2.GaussianBlur(hard, (0, 0), blur)
    fg = np.zeros((n, n, 3), np.float32)
    fg[...] = (200, 60, 40)
    bg = np.zeros((n, n, 3), np.float32)
    bg[...] = (30, 130, 210)
    tex = rng.normal(0, 6, (n, n, 1))
    img = alpha[..., None] * fg + (1 - alpha[..., None]) * bg + tex
    rgb = np.clip(img, 0, 255).astype(np.uint8)
    return rgb, (alpha * 255).astype(np.uint8)


def test_soft_edges_recover_a_soft_edge():
    import pytest
    pytest.importorskip("pymatting")
    rgb, truth = _defocused_edge_scene()
    hard = np.where(truth > 127, 255, 0).astype(np.uint8)        # what a detector hands us
    soft = matting.matte_alpha(rgb, hard)
    err_hard = np.abs(hard.astype(float) - truth).mean()
    err_soft = np.abs(soft.astype(float) - truth).mean()
    assert err_soft < 0.6 * err_hard
    assert soft[120, 120] == 255 and soft[3, 3] == 0              # certain areas stay certain
    assert ((soft > 20) & (soft < 235)).sum() > 500               # genuinely partial alpha


def test_soft_edges_noop_on_degenerate_masks(scene_image):
    import pytest
    pytest.importorskip("pymatting")
    rgb = np.array(scene_image)
    for fill in (0, 255):
        m = np.full(rgb.shape[:2], fill, np.uint8)
        assert (matting.matte_alpha(rgb, m) == m).all()


def test_process_soft_option(scene_image):
    import pytest
    pytest.importorskip("pymatting")
    out = engine.process(scene_image, "transparent", "classic", soft=True)
    assert out.mode == "RGBA" and out.size == scene_image.size
    a = np.array(out)[..., 3]
    assert a[150, 120] == 255 and a[5, 5] == 0


def test_soft_flag_without_pymatting_is_a_clear_error(scene_image, monkeypatch):
    """Regression (B2B-007): used to be silently ignored at library level."""
    import pytest
    monkeypatch.setattr(engine, "soft_edges_available", lambda: False)
    with pytest.raises(RuntimeError, match="pymatting"):
        engine.process(scene_image, "black", "classic", soft=True)


def test_warm_up_runs_quickly_once_compiled():
    import time

    import pytest
    pytest.importorskip("pymatting")
    matting.warm_up_soft_edges()                          # may compile on the first call
    t = time.time()
    matting.warm_up_soft_edges()
    assert time.time() - t < 10
