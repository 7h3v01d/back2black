import cv2
import numpy as np
import pytest

from back2black import detect


def iou(a, b):
    a, b = a > 127, b > 127
    return (a & b).sum() / max(1, (a | b).sum())


def test_resolved_engine(monkeypatch):
    monkeypatch.setattr(detect, "rembg_available", lambda: False)
    assert detect.resolved_engine("auto") == "classic"
    assert detect.resolved_engine("ai") == "classic"
    monkeypatch.setattr(detect, "rembg_available", lambda: True)
    assert detect.resolved_engine("auto") == "ai"
    assert detect.resolved_engine("classic") == "classic"


def test_unknown_engine_rejected(scene_image):
    with pytest.raises(ValueError):
        detect.detect_mask(scene_image, "magic")


def test_auto_falls_back_when_ai_breaks_but_ai_raises(scene_image, monkeypatch):
    monkeypatch.setattr(detect, "rembg_available", lambda: True)

    def boom(*a, **k):
        raise RuntimeError("model download failed")

    monkeypatch.setattr(detect, "ai_mask", boom)
    assert detect.detect_mask(scene_image, "auto").shape == scene_image.size[::-1]
    with pytest.raises(RuntimeError):
        detect.detect_mask(scene_image, "ai")


def test_classic_handles_busy_background():
    """Subject on a textured, non-uniform background: the old border-colour method failed here."""
    rng = np.random.default_rng(5)
    h, w = 300, 400
    yy, xx = np.mgrid[0:h, 0:w]
    bg = (110 + 70 * np.sin(xx / 17.0) * np.cos(yy / 23.0))[..., None] * np.array([1.0, 0.8, 0.6])
    img = np.clip(bg + rng.integers(-12, 13, (h, w, 3)), 0, 255).astype(np.uint8)
    truth = np.zeros((h, w), np.uint8)
    cv2.ellipse(truth, (200, 150), (95, 70), 0, 0, 360, 255, -1)
    img[truth > 0] = (40, 60, 210)
    mask = detect.classic_mask(__import__("PIL.Image", fromlist=["Image"]).fromarray(img))
    assert iou(mask, truth) > 0.85


def test_refine_with_hints_fixes_a_wrong_mask(scene, scene_image):
    truth = scene[1]
    wrong = np.zeros_like(truth)
    cv2.rectangle(wrong, (0, 0), (399, 120), 255, -1)           # selects background, misses subject
    hints = np.zeros_like(truth)
    cv2.line(hints, (150, 120), (250, 120), 1, 5)               # scribble on the ellipse
    cv2.circle(hints, (100, 225), 6, 1, -1)                     # and on the box
    cv2.line(hints, (10, 10), (390, 10), 2, 5)                  # scribble on the background
    cv2.line(hints, (10, 290), (390, 290), 2, 5)
    out = detect.refine_with_hints(scene_image, wrong, hints)
    assert iou(out, truth) > 0.9
    assert (out[hints == 2] == 0).all() and (out[hints == 1] == 255).all()


@pytest.mark.parametrize("start", ["inverted", "empty", "good"])
def test_refine_recovers_from_any_starting_mask(scene, scene_image, start):
    truth = scene[1]
    hints = np.zeros_like(truth)
    cv2.line(hints, (150, 120), (250, 120), 1, 5)
    cv2.circle(hints, (100, 225), 6, 1, -1)
    cv2.line(hints, (10, 10), (390, 10), 2, 5)
    cv2.line(hints, (10, 290), (390, 290), 2, 5)
    mask = {"inverted": np.where(truth > 0, 0, 255).astype(np.uint8),
            "empty": np.zeros_like(truth), "good": truth}[start]
    assert iou(detect.refine_with_hints(scene_image, mask, hints), truth) > 0.9


def test_refine_with_box_only(scene, scene_image):
    out = detect.refine_with_hints(scene_image, None, np.zeros_like(scene[1]),
                                   rect=(60, 40, 340, 275))
    assert iou(out, scene[1]) > 0.85
    assert out[:30].max() == 0 and out[:, :50].max() == 0       # nothing outside the box


def test_refine_without_seeds_returns_input(scene_image):
    m = np.full((300, 400), 255, np.uint8)
    out = detect.refine_with_hints(scene_image, m, np.zeros((300, 400), np.uint8))
    assert out.shape == m.shape
