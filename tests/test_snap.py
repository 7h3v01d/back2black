import numpy as np
from PIL import Image

from back2black.snap import prepare_snap, sample_ref, snap_region


def two_tone(h=200, w=300, edge=150):
    rng = np.random.default_rng(3)
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :edge] = (210, 40, 40)
    img[:, edge:] = (30, 90, 200)
    img = np.clip(img.astype(int) + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(img)


def test_region_stops_at_hard_edge():
    lab, edges = prepare_snap(two_tone())
    ref = sample_ref(lab, edges, 130, 100, 40)
    x0, y0, region, _ = snap_region(lab, edges, 145, 100, 40, ref, 22)
    cols = np.where(region.any(axis=0))[0] + x0
    assert cols.max() <= 151                    # never crosses into the blue half
    assert region.sum() > 1000                  # but fills most of the red part of the disc


def test_seed_on_other_side_selects_other_colour():
    lab, edges = prepare_snap(two_tone())
    ref = sample_ref(lab, edges, 200, 100, 40)   # blue reference
    x0, y0, region, _ = snap_region(lab, edges, 155, 100, 40, ref, 22)
    cols = np.where(region.any(axis=0))[0] + x0
    assert cols.min() >= 148                    # nothing painted on the red side


def test_no_region_when_colour_does_not_match():
    lab, edges = prepare_snap(two_tone())
    ref = sample_ref(lab, edges, 200, 100, 40)   # blue
    assert snap_region(lab, edges, 60, 100, 30, ref, 22) is None


def test_sample_ref_outside_image_is_none():
    lab, edges = prepare_snap(two_tone())
    assert sample_ref(lab, edges, -5, 10, 20) is None
    assert sample_ref(lab, edges, 10, 999, 20) is None
