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


def test_wand_fills_one_colour_region_and_stops_at_the_edge():
    from back2black.snap import wand_region
    lab, edges = prepare_snap(two_tone())
    red = wand_region(lab, edges, 60, 100, 22)
    assert red is not None and red.dtype == np.uint8
    cols = np.where(red.any(axis=0))[0]
    assert cols.min() == 0 and cols.max() <= 152            # whole red half, none of the blue
    assert (red > 0).mean() > 0.45 * (150 / 300) * 2 * 0.9
    blue = wand_region(lab, edges, 250, 100, 22)
    assert np.where(blue.any(axis=0))[0].min() >= 148


def test_wand_nudges_off_an_edge_and_ignores_outside_clicks():
    from back2black.snap import wand_region
    lab, edges = prepare_snap(two_tone())
    assert wand_region(lab, edges, 150, 100, 22) is not None   # clicked right on the boundary
    assert wand_region(lab, edges, -1, 5, 22) is None
    assert wand_region(lab, edges, 5, 999, 22) is None


def test_overlays_have_expected_shape():
    from back2black.snap import edge_glow_overlay, region_overlay, scaled_edges
    region = np.zeros((40, 60), np.uint8)
    region[10:30, 15:45] = 255
    ov = region_overlay(region)
    assert ov.shape == (40, 60, 4) and ov[20, 30, 3] > 0 and ov[2, 2, 3] == 0
    edges = np.zeros((100, 200), np.uint8)
    edges[:, 100] = 255
    small = scaled_edges(edges, (0, 0, 200, 100), (50, 25), 0.25)
    assert small.shape == (25, 50) and small.max() == 255      # thin line survives zoom-out
    glow = edge_glow_overlay(small, 25, 12, 20)
    assert glow[..., 3].max() > 100                            # bright near the cursor
    assert glow[0, 0, 3] == 0                                  # and off far away
