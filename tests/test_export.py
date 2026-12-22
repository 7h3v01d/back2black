import numpy as np
import pytest
from PIL import Image

from back2black.cli import main
from back2black.engine import PAD_FRAC, compose, process


def _box_case(w=200, h=100):
    """Grey photo with a 40x20 subject at (80, 40)."""
    img = Image.new("RGB", (w, h), (90, 90, 90))
    alpha = Image.new("L", (w, h), 0)
    alpha.paste(255, (80, 40, 120, 60))
    return img, alpha


def test_shadow_darkens_below_right_of_subject_on_white():
    img, alpha = _box_case()
    flat = np.asarray(compose(img, alpha, "white", clean=False))
    shad = np.asarray(compose(img, alpha, "white", clean=False, shadow=0.8))
    # directly below the subject: white without shadow, darker with it
    assert flat[66, 100].min() == 255 and shad[66, 100].max() < 235
    # far corner untouched, subject pixels identical
    assert (shad[2, 2] == 255).all() and (shad[50, 100] == flat[50, 100]).all()


def test_shadow_on_transparent_adds_soft_black_alpha():
    img, alpha = _box_case()
    out = np.asarray(compose(img, alpha, "transparent", clean=False, shadow=0.8))
    assert out.shape[2] == 4
    below = out[66, 100]
    assert 0 < below[3] < 255 and below[:3].max() == 0          # black, partly transparent
    assert out[50, 100, 3] == 255 and out[2, 2, 3] == 0


def test_shadow_zero_is_identical_to_no_shadow():
    img, alpha = _box_case()
    a = compose(img, alpha, "white", clean=False)
    b = compose(img, alpha, "white", clean=False, shadow=0.0)
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_trim_crops_to_subject_with_padding():
    img, alpha = _box_case()
    out = compose(img, alpha, "transparent", clean=False, trim=True)
    m = round(40 * PAD_FRAC)
    assert out.size == (40 + 2 * m, 20 + 2 * m)
    a = np.asarray(out)[..., 3]
    assert a[m:-m, m:-m].min() == 255 and a[0].max() == 0        # padding is transparent


def test_trim_pads_with_background_colour_when_subject_touches_edge():
    img = Image.new("RGB", (100, 100), (90, 90, 90))
    alpha = Image.new("L", (100, 100), 255)                      # subject fills the frame
    out = compose(img, alpha, "white", clean=False, trim=True)
    m = round(100 * PAD_FRAC)
    assert out.size == (100 + 2 * m, 100 + 2 * m)
    assert out.getpixel((0, 0)) == (255, 255, 255)
    assert out.getpixel((out.width // 2, out.height // 2)) == (90, 90, 90)


def test_square_and_max_side():
    img, alpha = _box_case()
    out = compose(img, alpha, "#102030", clean=False, square=True)
    assert out.size == (200, 200) and out.getpixel((0, 0)) == (16, 32, 48)
    small = compose(img, alpha, "black", clean=False, square=True, max_side=64)
    assert small.size == (64, 64)
    assert compose(img, alpha, "black", clean=False, max_side=500).size == (200, 100)


def test_trim_then_square_then_resize_order():
    img, alpha = _box_case()
    out = compose(img, alpha, "transparent", clean=False, trim=True, square=True, max_side=30)
    assert out.size == (30, 30)


def test_image_background_padding_is_background_not_subject(tmp_path):
    """Regression (B2B-010): padding used to repeat the subject's edge pixels."""
    bgp = tmp_path / "bg.png"
    Image.new("RGB", (50, 50), (10, 200, 10)).save(bgp)
    img = Image.new("RGB", (100, 100), (90, 90, 90))
    alpha = Image.new("L", (100, 100), 255)                      # subject fills the frame
    out = compose(img, alpha, str(bgp), clean=False, trim=True, square=True)
    m = round(100 * PAD_FRAC)
    assert out.size == (100 + 2 * m, 100 + 2 * m)
    assert out.getpixel((0, 0)) == (10, 200, 10)                 # real background
    assert out.getpixel((out.width // 2, out.height // 2)) == (90, 90, 90)


def test_empty_subject_is_left_alone():
    img = Image.new("RGB", (60, 40), (5, 5, 5))
    out = compose(img, Image.new("L", (60, 40), 0), "black", clean=False, trim=True)
    assert out.size == (60, 40)


def test_process_accepts_fx(scene_image, scene):
    out = process(scene_image, "transparent", mask=scene[1],
                  fx=dict(shadow=0.5, trim=True, max_side=100))
    assert max(out.size) <= 100 and out.mode == "RGBA"


def test_cli_export_options(scene_path, tmp_path):
    dst = tmp_path / "o.png"
    rc = main([str(scene_path), "--bg", "white", "--engine", "classic", "--trim", "--square",
               "--max-size", "128", "--shadow", "0.6", "-o", str(dst)])
    assert rc == 0
    im = Image.open(dst)
    assert im.size[0] == im.size[1] <= 128


@pytest.mark.parametrize("args", [["--shadow", "2"], ["--max-size", "-5"]])
def test_cli_rejects_bad_export_values(scene_path, args):
    with pytest.raises(SystemExit):
        main([str(scene_path), "--engine", "classic", *args])
