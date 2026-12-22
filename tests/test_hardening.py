"""Regressions for the 1.4.0 adversarial review (B2B-xxx ids refer to that report)."""
import os

import numpy as np
import pytest
from PIL import Image

from back2black import detect, engine
from back2black.cli import main


def _save(path, colour=(200, 40, 40), size=(64, 48), mode="RGB"):
    Image.new(mode, size, colour).save(path)
    return path


# ---------------------------------------------------------------- B2B-002 batch outputs
def test_same_stem_different_extension_keeps_both(tmp_path, monkeypatch):
    src = tmp_path / "in"
    src.mkdir()
    _save(src / "photo.jpg")
    _save(src / "photo.png", (40, 40, 200))
    monkeypatch.setattr(engine, "detect_mask", lambda *a, **k: np.full((48, 64), 255, np.uint8))
    done, fails, out = engine.process_folder(src, bg="white")
    names = sorted(p.name for p in out.iterdir())
    assert done == 2 and not fails
    assert names == ["photo_jpg_white.png", "photo_png_white.png"]


def test_case_only_difference_is_treated_as_collision(tmp_path):
    files = [tmp_path / "A.jpg", tmp_path / "a.png"]
    for f in files:
        _save(f)
    plan = engine.plan_outputs(files, tmp_path / "o", "black")
    assert len({os.path.normcase(str(p)) for p in plan.values()}) == 2


def test_outputs_never_replace_input_files(tmp_path, monkeypatch):
    _save(tmp_path / "x.png")
    _save(tmp_path / "x_black.png", (1, 2, 3))             # an input that looks like an output
    before = (tmp_path / "x_black.png").read_bytes()
    monkeypatch.setattr(engine, "detect_mask", lambda *a, **k: np.full((48, 64), 255, np.uint8))
    done, fails, _ = engine.process_folder(tmp_path, tmp_path, bg="black")
    assert done == 2 and not fails
    assert (tmp_path / "x_black.png").read_bytes() == before
    assert (tmp_path / "x_black_2.png").exists()


def test_keep_existing_adds_a_number(tmp_path, monkeypatch):
    src = tmp_path / "in"
    src.mkdir()
    _save(src / "p.png")
    monkeypatch.setattr(engine, "detect_mask", lambda *a, **k: np.full((48, 64), 255, np.uint8))
    engine.process_folder(src, bg="black")
    out = src / engine.OUT_DIRNAME
    first = (out / "p_black.png").read_bytes()
    engine.process_folder(src, bg="black", overwrite=False)
    assert (out / "p_black.png").read_bytes() == first
    assert (out / "p_black_2.png").exists()


def test_done_counts_only_written_files(tmp_path, monkeypatch):
    src = tmp_path / "in"
    src.mkdir()
    _save(src / "good.png")
    (src / "bad.png").write_bytes(b"not an image")
    monkeypatch.setattr(engine, "detect_mask", lambda *a, **k: np.full((48, 64), 255, np.uint8))
    done, fails, out = engine.process_folder(src)
    assert done == 1 and [n for n, _ in fails] == ["bad.png"]
    assert len(list(out.iterdir())) == 1


def test_unusable_output_folder_raises_oserror(tmp_path):
    _save(tmp_path / "a.png")
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    with pytest.raises(OSError):
        engine.process_folder(tmp_path, blocker)


# ---------------------------------------------------------------- B2B-003 hidden RGB
@pytest.mark.parametrize("clean", [True, False])
@pytest.mark.parametrize("fx", [None, dict(shadow=0.6), dict(trim=True, square=True),
                                dict(shadow=0.5, trim=True, max_side=60)])
def test_transparent_pixels_carry_no_colour(scene_image, scene, clean, fx):
    out = engine.process(scene_image, "transparent", mask=scene[1], clean=clean, fx=fx)
    arr = np.asarray(out)
    hidden = arr[arr[..., 3] == 0]
    assert len(hidden) > 0 and hidden[:, :3].max() == 0
    assert (arr[arr[..., 3] > 200][:, :3].max(axis=1) > 0).any()      # visible colour kept


# ---------------------------------------------------------------- B2B-006 atomic writes
def test_failed_write_keeps_existing_file_and_leaves_no_temp(tmp_path, monkeypatch):
    dst = tmp_path / "keep.png"
    dst.write_bytes(b"precious")
    real = Image.Image.save

    def broken(self, fp, *a, **k):
        with open(fp, "wb") as fh:
            fh.write(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(Image.Image, "save", broken)
    with pytest.raises(OSError):
        engine.save_png(Image.new("RGB", (4, 4)), dst)
    monkeypatch.setattr(Image.Image, "save", real)
    assert dst.read_bytes() == b"precious"
    assert [p.name for p in tmp_path.iterdir()] == ["keep.png"]


def test_cli_refuses_to_replace_the_original(tmp_path, capsys):
    src = _save(tmp_path / "me.png")
    before = src.read_bytes()
    assert main([str(src), "--engine", "classic", "-o", str(src)]) == 2
    assert "original" in capsys.readouterr().err and src.read_bytes() == before


def test_cli_unusable_output_folder_is_a_clean_error(tmp_path, capsys):
    _save(tmp_path / "a.png")
    blocker = tmp_path / "b"
    blocker.write_text("x")
    assert main([str(tmp_path), "--engine", "classic", "-o", str(blocker)]) == 2
    assert "error:" in capsys.readouterr().err


# ---------------------------------------------------------------- B2B-007 truthful engine
def test_auto_fallback_is_reported(scene_image, monkeypatch):
    monkeypatch.setattr(detect, "rembg_available", lambda: True)

    def boom(*a, **k):
        raise RuntimeError("model download failed")

    monkeypatch.setattr(detect, "ai_mask", boom)
    mask, info = detect.detect_mask_info(scene_image, "auto")
    assert info["engine"] == "classic" and "RuntimeError" in info["note"]
    assert mask.shape == (scene_image.height, scene_image.width)


def test_explicit_ai_without_rembg_is_reported(scene_image, monkeypatch):
    monkeypatch.setattr(detect, "rembg_available", lambda: False)
    _, info = detect.detect_mask_info(scene_image, "ai")
    assert info["engine"] == "classic" and "not installed" in info["note"]


def test_classic_choice_reports_no_note(scene_image):
    _, info = detect.detect_mask_info(scene_image, "classic")
    assert info == {"engine": "classic", "model": None, "note": ""}


# ---------------------------------------------------------------- B2B-008 background cache
def test_replaced_background_file_is_not_served_stale(tmp_path):
    p = tmp_path / "bg.png"
    Image.new("RGB", (20, 20), (255, 0, 0)).save(p)
    assert engine.background_image(str(p), (20, 20)).getpixel((1, 1)) == (255, 0, 0)
    Image.new("RGB", (20, 20), (0, 0, 255)).save(p)
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    assert engine.background_image(str(p), (20, 20)).getpixel((1, 1)) == (0, 0, 255)


# ---------------------------------------------------------------- B2B-009 input alpha
def test_existing_transparency_is_preserved(tmp_path, monkeypatch):
    im = Image.new("RGBA", (64, 48), (200, 40, 40, 255))
    im.paste((0, 0, 0, 0), (0, 0, 20, 48))                  # left strip already transparent
    p = tmp_path / "cut.png"
    im.save(p)
    rgb, alpha = engine.load_image_alpha(p)
    assert rgb.mode == "RGB" and alpha is not None and alpha.getpixel((5, 5)) == 0
    out = engine.process(rgb, "transparent", mask=np.full((48, 64), 255, np.uint8),
                         src_alpha=alpha)
    arr = np.asarray(out)
    assert arr[10, 5, 3] == 0 and arr[10, 50, 3] == 255


def test_opaque_file_has_no_alpha(tmp_path):
    assert engine.load_image_alpha(_save(tmp_path / "o.png"))[1] is None
    rgba = _save(tmp_path / "r.png", (1, 2, 3, 255), mode="RGBA")
    assert engine.load_image_alpha(rgba)[1] is None


# ---------------------------------------------------------------- input validation
@pytest.mark.parametrize("kw", [dict(max_side=-1), dict(shadow=float("nan")), dict(shadow=2),
                                dict(max_side=float("inf"))])
def test_compose_rejects_bad_options(kw):
    img = Image.new("RGB", (10, 10))
    with pytest.raises(ValueError):
        engine.compose(img, Image.new("L", (10, 10), 255), "black", **kw)


@pytest.mark.parametrize("kw", [dict(feather=float("inf")), dict(feather=-1),
                                dict(shift=1000), dict(shift=float("nan"))])
def test_make_alpha_rejects_bad_options(kw):
    with pytest.raises(ValueError):
        engine.make_alpha(Image.new("RGB", (10, 10)), np.zeros((10, 10), np.uint8), **kw)


def test_unknown_model_is_rejected(scene_image):
    with pytest.raises(ValueError):
        detect.detect_mask_info(scene_image, "auto", "no-such-model")


def test_cli_rejects_unknown_model_and_nan_feather(scene_path):
    with pytest.raises(SystemExit):
        main([str(scene_path), "--model", "nope"])
    with pytest.raises(SystemExit):
        main([str(scene_path), "--engine", "classic", "--feather", "nan"])
