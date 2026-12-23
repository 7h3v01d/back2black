"""Regressions for the 1.4.0 adversarial review (B2B-xxx ids refer to that report)."""
import os

import numpy as np
import pytest
from PIL import Image

from back2black import detect, engine
from back2black.cli import main


def _stub_detection(monkeypatch):
    """Whole-image mask, no real detection (batch code calls detect_mask_info)."""
    monkeypatch.setattr(engine, "detect_mask_info", lambda img, e, m: (
        np.full((img.height, img.width), 255, np.uint8),
        {"engine": "classic", "model": None, "note": ""}))


def _save(path, colour=(200, 40, 40), size=(64, 48), mode="RGB"):
    Image.new(mode, size, colour).save(path)
    return path


# ---------------------------------------------------------------- B2B-002 batch outputs
def test_same_stem_different_extension_keeps_both(tmp_path, monkeypatch):
    src = tmp_path / "in"
    src.mkdir()
    _save(src / "photo.jpg")
    _save(src / "photo.png", (40, 40, 200))
    _stub_detection(monkeypatch)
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
    _stub_detection(monkeypatch)
    done, fails, _ = engine.process_folder(tmp_path, tmp_path, bg="black")
    assert done == 2 and not fails
    assert (tmp_path / "x_black.png").read_bytes() == before
    assert (tmp_path / "x_black_2.png").exists()


def test_keep_existing_adds_a_number(tmp_path, monkeypatch):
    src = tmp_path / "in"
    src.mkdir()
    _save(src / "p.png")
    _stub_detection(monkeypatch)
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
    _stub_detection(monkeypatch)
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


def test_explicit_ai_without_rembg_is_an_error_not_a_silent_fallback(scene_image, monkeypatch):
    """Re-review R-004: explicit requests are strict; only Auto degrades."""
    monkeypatch.setattr(detect, "rembg_available", lambda: False)
    with pytest.raises(RuntimeError, match="rembg"):
        detect.detect_mask_info(scene_image, "ai")
    _, info = detect.detect_mask_info(scene_image, "auto")           # permissive
    assert info["engine"] == "classic"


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


# ================================================================ re-review (1.4.1)
# ---------------------------------------------------------------- R-003 transparency modes
def _with_exif_orientation(im, value):
    ex = Image.Exif()
    ex[0x0112] = value
    return ex


def test_every_png_transparency_style_is_recognised(tmp_path):
    cases = {}
    rgba = Image.new("RGBA", (30, 20), (200, 0, 0, 255))
    rgba.paste((0, 0, 0, 0), (0, 0, 10, 20))
    cases["rgba"] = rgba
    la = Image.new("LA", (30, 20), (200, 255))
    la.paste((0, 0), (0, 0, 10, 20))
    cases["la"] = la
    pal = Image.new("RGB", (30, 20), (200, 0, 0)).convert("P")
    pal.paste(1, (0, 0, 10, 20))
    pal.info["transparency"] = 1
    cases["palette"] = pal
    key = Image.new("RGB", (30, 20), (200, 0, 0))
    key.paste((1, 2, 3), (0, 0, 10, 20))
    key.info["transparency"] = (1, 2, 3)
    cases["rgb_colour_key"] = key
    grey = Image.new("L", (30, 20), 200)
    grey.paste(7, (0, 0, 10, 20))
    grey.info["transparency"] = 7
    cases["l_colour_key"] = grey
    for name, im in cases.items():
        p = tmp_path / f"{name}.png"
        im.save(p, transparency=im.info.get("transparency")) if "transparency" in im.info \
            else im.save(p)
        rgb, alpha = engine.load_image_alpha(p)
        assert alpha is not None, name
        assert alpha.getpixel((3, 5)) == 0 and alpha.getpixel((25, 5)) == 255, name
        assert rgb.mode == "RGB"


def test_direct_rgba_input_keeps_its_transparency():
    im = Image.new("RGBA", (40, 30), (10, 200, 10, 255))
    im.paste((0, 0, 0, 0), (0, 0, 15, 30))
    out = engine.process(im, "transparent", mask=np.full((30, 40), 255, np.uint8))
    arr = np.asarray(out)
    assert arr[10, 5, 3] == 0 and arr[10, 30, 3] == 255


def test_exif_rotation_is_applied_to_the_alpha_too(tmp_path):
    im = Image.new("RGBA", (40, 20), (200, 0, 0, 255))
    im.paste((0, 0, 0, 0), (0, 0, 10, 20))                      # left quarter transparent
    p = tmp_path / "rot.png"
    im.save(p, exif=_with_exif_orientation(im, 6))              # rotate 90 deg clockwise
    rgb, alpha = engine.load_image_alpha(p)
    assert rgb.size == alpha.size == (20, 40)
    assert alpha.getpixel((10, 5)) == 0 and alpha.getpixel((10, 35)) == 255   # now at the top


# ---------------------------------------------------------------- R-004 batch / CLI policy
def test_batch_reports_per_file_fallback_notes(tmp_path, monkeypatch):
    _save(tmp_path / "a.png")
    _save(tmp_path / "b.png")
    monkeypatch.setattr(engine, "detect_mask_info", lambda img, e, m: (
        np.full((img.height, img.width), 255, np.uint8),
        {"engine": "classic", "model": None, "note": "AI model failed (OSError): used classic"}))
    notes = []
    done, fails, _ = engine.process_folder(tmp_path, tmp_path / "o", warnings=notes)
    assert done == 2 and not fails
    assert sorted(n for n, _ in notes) == ["a.png", "b.png"] and "OSError" in notes[0][1]


def test_cli_soft_edges_without_pymatting_is_an_error(scene_path, monkeypatch, capsys):
    from back2black import cli
    monkeypatch.setattr(cli, "soft_edges_available", lambda: False)
    assert main([str(scene_path), "--engine", "classic", "--soft-edges"]) == 2
    assert "pymatting" in capsys.readouterr().err
    assert not list(scene_path.parent.glob("*_black.png"))              # nothing written


def test_cli_explicit_ai_without_rembg_is_an_error(scene_path, monkeypatch, capsys):
    from back2black import cli
    monkeypatch.setattr(cli, "rembg_available", lambda: False)
    assert main([str(scene_path), "--engine", "ai"]) == 2
    assert "rembg" in capsys.readouterr().err


# ---------------------------------------------------------------- R-005 viewport fidelity
def _view_case():
    """Wide picture, subject far left, viewport on the empty right: the shadow reaches in."""
    W, H = 300, 200
    rng = np.random.default_rng(3)
    img = Image.fromarray(rng.integers(60, 200, (H, W, 3), dtype=np.uint8))
    mask = np.zeros((H, W), np.uint8)
    mask[60:140, 20:110] = 255
    return img, mask, (W, H)


@pytest.mark.parametrize("bg", ["transparent", "white", "#204060"])
def test_viewport_matches_the_export_crop(bg):
    img, mask, (W, H) = _view_case()
    box = (112, 40, 232, 160)           # subject ends at x=110: only its shadow reaches in
    alpha = engine.make_alpha(img, mask, 1.2, 0)
    full = np.asarray(engine.compose(img, alpha, bg, True, shadow=0.9)).astype(int)
    full = full[box[1]:box[3], box[0]:box[2]]
    view = np.asarray(engine.render_view(img, mask, box, (120, 120), bg, shadow=0.9)).astype(int)
    assert view.shape == full.shape
    assert np.abs(view - full).max() <= 2
    if bg == "transparent":
        assert full[..., 3].max() > 0                         # the reviewer's case: shadow inside


def test_viewport_without_context_would_have_missed_the_shadow():
    img, mask, _ = _view_case()
    box = (112, 40, 232, 160)
    cropped = engine.make_alpha(img.crop(box), mask[40:160, 112:232], 1.2, 0)
    naive = np.asarray(engine.compose(img.crop(box), cropped, "transparent", True, shadow=0.9))
    assert naive[..., 3].max() == 0                           # what 1.4.1 showed


def test_zoomed_out_viewport_is_close_to_the_export():
    img, mask, (W, H) = _view_case()
    box = (0, 0, W, H)
    alpha = engine.make_alpha(img, mask, 1.2, 0)
    full = engine.compose(img, alpha, "white", True, shadow=0.7).resize((150, 100), Image.LANCZOS)
    view = engine.render_view(img, mask, box, (150, 100), "white", shadow=0.7)
    diff = np.abs(np.asarray(full).astype(int) - np.asarray(view).astype(int))
    assert diff.mean() < 4


# ---------------------------------------------------------------- R-006 case folding
def test_case_different_names_get_distinct_destinations_even_on_case_insensitive_disks(tmp_path):
    files = [tmp_path / "Photo.jpg", tmp_path / "photo.jpg"]    # two files on a case-sensitive disk
    for f in files:
        _save(f)
    if os.path.samefile(*files):          # Windows / default macOS: it is one file, nothing to plan
        pytest.skip("this filesystem is case-insensitive")
    plan = engine.plan_outputs(files, tmp_path / "o", "black")
    keys = {str(p).casefold() for p in plan.values()}
    assert len(keys) == 2


# ---------------------------------------------------------------- R-007 caches
def test_background_cache_is_bounded_by_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "BG_CACHE_BYTES", 3 * 40 * 40 * 3 + 10)
    monkeypatch.setattr(engine, "_bg_cache", engine.OrderedDict())
    monkeypatch.setattr(engine, "_bg_cache_bytes", 0)
    for i in range(6):
        p = _save(tmp_path / f"bg{i}.png", (i * 30, 10, 10), (40, 40))
        engine.background_image(str(p), (40, 40))
    assert len(engine._bg_cache) <= 3 and engine._bg_cache_bytes <= engine.BG_CACHE_BYTES
    big = _save(tmp_path / "big.png", (5, 5, 5), (200, 200))
    engine.background_image(str(big), (200, 200))               # larger than the budget
    assert all(k[1] != (200, 200) for k in engine._bg_cache)    # served, not kept


def test_solid_backgrounds_are_never_cached():
    before = len(engine._bg_cache)
    engine.background_image("#123456", (50, 50))
    engine.background_image("white", (50, 50))
    assert len(engine._bg_cache) == before


# ================================================================ release-candidate review (1.4.2)
def test_concurrent_cache_misses_are_accounted_once(tmp_path, monkeypatch):
    """F-002: two threads missing the same key both added its size."""
    import threading
    monkeypatch.setattr(engine, "_bg_cache", engine.OrderedDict())
    monkeypatch.setattr(engine, "_bg_cache_bytes", 0)
    p = _save(tmp_path / "bg.png", (9, 9, 9), (40, 40))
    barrier = threading.Barrier(2)
    real = engine.load_image

    def slow_load(path):
        img = real(path)
        barrier.wait(5)                     # both threads have missed the cache by now
        return img

    monkeypatch.setattr(engine, "load_image", slow_load)
    ts = [threading.Thread(target=engine.background_image, args=(str(p), (40, 40)))
          for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    assert len(engine._bg_cache) == 1 and engine._bg_cache_bytes == 40 * 40 * 3
