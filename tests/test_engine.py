import numpy as np
import pytest
from PIL import Image

from back2black import engine


def iou(a, b):
    a, b = a > 127, b > 127
    return (a & b).sum() / (a | b).sum()


def test_detect_mask_matches_ground_truth(scene, scene_image):
    mask = engine.detect_mask(scene_image, "classic")
    assert mask.shape == scene[1].shape and mask.dtype == np.uint8
    assert iou(mask, scene[1]) > 0.93


def test_hole_inside_subject_stays_transparent(scene_image):
    out = engine.process(scene_image, "transparent", "classic")
    assert out.mode == "RGBA"
    a = np.array(out)[..., 3]
    assert a[150, 200] == 0          # hole
    assert a[150, 120] == 255        # ellipse body
    assert a[5, 5] == 0              # background corner


@pytest.mark.parametrize("bg,corner", [("black", (0, 0, 0)), ("white", (255, 255, 255)),
                                        ("#ff7a00", (255, 122, 0)), ("#f70", (255, 119, 0))])
def test_solid_backgrounds(scene_image, bg, corner):
    out = engine.process(scene_image, bg, "classic")
    assert out.mode == "RGB"
    assert tuple(np.array(out)[5, 5]) == corner


def test_image_background_is_cover_cropped(tmp_path, scene_image):
    g = np.dstack([np.tile(np.arange(100, dtype=np.uint8) * 2, (50, 1))] * 3)   # 100x50, wide
    p = tmp_path / "bg.png"
    Image.fromarray(g).save(p)
    out = engine.process(scene_image, str(p), "classic")
    assert out.size == scene_image.size
    arr = np.array(out)
    assert arr[5, 5].tolist() != arr[5, 390].tolist()         # gradient survived the resize


def test_feather_and_shift_change_edge(scene):
    m = scene[1]
    hard = np.array(engine.refine_alpha(m, 0, 0))
    soft = np.array(engine.refine_alpha(m, 3, 0))
    grown = np.array(engine.refine_alpha(m, 0, 4))
    shrunk = np.array(engine.refine_alpha(m, 0, -4))
    assert ((soft > 0) & (soft < 255)).sum() > ((hard > 0) & (hard < 255)).sum()
    assert (grown > 127).sum() > (hard > 127).sum() > (shrunk > 127).sum()


def test_validate_bg_and_helpers(tmp_path):
    assert engine.validate_bg("black") == "black"
    assert engine.validate_bg("#abc") == "#abc"
    img = tmp_path / "x.png"
    Image.new("RGB", (4, 4)).save(img)
    assert engine.validate_bg(str(img)) == str(img)
    for bad in ("#zzz", "#12345", "nope.png", ""):
        with pytest.raises(ValueError):
            engine.validate_bg(bad)
    assert engine.bg_tag("transparent") == "transparent"
    assert engine.bg_tag("#FF7A00") == "ff7a00"
    assert engine.bg_tag(str(img)) == "custom"


def test_load_image_applies_exif_orientation(tmp_path):
    im = Image.new("RGB", (60, 40), (255, 0, 0))            # stored landscape
    exif = Image.Exif()
    exif[0x0112] = 6                                         # display rotated 90 degrees
    p = tmp_path / "rot.jpg"
    im.save(p, exif=exif)
    assert engine.load_image(p).size == (40, 60)


def test_process_folder(tmp_path, scene_path):
    folder = tmp_path / "in"
    folder.mkdir()
    for name in ("a.png", "b.png"):
        (folder / name).write_bytes(scene_path.read_bytes())
    (folder / "notes.txt").write_text("ignore me")
    (folder / "broken.jpg").write_bytes(b"not an image")
    seen = []
    done, fails, out = engine.process_folder(folder, bg="white", engine="classic",
                                             progress=lambda i, n, name: seen.append(name))
    assert done == 2 and [n for n, _ in fails] == ["broken.jpg"]
    assert sorted(p.name for p in out.iterdir()) == ["a_white.png", "b_white.png"]
    assert "notes.txt" not in seen
