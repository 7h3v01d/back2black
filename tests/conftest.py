import cv2
import numpy as np
import pytest
from PIL import Image


def make_scene(h=300, w=400, seed=1):
    """Noisy gradient background with a red ellipse (with a hole) and a blue box (BGR)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    bg = np.dstack([120 + xx * 0.05, 140 + yy * 0.04, np.full_like(xx, 150, dtype=float)])
    img = np.clip(bg + rng.integers(-6, 7, (h, w, 3)), 0, 255).astype(np.uint8)
    truth = np.zeros((h, w), np.uint8)
    cv2.ellipse(truth, (200, 150), (90, 65), 20, 0, 360, 255, -1)
    cv2.circle(truth, (200, 150), 18, 0, -1)
    cv2.rectangle(truth, (75, 190), (130, 260), 255, -1)
    img[truth > 0] = (30, 40, 200)
    cv2.rectangle(img, (75, 190), (130, 260), (200, 80, 20), -1)
    cv2.circle(img, (200, 150), 18, (120, 140, 150), -1)   # hole shows background
    return img, truth


@pytest.fixture(scope="session")
def scene():
    return make_scene()


@pytest.fixture
def scene_path(tmp_path, scene):
    p = tmp_path / "scene.png"
    cv2.imwrite(str(p), scene[0])
    return p


@pytest.fixture
def scene_image(scene):
    return Image.fromarray(cv2.cvtColor(scene[0], cv2.COLOR_BGR2RGB))


@pytest.fixture(autouse=True)
def _isolated_config(tmp_path, monkeypatch):
    """Never read or write the developer's real settings file."""
    monkeypatch.setenv("BACK2BLACK_CONFIG_DIR", str(tmp_path / "cfg"))


@pytest.fixture
def app():
    """A GUI window on a (virtual) display; skips when tkinter or a display is missing."""
    import gc

    tkinter = pytest.importorskip("tkinter")
    gui = pytest.importorskip("back2black.gui")
    try:
        a = gui.App()
    except tkinter.TclError:
        pytest.skip("no display available")
    a.geometry("1100x800+0+0")
    a.engine_var.set("classic")          # deterministic, no model download
    yield a
    try:
        a.destroy()
    except tkinter.TclError:             # a test may already have closed the window
        pass
    gc.collect()                         # drop Tk images on the main thread
