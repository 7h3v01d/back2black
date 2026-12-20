"""GUI smoke tests. Skipped automatically when there is no display / tkinter."""
import time

import numpy as np
import pytest

tkinter = pytest.importorskip("tkinter")
gui = pytest.importorskip("back2black.gui")


class Ev:
    def __init__(self, x, y, state=0):
        self.x, self.y, self.state, self.delta, self.num = x, y, state, 0, "??"


@pytest.fixture
def app():
    try:
        a = gui.App()
    except tkinter.TclError:
        pytest.skip("no display available")
    a.geometry("1100x800+0+0")
    yield a
    a.destroy()


def pump(app, seconds):
    end = time.time() + seconds
    while time.time() < end:
        app.update()
        time.sleep(0.01)


def wait_for_mask(app):
    t = time.time()
    while app.mask is None and time.time() - t < 20:
        pump(app, 0.05)
    assert app.mask is not None
    pump(app, 0.1)


def stroke(app, pts, right=False):
    x0, y0, s = app._view
    ev = lambda p: Ev(x0 + p[0] * s, y0 + p[1] * s)   # noqa: E731
    app._paint_start(ev(pts[0]), right)
    for p in pts[1:]:
        app._paint_move(ev(p), right)
    app._paint_end()


def test_open_erase_undo(app, scene_path):
    app.snap.set(False)
    app.load_path(str(scene_path))
    wait_for_mask(app)
    assert app.mask[225, 100] > 127                      # blue box detected
    app.tool.set("erase")
    app.brush.set(30)
    stroke(app, [(80, 200), (100, 225), (120, 250)])
    assert app.mask[225, 100] == 0
    app.undo_last()
    assert app.mask[225, 100] > 127


def test_snap_stroke_does_not_leak(app, scene_path):
    app.load_path(str(scene_path))
    wait_for_mask(app)
    app.mask[:] = 255                                    # pretend everything is kept
    app.tool.set("erase")
    app.brush.set(40)
    app.snap.set(True)
    stroke(app, [(210, 100), (225, 100), (240, 100)])     # starts on background, near ellipse
    erased = app.mask == 0
    assert erased.sum() > 100
    assert not erased[150, 200]                           # the red ellipse core is untouched


def test_zoom_and_pan(app, scene_path):
    app.load_path(str(scene_path))
    wait_for_mask(app)
    s0 = app._view[2]
    ev = Ev(500, 400)
    ev.delta = 120
    for _ in range(5):
        app._wheel(ev)
    pump(app, 0.1)
    assert not app.fit and app._view[2] > s0
    before = app.vcx
    app._paint_start(Ev(500, 400, state=1), False)
    app._paint_move(Ev(450, 400, state=1), False)
    app._paint_end()
    assert app.vcx > before                              # dragging left moves the view right
    app.fit_view()
    pump(app, 0.1)
    assert app.fit


def test_detection_failure_is_reported(app, scene_path, monkeypatch):
    errors = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *a, **k: errors.append(a))
    monkeypatch.setattr(gui, "detect_mask", lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("boom")))
    app.load_path(str(scene_path))
    t = time.time()
    while not errors and time.time() - t < 10:
        pump(app, 0.05)
    assert errors and "boom" in errors[0][1]
    assert app.busy is False
    assert isinstance(app.mask, (type(None), np.ndarray))
