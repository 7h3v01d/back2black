"""GUI smoke tests. Skipped automatically when there is no display / tkinter."""
import gc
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
    a.engine_var.set("classic")          # deterministic, no model download
    yield a
    try:
        a.destroy()
    except tkinter.TclError:             # a test may already have closed the window
        pass
    gc.collect()                         # drop Tk images on the main thread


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


def wait_idle(app, timeout=20):
    t = time.time()
    while app.busy and time.time() - t < timeout:
        pump(app, 0.05)
    assert not app.busy
    pump(app, 0.1)


def test_wand_add_remove_and_undo(app, scene_path):
    app.load_path(str(scene_path))
    wait_for_mask(app)
    app.mask[:] = 0
    app.set_tool = app._set_tool("wand")
    x0, y0, s = app._view
    app._paint_start(Ev(x0 + 100 * s, y0 + 225 * s), False)     # click inside the blue box
    app._paint_end()
    assert app.mask[225, 100] == 255 and app.hints[225, 100] == 1
    assert app.mask[10, 10] == 0                                  # background untouched
    app._paint_start(Ev(x0 + 100 * s, y0 + 225 * s), True)      # right click removes it again
    app._paint_end()
    assert app.mask[225, 100] == 0 and app.hints[225, 100] == 2
    app.undo_last()
    assert app.mask[225, 100] == 255 and app.hints[225, 100] == 1   # undo restores hints too


def test_refine_uses_the_marked_areas(app, scene_path):
    app.load_path(str(scene_path))
    wait_for_mask(app)
    app.mask[:] = 0                                              # pretend detection found nothing
    app.snap.set(False)
    app.tool.set("keep")
    app.brush.set(10)
    stroke(app, [(150, 150), (200, 150), (250, 150)])           # mark the ellipse
    app.tool.set("erase")
    stroke(app, [(10, 10), (390, 10)])                           # mark background
    stroke(app, [(10, 290), (390, 290)])
    app.refine()
    wait_idle(app)
    assert app.mask[150, 120] > 127 and app.mask[5, 5] < 128     # subject found, bg removed


def test_box_tool_selects_inside_the_box(app, scene_path):
    app.load_path(str(scene_path))
    wait_for_mask(app)
    app.mask[:] = 0
    app._set_tool("box")
    stroke(app, [(60, 40), (200, 150), (340, 275)])
    wait_idle(app)
    assert app.mask[150, 120] > 127
    assert app.mask[:25].max() == 0 and app.mask[:, :40].max() == 0


def test_glow_and_region_overlays_render(app, scene_path):
    app.load_path(str(scene_path))
    wait_for_mask(app)
    x0, y0, s = app._view
    app._cursor(Ev(x0 + 100 * s, y0 + 225 * s))
    for tool in ("wand", "keep", "box"):
        app._set_tool(tool)
        app._update_overlay()
        assert app.canvas.find_withtag("ovl"), tool
    app.glow.set(False)
    app._set_tool("box")
    app._update_overlay()
    assert not app.canvas.find_withtag("ovl")


def test_save_png_with_soft_edges(app, scene_path, tmp_path, monkeypatch):
    pytest.importorskip("pymatting")
    from PIL import Image

    app.load_path(str(scene_path))
    wait_for_mask(app)
    dst = tmp_path / "saved.png"
    monkeypatch.setattr(gui.filedialog, "asksaveasfilename", lambda **k: str(dst))
    app.bg_var.set("transparent")
    app.soft.set(True)
    app.save()
    wait_idle(app, timeout=120)                     # saving runs in the background
    out = Image.open(dst)
    a = np.array(out)[..., 3]
    assert out.mode == "RGBA" and a[150, 120] == 255 and a[5, 5] == 0


def test_ticking_soft_edges_warms_up_once(app, scene_path):
    pytest.importorskip("pymatting")
    app.load_path(str(scene_path))
    wait_for_mask(app)
    app.soft.set(True)
    app._soft_changed()
    assert app._soft_warm and "PREPARING" in app.status.cget("text")
    t = time.time()
    while "READY" not in app.status.cget("text") and time.time() - t < 120:
        pump(app, 0.1)
    assert "READY" in app.status.cget("text")
    app._soft_changed()                                   # second tick: no second warm-up
    assert "SOLVED WHEN YOU SAVE" in app.status.cget("text")


def test_settings_restored_and_saved(app, tmp_path):
    import json

    from back2black import settings

    a = app
    a.bg_var.set("white")
    a.feather.set(2.5)
    a.brush.set(55)
    a.soft.set(False)
    a.tool.set("wand")
    a.last_dir = str(tmp_path)
    a._on_close()                               # writes settings, destroys window
    saved = json.loads(settings.settings_path().read_text(encoding="utf-8"))
    assert saved["bg"] == "white" and saved["brush"] == 55 and saved["tool"] == "wand"
    assert saved["last_dir"] == str(tmp_path)

    b = gui.App()
    try:
        assert b.bg_var.get() == "white"
        assert b.feather.get() == 2.5 and b.brush.get() == 55
        assert b.tool.get() == "wand" and b.last_dir == str(tmp_path)
    finally:
        b.destroy()
        gc.collect()


def test_missing_background_image_falls_back(app, tmp_path):
    from back2black import settings

    settings.save(dict(settings.DEFAULTS, bg="image", bg_image=str(tmp_path / "gone.png"),
                       last_dir=str(tmp_path / "gone")))
    b = gui.App()
    try:
        assert b.bg_var.get() == "black" and b.bg_image is None and b.last_dir == ""
    finally:
        b.destroy()
        gc.collect()


def test_last_dir_follows_opened_file(app, scene_path):
    app.load_path(scene_path)
    assert app.last_dir == str(scene_path.parent)


def test_output_options_saved_restored_and_applied(app, tmp_path):
    from back2black import settings

    app.shadow.set(40)
    app.trim.set(True)
    app.square.set(True)
    app.max_side.set("512")
    assert app._export_fx() == dict(shadow=0.4, trim=True, square=True, max_side=512)
    app._on_close()
    saved = settings.load()
    assert (saved["shadow"], saved["trim"], saved["square"], saved["max_side"]) == (
        40, True, True, 512)
    b = gui.App()
    try:
        assert b.shadow.get() == 40 and b.trim.get() and b.square.get()
        assert b.max_side.get() == "512"
        b.max_side.set("OFF")
        assert b._export_fx()["max_side"] == 0
    finally:
        b.destroy()
        gc.collect()


def test_save_uses_export_options(app, scene_path, monkeypatch, tmp_path):
    from PIL import Image

    app.load_path(scene_path)
    wait_for_mask(app)
    dst = tmp_path / "out.png"
    monkeypatch.setattr(gui.filedialog, "asksaveasfilename", lambda **k: str(dst))
    app.bg_var.set("transparent")
    app.trim.set(True)
    app.square.set(True)
    app.max_side.set("512")
    app.shadow.set(50)
    app.save()
    wait_idle(app)
    im = Image.open(dst)
    assert im.width == im.height <= 512
