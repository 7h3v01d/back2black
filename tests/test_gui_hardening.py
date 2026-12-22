"""GUI lifecycle regressions for the 1.4.0 adversarial review (B2B-001, 004, 006, 007, 011)."""
import threading
import time

import numpy as np
import pytest
from helpers import pump, wait_for_mask, wait_idle
from PIL import Image

from back2black import settings

tkinter = pytest.importorskip("tkinter")
gui = pytest.importorskip("back2black.gui")


def _png(path, size, colour=(200, 40, 40), mode="RGB"):
    Image.new(mode, size, colour).save(path)
    return str(path)


def _fake_info(engine="classic", note=""):
    return {"engine": engine, "model": None, "note": note}


def test_stale_detection_cannot_overwrite_the_new_document(app, tmp_path, monkeypatch):
    """B2B-001: a 20x20 source ended with a 10x10 mask from the previous document."""
    a, b = _png(tmp_path / "a.png", (10, 10)), _png(tmp_path / "b.png", (20, 20))
    gate = threading.Event()

    def slow_then_fast(img, engine, model):
        if img.size == (10, 10):
            gate.wait(10)
        return np.full((img.height, img.width), 255, np.uint8), _fake_info()

    monkeypatch.setattr(gui, "detect_mask_info", slow_then_fast)
    app.load_path(a)
    pump(app, 0.2)
    assert app.busy                                   # A's detection is pending
    app.load_path(b)                                  # opening B cancels it
    pump(app, 0.3)
    gate.set()                                        # A's late result arrives (B waits for it)
    wait_for_mask(app)
    pump(app, 0.4)
    assert app.src.size == (20, 20) and app.mask.shape == (20, 20)
    assert app.hints.shape == (20, 20) and app.busy is False


def test_open_is_refused_while_saving_or_batching(app, scene_path, tmp_path):
    app.load_path(str(scene_path))
    wait_for_mask(app)
    before = app.path
    for kind in ("save", "batch"):
        app.busy, app._job_kind = True, kind
        app.load_path(_png(tmp_path / "other.png", (30, 30)))
        assert app.path == before and app.busy
    app.busy, app._job_kind = False, None


def test_undo_is_blocked_while_a_job_runs(app, scene_path):
    app.load_path(str(scene_path))
    wait_for_mask(app)
    app.undo.append((np.zeros_like(app.mask), np.zeros_like(app.hints)))
    app.busy = True
    app.undo_last()
    assert len(app.undo) == 1 and app.mask.any()
    app.busy = False


def test_batch_setup_failure_resets_busy_and_reports(app, tmp_path, monkeypatch):
    """B2B-004: an unusable output folder left busy=True forever."""
    shown = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *a, **k: shown.append(a))
    _png(tmp_path / "x.png", (20, 20))

    def boom(*a, **k):
        raise FileExistsError("output folder is a file")

    monkeypatch.setattr(gui, "process_folder", boom)
    app.batch(folder=tmp_path)
    t = time.time()
    while not shown and time.time() - t < 10:
        pump(app, 0.05)
    assert shown and "output folder" in shown[0][1]
    assert app.busy is False and app._job is None


def test_failing_callback_does_not_stop_the_event_loop(app, capsys):
    ran = []
    app.q.put(lambda: 1 / 0)
    app.q.put(lambda: ran.append(1))
    pump(app, 0.3)
    assert ran == [1] and "INTERNAL ERROR" in app.status.cget("text")
    app.q.put(lambda: ran.append(2))                  # still polling afterwards
    pump(app, 0.3)
    assert ran == [1, 2]
    assert "ZeroDivisionError" in capsys.readouterr().err


def test_closing_during_a_save_asks_first(app, monkeypatch):
    asked = []
    monkeypatch.setattr(gui.messagebox, "askyesno", lambda *a, **k: asked.append(a) or False)
    app.busy, app._job_kind = True, "save"
    app._on_close()
    assert asked and app.winfo_exists()               # stayed open
    monkeypatch.setattr(gui.messagebox, "askyesno", lambda *a, **k: True)
    app._on_close()
    with pytest.raises(tkinter.TclError):             # destroyed
        app.winfo_exists()


def test_soft_warmup_failure_does_not_clear_busy(app, monkeypatch):
    def boom():
        raise RuntimeError("numba exploded")

    monkeypatch.setattr(gui, "warm_up_soft_edges", boom)
    app.busy, app._job_kind = True, "save"
    app.soft.set(True)
    app._soft_changed()
    pump(app, 0.4)
    assert app.busy is True and app._soft_state is None   # unrelated job untouched, retry later
    app.busy, app._job_kind = False, None


def test_save_refuses_to_replace_the_original(app, scene_path, monkeypatch):
    app.load_path(str(scene_path))
    wait_for_mask(app)
    before = scene_path.read_bytes()
    warned = []
    monkeypatch.setattr(gui.filedialog, "asksaveasfilename", lambda **k: str(scene_path))
    monkeypatch.setattr(gui.messagebox, "showwarning", lambda *a, **k: warned.append(a))
    app.save()
    assert warned and scene_path.read_bytes() == before and app.busy is False


def test_status_names_the_engine_that_really_ran(app, scene_path, monkeypatch):
    """B2B-007: the label used to be decided before the work and could be wrong."""
    def fake(img, engine, model):
        return (np.full((img.height, img.width), 255, np.uint8),
                _fake_info("classic", "AI model failed (OSError): used classic"))

    monkeypatch.setattr(gui, "detect_mask_info", fake)
    app.engine_var.set("auto")
    app.load_path(str(scene_path))
    wait_for_mask(app)
    text = app.status.cget("text")
    assert "CLASSIC" in text and "AI MODEL FAILED" in text


def test_undo_history_respects_a_byte_budget(app, scene_path):
    app.load_path(str(scene_path))
    wait_for_mask(app)
    step = app.mask.nbytes + app.hints.nbytes
    app.UNDO_BYTES = step * 3 + 1
    for _ in range(8):
        app._push_undo()
    assert len(app.undo) == 3


def test_remembered_soft_edges_are_dropped_when_unavailable(app, monkeypatch):
    settings.save(dict(settings.DEFAULTS, soft=True))
    monkeypatch.setattr(gui, "soft_edges_available", lambda: False)
    b = gui.App()
    try:
        assert b.soft.get() is False
    finally:
        b.destroy()


def test_input_transparency_is_kept_in_preview_and_save(app, tmp_path, monkeypatch):
    im = Image.new("RGBA", (60, 40), (200, 40, 40, 255))
    im.paste((0, 0, 0, 0), (0, 0, 20, 40))
    p = tmp_path / "cut.png"
    im.save(p)
    monkeypatch.setattr(gui, "detect_mask_info", lambda img, e, m: (
        np.full((img.height, img.width), 255, np.uint8), _fake_info()))
    app.load_path(str(p))
    wait_for_mask(app)
    assert app.src_alpha is not None
    app.bg_var.set("transparent")
    app._render()                                     # preview path must not raise
    dst = tmp_path / "out.png"
    monkeypatch.setattr(gui.filedialog, "asksaveasfilename", lambda **k: str(dst))
    app.save()
    wait_idle(app)
    out = np.asarray(Image.open(dst))
    assert out[20, 5, 3] == 0 and out[20, 50, 3] == 255


def test_preview_shadow_geometry_matches_the_export(app, scene_path):
    """B2B-005: the shadow used to scale with the zoomed crop instead of the picture."""
    from back2black.engine import _shadow_alpha

    a = Image.new("L", (100, 100), 0)
    a.paste(255, (30, 30, 50, 50))
    full = np.asarray(_shadow_alpha(a, 1.0))
    half_scale = Image.new("L", (50, 50), 0)
    half_scale.paste(255, (15, 15, 25, 25))
    # a half-size preview told the full picture's scaled long side (50) matches the export
    small = np.asarray(_shadow_alpha(half_scale, 1.0, ref_side=50))
    ref = np.asarray(Image.fromarray(full).resize((50, 50), Image.BILINEAR))
    assert abs(small.astype(int) - ref.astype(int)).mean() < 6
    # without ref_side a crop of the same content would shrink the shadow wrongly
    crop = Image.new("L", (20, 20), 0)
    crop.paste(255, (5, 5, 15, 15))
    assert not np.array_equal(_shadow_alpha(crop, 1.0), _shadow_alpha(crop, 1.0, ref_side=50))


@pytest.mark.parametrize("value, expected", [(0, "NOTHING FOUND"), (255, "WHOLE IMAGE")])
def test_degenerate_masks_are_flagged_not_called_ok(app, scene_path, monkeypatch, value, expected):
    monkeypatch.setattr(gui, "detect_mask_info", lambda img, e, m: (
        np.full((img.height, img.width), value, np.uint8), _fake_info()))
    app.load_path(str(scene_path))
    wait_for_mask(app)
    assert expected in app.status.cget("text")


# ================================================================ re-review (1.4.1)
def test_unrelated_callback_failure_does_not_disturb_a_running_save(app):
    """R-001: the generic handler used to clear busy and the job token."""
    app.busy, app._job, app._job_kind = True, 7, "save"
    app.q.put(lambda: 1 / 0)
    pump(app, 0.3)
    assert (app.busy, app._job, app._job_kind) == (True, 7, "save")
    assert "INTERNAL ERROR" in app.status.cget("text")
    app.busy, app._job, app._job_kind = False, None, None


def test_failed_open_keeps_the_pending_detection(app, tmp_path, monkeypatch):
    """R-002: a bad replacement file used to cancel the valid pending result."""
    good = _png(tmp_path / "a.png", (10, 10))
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    gate = threading.Event()

    def slow(img, engine, model):
        gate.wait(10)
        return np.full((img.height, img.width), 255, np.uint8), _fake_info()

    shown = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *a, **k: shown.append(a))
    monkeypatch.setattr(gui, "detect_mask_info", slow)
    app.load_path(good)
    pump(app, 0.2)
    assert app.busy
    app.load_path(str(bad))                         # fails to decode
    assert shown and app.busy and app.src.size == (10, 10)
    gate.set()
    wait_for_mask(app)
    assert app.mask.shape == (10, 10) and app.busy is False


def test_undo_history_never_exceeds_its_budget_even_for_one_step(app, scene_path):
    """R-007: one snapshot used to be kept even when larger than the budget."""
    app.load_path(str(scene_path))
    wait_for_mask(app)
    raw = app.mask.nbytes + app.hints.nbytes
    app.UNDO_BYTES = raw // 4                       # a single raw step cannot fit
    for _ in range(3):
        app._push_undo()
    assert sum(app._step_bytes(e) for e in app.undo) <= app.UNDO_BYTES
    assert app.undo                                 # compressed steps still allow undo
    before = app.mask.copy()
    app.mask[:] = 0
    app.undo_last()
    assert np.array_equal(app.mask, before)         # and restore exactly
    app.UNDO_BYTES = 10                             # absurdly small: history dropped, not exceeded
    app._push_undo()
    assert sum(app._step_bytes(e) for e in app.undo) <= 10


def test_only_one_heavy_worker_runs_at_a_time(app, tmp_path, monkeypatch):
    """R-007: a cancelled detection used to keep running beside the next one."""
    running, peak, lock = [0], [0], threading.Lock()
    gate = threading.Event()

    def counted(img, engine, model):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        if img.size == (10, 10):
            gate.wait(5)
        else:
            time.sleep(0.2)
        with lock:
            running[0] -= 1
        return np.full((img.height, img.width), 255, np.uint8), _fake_info()

    monkeypatch.setattr(gui, "detect_mask_info", counted)
    app.load_path(_png(tmp_path / "a.png", (10, 10)))
    pump(app, 0.2)
    app.load_path(_png(tmp_path / "b.png", (20, 20)))
    pump(app, 0.3)
    gate.set()
    wait_for_mask(app)
    pump(app, 0.5)
    assert peak[0] == 1 and app.mask.shape == (20, 20)


def test_gui_batch_summary_names_images_that_used_the_fallback(app, tmp_path, monkeypatch):
    """F-001: a fallback during a GUI batch used to look like ordinary success."""
    shown = []
    monkeypatch.setattr(gui.messagebox, "showinfo", lambda *a, **k: shown.append(a[1]))
    _png(tmp_path / "x.png", (20, 20))

    def fake(folder, progress=None, warnings=None, **kw):
        warnings.append(("x.png", "AI model failed (OSError): used classic"))
        return 1, [], tmp_path / "out"

    monkeypatch.setattr(gui, "process_folder", fake)
    app.batch(folder=tmp_path)
    t = time.time()
    while not shown and time.time() - t < 10:
        pump(app, 0.05)
    assert shown and "classic engine" in shown[0] and "x.png" in shown[0]
    assert "FALLBACK" in app.status.cget("text")


def test_superseded_waiting_job_is_skipped_not_run(app, tmp_path, monkeypatch):
    """A detection queued behind a running one, then superseded, never starts."""
    started, gate = [], threading.Event()

    def tracked(img, engine, model):
        started.append(img.size)
        if img.size == (10, 10):
            gate.wait(5)
        return np.full((img.height, img.width), 255, np.uint8), _fake_info()

    monkeypatch.setattr(gui, "detect_mask_info", tracked)
    app.load_path(_png(tmp_path / "a.png", (10, 10)))
    pump(app, 0.2)
    app.load_path(_png(tmp_path / "b.png", (20, 20)))      # waits behind A
    pump(app, 0.2)
    app.load_path(_png(tmp_path / "c.png", (30, 30)))      # supersedes B while it waits
    pump(app, 0.2)
    gate.set()
    wait_for_mask(app)
    pump(app, 0.4)
    assert (20, 20) not in started and app.mask.shape == (30, 30)
