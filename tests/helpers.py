"""Shared helpers for the GUI tests."""
import time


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


def wait_idle(app, timeout=20):
    t = time.time()
    while app.busy and time.time() - t < timeout:
        pump(app, 0.05)
    assert not app.busy
    pump(app, 0.1)
