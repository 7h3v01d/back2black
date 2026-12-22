"""Entry point used to freeze back2Black into a standalone desktop app with PyInstaller.

``back2Black --selftest`` runs a quick headless check of the bundled libraries and exits with
status 0 on success. ``--selftest-ai`` also checks the AI engine and soft edges, and
``--selftest-gui`` opens the real window (needs a display). The release workflow runs them on
the *extracted* release archives (see packaging/verify_archive.py).

The lite check is a deterministic functional test of the classic engine. The AI check is
partly a packaging smoke test (the libraries load, the model runs): whether a model treats a
synthetic rectangle as a "subject" says nothing about packaging, so that is not judged. The
matting solve is checked separately on a known soft-edged picture.
"""
import sys


def _scene():
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(1)
    img = np.full((240, 320, 3), (30, 90, 160), np.uint8)
    img[60:180, 90:230] = (230, 200, 40)
    img = np.clip(img + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(img)


def selftest_lite():
    import tempfile
    from pathlib import Path

    import numpy as np
    from PIL import Image

    from back2black.engine import process, save_png

    out = process(_scene(), "transparent", engine="classic")
    a = np.asarray(out)[..., 3]
    inside, outside = a[100:140, 120:200].mean(), a[:30, :30].mean()
    ok = inside > 200 and outside < 50
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.png"
        save_png(out, p)
        ok = ok and Image.open(p).mode == "RGBA"
    print("selftest", "OK" if ok else f"FAILED (inside={inside:.0f}, outside={outside:.0f})")
    return 0 if ok else 1


def selftest_ai():
    import numpy as np

    from back2black.engine import process, rembg_available, soft_edges_available

    missing = [n for n, have in (("rembg", rembg_available()),
                                 ("soft edges (pymatting)", soft_edges_available())) if not have]
    if missing:
        print("selftest FAILED: not bundled:", ", ".join(missing))
        return 1
    out = process(_scene(), "transparent", engine="ai", soft=True)
    ok = out.size == (320, 240) and out.mode == "RGBA" and np.asarray(out).dtype == np.uint8
    # The model's mask on a synthetic scene may be empty or full, which makes matting return
    # early. So the matting solve is also run on a known, non-degenerate mask.
    import cv2

    from back2black.engine import refine_alpha
    from back2black.matting import matte_alpha

    mask = np.zeros((240, 320), np.uint8)
    mask[60:180, 90:230] = 255
    true_alpha = cv2.GaussianBlur(mask, (0, 0), 3).astype(np.float32) / 255      # soft edge
    fg = np.array((230, 200, 40), np.float32)
    bg = np.array((30, 90, 160), np.float32)
    photo = (true_alpha[..., None] * fg + (1 - true_alpha[..., None]) * bg).astype(np.uint8)
    base = np.array(refine_alpha(mask, 0, 0))                                    # hard mask
    solved = matte_alpha(photo, base)
    partial = int(((solved > 10) & (solved < 245)).sum())
    ok = ok and partial > 0 and solved[120, 160] > 240 and solved[5, 5] < 15
    print("selftest (ai + soft edges)",
          "OK" if ok else f"FAILED (output ok={out.size == (320, 240)}, partial={partial})")
    return 0 if ok else 1


def selftest_gui():
    """Start the real window, let it draw once, close it. Needs a display."""
    import os
    import tempfile

    os.environ["BACK2BLACK_CONFIG_DIR"] = tempfile.mkdtemp(prefix="b2b-selftest-")
    from back2black import gui

    app = gui.App()
    app.update()
    app.update_idletasks()
    ok = app.winfo_exists() and app.winfo_width() > 100
    app._on_close()
    print("selftest (gui)", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--selftest-gui" in sys.argv:
        sys.exit(selftest_gui())
    if "--selftest-ai" in sys.argv:
        sys.exit(selftest_ai())
    if "--selftest" in sys.argv:
        sys.exit(selftest_lite())
    from back2black.gui import run_gui
    run_gui()
