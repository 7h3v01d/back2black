"""Entry point used to freeze back2Black into a standalone desktop app with PyInstaller.

``back2Black --selftest`` runs a quick headless check of the bundled libraries and exits with
status 0 on success; ``--selftest-ai`` also checks the AI engine and soft edges. The release
workflow runs them on the *extracted* release archives (see packaging/verify_archive.py).

The lite check is a deterministic functional test of the classic engine. The AI check is only
a packaging smoke test (the libraries load, the model runs, soft edges solve): whether a model
treats a synthetic rectangle as a "subject" says nothing about packaging, so it is not judged.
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
    print("selftest (ai + soft edges)", "OK" if ok else "FAILED (unexpected output)")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--selftest-ai" in sys.argv:
        sys.exit(selftest_ai())
    if "--selftest" in sys.argv:
        sys.exit(selftest_lite())
    from back2black.gui import run_gui
    run_gui()
