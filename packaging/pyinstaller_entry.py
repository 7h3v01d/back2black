"""Entry point used to freeze back2Black into a standalone desktop app with PyInstaller.

``back2Black --selftest`` (``--selftest-ai`` for the AI build) runs a quick headless check
of the bundled libraries (detect, cut out, save) and exits with status 0 on success; the
release workflow uses it.
"""
import sys


def selftest(ai=False):
    import tempfile
    from pathlib import Path

    import numpy as np
    from PIL import Image

    from back2black.engine import process

    rng = np.random.default_rng(1)
    img = np.full((240, 320, 3), (30, 90, 160), np.uint8)
    img[60:180, 90:230] = (230, 200, 40)
    img = np.clip(img + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)
    out = process(Image.fromarray(img), "transparent", engine="ai" if ai else "classic", soft=ai)
    a = np.asarray(out)[..., 3]
    inside, outside = a[100:140, 120:200].mean(), a[:30, :30].mean()
    # the AI model may not call a flat box a "subject", so its threshold is looser
    ok = inside > (100 if ai else 200) and outside < 50
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.png"
        out.save(p, "PNG")
        ok = ok and Image.open(p).mode == "RGBA"
    name = "selftest (ai + soft edges)" if ai else "selftest"
    print(name, "OK" if ok else f"FAILED (inside={inside:.0f}, outside={outside:.0f})")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv or "--selftest-ai" in sys.argv:
        sys.exit(selftest(ai="--selftest-ai" in sys.argv))
    from back2black.gui import run_gui
    run_gui()
