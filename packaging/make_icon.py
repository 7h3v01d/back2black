"""Write icon.png / icon.ico / icon.icns into packaging/ (used by build.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from back2black.icon import make_icon  # noqa: E402

OUT = Path(__file__).resolve().parent


def main():
    big = make_icon(1024)
    big.resize((512, 512)).save(OUT / "icon.png")
    big.save(OUT / "icon.ico", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    big.save(OUT / "icon.icns")
    print("wrote", ", ".join(p.name for p in sorted(OUT.glob("icon.*"))))


if __name__ == "__main__":
    main()
