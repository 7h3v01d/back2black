"""Build a standalone app folder + zip with PyInstaller.

    pip install pyinstaller
    python packaging/build.py            # lite: no AI model, small (~100 MB)
    python packaging/build.py --ai       # adds rembg + onnxruntime + pymatting (large)

Run it on the OS you are building for: PyInstaller cannot cross-compile.
Output: dist/back2Black-<version>-<os>[-ai].zip
"""
import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ai", action="store_true", help="bundle the AI engine (rembg/onnxruntime)")
    ap.add_argument("--name", default="back2Black")
    args = ap.parse_args(argv)

    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        sys.exit("PyInstaller is not installed: pip install pyinstaller")

    from back2black import __version__
    from back2black.icon import make_icon  # noqa: F401  (import check)

    subprocess.check_call([sys.executable, str(HERE / "make_icon.py")])
    system = {"Windows": "windows", "Darwin": "macos"}.get(platform.system(), "linux")
    icon = {"windows": "icon.ico", "macos": "icon.icns"}.get(system, "icon.png")

    cmd = [
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed",
        "--name", args.name,
        "--icon", str(HERE / icon),
        "--paths", str(ROOT / "src"),
        "--distpath", str(ROOT / "dist"), "--workpath", str(ROOT / "build"),
        "--specpath", str(ROOT / "build"),
        "--hidden-import", "PIL._tkinter_finder",
        "--collect-all", "tkinterdnd2",
        "--exclude-module", "pytest",
    ]
    if args.ai:
        for pkg in ("rembg", "onnxruntime", "pymatting", "numba", "llvmlite"):
            cmd += ["--collect-all", pkg]
    cmd.append(str(HERE / "pyinstaller_entry.py"))
    print(" ".join(cmd))
    subprocess.check_call(cmd, cwd=str(ROOT))

    dist = ROOT / "dist"
    suffix = "-ai" if args.ai else ""
    base = dist / f"{args.name}-{__version__}-{system}{suffix}"
    # macOS --windowed also leaves a plain folder next to the .app: ship the .app only
    src_dir = dist / (f"{args.name}.app" if system == "macos" else args.name)
    if not src_dir.exists():
        sys.exit(f"build output not found: {src_dir}")
    if system == "macos":
        staging = dist / "_zip"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir()
        subprocess.check_call(["ditto", str(src_dir), str(staging / src_dir.name)])
        archive = shutil.make_archive(str(base), "zip", str(staging))
        shutil.rmtree(staging)
    else:
        archive = shutil.make_archive(str(base), "zip", str(dist), src_dir.name)
    print("built", archive)
    return archive


if __name__ == "__main__":
    main()
