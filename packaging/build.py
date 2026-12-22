"""Build a standalone app folder + zip with PyInstaller.

    pip install pyinstaller
    python packaging/build.py            # lite: no AI model, small (~100 MB)
    python packaging/build.py --ai       # adds rembg + onnxruntime + pymatting (large)

Run it on the OS you are building for: PyInstaller cannot cross-compile.
Output: dist/back2Black-<version>-<os>[-ai].zip
"""
import argparse
import os
import platform
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def zip_tree(folder: Path, archive: Path):
    """Zip `folder` (kept as the top-level entry) with Unix permissions and symlinks intact.
    shutil.make_archive loses both, which leaves an unpacked app that cannot be started."""
    folder, archive = Path(folder), Path(archive)
    archive.unlink(missing_ok=True)
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in [folder, *sorted(folder.rglob("*"))]:
            name = path.relative_to(folder.parent).as_posix()
            st = path.lstat()
            if path.is_symlink():
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                z.writestr(info, os.readlink(path))
            elif path.is_dir():
                info = zipfile.ZipInfo(name + "/")
                info.create_system = 3
                info.external_attr = ((stat.S_IFDIR | stat.S_IMODE(st.st_mode)) << 16) | 0x10
                z.writestr(info, b"")
            else:
                info = zipfile.ZipInfo.from_file(path, name)
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | stat.S_IMODE(st.st_mode)) << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                with open(path, "rb") as fh:
                    z.writestr(info, fh.read())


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
    archive = dist / f"{args.name}-{__version__}-{system}{suffix}.zip"
    src_dir = dist / (f"{args.name}.app" if system == "macos" else args.name)
    if not src_dir.exists():
        sys.exit(f"build output not found: {src_dir}")
    zip_tree(src_dir, archive)
    print("built", archive)
    return str(archive)


if __name__ == "__main__":
    main()
