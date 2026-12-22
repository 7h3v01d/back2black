"""Check a release zip the way a user will meet it: extract it somewhere fresh, start the
app from there, and run its self-test.

    python packaging/verify_archive.py dist/back2Black-1.4.1-linux.zip [--ai]
"""
import argparse
import os
import platform
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def extract(archive: Path, dest: Path):
    """Extract with the platform's own tool so permissions and symlinks are honoured."""
    system = platform.system()
    if system == "Darwin":
        subprocess.check_call(["ditto", "-x", "-k", str(archive), str(dest)])
    elif system == "Windows":
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    else:
        subprocess.check_call(["unzip", "-q", str(archive), "-d", str(dest)])


def find_executable(root: Path) -> Path:
    app = next(root.glob("*.app"), None)
    if app is not None:                                   # macOS bundle
        exe = next((app / "Contents" / "MacOS").glob("back2Black*"), None)
    elif platform.system() == "Windows":
        exe = next(root.glob("*/back2Black.exe"), None)
    else:
        exe = next(iter(root.glob("*/back2Black")), None)
    if exe is None:
        sys.exit(f"no app executable found in {root}")
    return exe


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("archive", type=Path)
    ap.add_argument("--ai", action="store_true", help="run the AI / soft-edges self-test")
    ap.add_argument("--gui", action="store_true",
                    help="also start the real window (needs a display; use xvfb-run on Linux)")
    a = ap.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="b2b-verify-") as tmp:
        dest = Path(tmp)
        extract(a.archive.resolve(), dest)
        exe = find_executable(dest)
        if platform.system() != "Windows" and not os.access(exe, os.X_OK):
            sys.exit(f"not executable after extraction: {exe}")
        flag = "--selftest-ai" if a.ai else "--selftest"
        proc = subprocess.run([str(exe), flag], cwd=tmp, timeout=900,
                              capture_output=True, text=True)
        print(proc.stdout, end="")
        print(proc.stderr, end="", file=sys.stderr)
        if proc.returncode != 0:
            sys.exit(f"{exe.name} {flag} failed with exit code {proc.returncode}")
        if a.gui:
            proc = subprocess.run([str(exe), "--selftest-gui"], cwd=tmp, timeout=300,
                                  capture_output=True, text=True)
            print(proc.stdout, end="")
            print(proc.stderr, end="", file=sys.stderr)
            if proc.returncode != 0:
                sys.exit(f"{exe.name} --selftest-gui failed with exit code {proc.returncode}")
    print("verified", a.archive.name)


if __name__ == "__main__":
    main()
