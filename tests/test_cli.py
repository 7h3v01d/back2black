import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from back2black.cli import main


def test_single_image_default_name(scene_path, capsys):
    assert main([str(scene_path), "--bg", "transparent", "--engine", "classic"]) == 0
    out = scene_path.with_name("scene_transparent.png")
    assert out.exists() and Image.open(out).mode == "RGBA"


def test_explicit_output_and_hex(scene_path, tmp_path):
    dst = tmp_path / "o.png"
    assert main([str(scene_path), "--bg", "#102030", "--engine", "classic", "-o", str(dst)]) == 0
    assert Image.open(dst).getpixel((3, 3)) == (16, 32, 48)


def test_folder_batch(scene_path, tmp_path):
    out = tmp_path / "out"
    args = [str(scene_path.parent), "--bg", "black", "--engine", "classic", "-o", str(out)]
    assert main(args) == 0
    assert (out / "scene_black.png").exists()


def test_bad_background_is_a_clean_error(scene_path, capsys):
    with pytest.raises(SystemExit) as e:
        main([str(scene_path), "--bg", "#zzz"])
    assert e.value.code == 2
    assert "bad colour" in capsys.readouterr().err


def test_module_entry_point(scene_path, tmp_path):
    dst = tmp_path / "m.png"
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    cmd = [sys.executable, "-m", "back2black", str(scene_path), "--bg", "white",
           "--engine", "classic", "-o", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert dst.exists()


def test_soft_edges_flag(scene_path, tmp_path):
    pytest.importorskip("pymatting")        # without it the flag is an error (see test_hardening)
    dst = tmp_path / "s.png"
    assert main([str(scene_path), "--bg", "transparent", "--engine", "classic",
                 "--soft-edges", "-o", str(dst)]) == 0
    assert dst.exists()
