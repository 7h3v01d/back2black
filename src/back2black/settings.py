"""Remember the GUI's options between sessions (small, validated JSON file).

Location, per OS (override with the ``BACK2BLACK_CONFIG_DIR`` environment variable):

* Windows: ``%APPDATA%\\back2Black\\settings.json``
* macOS:   ``~/Library/Application Support/back2Black/settings.json``
* Linux:   ``$XDG_CONFIG_HOME/back2black/settings.json`` (default ``~/.config``)

A missing, unreadable or damaged file is never an error: defaults are used instead.
Unknown keys and values of the wrong type or range are dropped one by one.
"""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

from .detect import AI_MODELS, ENGINES
from .engine import MAX_SIDES

BG_CHOICES = ("black", "white", "transparent", "color", "image")
TOOLS = ("keep", "erase", "wand", "box")
_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")

DEFAULTS = {
    "bg": "black",
    "custom_color": "#ff7a00",
    "bg_image": "",
    "engine": "auto",
    "model": "u2net",
    "feather": 1.2,
    "shift": 0,
    "clean": True,
    "soft": False,
    "brush": 24,
    "tol": 22,
    "snap": True,
    "glow": True,
    "tool": "keep",
    "shadow": 0,
    "trim": False,
    "square": False,
    "max_side": 0,
    "last_dir": "",
}


def _num(v, lo, hi, kind):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
        raise ValueError
    if not lo <= v <= hi:
        raise ValueError
    return kind(v)


def _text(v):
    if not isinstance(v, str) or len(v) > 4096 or "\x00" in v:
        raise ValueError
    return v


def _flag(v):
    if not isinstance(v, bool):
        raise ValueError
    return v


def _choice(options):
    def check(v):
        if v not in options:
            raise ValueError
        return v
    return check


def _colour(v):
    if not isinstance(v, str) or not _HEX.match(v):
        raise ValueError
    return v.lower()


_CHECKS = {
    "bg": _choice(BG_CHOICES),
    "custom_color": _colour,
    "bg_image": _text,
    "engine": _choice(ENGINES),
    "model": _choice(tuple(AI_MODELS)),
    "feather": lambda v: _num(v, 0, 8, float),
    "shift": lambda v: _num(v, -10, 10, int),
    "clean": _flag,
    "soft": _flag,
    "brush": lambda v: _num(v, 2, 400, int),
    "tol": lambda v: _num(v, 1, 80, int),
    "snap": _flag,
    "glow": _flag,
    "tool": _choice(TOOLS),
    "shadow": lambda v: _num(v, 0, 100, int),
    "trim": _flag,
    "square": _flag,
    "max_side": _choice(MAX_SIDES),
    "last_dir": _text,
}


def config_dir():
    env = os.environ.get("BACK2BLACK_CONFIG_DIR")
    if env:
        return Path(env)
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "back2Black"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "back2Black"
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "back2black"


def settings_path():
    return config_dir() / "settings.json"


def sanitize(data):
    """Return DEFAULTS updated with every valid entry of ``data``."""
    out = dict(DEFAULTS)
    if isinstance(data, dict):
        for key, check in _CHECKS.items():
            if key in data:
                try:
                    out[key] = check(data[key])
                except (ValueError, TypeError):
                    pass
    return out


def load(path=None):
    path = Path(path) if path else settings_path()
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return sanitize(json.load(fh))
    except (OSError, ValueError):
        return dict(DEFAULTS)


def save(values, path=None):
    """Write atomically. Returns True on success, False if the disk refused (never raises)."""
    path = Path(path) if path else settings_path()
    data = sanitize(values)
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix="settings.", suffix=".tmp", dir=str(path.parent))
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        os.replace(tmp, path)
        return True
    except OSError:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        return False
