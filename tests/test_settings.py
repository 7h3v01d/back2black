import json

from back2black import settings


def test_defaults_when_missing(tmp_path):
    assert settings.load(tmp_path / "nope.json") == settings.DEFAULTS


def test_round_trip(tmp_path):
    p = tmp_path / "s.json"
    vals = dict(settings.DEFAULTS, bg="white", feather=3.5, shift=-2, brush=60,
                soft=True, tool="wand", engine="classic", custom_color="#00FF88")
    assert settings.save(vals, p)
    got = settings.load(p)
    assert got["bg"] == "white" and got["feather"] == 3.5 and got["shift"] == -2
    assert got["brush"] == 60 and got["soft"] is True and got["tool"] == "wand"
    assert got["custom_color"] == "#00ff88"          # normalised to lower case


def test_garbage_file_gives_defaults(tmp_path):
    p = tmp_path / "s.json"
    for text in ("", "{not json", "[1, 2]", "null", "\x00\x01"):
        p.write_text(text, encoding="utf-8")
        assert settings.load(p) == settings.DEFAULTS


def test_bad_values_dropped_one_by_one(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({
        "bg": "purple", "feather": 99, "brush": "big", "tool": "wand", "clean": 1,
        "shift": True, "custom_color": "red", "engine": "ai", "evil": "x",
        "tol": float("nan"),
    }), encoding="utf-8")
    got = settings.load(p)
    d = settings.DEFAULTS
    assert got["bg"] == d["bg"] and got["feather"] == d["feather"]
    assert got["brush"] == d["brush"] and got["clean"] == d["clean"]
    assert got["shift"] == d["shift"] and got["custom_color"] == d["custom_color"]
    assert got["tol"] == d["tol"]
    assert got["tool"] == "wand" and got["engine"] == "ai"      # valid ones survive
    assert "evil" not in got


def test_save_never_raises_and_leaves_no_temp(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert settings.save(settings.DEFAULTS, blocker / "sub" / "s.json") is False
    p = tmp_path / "ok" / "s.json"
    assert settings.save(settings.DEFAULTS, p)
    assert [f.name for f in p.parent.iterdir()] == ["s.json"]


def test_env_override_and_default_location(tmp_path):
    assert settings.settings_path() == tmp_path / "cfg" / "settings.json"
    assert settings.save(settings.DEFAULTS)
    assert (tmp_path / "cfg" / "settings.json").is_file()


def test_per_os_locations(monkeypatch, tmp_path):
    monkeypatch.delenv("BACK2BLACK_CONFIG_DIR")
    monkeypatch.setattr(settings.sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    assert settings.config_dir() == tmp_path / "roaming" / "back2Black"
    monkeypatch.setattr(settings.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert settings.config_dir() == tmp_path / "xdg" / "back2black"


def test_every_gui_background_choice_is_remembered(tmp_path):
    """Regression: 'transparent' (the GUI's value for ALPHA) used to be rejected."""
    p = tmp_path / "s.json"
    for bg in ("black", "white", "transparent", "color", "image"):
        settings.save(dict(settings.DEFAULTS, bg=bg), p)
        assert settings.load(p)["bg"] == bg


def test_output_options_round_trip_and_validate(tmp_path):
    p = tmp_path / "s.json"
    settings.save(dict(settings.DEFAULTS, shadow=35, trim=True, square=True, max_side=1024), p)
    got = settings.load(p)
    assert (got["shadow"], got["trim"], got["square"], got["max_side"]) == (35, True, True, 1024)
    p.write_text(json.dumps({"shadow": 500, "max_side": 777, "trim": "yes"}), encoding="utf-8")
    got = settings.load(p)
    assert (got["shadow"], got["max_side"], got["trim"]) == (0, 0, False)
