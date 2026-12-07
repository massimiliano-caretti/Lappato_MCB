# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    gui/tests/test_settings_and_cli.py
# ║ FUNCTION  GUI configuration (defaults, user file, environment, validation)
# ║           and the start-up command's handling of bad configuration.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import pytest
from lappato_mcb_gui.__main__ import main
from lappato_mcb_gui.activity import ActivityFeed
from lappato_mcb_gui.settings import load_gui_settings

# ******************************************************************************
# ** SETTINGS
# ******************************************************************************


def test_defaults():
    s = load_gui_settings(environ={})
    assert (s.host, s.port, s.online) == ("127.0.0.1", 8765, False)
    assert "localhost" in s.allowed_hosts
    assert s.activity_level == "INFO"


def test_user_file_and_environment(tmp_path):
    user = tmp_path / "gui.toml"
    user.write_text('[server]\nport = 9000\n[sandbox]\nonline = true\n', encoding="utf-8")
    s = load_gui_settings(user, environ={"LAPPATO_MCB_GUI__SERVER__PORT": "9100"})
    assert s.port == 9100  # environment beats the file
    assert s.online is True


def test_file_from_environment_variable(tmp_path):
    user = tmp_path / "gui.toml"
    user.write_text('[activity]\nlevel = "warning"\n', encoding="utf-8")
    assert load_gui_settings(environ={"LAPPATO_MCB_GUI_CONFIG": str(user)}).activity_level == "WARNING"


@pytest.mark.parametrize("environ", [
    {"LAPPATO_MCB_GUI__SERVER__NOPE": "1"},
    {"LAPPATO_MCB_GUI__NOPE__PORT": "1"},
    {"LAPPATO_MCB_GUI__SERVER__PORT": '"text"'},
])
def test_invalid_overrides_are_rejected(environ):
    with pytest.raises(ValueError):
        load_gui_settings(environ=environ)


def test_replace_ignores_unset_values():
    s = load_gui_settings(environ={})
    assert s.replace(port=None, host="0.0.0.0").port == s.port


# ******************************************************************************
# ** ACTIVITY FEED
# ******************************************************************************


def test_feed_keeps_the_latest_records_in_order():
    import logging

    feed = ActivityFeed(capacity=3, level="INFO")
    log = logging.getLogger("gui-test-feed")
    log.addHandler(feed)
    log.setLevel(logging.DEBUG)
    try:
        for i in range(5):
            log.info("message %d", i)
        log.debug("ignored")
    finally:
        log.removeHandler(feed)
    rows = feed.since(0)
    assert [r["message"] for r in rows] == ["message 2", "message 3", "message 4"]
    assert feed.since(rows[-1]["seq"]) == []
    assert len(feed.since(0, limit=1)) == 1


# ******************************************************************************
# ** COMMAND LINE
# ******************************************************************************


def test_main_reports_a_missing_root(tmp_path, capsys):
    assert main(["--root", str(tmp_path / "missing"), "--no-browser"]) == 2
    assert "lappato-mcb-gui:" in capsys.readouterr().err


def test_main_reports_a_bad_settings_file(tmp_path, capsys):
    bad = tmp_path / "gui.toml"
    bad.write_text("[server]\nunknown = 1\n", encoding="utf-8")
    assert main(["--config", str(bad), "--no-browser"]) == 2
    assert "unknown key" in capsys.readouterr().err
