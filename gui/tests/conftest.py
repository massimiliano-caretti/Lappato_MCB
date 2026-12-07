# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    gui/tests/conftest.py
# ║ FUNCTION  Fixtures of the GUI tests: a sandbox project folder, GUI settings
# ║           that accept the test client's host, and a running test client.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from pathlib import Path

import pytest
from lappato_mcb_gui.server import create_app
from lappato_mcb_gui.settings import GuiSettings, load_gui_settings
from starlette.testclient import TestClient


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    """Sandbox root with an empty ``checkpoints/`` folder."""
    (tmp_path / "checkpoints").mkdir()
    return tmp_path


@pytest.fixture
def gui_settings(sandbox: Path) -> GuiSettings:
    """Default settings, rooted in the sandbox, accepting ``testserver``."""
    base = load_gui_settings(environ={})
    return base.replace(root=str(sandbox), allowed_hosts=(*base.allowed_hosts, "testserver"), open_browser=False)


@pytest.fixture
def client(gui_settings: GuiSettings) -> TestClient:
    """Test client with the lifespan running (logging into the activity feed)."""
    with TestClient(create_app(gui_settings)) as test_client:
        yield test_client

