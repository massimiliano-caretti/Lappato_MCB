# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    gui/lappato_mcb_gui/settings.py
# ║ FUNCTION  Load the GUI settings: defaults.toml, then a user file, then
# ║           LAPPATO_MCB_GUI__SECTION__KEY variables, with type checks.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULTS_PATH = Path(__file__).with_name("defaults.toml")
USER_FILE_ENV = "LAPPATO_MCB_GUI_CONFIG"
USER_FILE_NAME = "lappato_mcb_gui.toml"
ENV_PREFIX = "LAPPATO_MCB_GUI__"

# ******************************************************************************
# ** TYPED SETTINGS
# ******************************************************************************


@dataclass(frozen=True)
class GuiSettings:
    """Effective GUI settings.

    Attributes:
        host, port: Listening address.
        open_browser: Open the default browser after start-up.
        allowed_hosts: Accepted ``Host`` headers (DNS-rebinding protection).
        max_body_bytes: Largest accepted request body.
        root: Sandbox root ("" = current directory).
        online: Literature default when a form leaves ``offline`` unset.
        activity_capacity: Records kept for the Activity page.
        activity_level: Lowest level kept for the Activity page.
    """

    host: str
    port: int
    open_browser: bool
    allowed_hosts: tuple[str, ...]
    max_body_bytes: int
    root: str
    online: bool
    activity_capacity: int
    activity_level: str

    def replace(self, **changes: Any) -> GuiSettings:
        """Copy with some fields changed (command-line flags)."""
        data = {**self.__dict__, **{k: v for k, v in changes.items() if v is not None}}
        return GuiSettings(**data)


# ******************************************************************************
# ** LOADING
# ******************************************************************************


def load_gui_settings(path: str | Path | None = None,
                      environ: Mapping[str, str] | None = None) -> GuiSettings:
    """Read defaults, an optional user file and environment overrides.

    Args:
        path: User TOML file (default ``$LAPPATO_MCB_GUI_CONFIG`` or
            ``./lappato_mcb_gui.toml`` when present).
        environ: Environment mapping (default ``os.environ``).

    Returns:
        The validated settings.

    Raises:
        ValueError: Unknown key or value of the wrong type.
    """
    env = os.environ if environ is None else environ
    raw = _read(DEFAULTS_PATH)
    user = Path(path) if path else Path(env[USER_FILE_ENV]) if env.get(USER_FILE_ENV) else None
    if user is None and Path(USER_FILE_NAME).is_file():
        user = Path(USER_FILE_NAME)
    if user is not None:
        _merge(raw, _read(user), str(user))
    for name, value in env.items():
        if name.startswith(ENV_PREFIX):
            section, _, key = name[len(ENV_PREFIX):].lower().partition("__")
            _merge(raw, {section: {key: _parse(value)}}, name)
    s, a, b = raw["server"], raw["sandbox"], raw["activity"]
    return GuiSettings(
        host=str(s["host"]), port=int(s["port"]), open_browser=bool(s["open_browser"]),
        allowed_hosts=tuple(s["allowed_hosts"]), max_body_bytes=int(s["max_body_bytes"]),
        root=str(a["root"]), online=bool(a["online"]),
        activity_capacity=int(b["capacity"]), activity_level=str(b["level"]).upper(),
    )


def _read(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _merge(base: dict, extra: Mapping, where: str) -> None:
    for section, values in extra.items():
        if section not in base or not isinstance(values, Mapping):
            raise ValueError(f"{where}: unknown section [{section}]")
        for key, value in values.items():
            if key not in base[section]:
                raise ValueError(f"{where}: unknown key {section}.{key}")
            expected = type(base[section][key])
            if expected is float and isinstance(value, int):
                value = float(value)
            if not isinstance(value, expected) or (expected is int and isinstance(value, bool)):
                raise ValueError(f"{where}: {section}.{key} must be {expected.__name__}")
            base[section][key] = value


def _parse(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text
