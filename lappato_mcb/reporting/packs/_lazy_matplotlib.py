# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/reporting/packs/_lazy_matplotlib.py
# ║ FUNCTION  Deferred import of matplotlib.pyplot (Agg backend), so report
# ║           packs can parse and summarise CSVs without the [reports] extra;
# ║           matplotlib is needed only when a figure is actually drawn.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any

from ...foundation.errors import DependencyMissingError


def pyplot() -> ModuleType:
    """Import matplotlib with the headless Agg backend and return pyplot.

    Raises:
        DependencyMissingError: matplotlib is not installed.
    """
    try:
        matplotlib = importlib.import_module("matplotlib")
    except ImportError as exc:
        raise DependencyMissingError(
            "drawing report figures needs matplotlib",
            hint="pip install 'lappato_mcb[reports]'",
        ) from exc
    matplotlib.use("Agg")
    return importlib.import_module("matplotlib.pyplot")


class _PyplotProxy:
    """Attribute access triggers the import; nothing happens before."""

    def __getattr__(self, name: str) -> Any:
        return getattr(pyplot(), name)


plt = _PyplotProxy()

__all__ = ["plt", "pyplot"]
