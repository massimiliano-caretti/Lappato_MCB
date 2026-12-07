# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/cli/__init__.py
# ║ FUNCTION  Command-line adapter of the operation catalogue (`lappato-mcb`).
# ╚═════════════════════════════════════════════════════════════════════════════
"""``lappato-mcb <operation> [--argument value ...]``; see ``lappato-mcb --help``."""
from __future__ import annotations

from .app import build_parser, main

__all__ = ["build_parser", "main"]
