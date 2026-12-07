# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    gui/lappato_mcb_gui/__init__.py
# ║ FUNCTION  Optional local web interface for LAPPATO_MCB. It calls the
# ║           library's operation catalogue over a small JSON API; deleting
# ║           the gui/ folder leaves the library unaffected.
# ╚═════════════════════════════════════════════════════════════════════════════
"""LAPPATO_MCB web GUI: ``create_app()`` builds the ASGI application."""

__version__ = "2.0.0"

from .server import create_app  # noqa: E402

__all__ = ["__version__", "create_app"]
