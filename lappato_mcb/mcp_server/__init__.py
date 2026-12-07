# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/mcp_server/__init__.py
# ║ FUNCTION  Model Context Protocol adapter (optional `[mcp]` extra). The
# ║           library never imports this package; it imports the SDK lazily.
# ╚═════════════════════════════════════════════════════════════════════════════
"""MCP server: every operation as a tool, plus resources and prompts.

Install with ``pip install 'lappato_mcb[mcp]'`` and run ``lappato-mcb-mcp``.

Layout:
    tools.py      operations -> tools (schema from type hints and docstrings)
    resources.py  lappato:// JSON resources
    prompts.py    workflow prompts
    app.py        build_server()
    __main__.py   stdio entry point
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

__all__ = ["build_server"]


def build_server(*args: Any, **kwargs: Any) -> MCPServer:
    """Build the server (imports the ``mcp`` SDK lazily; see :mod:`.app`)."""
    from .app import build_server as _build_server

    return _build_server(*args, **kwargs)
