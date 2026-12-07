# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/operations/catalog/system.py
# ║ FUNCTION  Introspection operations: the effective configuration and the
# ║           catalogue of operations itself.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from typing import Any

from ...foundation.version import __version__
from ..context import OperationContext
from ..registry import catalogue, operation


@operation(category="system", title="Show configuration", read_only=True)
async def get_configuration(ctx: OperationContext) -> dict[str, Any]:
    """Return the effective configuration (API keys masked) and where it came from.

    Returns:
        ``{"version", "origin", "sandbox_root", "default_offline", "settings"}``.
    """
    return {
        "version": __version__,
        "origin": list(ctx.settings.origin),
        "sandbox_root": str(ctx.allowed_root) if ctx.allowed_root else None,
        "default_offline": ctx.default_offline,
        "settings": ctx.settings.to_dict(),
    }


@operation(category="system", title="List operations", read_only=True)
async def list_operations(ctx: OperationContext) -> dict[str, Any]:
    """List every operation with its arguments, result and side effects.

    Returns:
        ``{"version", "operations"}``; each operation has ``name``,
        ``category``, ``title``, ``summary``, ``description``, ``returns``,
        ``read_only``, ``open_world``, ``idempotent``, ``input_schema``, ``examples``.
    """
    return {"version": __version__, "operations": [op.describe() for op in catalogue()]}
