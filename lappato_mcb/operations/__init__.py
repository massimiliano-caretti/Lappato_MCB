# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/operations/__init__.py
# ║ FUNCTION  The operation catalogue: every atomic capability of the library
# ║           as a documented async function, shared by the MCP server, the
# ║           command line and the web GUI.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Atomic operations, callable one by one, combined, or as a full audit.

Example:
    >>> import asyncio
    >>> from lappato_mcb.operations import OperationContext, invoke
    >>> ctx = OperationContext.local()
    >>> out = asyncio.run(invoke("list_manifests", ctx))
    >>> len(out["manifests"])
    35
"""
from __future__ import annotations

from .context import OperationContext, resolve_within
from .registry import OPERATIONS, Operation, Parameter, catalogue, get_operation, invoke

__all__ = [
    "OPERATIONS",
    "Operation",
    "OperationContext",
    "Parameter",
    "catalogue",
    "get_operation",
    "invoke",
    "resolve_within",
]
