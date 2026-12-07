# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/mcp_server/tools.py
# ║ FUNCTION  Expose every operation of the catalogue as an MCP tool: the tool
# ║           schema is generated from the operation's type hints and Google
# ║           docstring; failures become structured, self-explanatory errors.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import inspect
import json
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp_types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field

from ..foundation.errors import ErrorInfo, describe_error
from ..foundation.structured_logging import get_logger
from ..operations import Operation, OperationContext, catalogue, invoke

_LOG = get_logger("mcp.tools")


# ******************************************************************************
# ** REGISTRATION
# ** One MCP tool per catalogue operation.
# ******************************************************************************
def register_tools(server: MCPServer, ctx: OperationContext) -> list[str]:
    """Register one tool per operation.

    Args:
        server: The MCP server.
        ctx: Sandboxed execution context shared by every tool.

    Returns:
        The registered tool names.
    """
    names = []
    for op in catalogue():
        server.add_tool(
            tool_function(op, ctx),
            name=op.name,
            title=op.title,
            description=tool_description(op),
            annotations=ToolAnnotations(
                title=op.title,
                read_only_hint=op.read_only,
                destructive_hint=False,
                idempotent_hint=op.idempotent,
                open_world_hint=op.open_world,
            ),
        )
        names.append(op.name)
    return names


# ******************************************************************************
# ** TOOL CONSTRUCTION
# ** Description, signature and structured errors of each tool.
# ******************************************************************************
def tool_description(op: Operation) -> str:
    """Docstring text plus the Returns section and one example call."""
    parts = [op.description]
    if op.returns:
        parts.append(f"Returns: {op.returns}")
    if op.examples:
        parts.append(f"Example arguments: {json.dumps(op.examples[0])}")
    return "\n\n".join(parts)


def tool_function(op: Operation, ctx: OperationContext) -> Any:
    """Build the coroutine the SDK calls, with a signature mirroring the operation."""

    async def call(**arguments: Any) -> dict[str, Any] | CallToolResult:
        try:
            return await invoke(op.name, ctx, arguments)
        except Exception as exc:  # every failure is reported, none escapes
            info = describe_error(exc)
            if info.code == "internal_error":
                _LOG.exception("tool failed", extra={"event": "tool_error", "tool": op.name})
            return error_result(info)

    call.__name__ = op.name
    call.__doc__ = op.description
    call.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [
            inspect.Parameter(
                p.name,
                inspect.Parameter.KEYWORD_ONLY,
                default=p.default,
                annotation=Annotated[_annotation(p), Field(description=p.description or None)],
            )
            for p in op.parameters
        ],
        return_annotation=dict[str, Any],
    )
    return call


def error_result(info: ErrorInfo) -> CallToolResult:
    """Tool result flagged ``isError`` whose text is exactly ``{"error": ErrorInfo}``."""
    payload = {"error": info.to_dict()}
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
        structured_content=payload,
        is_error=True,
    )


def _annotation(param: Any) -> Any:
    """The parameter type; enumerations become Literal so clients see the choices."""
    if param.choices is None:
        return param.annotation
    return Literal[tuple(param.choices())]  # type: ignore[valid-type]


__all__ = ["error_result", "register_tools", "tool_description", "tool_function"]
