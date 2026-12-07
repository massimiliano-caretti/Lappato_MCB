# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/mcp_server/app.py
# ║ FUNCTION  Assemble the MCP server: sandboxed context from the settings,
# ║           then tools (one per operation), resources and prompts.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

try:
    from mcp.server.mcpserver import MCPServer
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    from ..foundation.errors import DependencyMissingError

    raise DependencyMissingError(
        "the LAPPATO_MCB MCP server needs the optional 'mcp' extra",
        hint="pip install 'lappato_mcb[mcp]'",
    ) from exc

from ..foundation.settings import Settings, get_settings
from ..foundation.version import __version__
from ..operations import OperationContext
from .prompts import register_prompts
from .resources import register_resources
from .tools import register_tools

# ******************************************************************************
# ** SERVER IDENTITY
# ** Name and instructions sent to clients at initialisation.
# ******************************************************************************
SERVER_NAME = "lappato-mcb"

INSTRUCTIONS = """\
LAPPATO_MCB audits machine-learning pipelines. It reads diagnostic CSVs that a
training/evaluation pipeline writes to <project>/checkpoints/, detects known
weaknesses (class imbalance, poor calibration, leakage, subgroup disparity, ...)
and retrieves literature about each one from arXiv, OpenAlex, Crossref and JOSS.

Typical flow: list_manifests -> describe_manifest -> validate_evidence ->
detect_weaknesses (no network, no writes) -> run_audit -> get_weakness_cards.
Building blocks are also tools: search_literature, score_papers,
deduplicate_titles, evidence_templates, get_thresholds, summarise_run,
build_report. The prompts audit_pipeline, instrument_pipeline,
act_on_weakness_card and literature_brief chain them.

All paths are relative to, and confined within, the server's root. Literature
access is offline (local corpus) unless the server runs with --online or the
call passes offline=false. Errors are JSON objects {"error": {code, message,
hint}}; read the hint before retrying.
"""


# ******************************************************************************
# ** ASSEMBLY
# ******************************************************************************
def build_server(
    settings: Settings | None = None,
    *,
    root: str | None = None,
    online: bool | None = None,
) -> MCPServer:
    """Return a ready-to-run server.

    Args:
        settings: Configuration (default: process-wide settings).
        root: Sandbox root; default ``[mcp] root``, else the current directory.
        online: Literature default; default ``[mcp] online``.

    Returns:
        The configured server (call ``.run("stdio")``).
    """
    s = settings or get_settings()
    use_online = s.mcp.online if online is None else online
    ctx = OperationContext.sandboxed(root or s.mcp.root or ".", s, default_offline=not use_online)
    server = MCPServer(name=SERVER_NAME, title="LAPPATO_MCB", version=__version__,
                       instructions=INSTRUCTIONS)
    register_tools(server, ctx)
    register_resources(server, ctx)
    register_prompts(server)
    return server


__all__ = ["INSTRUCTIONS", "SERVER_NAME", "build_server"]
