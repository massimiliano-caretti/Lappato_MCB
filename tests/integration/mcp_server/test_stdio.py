# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/integration/mcp_server/test_stdio.py
# ║ FUNCTION  The real entry point over stdio (the path MCP clients use), and
# ║           the guarantee that the core library never imports the MCP SDK.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio
import subprocess
import sys

from tests.support import REPO_ROOT


def test_client_lists_and_calls_tools_over_stdio(tmp_path):
    from mcp import Client, StdioServerParameters

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "lappato_mcb.mcp_server", "--root", str(tmp_path)],
        cwd=str(REPO_ROOT),
    )

    async def session():
        async with Client(params) as client:
            tools = (await client.list_tools()).tools
            return tools, await client.call_tool("list_manifests", {})

    tools, result = asyncio.run(session())
    assert "run_audit" in {t.name for t in tools}
    assert not result.is_error


def test_invalid_root_exits_with_status_2_and_clean_stdout():
    done = subprocess.run(
        [sys.executable, "-m", "lappato_mcb.mcp_server", "--root", "/no/such/dir"],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=60,
    )
    assert done.returncode == 2
    assert "not a directory" in done.stderr
    assert done.stdout == ""


def test_core_library_never_imports_the_mcp_sdk():
    code = (
        "import sys, lappato_mcb, lappato_mcb.operations, lappato_mcb.cli.app, lappato_mcb.mcp_server; "
        "lappato_mcb.operations.catalogue(); "
        "sys.exit(1 if any(m == 'mcp' or m.startswith('mcp.') for m in sys.modules) else 0)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT)
    assert done.returncode == 0, done.stderr
