# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/integration/mcp_server/conftest.py
# ║ FUNCTION  Fixtures for the MCP server tests: a server confined to a fresh
# ║           temporary root, driven by the SDK's in-memory client so arguments
# ║           and results pass the same validation as with a real client.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("mcp", reason="optional 'mcp' extra not installed")


# ******************************************************************************
# ** CLIENT HARNESS
# ******************************************************************************
class McpHarness:
    """Run client calls against one server instance."""

    def __init__(self, server, root):
        self.server = server
        self.root = root

    def session(self, action):
        from mcp import Client

        async def run():
            async with Client(self.server) as client:
                return await action(client)

        return asyncio.run(run())

    def call(self, tool, **arguments):
        return self.session(lambda c: c.call_tool(tool, arguments))

    def ok(self, tool, **arguments):
        result = self.call(tool, **arguments)
        assert not result.is_error, result.content[0].text if result.content else ""
        return result.structured_content

    def error(self, tool, **arguments):
        result = self.call(tool, **arguments)
        assert result.is_error, f"{tool} unexpectedly succeeded"
        return json.loads(result.content[0].text)["error"]

    def read(self, uri):
        from mcp.shared.exceptions import MCPError

        async def action(client):
            try:
                return await client.read_resource(uri)
            except MCPError as exc:  # caught inside the session (no ExceptionGroup)
                return exc

        result = self.session(action)
        if isinstance(result, Exception):
            raise result
        return json.loads(result.contents[0].text)


@pytest.fixture
def mcp_offline(tmp_path):
    from lappato_mcb.mcp_server import build_server

    return McpHarness(build_server(root=str(tmp_path), online=False), tmp_path)


@pytest.fixture
def mcp_online(tmp_path):
    from lappato_mcb.mcp_server import build_server

    return McpHarness(build_server(root=str(tmp_path), online=True), tmp_path)
