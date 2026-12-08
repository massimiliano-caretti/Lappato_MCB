# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/mcp_server/resources.py
# ║ FUNCTION  Read-only MCP resources: manifests, evidence schemas, thresholds
# ║           and templates per domain, plus the configuration, the source list
# ║           and the operation catalogue, all as JSON documents.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ResourceError

from ..foundation.errors import describe_error
from ..operations import OperationContext, invoke
from ..validation import load_schema

# ******************************************************************************
# ** RESOURCE TABLE
# ** URI -> operation that produces its JSON body.
# ******************************************************************************
_JSON = "application/json"

# URI template -> (operation, description); {domain} is passed through.
DOMAIN_RESOURCES = {
    "lappato://manifests/{domain}": ("describe_manifest", "Weaknesses a manifest detects, with evidence files and guidance."),
    "lappato://thresholds/{domain}": ("get_thresholds", "Detector thresholds of a domain, defaults and overrides."),
    "lappato://templates/{domain}": ("evidence_templates", "Python code that writes each evidence CSV of a domain."),
}
STATIC_RESOURCES = {
    "lappato://configuration": ("get_configuration", "Effective configuration of the server (API keys masked)."),
    "lappato://sources": ("list_sources", "Configured literature sources, lanes and rate limits."),
    "lappato://operations": ("list_operations", "Every operation with its arguments and side effects."),
    "lappato://manifests": ("list_manifests", "Registered domain manifests."),
}
# Served by a dedicated reader (the schema file itself, not an operation).
SCHEMA_RESOURCE = "lappato://schemas/{domain}"
RESOURCE_URIS = (*STATIC_RESOURCES, *DOMAIN_RESOURCES, SCHEMA_RESOURCE)


# ******************************************************************************
# ** REGISTRATION AND READERS
# ******************************************************************************
def register_resources(server: MCPServer, ctx: OperationContext) -> list[str]:
    """Register every resource; returns their URIs."""
    for uri, (op_name, description) in DOMAIN_RESOURCES.items():
        server.resource(uri, mime_type=_JSON, description=description)(_domain_reader(op_name, ctx))
    for uri, (op_name, description) in STATIC_RESOURCES.items():
        server.resource(uri, mime_type=_JSON, description=description)(_static_reader(op_name, ctx))

    @server.resource(SCHEMA_RESOURCE, mime_type=_JSON,
                     description="JSON Schema of the evidence CSVs a manifest's detectors read.")
    def schema_resource(domain: str) -> str:
        try:
            return json.dumps(load_schema(domain), ensure_ascii=False)
        except Exception as exc:
            raise ResourceError(json.dumps({"error": describe_error(exc).to_dict()})) from exc

    return list(RESOURCE_URIS)


def _domain_reader(op_name: str, ctx: OperationContext) -> Any:
    async def read(domain: str) -> str:
        return await _read(op_name, ctx, {"domain": domain})

    read.__name__ = f"{op_name}_resource"
    return read


def _static_reader(op_name: str, ctx: OperationContext) -> Any:
    async def read() -> str:
        return await _read(op_name, ctx, {})

    read.__name__ = f"{op_name}_resource"
    return read


async def _read(op_name: str, ctx: OperationContext, arguments: dict) -> str:
    try:
        return json.dumps(await invoke(op_name, ctx, arguments), ensure_ascii=False, default=str)
    except Exception as exc:
        raise ResourceError(json.dumps({"error": describe_error(exc).to_dict()})) from exc


__all__ = ["DOMAIN_RESOURCES", "RESOURCE_URIS", "SCHEMA_RESOURCE", "STATIC_RESOURCES", "register_resources"]
