# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/integration/mcp_server/test_server.py
# ║ FUNCTION  MCP surface: tools generated from the catalogue, annotations,
# ║           structured results and errors, sandbox, resources, prompts.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import csv
import json

import pytest

from lappato_mcb.operations import catalogue
from lappato_mcb.retrieval import search as search_module
from lappato_mcb.sources.gateway import OnlineGateway

# ******************************************************************************
# ** TOOLS
# ******************************************************************************


def test_one_tool_per_operation_with_annotations(mcp_offline):
    tools = {t.name: t for t in mcp_offline.session(lambda c: c.list_tools()).tools}
    ops = {op.name: op for op in catalogue()}
    assert set(tools) == set(ops)
    for name, tool in tools.items():
        assert tool.annotations.read_only_hint == ops[name].read_only
        assert tool.annotations.open_world_hint == ops[name].open_world
        assert tool.description
        assert set(tool.input_schema["properties"]) == {p.name for p in ops[name].parameters}


def test_domain_argument_is_an_enum(mcp_offline):
    tools = {t.name: t for t in mcp_offline.session(lambda c: c.list_tools()).tools}
    schema = json.dumps(tools["describe_manifest"].input_schema)
    assert '"wdbc"' in schema and '"enum"' in schema


def test_structured_result(mcp_offline):
    out = mcp_offline.ok("get_thresholds", domain="wdbc")
    assert "brier_warning" in json.dumps(out)


def _wdbc_project(root):
    cp = root / "project" / "checkpoints"
    cp.mkdir(parents=True)
    with (cp / "wdbc_per_fold.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "precision_M", "recall_M", "precision_B", "recall_B"])
        w.writerows([[0, 0.70, 0.60, 0.95, 0.97], [1, 0.72, 0.58, 0.96, 0.98]])
    (cp / "corpus.jsonl").write_text(json.dumps({
        "source": "arXiv", "id": "2401.00001", "year": "2024",
        "title": "Focal loss reweighting for class imbalance in medical classification",
        "abstract": "class imbalance binary classification calibration"}) + "\n")


def test_offline_audit_and_cards(mcp_offline):
    _wdbc_project(mcp_offline.root)
    first = mcp_offline.ok("run_audit", domain="wdbc", project_root="project")
    assert first["offline"] is True and "class_imbalance" in first["active_weaknesses"]
    latest = mcp_offline.ok("get_weakness_cards", domain="wdbc", project_root="project")
    assert "class_imbalance" in {c["weakness"] for c in latest["cards"]}


@pytest.mark.parametrize("arguments, code", [
    ({"domain": "wdbc", "project_root": "../elsewhere"}, "path_outside_root"),
    ({"domain": "wdbc", "project_root": "missing_dir"}, "project_not_found"),
])
def test_errors_are_structured(mcp_offline, arguments, code):
    error = mcp_offline.error("detect_weaknesses", **arguments)
    assert error["code"] == code and error["message"]


def test_schema_violations_are_tool_errors(mcp_offline):
    assert mcp_offline.call("describe_manifest", domain="nope").is_error
    assert mcp_offline.call("search_literature", query="q", max_results="many").is_error


def test_online_server_uses_network_sources(mcp_online, monkeypatch):
    class Stub:
        def search(self, query, max_results):
            return [{"id": "x1", "title": f"About {query}", "year": "2025"}]

    async def no_sleep(_s):
        return None

    monkeypatch.setattr(search_module, "OnlineGateway",
                        lambda s: OnlineGateway(s, adapters={"JOSS": Stub()}, sleep=no_sleep))
    out = mcp_online.ok("search_literature", query="pipelines", sources=["JOSS"])
    assert out["offline"] is False
    (hit,) = out["hits"]
    assert {k: hit[k] for k in ("id", "title", "year", "source")} == {
        "id": "x1", "title": "About pipelines", "year": "2025", "source": "JOSS"}
    assert hit["lappato_score"] > 0


# ******************************************************************************
# ** RESOURCES AND PROMPTS
# ******************************************************************************


@pytest.mark.parametrize("uri", [
    "lappato://manifests/wdbc", "lappato://thresholds/wdbc", "lappato://templates/wdbc",
    "lappato://schemas/wdbc", "lappato://configuration", "lappato://sources",
    "lappato://operations", "lappato://manifests",
])
def test_resources_are_readable_json(mcp_offline, uri):
    assert mcp_offline.read(uri)


def test_unknown_domain_resource_is_an_error(mcp_offline):
    from mcp.shared.exceptions import MCPError

    for uri in ("lappato://manifests/nope", "lappato://schemas/nope"):
        with pytest.raises(MCPError):
            mcp_offline.read(uri)


def test_configuration_resource_reports_sandbox(mcp_offline):
    config = mcp_offline.read("lappato://configuration")
    assert config["sandbox_root"] == str(mcp_offline.root.resolve())
    assert config["default_offline"] is True
    assert all(s["api_key"] in ("", "***") for s in config["settings"]["sources"].values())


def test_prompts_render(mcp_offline):
    prompts = {p.name for p in mcp_offline.session(lambda c: c.list_prompts()).prompts}
    assert prompts == {"audit_pipeline", "instrument_pipeline", "act_on_weakness_card", "literature_brief"}
    result = mcp_offline.session(lambda c: c.get_prompt("audit_pipeline", {"domain": "wdbc"}))
    assert "wdbc" in result.messages[0].content.text
