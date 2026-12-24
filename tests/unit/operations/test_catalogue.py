# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/operations/test_catalogue.py
# ║ FUNCTION  The operation catalogue that every adapter (Python, CLI, MCP,
# ║           GUI) is generated from: metadata completeness, argument checks,
# ║           sandbox policy, and every documented example executed offline.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio
import inspect
import json
import os

import pytest

from lappato_mcb.foundation.errors import (
    InvalidArgumentError,
    PathOutsideRootError,
    ProjectNotFoundError,
    UnknownOperationError,
)
from lappato_mcb.operations import OperationContext, catalogue, get_operation, invoke
from lappato_mcb.operations.context import resolve_within
from lappato_mcb.operations.docstrings import parse_docstring

OPERATIONS = catalogue()
NAMES = [op.name for op in OPERATIONS]


@pytest.fixture
def sandbox(tmp_path):
    (tmp_path / "proj").mkdir()
    return OperationContext.sandboxed(tmp_path)


def run(name, ctx, **arguments):
    return asyncio.run(invoke(name, ctx, arguments))


# ******************************************************************************
# ** METADATA: what adapters publish must be complete
# ******************************************************************************


def test_catalogue_size_and_unique_names():
    assert len(NAMES) == len(set(NAMES)) == 26


@pytest.mark.parametrize("op", OPERATIONS, ids=NAMES)
def test_every_parameter_is_documented(op):
    documented = parse_docstring(op.func.__doc__).args
    assert op.summary, op.name
    for param in op.parameters:
        assert param.description, f"{op.name}.{param.name} missing from Args:"
        assert param.name in documented


@pytest.mark.parametrize("op", OPERATIONS, ids=NAMES)
def test_input_schema_is_valid_json_schema_object(op):
    schema = op.input_schema()
    assert schema["type"] == "object"
    assert set(schema["properties"]) == {p.name for p in op.parameters}
    assert set(schema.get("required", [])) == {p.name for p in op.parameters if p.required}
    json.dumps(op.describe())


def test_domain_parameters_enumerate_registered_domains():
    schema = get_operation("describe_manifest").input_schema()
    assert "wdbc" in schema["properties"]["domain"]["enum"]


@pytest.mark.parametrize("op", OPERATIONS, ids=NAMES)
def test_operations_are_coroutines(op):
    assert inspect.iscoroutinefunction(op.func)


# ******************************************************************************
# ** EVERY DOCUMENTED EXAMPLE RUNS (sandboxed, therefore offline)
# ******************************************************************************

EXAMPLES = [(op.name, ex) for op in OPERATIONS for ex in (op.examples or ({},))
            if not any(p.required for p in op.parameters) or ex]


@pytest.mark.parametrize("name, arguments", EXAMPLES, ids=[f"{n}-{i}" for i, (n, _) in enumerate(EXAMPLES)])
def test_documented_examples_execute(sandbox, name, arguments, monkeypatch):
    if name == "build_report":
        pytest.importorskip("matplotlib")
    if name == "download_model":  # no network in tests: the download itself is tested elsewhere
        import lappato_mcb.semantic as semantic

        monkeypatch.setattr(semantic, "download_model", lambda model, settings, force=False: {
            "name": model, "path": "", "downloaded": False, "bytes": 0, "files": []})
    if name == "semantic_similarity":  # no model is installed in tests: documented refusal
        with pytest.raises(InvalidArgumentError, match="no embedding model"):
            run(name, sandbox, **arguments)
        return
    if name == "search_web":  # web sources are disabled by default: documented refusal
        with pytest.raises(InvalidArgumentError, match="no web search source"):
            run(name, sandbox, **arguments)
        return
    if name == "capture_evidence_files":
        _write_predictions(sandbox.allowed_root)
    result = run(name, sandbox, **arguments)
    json.dumps(result, default=str)


def _write_predictions(root):
    lines = ["item_id,y_true,p_positive,split,group_sex"]
    lines += [f"i{k},{k % 2},{0.2 + 0.6 * (k % 2) if k % 7 else 0.5},{'train' if k < 60 else 'test'},"
              f"{'FM'[k % 3 == 0]}" for k in range(120)]
    (root / "predictions.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "features.csv").write_text("age,dose\n" + "".join(f"{20 + k % 50},1\n" for k in range(120)),
                                       encoding="utf-8")


# ******************************************************************************
# ** ARGUMENT CHECKS
# ******************************************************************************


def test_unknown_operation(sandbox):
    with pytest.raises(UnknownOperationError):
        run("nope", sandbox)


@pytest.mark.parametrize("arguments", [
    {},                                         # missing domain
    {"domain": "wdbc", "extra": 1},             # unknown argument
    {"domain": 3},                              # wrong type
    {"domain": "not-a-domain"},                 # not in the enumeration
])
def test_bad_arguments_are_rejected(sandbox, arguments):
    with pytest.raises(InvalidArgumentError):
        run("describe_manifest", sandbox, **arguments)


def test_booleans_are_not_integers(sandbox):
    with pytest.raises(InvalidArgumentError):
        run("search_literature", sandbox, query="q", max_results=True)


# ******************************************************************************
# ** SANDBOX POLICY
# ******************************************************************************


def test_paths_resolve_inside_the_root(sandbox):
    assert run("validate_evidence", sandbox, domain="wdbc", project_root="proj")


@pytest.mark.parametrize("candidate", ["..", "proj/../../x", "/etc"])
def test_paths_escaping_the_root_are_rejected(sandbox, candidate):
    with pytest.raises(PathOutsideRootError):
        run("detect_weaknesses", sandbox, domain="wdbc", project_root=candidate)


def test_sibling_prefix_is_not_inside(tmp_path):
    with pytest.raises(PathOutsideRootError):
        resolve_within(tmp_path, str(tmp_path) + "-sibling")


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_symlink_pointing_outside_is_rejected(tmp_path, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    (tmp_path / "link").symlink_to(outside)
    with pytest.raises(PathOutsideRootError):
        resolve_within(tmp_path, "link")


def test_missing_project_is_reported(sandbox):
    with pytest.raises(ProjectNotFoundError):
        run("detect_weaknesses", sandbox, domain="wdbc", project_root="missing")


def test_sandbox_root_must_exist(tmp_path):
    with pytest.raises(ProjectNotFoundError):
        OperationContext.sandboxed(tmp_path / "absent")


def test_sandbox_defaults_offline_local_defaults_online(tmp_path):
    assert OperationContext.sandboxed(tmp_path).offline(None) is True
    assert OperationContext.local().offline(None) is False
    assert OperationContext.sandboxed(tmp_path).offline(False) is False


@pytest.mark.parametrize("tau", [0.0, 1.5, 5.0])
def test_deduplicate_titles_rejects_tau_outside_the_unit_interval(tau):
    with pytest.raises(InvalidArgumentError):
        asyncio.run(invoke("deduplicate_titles", OperationContext.local(), {"titles": ["a", "b"], "tau": tau}))
