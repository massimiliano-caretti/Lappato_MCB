# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/operations/test_expansion_operations.py
# ║ FUNCTION  Operations added with expansion and the embedding models, as
# ║           the CLI, the MCP server and the GUI call them: citation chasing
# ║           (offline replay, argument checks), credit usage, the model
# ║           registry, similarity and the semantic reranker.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio
import json

import pytest

from lappato_mcb.foundation.errors import InvalidArgumentError, PathOutsideRootError
from lappato_mcb.operations import OperationContext, invoke
from lappato_mcb.operations.registry import get_operation
from tests.support import install_tiny_model


def run(name, ctx, **arguments):
    return asyncio.run(invoke(name, ctx, arguments))


@pytest.fixture
def project(tmp_path):
    cp = tmp_path / "project" / "checkpoints"
    cp.mkdir(parents=True)
    rows = [
        {"source": "OpenAlexCitations", "query": "forward W1", "relation": "forward", "seed": "W1",
         "id": "c1", "title": "Calibration of a probabilistic classifier under shift", "year": "2023"},
        {"source": "OpenAlexCitations", "query": "forward W1", "relation": "forward", "seed": "W1",
         "id": "c2", "title": "Deep residual learning for image recognition", "year": "2016"},
        {"source": "OpenAlexCitations", "query": "backward W1", "relation": "backward", "seed": "W1",
         "id": "c3", "title": "Reliability of probabilistic forecasts", "year": "1983"},
    ]
    (cp / "corpus.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return OperationContext.sandboxed(tmp_path)


# ******************************************************************************
# ** CITATION CHASING
# ******************************************************************************


def test_related_literature_replays_recorded_directions_offline(project):
    out = run("find_related_literature", project, seed="https://openalex.org/W1", project_root="project")
    assert out["offline"] is True and out["directions"] == ["forward", "backward", "related"]
    assert [h["id"] for h in out["hits"]] == ["c1", "c2", "c3"]
    assert out["stats"] == {"n_raw": 3, "n_hits": 3, "credits_used": 0} and out["errors"] == {}
    forward = run("find_related_literature", project, seed="W1", directions=["forward"], max_results=1,
                  project_root="project")
    assert [h["id"] for h in forward["hits"]] == ["c1"]


def test_related_literature_can_be_gated_by_a_query(project):
    out = run("find_related_literature", project, seed="W1", query="probabilistic classifier calibration",
              project_root="project")
    # c2 shares no query word; c3 shares "probabilistic" (1 of 3 = the 0.25 floor passed)
    assert [h["id"] for h in out["hits"]] == ["c1", "c3"]
    assert out["stats"]["n_raw"] == 3 and out["stats"]["n_hits"] == 2
    assert out["hits"][0]["lappato_score"] > 0


@pytest.mark.parametrize("arguments", [
    {"seed": "calibration"}, {"seed": "W1", "directions": ["sideways"]},
    {"seed": "W1", "max_results": 0}, {"seed": "W1", "query": "x", "min_query_coverage": 2.0},
])
def test_related_literature_rejects_bad_arguments(project, arguments):
    with pytest.raises(InvalidArgumentError):
        run("find_related_literature", project, project_root="project", **arguments)


def test_related_literature_stays_inside_the_sandbox(project):
    with pytest.raises(PathOutsideRootError):
        run("find_related_literature", project, seed="W1", project_root="../..")


def test_related_literature_is_an_open_world_read_only_tool():
    op = get_operation("find_related_literature")
    assert op.read_only and op.open_world


def test_source_usage_lists_hosts_and_says_which_keys_are_set(project):
    out = run("source_usage", project)
    assert isinstance(out["hosts"], dict)
    assert out["api_keys"]["OpenAlex"] is False


# ******************************************************************************
# ** MODELS
# ******************************************************************************


def test_list_models_shows_the_registry_and_nothing_installed(project):
    out = run("list_models", project)
    assert out["active"] is None and out["configured"] == "auto"
    names = [m["name"] for m in out["models"]]
    assert names[:3] == ["potion-base-8M", "potion-retrieval-32M", "potion-base-2M"]
    assert not any(m["installed"] for m in out["models"])


def test_model_operations_reject_unknown_names(project):
    for name in ("verify_model", "remove_model", "download_model"):
        with pytest.raises(InvalidArgumentError):
            run(name, project, model="bert-large")


def test_similarity_and_semantic_reranker_with_an_installed_model(tmp_path, monkeypatch):
    settings = install_tiny_model(tmp_path / "m", monkeypatch)
    (tmp_path / "root").mkdir()
    ctx = OperationContext.sandboxed(tmp_path / "root", settings)
    out = run("semantic_similarity", ctx, query="probability calibration",
              texts=["Reliability diagram for neural classifiers", "Soil erosion in alpine meadow"])
    high, low = out["similarities"]
    assert high > 0.9 > 0.2 > low and out["model"]["model_name"] == "tiny-test"
    explicit = run("semantic_similarity", ctx, query="soil", texts=["meadow"], model="tiny-test")
    assert explicit["similarities"][0] > 0.9
    assert run("verify_model", ctx, model="tiny-test")["ok"] is True
    papers = [{"id": "a", "title": "Soil erosion in alpine meadow calibration"},
              {"id": "b", "title": "Reliability diagram for neural classifiers"}]
    ranked = run("score_papers", ctx, query="probability calibration", papers=papers, reranker="semantic")
    assert ranked["reranker"] == "semantic" and ranked["model"]["model_name"] == "tiny-test"
    rerank = {p["id"]: p["lappato_rerank_score"] for p in ranked["papers"]}
    assert rerank["b"] > 0.9 > 0.5 > rerank["a"]  # "calibration" pulls "a" up a little


def test_similarity_rejects_empty_and_oversized_input(project):
    with pytest.raises(InvalidArgumentError):
        run("semantic_similarity", project, query=" ", texts=["a"])
    with pytest.raises(InvalidArgumentError):
        run("semantic_similarity", project, query="q", texts=["a"] * 1001)
