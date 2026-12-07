# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/operations/test_workflows.py
# ║ FUNCTION  Operations chained as a client would: validate evidence, detect,
# ║           audit offline, read cards back, summarise; ranking utilities.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio
import csv
import json

import pytest

from lappato_mcb.operations import OperationContext, invoke


def run(name, ctx, **arguments):
    return asyncio.run(invoke(name, ctx, arguments))


# ******************************************************************************
# ** PROJECT FIXTURE
# ******************************************************************************
@pytest.fixture
def wdbc_project(tmp_path):
    """Project whose evidence activates WDBC's class_imbalance; corpus with one paper."""
    cp = tmp_path / "project" / "checkpoints"
    cp.mkdir(parents=True)
    with (cp / "wdbc_per_fold.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "precision_M", "recall_M", "precision_B", "recall_B"])
        w.writerows([[0, 0.70, 0.60, 0.95, 0.97], [1, 0.72, 0.58, 0.96, 0.98]])
    (cp / "corpus.jsonl").write_text(json.dumps({
        "source": "arXiv", "id": "2401.00001", "year": "2024",
        "title": "Focal loss reweighting for class imbalance in medical classification",
        "abstract": "class imbalance binary classification calibration",
    }) + "\n")
    return OperationContext.sandboxed(tmp_path)


# ******************************************************************************
# ** CHAINED OPERATIONS
# ******************************************************************************
def test_audit_cycle_and_read_back(wdbc_project):
    ctx = wdbc_project
    empty = run("get_weakness_cards", ctx, domain="wdbc", project_root="project")
    assert empty["cards"] == [] and empty["updated_at"] is None

    first = run("run_audit", ctx, domain="wdbc", project_root="project")
    assert first["offline"] is True
    assert "class_imbalance" in first["active_weaknesses"]
    card = next(c for c in first["cards"] if c["weakness"] == "class_imbalance")
    assert card["top_papers"][0]["id"] == "2401.00001"

    latest = run("get_weakness_cards", ctx, domain="wdbc", project_root="project")
    assert "class_imbalance" in {c["weakness"] for c in latest["cards"]}

    summary = run("summarise_run", ctx, domain="wdbc", project_root="project")
    assert summary["cycles"]["n_cycles"] == 1


def test_dry_run_writes_nothing(wdbc_project):
    before = sorted(p.name for p in (wdbc_project.allowed_root / "project" / "checkpoints").iterdir())
    out = run("run_audit", wdbc_project, domain="wdbc", project_root="project", write_outputs=False)
    after = sorted(p.name for p in (wdbc_project.allowed_root / "project" / "checkpoints").iterdir())
    assert out["wrote_outputs"] is False and before == after


def test_detection_without_search(wdbc_project):
    out = run("detect_weaknesses", wdbc_project, domain="wdbc", project_root="project")
    assert "class_imbalance" in out["active_weaknesses"]


def test_validate_evidence_reports_columns(wdbc_project):
    out = run("validate_evidence", wdbc_project, domain="wdbc", project_root="project")
    per_fold = next(f for f in out["files"] if f["filename"] == "wdbc_per_fold.csv")
    assert out["ok"] and per_fold["present"] and not per_fold["missing_required"]


def test_offline_literature_search_uses_project_corpus(wdbc_project):
    out = run("search_literature", wdbc_project, query="class imbalance", project_root="project")
    assert [h["id"] for h in out["hits"]] == ["2401.00001"]
    assert run("corpus_stats", wdbc_project, project_root="project")["n_rows"] == 1


def test_ranking_utilities(wdbc_project):
    scored = run("score_papers", wdbc_project, query="calibration", papers=[
        {"title": "Unrelated", "year": "2020"},
        {"title": "Calibration of neural networks", "year": "2017"},
    ])
    assert scored["papers"][0]["title"] == "Calibration of neural networks"
    dedup = run("deduplicate_titles", wdbc_project,
                titles=["Attention Is All You Need", "Attention is all you need."])
    assert [r["duplicate"] for r in dedup["results"]] == [False, True]
    assert dedup["stats"]["unique_kept"] == 1
