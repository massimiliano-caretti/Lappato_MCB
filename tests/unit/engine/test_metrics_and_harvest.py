# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/engine/test_metrics_and_harvest.py
# ║ FUNCTION  Per-cycle counters, the meta-log CSV writer, paper identifiers
# ║           and the harvest state (retraction screening, identifier and
# ║           title deduplication).
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import csv

from lappato_mcb.engine.harvest import HarvestState, canonical_paper_id
from lappato_mcb.engine.metrics import CycleMetrics, MetaLogWriter, meta_log_columns

# ******************************************************************************
# ** METRICS
# ******************************************************************************


def test_first_paper_is_recorded_once():
    m = CycleMetrics(cycle=1, ts_started_iso="2026-01-01T00:00:00")
    m.mark_first_paper()
    first = m.first_paper_seconds
    m.mark_first_paper()
    assert m.first_paper_seconds == first


def test_per_source_columns_follow_source_names():
    m = CycleMetrics(cycle=1, ts_started_iso="t")
    m.add_source_hits("arXiv", 3)
    m.add_source_hits("MyRepo", 5)
    m.add_source_error("MyRepo")
    row = m.finalise()
    assert row["n_arxiv_hits_raw"] == 3
    assert row["n_myrepo_hits_raw"] == 5 and row["n_myrepo_errors"] == 1
    assert row["wall_seconds"] >= 0


def test_meta_log_header_written_once(tmp_path):
    path = tmp_path / "meta.csv"
    writer = MetaLogWriter(path, ["arXiv"])
    writer.append({"cycle": 1})
    writer.append({"cycle": 2})
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(meta_log_columns(["arXiv"])) and len(lines) == 3


def test_meta_log_of_an_older_version_gains_the_new_columns(tmp_path):
    path = tmp_path / "meta.csv"
    MetaLogWriter(path, ["arXiv"]).append({"cycle": 1, "n_arxiv_hits_raw": 2})
    MetaLogWriter(path, ["arXiv", "OpenAlex"]).append({"cycle": 2, "n_openalex_hits_raw": 9})
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    new = [c for c in meta_log_columns(["arXiv", "OpenAlex"]) if c not in meta_log_columns(["arXiv"])]
    assert list(rows[0]) == [*meta_log_columns(["arXiv"]), *new]
    assert [r["cycle"] for r in rows] == ["1", "2"]
    assert rows[0]["n_arxiv_hits_raw"] == "2" and rows[0]["n_openalex_hits_raw"] == ""
    assert rows[1]["n_openalex_hits_raw"] == "9"
    assert not (tmp_path / "meta.csv.tmp").exists()


# ******************************************************************************
# ** HARVEST STATE
# ******************************************************************************


def test_canonical_id_normalises_doi_forms():
    assert canonical_paper_id({"id": "https://doi.org/10.21105/joss.03733"}) == "10.21105/joss.03733"
    assert canonical_paper_id({"id": "doi:10.21105/JOSS.03733/"}) == "10.21105/joss.03733"


def test_admit_blocks_ids_then_titles():
    state, m = HarvestState(tau=0.8), CycleMetrics(cycle=1, ts_started_iso="t")
    assert state.admit("arXiv", {"id": "a", "title": "Alpha beta gamma delta"}, m)
    assert not state.admit("arXiv", {"id": "a", "title": "Other"}, m)
    assert not state.admit("Crossref", {"id": "b", "title": "Alpha beta gamma delta!"}, m)
    assert not state.admit("arXiv", {"id": "", "title": "No id"}, m)
    assert (m.n_id_dedup_blocked, m.n_fp_dedup_blocked) == (2, 1)


def test_seed_registers_previous_rows_by_weakness():
    state = HarvestState(tau=0.8)
    prior = state.seed([
        {"weakness": "w", "source": "Crossref", "id": "10.21105/joss.03733", "title": "Toolbox"},
        {"source": "arXiv", "id": "ignored-no-weakness"},
    ])
    assert set(prior) == {"w"}
    m = CycleMetrics(cycle=1, ts_started_iso="t")
    assert not state.admit("JOSS", {"id": "https://doi.org/10.21105/joss.03733", "title": "x"}, m)
    assert m.n_id_dedup_blocked == 1


# ******************************************************************************
# ** CROSS-SOURCE IDENTITY AND RETRACTION SCREENING
# ******************************************************************************


def test_openalex_and_crossref_copies_of_one_doi_are_one_paper():
    state, m = HarvestState(tau=0.8), CycleMetrics(cycle=1, ts_started_iso="t")
    assert state.admit("OpenAlex", {"id": "https://openalex.org/W1", "doi": "10.1/x", "title": "First wording"}, m)
    assert not state.admit("Crossref", {"id": "10.1/X", "doi": "10.1/x", "title": "Second wording"}, m)
    assert state.admit("arXiv", {"id": "http://arxiv.org/abs/2401.1v1", "title": "A"}, m)
    assert not state.admit("OpenAlex", {"id": "https://openalex.org/W2",
                                        "doi": "10.48550/arxiv.2401.1", "title": "B"}, m)
    assert m.n_id_dedup_blocked == 2


def test_retracted_and_notice_hits_are_dropped_by_default():
    state, m = HarvestState(tau=0.8), CycleMetrics(cycle=1, ts_started_iso="t")
    assert not state.admit("Crossref", {"id": "10.1/r", "title": "R", "retracted": True}, m)
    assert not state.admit("Crossref", {"id": "10.1/n", "title": "N", "retraction_notice_for": "10.1/r"}, m)
    assert m.n_retracted_blocked == 2 and m.finalise()["n_retracted_blocked"] == 2


def test_flag_keeps_markers_and_keep_removes_them():
    m = CycleMetrics(cycle=1, ts_started_iso="t")
    flagged = {"id": "a", "title": "A", "retracted": True, "retraction_source": "openalex"}
    assert HarvestState(tau=0.8, retracted="flag").admit("OpenAlex", flagged, m)
    assert flagged["retracted"] is True
    kept = {"id": "b", "title": "B", "retracted": True, "retraction_source": "openalex"}
    assert HarvestState(tau=0.8, retracted="keep").admit("OpenAlex", kept, m)
    assert "retracted" not in kept and "retraction_source" not in kept
    assert m.n_retracted_blocked == 0


def test_meta_log_lists_the_retraction_column():
    assert "n_retracted_blocked" in meta_log_columns(["arXiv"])
