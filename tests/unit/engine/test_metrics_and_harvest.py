# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/engine/test_metrics_and_harvest.py
# ║ FUNCTION  Per-cycle counters, the meta-log CSV writer, paper identifiers
# ║           and the two-gate harvest deduplication state.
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


def test_meta_log_header_written_once_and_kept(tmp_path):
    path = tmp_path / "meta.csv"
    MetaLogWriter(path, ["arXiv"]).append({"cycle": 1, "n_arxiv_hits_raw": 2})
    MetaLogWriter(path, ["arXiv", "OpenAlex"]).append({"cycle": 2, "n_openalex_hits_raw": 9})
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert list(rows[0]) == meta_log_columns(["arXiv"])
    assert [r["cycle"] for r in rows] == ["1", "2"]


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
