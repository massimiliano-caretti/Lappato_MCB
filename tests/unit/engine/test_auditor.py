# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/engine/test_auditor.py
# ║ FUNCTION  One audit cycle end to end with a scripted source backend:
# ║           cards, papers, meta-log, deduplication, stage switches, offline
# ║           replay, constructor overrides, daemon start/stop.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio
import csv
import json
import time

import pytest

from lappato_mcb import LAPPATO_MCB
from lappato_mcb.engine.artefacts import iter_jsonl, read_latest_cards
from lappato_mcb.foundation.errors import ConfigurationError, InvalidArgumentError
from lappato_mcb.retrieval.corpus import CorpusCache
from lappato_mcb.retrieval.scoring import ScoreWeights
from tests.support import FakeGateway, simple_manifest

QUERY = "calibration probabilistic classifier"
PAPER = {"id": "p1", "title": "Isotonic calibration of probabilistic classifiers",
         "abstract": "calibration", "year": "2025", "url": "https://example.test/p1"}


@pytest.fixture
def project(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "calibration.csv").write_text("brier\n0.18\n", encoding="utf-8")
    return tmp_path


def _auditor(root, gateway=None, **kw):
    return LAPPATO_MCB(root, manifest=simple_manifest(), run_tag="t",
                       gateway=gateway or FakeGateway({("arXiv", QUERY): [PAPER]}), **kw)


# ******************************************************************************
# ** ONE CYCLE
# ******************************************************************************


def test_cycle_report_and_files(project):
    lap = _auditor(project)
    report = lap.run_once()
    assert report.cycle == 1
    assert report.active_weaknesses == ["low_calibration"]
    (card,) = report.cards
    assert card["severity"] == "high"
    assert card["evidence_summary"] == {"mean_brier": 0.18}
    assert card["n_papers_kept"] == 1
    assert card["harvest_complete"] is True
    assert card["top_papers"][0]["score"] > 0
    a = lap.artefacts
    assert [r["id"] for r in iter_jsonl(a.papers_jsonl)] == ["p1"]
    latest = read_latest_cards(a)
    assert [c["weakness"] for c in latest["cards"]] == ["low_calibration"]
    assert "Poor calibration" in a.log.read_text(encoding="utf-8")
    (row,) = csv.DictReader(a.meta_log.open(encoding="utf-8"))
    assert row["n_arxiv_hits_raw"] == "1" and row["n_papers_kept"] == "1"
    json.dumps(report.to_dict())


EXPANSION_SOURCES = {"OpenAlexSemantic", "OpenAlexCitations"}


def _keyword_calls(gw):
    """Requests of the keyword pass (the expansion pass follows it)."""
    return [(src, q) for src, q in gw.calls if src not in EXPANSION_SOURCES]


def test_general_sources_are_queried_in_configuration_order(project):
    gw = FakeGateway()
    _auditor(project, gw).run_once()
    assert [src for src, _ in _keyword_calls(gw)] == ["arXiv", "OpenAlex", "Crossref"]
    assert [src for src, _ in gw.calls][:3] == ["arXiv", "OpenAlex", "Crossref"]


def test_weakness_can_restrict_its_sources(project):
    manifest = simple_manifest()
    manifest[0]["sources"] = ["JOSS"]
    gw = FakeGateway()
    LAPPATO_MCB(project, manifest=manifest, run_tag="t", gateway=gw).run_once()
    assert _keyword_calls(gw) == [("JOSS", QUERY)]


def test_inactive_weakness_produces_no_requests(tmp_path):
    gw = FakeGateway()
    report = _auditor(tmp_path, gw).run_once()
    assert report.active_weaknesses == [] and report.cards == [] and gw.calls == []


def test_query_template_uses_context_file(project):
    (project / "checkpoints" / "lappato_context.json").write_text(
        json.dumps({"model_family": "LightGBM", "domain": "clinical"}))
    manifest = simple_manifest(queries=["Brier calibration {model_family} {domain} {missing}"])
    gw = FakeGateway()
    report = LAPPATO_MCB(project, manifest=manifest, run_tag="t", gateway=gw).run_once()
    assert report.cards[0]["queries"] == ["Brier calibration LightGBM clinical"]


def test_failed_source_is_counted_not_raised(project):
    gw = FakeGateway({("OpenAlex", QUERY): [PAPER]}, errors={("arXiv", QUERY)})
    report = _auditor(project, gw).run_once()
    assert report.metrics["n_arxiv_errors"] == 1
    assert report.cards[0]["n_papers_kept"] == 1


# ******************************************************************************
# ** DEDUPLICATION ACROSS SOURCES, CYCLES AND PROCESSES
# ******************************************************************************


def test_same_paper_from_two_sources_is_kept_once(project):
    doi_a = {**PAPER, "id": "https://doi.org/10.1/abc"}
    doi_b = {**PAPER, "id": "10.1/ABC", "title": "Different wording entirely"}
    gw = FakeGateway({("arXiv", QUERY): [doi_a], ("Crossref", QUERY): [doi_b]})
    report = _auditor(project, gw).run_once()
    assert report.metrics["n_papers_kept"] == 1
    assert report.metrics["n_id_dedup_blocked"] == 1


RETRACTED = {"id": "10.9/ret", "doi": "10.9/ret", "title": "Isotonic calibration of probabilistic classifiers",
             "year": "2020", "retracted": True, "retraction_source": "crossref:retraction-watch"}


@pytest.mark.parametrize("copy_first", [True, False])
def test_copies_of_a_retracted_work_are_dropped_whatever_the_order(project, copy_first):
    copy = {**PAPER, "id": "2401.00001", "url": "https://arxiv.org/abs/2401.00001"}
    first, second = ("arXiv", "Crossref") if copy_first else ("Crossref", "arXiv")
    answers = {(first, QUERY): [copy if first == "arXiv" else RETRACTED],
               (second, QUERY): [RETRACTED if second == "Crossref" else copy]}
    report = _auditor(project, FakeGateway(answers)).run_once()
    assert report.metrics["n_papers_kept"] == 0
    assert report.metrics["n_retracted_blocked"] == 2


def test_flag_policy_marks_a_late_copy(project):
    copy = {**PAPER, "id": "2401.00001"}
    gw = FakeGateway({("arXiv", QUERY): [copy], ("Crossref", QUERY): [RETRACTED]})
    lap = _auditor(project, gw, settings=_flag_settings())
    report = lap.run_once()
    rows = list(iter_jsonl(lap.artefacts.papers_jsonl))
    assert report.metrics["n_papers_kept"] == 1  # the flagged twin is then a title duplicate
    (marked,) = rows
    assert marked["retracted"] is True and marked["retraction_source"] == "copy:crossref:retraction-watch"


def _flag_settings():
    from lappato_mcb.foundation.settings import load_settings
    return load_settings(environ={}).with_overrides({"screening": {"retracted": "flag"}})


def test_second_cycle_keeps_nothing_new(project):
    lap = _auditor(project)
    lap.run_once()
    second = lap.run_once()
    assert second.cycle == 2 and second.metrics["n_papers_kept"] == 0


def test_existing_papers_file_seeds_a_new_process(project):
    _auditor(project).run_once()
    fresh = _auditor(project).run_once()
    assert fresh.metrics["n_papers_kept"] == 0
    assert fresh.metrics["n_id_dedup_blocked"] == 1


# ******************************************************************************
# ** STAGE SWITCHES
# ******************************************************************************


def test_search_stage_off_audits_without_requests(project):
    gw = FakeGateway({("arXiv", QUERY): [PAPER]})
    report = _auditor(project, gw, stages={"search": False}).run_once()
    assert gw.calls == []
    assert report.active_weaknesses == ["low_calibration"]
    assert report.metrics["n_queries_executed"] == 0


@pytest.mark.parametrize("stage, artefact", [
    ("write_log", "log"),
    ("write_papers", "papers_jsonl"),
    ("write_cards", "cards_jsonl"),
    ("write_meta_log", "meta_log"),
])
def test_write_stages_can_be_disabled(project, stage, artefact):
    lap = _auditor(project, stages={stage: False})
    lap.run_once()
    assert not getattr(lap.artefacts, artefact).exists()


def test_online_hits_feed_the_corpus_unless_disabled(project):
    _auditor(project).run_once()
    assert len(CorpusCache(project / "checkpoints" / "corpus.jsonl")) == 1
    other = project / "other"
    (other / "checkpoints").mkdir(parents=True)
    (other / "checkpoints" / "calibration.csv").write_text("brier\n0.2\n")
    _auditor(other, stages={"record_corpus": False}).run_once()
    assert not (other / "checkpoints" / "corpus.jsonl").exists()


def test_unknown_stage_is_rejected(project):
    with pytest.raises(ConfigurationError):
        _auditor(project, stages={"serach": False})


# ******************************************************************************
# ** OFFLINE REPLAY AND OVERRIDES
# ******************************************************************************


def test_offline_cycle_reads_corpus(project):
    corpus = project / "checkpoints" / "corpus.jsonl"
    CorpusCache(corpus).record({**PAPER, "source": "arXiv"})
    report = LAPPATO_MCB(project, manifest=simple_manifest(), run_tag="t",
                         offline=True, corpus_path=corpus).run_once()
    assert report.offline is True
    assert report.cards[0]["n_papers_kept"] == 1


def test_constructor_score_weights_are_applied(project):
    base = ScoreWeights.from_settings()
    heavy = ScoreWeights(**{**base.__dict__, "title_overlap": 100.0})
    report = _auditor(project, score_weights=heavy).run_once()
    assert report.cards[0]["top_papers"][0]["score"] > 90.0


def test_custom_manifest_requires_run_tag(tmp_path):
    with pytest.raises(InvalidArgumentError):
        LAPPATO_MCB(tmp_path, manifest=simple_manifest())


def test_default_manifest_comes_from_configuration(tmp_path):
    assert LAPPATO_MCB(tmp_path, offline=True).run_tag == "wdbc"


def test_async_cycle_inside_running_loop(project):
    async def main():
        return await _auditor(project).arun_once()

    assert asyncio.run(main()).cycle == 1


# ******************************************************************************
# ** DAEMON
# ******************************************************************************


def test_daemon_runs_cycles_and_stops(project):
    lap = _auditor(project, poll_interval=0.05)
    lap.start()
    deadline = time.monotonic() + 5
    while not lap.artefacts.meta_log.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    lap.stop(timeout=5)
    assert not lap.is_running()
    assert "stopped" in lap.artefacts.log.read_text(encoding="utf-8")


def test_daemon_survives_a_crashing_cycle(project):
    class Exploding(FakeGateway):
        async def fetch(self, source, query, max_results):
            raise RuntimeError("backend bug")

    lap = _auditor(project, Exploding(), poll_interval=0.05)
    lap.start()
    time.sleep(0.3)
    assert lap.is_running()
    lap.stop(timeout=5)
    assert "Cycle crashed" in lap.artefacts.log.read_text(encoding="utf-8")


def test_cycle_numbers_continue_across_processes(project):
    assert _auditor(project).run_once().cycle == 1
    second_process = _auditor(project)  # e.g. a later CLI, MCP or GUI audit
    assert second_process.run_once().cycle == 2
    with (project / "checkpoints" / "t_lappato_mcb_meta.csv").open(encoding="utf-8") as fh:
        assert [row["cycle"] for row in csv.DictReader(fh)] == ["1", "2"]
