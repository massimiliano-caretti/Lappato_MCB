# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/engine/test_expansion.py
# ║ FUNCTION  The expansion pass of a cycle: semantic search and citation
# ║           chasing after the keyword pass, the relevance gate applied to
# ║           their hits, what the card and the meta-log record, the "once"
# ║           policy across cycles, and the opt-in semantic gate and reranker
# ║           with a tiny installed model.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import csv

import pytest

from lappato_mcb import LAPPATO_MCB
from lappato_mcb.engine import expansion as expand
from lappato_mcb.engine.artefacts import iter_jsonl
from lappato_mcb.foundation.errors import ConfigurationError
from lappato_mcb.foundation.settings import get_settings
from lappato_mcb.sources.scheduler import FetchRequest
from tests.support import FakeGateway, install_tiny_model, simple_manifest

QUERY = "calibration probabilistic classifier"
SEMANTIC = "Poor calibration. Decisions read the probabilities. Topics: calibration probabilistic classifier."
SEED = "doi:10.1/seed"
KEYWORD_PAPER = {"id": "p1", "doi": "10.1/seed", "title": "Isotonic calibration of probabilistic classifiers",
                 "abstract": "calibration", "year": "2025"}
NO_SHARED_WORDS = {"id": "s1", "title": "Reliability diagrams for neural networks", "year": "2024"}
CITING_ON_TOPIC = {"id": "c1", "title": "Calibration of a probabilistic classifier under shift", "year": "2023"}
CITING_OFF_TOPIC = {"id": "c2", "title": "Deep residual learning for image recognition", "year": "2016"}


def _manifest(**extra):
    weakness = simple_manifest()[0]
    weakness["why_it_matters"] = "Decisions read the probabilities"
    weakness.update(extra)
    return [weakness]


@pytest.fixture
def project(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "calibration.csv").write_text("brier\n0.18\n", encoding="utf-8")
    return tmp_path


def _answers():
    return {
        ("arXiv", QUERY): [KEYWORD_PAPER],
        ("OpenAlexSemantic", SEMANTIC): [NO_SHARED_WORDS],
        ("OpenAlexCitations", f"forward {SEED}"): [CITING_ON_TOPIC, CITING_OFF_TOPIC],
    }


def _auditor(root, gateway, settings=None, manifest=None):
    return LAPPATO_MCB(root, manifest=manifest or _manifest(), run_tag="t", gateway=gateway,
                       settings=settings or get_settings())


def _expansion_calls(gw):
    return [(s, q) for s, q in gw.calls if s in ("OpenAlexSemantic", "OpenAlexCitations")]


# ******************************************************************************
# ** PLANNING
# ******************************************************************************


def test_semantic_query_is_written_from_the_weakness_and_its_topics():
    weakness = {"title": "Poor calibration.", "why_it_matters": "It matters."}
    assert expand.semantic_query(weakness) == "Poor calibration. It matters."
    assert expand.semantic_query(weakness, ["isotonic calibration", " ", "brier score"]) == \
        "Poor calibration. It matters. Topics: isotonic calibration; brier score."
    assert expand.semantic_query({}, ["calibration"]) == "Topics: calibration."
    assert expand.semantic_query({}) == ""
    assert len(expand.semantic_query({"title": "x" * 3000})) == 1500


def test_seeds_put_curated_references_first_then_best_papers():
    s = get_settings()
    weakness = {"method_references": [{"doi": "10.9/ref"}, {"arxiv": "1706.04599"}, {"note": "no id"}]}
    papers = [{"id": "a", "doi": "10.1/low", "lappato_score": 0.2},
              {"id": "https://openalex.org/W7", "doi": "10.1/high", "lappato_score": 0.9},
              {"id": "no-identifier", "lappato_score": 0.95}]
    # with curated references, keyword papers are not seeds by default
    assert expand.seeds(weakness, papers, s) == ["doi:10.9/ref", "doi:10.48550/arxiv.1706.04599"]
    always = s.with_overrides({"expansion": {"papers_as_seeds": "always"}})
    assert expand.seeds(weakness, papers, always) == ["doi:10.9/ref", "doi:10.48550/arxiv.1706.04599", "W7"]
    assert expand.seeds({}, papers, s) == ["W7", "doi:10.1/low"]
    no_references = always.with_overrides({"expansion": {"seeds_from_references": False}})
    assert expand.seeds(weakness, papers, no_references) == ["W7", "doi:10.1/low"]


def test_requests_skip_what_earlier_cycles_completed():
    s = get_settings()
    weakness = {"title": "Poor calibration", "method_references": [{"doi": "10.9/ref"}]}
    requests, skipped, used = expand.requests_for(weakness, [], s, set(), queries=["calibration"])
    assert [(r.source, r.query) for r in requests] == [
        ("OpenAlexSemantic", "Poor calibration. Topics: calibration."),
        ("OpenAlexCitations", "forward doi:10.9/ref"),
        ("OpenAlexCitations", "backward doi:10.9/ref"),
        ("OpenAlexCitations", "related doi:10.9/ref"),
    ] and skipped == 0 and used == ["doi:10.9/ref"]
    done = {expand.request_key(requests[0]), expand.request_key(requests[2])}
    again, skipped, _ = expand.requests_for(weakness, [], s, done, queries=["calibration"])
    assert len(again) == 2 and skipped == 2
    always = s.with_overrides({"expansion": {"repeat": "always"}})
    assert len(expand.requests_for(weakness, [], always, done, queries=["calibration"])[0]) == 4
    assert expand.request_key(FetchRequest("A", "q", 1)) == "A|q"


# ******************************************************************************
# ** CYCLE
# ******************************************************************************


def test_expansion_runs_after_the_keyword_pass(project):
    gw = FakeGateway(_answers())
    _auditor(project, gw).run_once()
    first_expansion = next(i for i, (s, _) in enumerate(gw.calls) if s.startswith("OpenAlexS")
                           or s == "OpenAlexCitations")
    assert all(s in ("arXiv", "OpenAlex", "Crossref") for s, _ in gw.calls[:first_expansion])
    assert _expansion_calls(gw) == [("OpenAlexSemantic", SEMANTIC),
                                    ("OpenAlexCitations", f"forward {SEED}"),
                                    ("OpenAlexCitations", f"backward {SEED}"),
                                    ("OpenAlexCitations", f"related {SEED}")]


def test_expansion_hits_are_gated_and_recorded_with_how_they_were_found(project):
    report = _auditor(project, FakeGateway(_answers())).run_once()
    (card,) = report.cards
    rows = {r["id"]: r for r in iter_jsonl(project / "checkpoints" / "t_lappato_mcb_papers.jsonl")}
    # semantic search keeps what it returns (its coverage floor is 0); citations face the query gate
    assert set(rows) == {"p1", "s1", "c1"}
    assert {k: rows[k]["found_by"] for k in rows} == {"p1": "keyword", "s1": "semantic", "c1": "citation"}
    assert card["expansion"]["papers_kept"] == {"keyword": 1, "semantic": 1, "citation": 1}
    assert card["expansion"]["requests"] == 4 and card["expansion"]["answered"] == 4
    assert card["expansion"]["failed"] == 0 and card["expansion"]["seeds"] == [SEED]
    assert {p["found_by"] for p in card["top_papers"]} == {"keyword", "semantic", "citation"}
    assert card["relevance_gate"] == {"mode": "lexical", "min_query_coverage": 0.25}
    (row,) = csv.DictReader((project / "checkpoints" / "t_lappato_mcb_meta.csv").open())
    assert row["n_expansion_requests"] == "4" and row["n_expansion_kept"] == "2"
    assert row["n_credits_used"] == "0"


def test_once_policy_skips_completed_requests_and_retries_failed_ones(project):
    gw = FakeGateway(_answers(), errors={("OpenAlexCitations", f"related {SEED}")})
    auditor = _auditor(project, gw)
    first = auditor.run_once().cards[0]["expansion"]
    assert first["failed"] == 1 and len(first["completed"]) == 3
    gw.calls.clear()
    second = auditor.run_once().cards[0]["expansion"]
    assert _expansion_calls(gw) == [("OpenAlexCitations", f"related {SEED}")]
    # the seed came from a paper that cycle 2 deduplicates away: the card keeps it
    assert second["seeds"] == [SEED]
    assert second["skipped_as_done"] == 3 and second["failed"] == 1 and len(second["completed"]) == 3
    gw.errors.clear()
    gw.calls.clear()
    third = auditor.run_once().cards[0]["expansion"]
    assert _expansion_calls(gw) == [("OpenAlexCitations", f"related {SEED}")]
    assert third["failed"] == 0 and len(third["completed"]) == 4


def test_expansion_can_be_switched_off_per_method(project):
    gw = FakeGateway(_answers())
    off = get_settings().with_overrides({"expansion": {"enabled": False}})
    report = _auditor(project, gw, off).run_once()
    assert _expansion_calls(gw) == [] and "expansion" not in report.cards[0]
    gw = FakeGateway(_answers())
    no_citations = get_settings().with_overrides({"expansion": {"citations": False}})
    _auditor(project, gw, no_citations).run_once()
    assert _expansion_calls(gw) == [("OpenAlexSemantic", SEMANTIC)]


def test_reminders_are_not_expanded_by_default(project):
    reminder = {"id": "calibration_reminder", "title": "Calibration not audited", "evidence": None,
                "queries": [QUERY], "transplant": "Audit calibration."}
    gw = FakeGateway({})
    _auditor(project / "x", gw, manifest=[reminder]).run_once()
    assert gw.calls and _expansion_calls(gw) == []
    gw = FakeGateway({})
    every = get_settings().with_overrides({"expansion": {"weaknesses": "all"}})
    _auditor(project / "y", gw, every, manifest=[reminder]).run_once()
    assert _expansion_calls(gw) == [("OpenAlexSemantic", f"Calibration not audited. Topics: {QUERY}.")]


def test_failed_keyword_pass_skips_expansion_when_stopped(project):
    gw = FakeGateway(_answers())
    auditor = _auditor(project, gw)
    auditor._stop.set()
    auditor.run_once()
    assert _expansion_calls(gw) == []


# ******************************************************************************
# ** OPT-IN SEMANTIC GATE AND RERANKER
# ******************************************************************************


def test_semantic_gate_needs_an_installed_model(project):
    with pytest.raises(ConfigurationError, match="needs an installed embedding model"):
        _auditor(project, FakeGateway(), get_settings().with_overrides({"screening": {"gate": "semantic"}}))


def test_semantic_gate_keeps_papers_by_meaning(project, tmp_path, monkeypatch):
    settings = install_tiny_model(tmp_path, monkeypatch, screening={"gate": "semantic"},
                                  expansion={"enabled": False})
    paraphrase = {"id": "d1", "title": "Reliability diagram for neural classifiers", "year": "2024"}
    off = {"id": "d2", "title": "Soil erosion in alpine meadow", "abstract": "calibration", "year": "2024"}
    report = _auditor(project, FakeGateway({("arXiv", QUERY): [paraphrase, off]}), settings).run_once()
    (card,) = report.cards
    assert [p["title"] for p in card["top_papers"]] == [paraphrase["title"]]
    assert card["top_papers"][0]["semantic_similarity"] > 0.9
    gate = card["relevance_gate"]
    assert gate["mode"] == "semantic" and gate["min_similarity"] == 0.35
    assert "min_query_coverage" not in gate and gate["model"]["model_name"] == "tiny-test"


def test_both_gate_requires_shared_words_and_meaning(project, tmp_path, monkeypatch):
    settings = install_tiny_model(tmp_path, monkeypatch, screening={"gate": "both"},
                                  expansion={"enabled": False})
    paraphrase = {"id": "d1", "title": "Reliability diagram for neural classifiers", "year": "2024"}
    report = _auditor(project, FakeGateway({("arXiv", QUERY): [KEYWORD_PAPER, paraphrase]}), settings).run_once()
    assert [p["title"] for p in report.cards[0]["top_papers"]] == [KEYWORD_PAPER["title"]]


def test_installed_model_reranks_only_when_asked(project, tmp_path, monkeypatch):
    answers = {("arXiv", QUERY): [KEYWORD_PAPER]}
    plain = install_tiny_model(tmp_path, monkeypatch, expansion={"enabled": False})
    assert _auditor(project, FakeGateway(answers), plain).run_once().cards[0].get("reranker") is None
    asked = plain.with_overrides({"semantic": {"rerank": True}})
    (project / "checkpoints" / "t_lappato_mcb_papers.jsonl").unlink()
    block = _auditor(project, FakeGateway(answers), asked).run_once().cards[0]["reranker"]
    assert block["configured"] and block["blend_mode"] == "rrf" and block["model_name"] == "tiny-test"


def test_papers_found_by_meaning_stay_visible_below_the_top_list(project):
    answers = _answers()
    topics = ["boosting", "forests", "kernels", "networks", "medicine", "finance", "weather",
              "ecology", "genomics", "vision", "speech", "robotics"]
    papers = [dict(KEYWORD_PAPER, id=f"k{i}", doi=f"10.1/k{i}",
                   title=f"{t.title()}: calibration of a probabilistic classifier")
              for i, t in enumerate(topics)]
    for k, source in enumerate(("arXiv", "OpenAlex", "Crossref")):  # 5 results per request at most
        answers[(source, QUERY)] = papers[4 * k:4 * k + 4]
    # near-identical titles on purpose; a strict dedup threshold keeps all twelve
    settings = get_settings().with_overrides({"expansion": {"citations": False}, "dedup": {"jaccard_tau": 0.99}})
    report = _auditor(project, FakeGateway(answers), settings).run_once()
    (card,) = report.cards
    assert all(p["found_by"] == "keyword" for p in card["top_papers"])
    assert [p["title"] for p in card["expansion"]["semantic_papers"]] == [NO_SHARED_WORDS["title"]]
    log = (project / "checkpoints" / "t_lappato_mcb_log.md").read_text(encoding="utf-8")
    assert "**Found by meaning**" in log and NO_SHARED_WORDS["title"] in log
