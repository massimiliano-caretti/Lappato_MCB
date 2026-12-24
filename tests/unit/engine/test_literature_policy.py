# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/engine/test_literature_policy.py
# ║ FUNCTION  What the audit keeps from the literature: the query-coverage
# ║           gate, detected weaknesses served before reminders, the origin
# ║           of every paper row, the reminder search policy and the curated
# ║           method references.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import csv

import pytest

from lappato_mcb import LAPPATO_MCB, manifests
from lappato_mcb.engine.artefacts import iter_jsonl
from lappato_mcb.foundation.errors import ConfigurationError
from lappato_mcb.foundation.settings import get_settings
from lappato_mcb.manifests import method_references
from lappato_mcb.retrieval.scoring import query_coverage
from tests.support import FakeGateway, simple_manifest

QUERY = "calibration probabilistic classifier"
REMINDER_QUERY = "probabilistic classifier calibration audit"
ON_TOPIC = {"id": "p1", "title": "Isotonic calibration of a probabilistic classifier", "year": "2025"}
OFF_TOPIC = {"id": "p2", "title": "A benchmark generator for maze-navigating agents", "year": "2025"}


def _manifest():
    reminder = {"id": "calibration_reminder", "title": "Calibration not audited", "evidence": None,
                "queries": [REMINDER_QUERY], "transplant": "Audit calibration."}
    return [reminder, *simple_manifest()]  # the reminder comes first in manifest order


@pytest.fixture
def project(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "calibration.csv").write_text("brier\n0.18\n", encoding="utf-8")
    return tmp_path


def _run(root, answers, settings=None, cycles=1):
    gateway = FakeGateway(answers)
    auditor = LAPPATO_MCB(root, manifest=_manifest(), run_tag="t", gateway=gateway,
                          settings=settings or get_settings())
    reports = [auditor.run_once() for _ in range(cycles)]
    return reports, gateway


def _papers(root):
    return list(iter_jsonl(root / "checkpoints" / "t_lappato_mcb_papers.jsonl"))


# ******************************************************************************
# ** RELEVANCE GATE
# ******************************************************************************


def test_query_coverage_counts_title_and_abstract_tokens():
    s = get_settings()
    assert query_coverage(QUERY, ON_TOPIC, settings=s) == 1.0
    # Tokens are not stemmed: "classifiers" does not match "classifier".
    assert query_coverage(QUERY, {"title": "Calibrating probabilistic classifiers"}, settings=s) == 0.333
    assert query_coverage(QUERY, OFF_TOPIC, settings=s) == 0.0
    assert query_coverage(QUERY, {"title": "Calibration", "abstract": "a classifier"}, settings=s) == 0.667
    assert query_coverage("the of", OFF_TOPIC, settings=s) == 1.0  # no informative token


def test_off_query_hits_are_counted_not_kept(project):
    _run(project, {("arXiv", QUERY): [ON_TOPIC, OFF_TOPIC]})
    rows = _papers(project)
    assert [r["id"] for r in rows] == ["p1"]
    assert rows[0]["query_coverage"] == 1.0
    with (project / "checkpoints" / "t_lappato_mcb_meta.csv").open() as fh:
        meta = next(csv.DictReader(fh))
    assert meta["n_off_query_blocked"] == "1" and meta["n_papers_kept"] == "1"


def test_gate_off_keeps_every_hit(project):
    s = get_settings().with_overrides({"screening": {"min_query_coverage": 0.0}})
    _run(project, {("arXiv", QUERY): [ON_TOPIC, OFF_TOPIC]}, settings=s)
    assert [r["id"] for r in _papers(project)] == ["p1", "p2"]


def test_off_query_paper_stays_free_for_a_weakness_it_matches(project):
    # Off-query for the detected weakness, so not registered by deduplication there.
    shared = {"id": "p3", "title": "Calibration audit of probabilistic classifier outputs", "year": "2025"}
    _run(project, {("arXiv", "unrelated words entirely"): [shared], ("arXiv", REMINDER_QUERY): [shared]},
         settings=get_settings())
    assert [(r["id"], r["weakness"]) for r in _papers(project)] == [("p3", "calibration_reminder")]


def test_coverage_settings_are_checked():
    with pytest.raises(ConfigurationError):
        get_settings().with_overrides({"screening": {"min_query_coverage": 1.5}})
    with pytest.raises(ConfigurationError):
        get_settings().with_overrides({"engine": {"reminder_search": "sometimes"}})


# ******************************************************************************
# ** ORDER AND ORIGIN
# ******************************************************************************


def test_detected_weakness_gets_a_paper_both_queries_return(project):
    reports, gateway = _run(project, {("arXiv", QUERY): [ON_TOPIC], ("arXiv", REMINDER_QUERY): [ON_TOPIC]})
    rows = _papers(project)
    assert [(r["weakness"], r["origin"]) for r in rows] == [("low_calibration", "detected")]
    assert gateway.calls[0] == ("arXiv", QUERY)  # detected first, though listed second
    assert [c["weakness"] for c in reports[0].cards] == ["calibration_reminder", "low_calibration"]


def test_reminder_rows_carry_their_origin(project):
    _run(project, {("arXiv", REMINDER_QUERY): [ON_TOPIC]})
    assert [(r["weakness"], r["origin"]) for r in _papers(project)] == [("calibration_reminder", "reminder")]


# ******************************************************************************
# ** REMINDER SEARCH POLICY
# ******************************************************************************


def _reminder_calls(gateway):
    return [q for _, q in gateway.calls if q == REMINDER_QUERY]


def _cycles_searched(gateway, query, n_cycles_detected):
    """Cycles in which ``query`` was sent, given the detected query is sent every cycle."""
    per_cycle = sum(q == QUERY for _, q in gateway.calls) // n_cycles_detected
    return sum(q == query for _, q in gateway.calls) / per_cycle


def test_once_searches_a_reminder_until_one_complete_harvest(project):
    reports, gateway = _run(project, {("arXiv", REMINDER_QUERY): [ON_TOPIC]}, cycles=2)
    assert _cycles_searched(gateway, REMINDER_QUERY, 2) == 1  # detected: every cycle
    second = next(c for c in reports[1].cards if c["weakness"] == "calibration_reminder")
    assert second["searched"] is False and second["literature_from_cycle"] == 1
    assert [p["id"] for p in second["top_papers"]] == ["p1"]
    log = (project / "checkpoints" / "t_lappato_mcb_log.md").read_text()
    assert 'reminder_search = "once"' in log
    cards = list(iter_jsonl(project / "checkpoints" / "t_lappato_mcb_weakness_cards.jsonl"))
    assert [c["weakness"] for c in cards].count("calibration_reminder") == 1  # not rewritten


def test_once_holds_across_processes(project):
    _run(project, {("arXiv", REMINDER_QUERY): [ON_TOPIC]})
    _, gateway = _run(project, {("arXiv", REMINDER_QUERY): [ON_TOPIC]})
    assert _reminder_calls(gateway) == []


def test_once_retries_a_reminder_whose_search_returned_nothing(project):
    _, gateway = _run(project, {}, cycles=2)
    assert _cycles_searched(gateway, REMINDER_QUERY, 2) == 2


def test_always_and_never(project):
    always = get_settings().with_overrides({"engine": {"reminder_search": "always"}})
    _, gateway = _run(project, {("arXiv", REMINDER_QUERY): [ON_TOPIC]}, settings=always, cycles=2)
    assert _cycles_searched(gateway, REMINDER_QUERY, 2) == 2
    never = get_settings().with_overrides({"engine": {"reminder_search": "never"}})
    reports, gateway = _run(project, {("arXiv", REMINDER_QUERY): [ON_TOPIC]}, settings=never)
    assert _reminder_calls(gateway) == []
    card = next(c for c in reports[0].cards if c["weakness"] == "calibration_reminder")
    assert card["searched"] is False


# ******************************************************************************
# ** METHOD REFERENCES
# ******************************************************************************


def test_every_mapped_weakness_exists_and_every_publication_has_one_identifier():
    for (domain, weakness_id), refs in method_references.REFERENCES.items():
        assert weakness_id in {w["id"] for w in manifests.get(domain)[0]}, (domain, weakness_id)
        assert refs and all(key in method_references.PUBLICATIONS and supports for key, supports in refs)
    for key, pub in method_references.PUBLICATIONS.items():
        assert bool(pub.get("doi")) != bool(pub.get("arxiv")), key
        assert {"authors", "year", "title", "venue"} <= set(pub), key
    used = {key for refs in method_references.REFERENCES.values() for key, _ in refs}
    assert used == set(method_references.PUBLICATIONS)


def test_references_reach_the_manifest_the_card_and_the_log(tmp_path):
    manifest, _ = manifests.get("pipeline_health")
    entry = next(w for w in manifest if w["id"] == "train_test_overlap_detected")
    assert [r["doi"] for r in entry["method_references"]] == ["10.1016/j.patter.2023.100804",
                                                              "10.1145/2382577.2382579"]
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "calibration.csv").write_text("brier\n0.18\n", encoding="utf-8")
    weakness = simple_manifest()[0]
    weakness["method_references"] = method_references.references_for("tabular_generic",
                                                                      "probability_calibration")
    report = LAPPATO_MCB(tmp_path, manifest=[weakness], run_tag="t", gateway=FakeGateway()).run_once()
    assert report.cards[0]["method_references"][0]["doi"] == "10.1186/s12916-019-1466-7"
    log = (tmp_path / "checkpoints" / "t_lappato_mcb_log.md").read_text()
    assert "**Method references**" in log and "doi:10.1186/s12916-019-1466-7" in log


def test_only_the_three_reviewed_domains_have_references():
    domains = {d for d, _ in method_references.REFERENCES}
    assert domains == {"pipeline_health", "tabular_generic", "fairness"}
