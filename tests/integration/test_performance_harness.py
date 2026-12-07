# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/integration/test_performance_harness.py
# ║ FUNCTION  Smoke tests of the benchmark scripts on tiny inputs, without
# ║           network or downloads: lanes beat the single-lane plan, spans and
# ║           corpus search report sane numbers, ranking metrics are correct,
# ║           and the online harness keeps the 2.0 retry rule.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import pytest

from tests.support import load_example


@pytest.fixture(scope="module")
def harness():
    return load_example("benchmarks/performance/measure_overheads.py")


def test_lanes_are_faster_than_one_lane(harness):
    out = harness.scheduling(n_queries=2, latency=0.02, scale=0.0)
    assert out["requests"] == 2 * len(out["sources"])
    assert out["lanes_s"] < out["sequential_s"]


def test_tracing_and_corpus_report_positive_costs(harness):
    assert harness.tracing(200)["span_us_level_info"] > 0
    corpus = harness.corpus(n_rows=200, n_queries=5)
    assert corpus["rows"] == 200 and corpus["search_ms_median"] >= 0


# ******************************************************************************
# ** RETRIEVAL AND ONLINE-CYCLE HARNESSES (no download, no network)
# ******************************************************************************


@pytest.fixture(scope="module")
def ranking_harness():
    return load_example("benchmarks/retrieval/evaluate_corpus_ranking.py")


def test_ranking_metrics_on_hand_computed_cases(ranking_harness):
    assert ranking_harness.ndcg_at(["a", "b"], {"a"}) == pytest.approx(1.0)
    assert ranking_harness.ndcg_at(["x", "a"], {"a"}) == pytest.approx(1 / __import__("math").log2(3))
    assert ranking_harness.ndcg_at(["x"], set()) == 0.0
    assert ranking_harness.recall_at(["a", "x", "b"], {"a", "b", "c"}, k=2) == pytest.approx(1 / 3)


def test_ranking_evaluation_on_a_tiny_collection(ranking_harness, tmp_path):
    import json

    from lappato_mcb.retrieval.corpus import Ranking
    corpus = tmp_path / "c.jsonl"
    corpus.write_text("\n".join(json.dumps(r) for r in [
        {"id": "1", "title": "calibration of trees", "abstract": "isotonic"},
        {"id": "2", "title": "graph networks", "abstract": "message passing"},
    ]), encoding="utf-8")
    out = ranking_harness.evaluate(corpus, Ranking("bm25"), {"q": "isotonic calibration"}, {"q": {"1"}})
    assert out["ndcg@10"] == 1.0 and out["recall@100"] == 1.0 and out["n_rows"] == 2


def test_online_harness_reproduces_the_2_0_retry_rule():
    harness = load_example("benchmarks/performance/measure_online_cycle.py")
    from lappato_mcb import get_settings
    http = get_settings().http
    assert harness.legacy_retry(ValueError("bad JSON"), 1, http) == http.backoff_base_s
    assert harness.LegacyHttp(http).min_interval("api.crossref.org") == 0.0
