# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/integration/test_performance_harness.py
# ║ FUNCTION  Smoke test of examples/benchmarks/performance/measure_overheads.py
# ║           on tiny inputs: lanes beat the single-lane plan, spans and corpus
# ║           search report sane numbers.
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
