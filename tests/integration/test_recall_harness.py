# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/integration/test_recall_harness.py
# ║ FUNCTION  Topic-matching semantics of examples/benchmarks/recall/
# ║           measure_recall.py against the bundled gold sets.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import pytest

from tests.support import load_example


@pytest.fixture(scope="module")
def harness():
    return load_example("benchmarks/recall/measure_recall.py")


def test_topic_found_requires_all_keywords(harness):
    topic = {"must_match_keywords": ["isotonic", "calibration"]}
    assert harness._topic_found(topic, ["isotonic regression for probability calibration"])
    assert not harness._topic_found(topic, ["temperature scaling for calibration"])


def test_evaluate_domain_counts_only_active_weaknesses(harness):
    papers = [{"weakness": "low_calibration",
               "title": "Isotonic regression for probability calibration",
               "abstract": "Brier reliability decomposition"}]
    result = harness.evaluate_domain("wdbc", papers)
    active = [w for w in result["per_weakness"] if w["active"]]
    assert [w["weakness"] for w in active] == ["low_calibration"]
    assert active[0]["recall"] >= 0.50
    assert result["macro_recall"] >= 0.50
