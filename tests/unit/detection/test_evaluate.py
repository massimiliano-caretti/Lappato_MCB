# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/detection/test_evaluate.py
# ║ FUNCTION  Evidence gating, severity grading and summaries of detectors,
# ║           including fail-closed behaviour of detectors that raise.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio

import pytest

from lappato_mcb.detection import adetect, detect
from lappato_mcb.detection.evaluate import evaluate, gate, grade


def _weakness(**kw):
    base = {"id": "w", "title": "W", "evidence": "e.csv",
            "evidence_check": lambda p: p.exists(), "queries": ["q"]}
    return {**base, **kw}


@pytest.fixture
def cp(tmp_path):
    (tmp_path / "e.csv").write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    return tmp_path


# ******************************************************************************
# ** GATING
# ******************************************************************************
def test_evidence_gated_weakness_fires_when_check_passes(cp):
    d = evaluate(_weakness(), cp)
    assert d.active and d.evidence_present and not d.structural
    assert d.evidence_summary == {"file": "e.csv", "present": True, "rows": 2, "columns": ["a", "b"]}


def test_missing_evidence_keeps_weakness_inactive(tmp_path):
    d = evaluate(_weakness(), tmp_path)
    assert not d.active and not d.evidence_present and d.severity == ""


def test_structural_weakness_is_always_active(tmp_path):
    d = evaluate(_weakness(evidence=None, evidence_check=None), tmp_path)
    assert d.active and d.structural and d.severity == "info"


def test_raising_detector_fails_closed_with_message(cp):
    def boom(_p):
        raise ValueError("bad csv")

    active, error = gate(_weakness(evidence_check=boom), cp)
    assert active is False and error == "ValueError: bad csv"
    assert evaluate(_weakness(evidence_check=boom), cp).error == "ValueError: bad csv"


@pytest.mark.parametrize("rule, expected", [
    ("HIGH", "high"),
    (lambda p: "critical", "critical"),
    ("catastrophic", "medium"),   # unknown grade -> fallback_evidence
    (None, "medium"),
])
# ******************************************************************************
# ** GRADING AND SUMMARIES
# ******************************************************************************
def test_grade_normalises_to_configured_levels(cp, rule, expected):
    assert grade(_weakness(severity=rule), cp) == expected


def test_grader_exception_uses_fallback(cp):
    def boom(_p):
        raise RuntimeError("x")

    assert grade(_weakness(severity=boom), cp) == "medium"


def test_summary_error_is_reported_not_raised(cp):
    def boom(_p):
        raise RuntimeError("x")

    assert evaluate(_weakness(evidence_summary=boom), cp).evidence_summary["summary_error"] is True


def test_detect_and_adetect_preserve_manifest_order(cp):
    manifest = [_weakness(id="a"), _weakness(id="b", evidence="absent.csv")]
    sync = detect(manifest, cp)
    asynchronous = asyncio.run(adetect(manifest, cp))
    assert [d.weakness for d in sync] == ["a", "b"]
    assert [d.to_dict() for d in sync] == [d.to_dict() for d in asynchronous]
