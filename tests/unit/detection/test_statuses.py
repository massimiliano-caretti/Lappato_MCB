# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/detection/test_statuses.py
# ║ FUNCTION  Every detector outcome has its own status; cycle reports, cards
# ║           and the log keep detections apart from structural reminders.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import pytest

from lappato_mcb import LAPPATO_MCB
from lappato_mcb.detection import STATUSES, Detection, detect
from tests.support import FakeGateway

SPEC = {"columns": [{"name": "ece", "aliases": [], "type": "number", "required": True,
                     "minimum": 0, "maximum": 1}]}


def _weakness(wid: str, evidence: str | None, check=None) -> dict:
    return {"id": wid, "title": wid.replace("_", " "), "evidence": evidence,
            "evidence_check": check, "evidence_spec": SPEC if evidence else None,
            "severity": "medium" if evidence else "info", "queries": [f"query {wid}"]}


def _raise(path):
    raise RuntimeError("boom")


def _over(path):
    return float(path.read_text().split()[1]) > 0.05


MANIFEST = [
    _weakness("reminder_w", None),
    _weakness("absent_w", "absent.csv", _over),
    _weakness("invalid_w", "invalid.csv", _over),
    _weakness("insufficient_w", "empty.csv", _over),
    _weakness("blank_w", "blank.csv", _over),
    _weakness("error_w", "error.csv", _raise),
    _weakness("passed_w", "passed.csv", _over),
    _weakness("detected_w", "detected.csv", _over),
]
EXPECTED = {
    "reminder_w": "reminder", "absent_w": "absent", "invalid_w": "invalid_input",
    "insufficient_w": "insufficient", "blank_w": "insufficient", "error_w": "error",
    "passed_w": "passed", "detected_w": "detected",
}


@pytest.fixture
def checkpoints(tmp_path):
    c = tmp_path / "checkpoints"
    c.mkdir()
    (c / "invalid.csv").write_text("ece\n12\n")
    (c / "empty.csv").write_text("ece\n")
    (c / "blank.csv").write_text("ece\n\nnan\n")
    (c / "error.csv").write_text("ece\n0.2\n")
    (c / "passed.csv").write_text("ece\n0.01\n")
    (c / "detected.csv").write_text("ece\n0.2\n")
    return c


# ******************************************************************************
# ** STATUS OF EACH OUTCOME
# ******************************************************************************


def test_every_outcome_has_its_status(checkpoints):
    got = {d.weakness: d.status for d in detect(MANIFEST, checkpoints)}
    assert got == EXPECTED
    assert set(EXPECTED.values()) == set(STATUSES)


def test_only_detected_and_reminder_are_active(checkpoints):
    by_id = {d.weakness: d for d in detect(MANIFEST, checkpoints)}
    assert {w for w, d in by_id.items() if d.active} == {"reminder_w", "detected_w"}
    assert {w for w, d in by_id.items() if d.measured} == {"passed_w", "detected_w"}


def test_unknown_status_is_rejected():
    with pytest.raises(ValueError):
        Detection("w", "t", None, True, True, True, status="maybe")


# ******************************************************************************
# ** REPORT, CARDS AND LOG
# ******************************************************************************


def test_cycle_report_separates_detected_from_reminders(checkpoints):
    auditor = LAPPATO_MCB(checkpoints.parent, manifest=MANIFEST, run_tag="s", gateway=FakeGateway({}))
    report = auditor.run_once()
    assert report.detected == ["detected_w"]
    assert report.reminders == ["reminder_w"]
    assert sorted(report.active_weaknesses) == ["detected_w", "reminder_w"]
    assert sum(report.status_counts.values()) == len(MANIFEST)
    assert report.status_counts["insufficient"] == 2
    assert {c["weakness"]: c["status"] for c in report.cards} == {"reminder_w": "reminder", "detected_w": "detected"}
    data = report.to_dict()
    assert data["detected"] == ["detected_w"] and data["status_counts"]["invalid_input"] == 1

    log = auditor.artefacts.log.read_text(encoding="utf-8")
    cycle = log[log.index("## Cycle"):]
    assert "detected: detected_w  ·  reminders: 1" in cycle
    detected_part, reminder_part = cycle.split("#### Structural reminders (not measured)")
    assert "### detected w" in detected_part and "### reminder w" not in detected_part
    assert "### reminder w" in reminder_part and "not measured" in reminder_part
    assert "1 detected, 1 passed, 1 evidence absent, 1 invalid input, 2 insufficient evidence" in cycle
