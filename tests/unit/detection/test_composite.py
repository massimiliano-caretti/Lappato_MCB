# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/detection/test_composite.py
# ║ FUNCTION  Composite rules run after the elementary ones, on the ids
# ║           detected from evidence in the same call (not on reminders).
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from lappato_mcb import manifests
from lappato_mcb.detection import detect, evaluate

# ******************************************************************************
# ** SHIPPED COMPOSITE: syndrome_composition
# ******************************************************************************


def _write(folder, files):
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")


TRIGGERS = {
    # small_minority_class
    "pipeline_class_counts.csv": "class,count\nA,10000\nB,5\n",
    # high_cross_seed_variance and acc_BAC_gap_high
    "pipeline_cv_metrics.csv": "seed,accuracy,balanced_accuracy\n0,0.95,0.60\n1,0.96,0.85\n2,0.94,0.62\n",
}


def test_syndrome_fires_on_detected_triggers(tmp_path):
    # Before 2.2.0 syndrome_composition read a set no production code filled: it never fired.
    _write(tmp_path, TRIGGERS)
    manifest, _ = manifests.get("pipeline_health")
    by_id = {d.weakness: d for d in detect(manifest, tmp_path)}
    for t in ("small_minority_class", "high_cross_seed_variance", "acc_BAC_gap_high"):
        assert by_id[t].status == "detected", t
    syndrome = by_id["syndrome_composition"]
    assert syndrome.composite and syndrome.status == "detected"
    assert "underpowered_imbalanced_clinical_cohort" in syndrome.evidence_summary["syndromes"]


def test_syndrome_passes_with_one_trigger(tmp_path):
    _write(tmp_path, {"pipeline_class_counts.csv": TRIGGERS["pipeline_class_counts.csv"]})
    manifest, _ = manifests.get("pipeline_health")
    by_id = {d.weakness: d for d in detect(manifest, tmp_path)}
    assert by_id["syndrome_composition"].status == "passed"


def test_composite_does_not_read_the_meta_log(tmp_path):
    (tmp_path / "pipeline_health_lappato_mcb_meta.csv").write_text("cycle,n_papers_kept\n1,5\n2,9\n")
    manifest, _ = manifests.get("pipeline_health")
    entry = next(w for w in manifest if w["id"] == "syndrome_composition")
    assert entry["evidence"] is None


# ******************************************************************************
# ** GENERIC COMPOSITE RULES
# ******************************************************************************


def _rule(wid, evidence=None, check=None, composite=None):
    return {"id": wid, "title": wid, "evidence": evidence, "evidence_check": check,
            "composite": composite, "severity": "medium", "queries": []}


def _both(detected):
    return {"a", "b"} <= detected, {"seen": sorted(detected)}


def test_composite_sees_later_rules_and_ignores_reminders(tmp_path):
    (tmp_path / "a.csv").write_text("v\n1\n")
    manifest = [
        _rule("combo", composite=_both),                    # listed before its triggers
        _rule("a", "a.csv", lambda p: True),
        _rule("b"),                                         # structural reminder, not a measurement
    ]
    by_id = {d.weakness: d for d in detect(manifest, tmp_path)}
    assert by_id["b"].status == "reminder"
    assert by_id["combo"].status == "passed"
    manifest[2] = _rule("b", "a.csv", lambda p: True)
    by_id = {d.weakness: d for d in detect(manifest, tmp_path)}
    assert by_id["combo"].status == "detected"
    assert by_id["combo"].evidence_summary == {"seen": ["a", "b"]}


def test_composite_alone_does_not_fire(tmp_path):
    assert evaluate(_rule("combo", composite=_both), tmp_path).status == "passed"


def test_composite_that_raises_is_an_error(tmp_path):
    def bad(detected):
        raise RuntimeError("boom")
    d = detect([_rule("combo", composite=bad)], tmp_path)[0]
    assert d.status == "error" and not d.active
