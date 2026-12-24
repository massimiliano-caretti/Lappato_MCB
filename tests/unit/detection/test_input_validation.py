# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/detection/test_input_validation.py
# ║ FUNCTION  Evidence files are validated before any detector reads them:
# ║           foreign files, missing columns, invalid values on any row,
# ║           ranges, booleans, required_any groups, the cycle log note.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import pytest

from lappato_mcb import LAPPATO_MCB, manifests
from lappato_mcb.detection import detect
from lappato_mcb.manifests import cybersecurity, econometrics
from lappato_mcb.manifests._common import f
from lappato_mcb.validation import input_problems, spec_for_evidence
from tests.support import FakeGateway


def _detections(domain: str, folder, files: dict[str, str]):
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    manifest, _ = manifests.get(domain)
    return {d.weakness: d for d in detect(manifest, folder)}


# ******************************************************************************
# ** FOREIGN FILES
# ******************************************************************************


@pytest.mark.parametrize("content", ["x,y\n1,2\n3,4\n", "x,y\n1,2\n"])
def test_foreign_csv_in_every_evidence_file_fires_nothing(tmp_path, content):
    # Before 2.2.0: 6 detectors fired on the two-row file, 7 on the one-row file
    # (of 155 evidence-gated; syndrome_composition is now a composite rule).
    fired, rejected, evidence_gated = [], 0, 0
    for domain, (manifest, _) in manifests.REGISTRY.items():
        folder = tmp_path / domain
        folder.mkdir()
        for w in manifest:
            if w.get("evidence"):
                (folder / w["evidence"]).write_text(content, encoding="utf-8")
        for d in detect(manifest, folder):
            if d.structural or d.composite:
                continue
            evidence_gated += 1
            rejected += bool(d.input_problems)
            if d.active:
                fired.append(f"{domain}.{d.weakness}")
    assert fired == []
    assert rejected == evidence_gated == 154


def test_valid_file_still_fires(tmp_path):
    out = _detections("tabular_generic", tmp_path, {"tabular_calibration.csv": "ece\n0.08\n"})
    assert out["probability_calibration"].active
    assert out["probability_calibration"].input_problems == []


# ******************************************************************************
# ** VALUES ON EVERY ROW
# ******************************************************************************


def test_invalid_value_after_the_fifth_row_is_found(tmp_path):
    # 2.1 sampled 5 rows for type checks (and only warned).
    text = "seed,balanced_accuracy\n" + "".join(f"{i},0.8\n" for i in range(6)) + "6,high\n"
    out = _detections("pipeline_health", tmp_path, {"pipeline_cv_metrics.csv": text})
    d = out["high_cross_seed_variance"]
    assert not d.active
    assert any("line 8" in p and "'high' is not a number" in p for p in d.input_problems)


def test_percentages_are_rejected_where_a_proportion_is_expected(tmp_path):
    text = "seed,accuracy,balanced_accuracy\n0,95,80\n1,94,82\n"
    out = _detections("pipeline_health", tmp_path, {"pipeline_cv_metrics.csv": text})
    assert not out["acc_BAC_gap_high"].active
    assert any("outside [0, 1]" in p for p in out["acc_BAC_gap_high"].input_problems)


def test_same_file_as_proportions_fires(tmp_path):
    text = "seed,accuracy,balanced_accuracy\n0,0.95,0.80\n1,0.94,0.82\n"
    out = _detections("pipeline_health", tmp_path, {"pipeline_cv_metrics.csv": text})
    assert out["acc_BAC_gap_high"].active


def test_infinite_value_is_rejected(tmp_path):
    out = _detections("tabular_generic", tmp_path, {"tabular_calibration.csv": "brier\ninf\n"})
    assert out["probability_calibration"].input_problems


def test_nan_counts_as_missing(tmp_path):
    out = _detections("tabular_generic", tmp_path, {"tabular_calibration.csv": "ece\nnan\n0.08\n"})
    assert out["probability_calibration"].input_problems == []
    assert out["probability_calibration"].active


def test_helper_skips_nan():
    assert f({"a": "nan", "b": "0.3"}, "a", "b") == 0.3
    assert f({"a": "NaN"}, "a") is None


def test_boolean_columns(tmp_path):
    spec = spec_for_evidence("neuro_artifact.csv")
    good, bad = tmp_path / "good.csv", tmp_path / "bad.csv"
    good.write_text("trial,blink\n1,true\n2,0\n3,yes\n")
    bad.write_text("trial,blink\n1,maybe\n")
    assert input_problems(good, spec) == []
    assert input_problems(bad, spec)


def test_required_any_group(tmp_path):
    spec = spec_for_evidence("tabular_calibration.csv")
    brier_only, neither = tmp_path / "a.csv", tmp_path / "b.csv"
    brier_only.write_text("brier\n0.1\n")
    neither.write_text("fold\n1\n")
    assert input_problems(brier_only, spec) == []
    assert input_problems(neither, spec) == ["missing required column(s): brier or ece"]


def test_missing_file_is_not_a_problem(tmp_path):
    assert input_problems(tmp_path / "absent.csv", spec_for_evidence("tabular_calibration.csv")) == []


# ******************************************************************************
# ** DETECTORS FIXED WHILE ALIGNING SCHEMAS
# ******************************************************************************


def test_parallel_trends_reads_pre_period_rows(tmp_path):
    p = tmp_path / "econ_parallel_trends.csv"
    # pre-period treated and control agree; the post period carries the effect
    p.write_text("period,treated,control\npre,1.00,1.01\npost,2.00,1.00\n")
    assert econometrics._parallel_trends_violation(p) is False  # 2.1 reported True
    p.write_text("period,treated,control\npre,1.50,1.00\npost,2.00,1.00\n")
    assert econometrics._parallel_trends_violation(p) is True
    assert input_problems(p, spec_for_evidence(p.name)) == []


def test_traffic_drift_file_that_matches_the_schema_can_fire(tmp_path):
    # 2.1's schema required a `threshold` column the detector never read.
    p = tmp_path / "cyber_drift.csv"
    p.write_text("window,alert_rate\nw1,0.01\nw2,0.05\n")
    assert input_problems(p, spec_for_evidence(p.name)) == []
    assert cybersecurity._drift_high(p) is True


# ******************************************************************************
# ** CYCLE LOG
# ******************************************************************************


def test_cycle_logs_rejected_file(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    (checkpoints / "tabular_calibration.csv").write_text("x,y\n1,2\n")
    manifest, tag = manifests.get("tabular_generic")
    auditor = LAPPATO_MCB(tmp_path, manifest=manifest, run_tag=tag, gateway=FakeGateway({}))
    report = auditor.run_once()
    assert "probability_calibration" not in report.active_weaknesses
    log = auditor.artefacts.log.read_text(encoding="utf-8")
    assert "Evidence file rejected" in log and "brier or ece" in log
