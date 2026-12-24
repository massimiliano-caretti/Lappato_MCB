# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/capture/test_capture.py
# ║ FUNCTION  capture_evidence with plain Python lists: every written file is
# ║           schema-valid and read by its detectors, every other file names
# ║           what is missing, and the computed values are the expected ones.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import csv
import random

import pytest

from lappato_mcb import manifests
from lappato_mcb.capture import capture_evidence
from lappato_mcb.detection import detect
from lappato_mcb.validation import load_schema


def _read(path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture
def full(tmp_path):
    rng = random.Random(0)
    n = 600
    y = [int(rng.random() < 0.3) for _ in range(n)]
    p = [min(max(0.3 * v + 0.35 + rng.gauss(0, 0.2), 0.0), 1.0) for v in y]
    split = ["train"] * 300 + ["validation"] * 100 + ["test"] * 200
    X = [[rng.gauss(v, 1), 1.0, rng.choice("abc")] for v in y]
    report = capture_evidence(
        tmp_path, y_true=y, y_score=p, split=split, X=X, feature_names=["f1", "const", "cat"],
        groups={"sex": [rng.choice("FM") for _ in range(n)]}, cluster_ids=[f"p{i // 3}" for i in range(n)],
        cv_results={"test_roc_auc": [0.8, 0.82, 0.79], "test_accuracy": [0.7, 0.72, 0.71], "fit_time": [1, 1, 1]},
        search_results=[0.7, 0.71, 0.69, 0.8, 0.72], feature_importances={"f1": 0.9, "const": 0.0, "cat": 0.1},
        loss_history={"loss": [1.0, 0.8, 0.6], "val_auc": [0.7, 0.71, 0.71]}, metric_history=[0.8, 0.81, 0.79],
        annotations=[[1, 1], [1, 0], [0, 0, None]], threshold_selected_on="validation")
    return report, y, p, split


# ******************************************************************************
# ** EVERY FILE IS VALID, READ BY ITS DETECTORS, OR EXPLAINED
# ******************************************************************************


def test_all_files_written_are_valid_and_the_rest_explained(full):
    report = full[0]
    assert report.problems == {}
    assert len(report.written) == 21
    assert set(report.skipped) == {"fairness_calibration.csv"}
    every = set()
    for domain in ("pipeline_health", "tabular_generic", "fairness"):
        every |= set(load_schema(domain)["evidence_files"])
    assert set(report.written) | set(report.skipped) == every


def test_detectors_read_every_written_file(full):
    report = full[0]
    for domain in report.domains:
        manifest, _ = manifests.get(domain)
        for d in detect(manifest, report.checkpoints):
            if d.evidence and d.evidence in report.written:
                assert d.status in ("detected", "passed", "insufficient"), (d.weakness, d.status, d.input_problems)


def test_only_y_true_writes_class_files_and_explains_the_rest(tmp_path):
    report = capture_evidence(tmp_path, y_true=[0, 1, 1, 0, 1])
    assert set(report.written) == {"pipeline_class_counts.csv", "tabular_imbalance.csv"}
    assert "y_score" in report.skipped["pipeline_reliability_diagram.csv"]
    assert "X" in report.skipped["pipeline_feature_variance.csv"]


# ******************************************************************************
# ** VALUES
# ******************************************************************************


def test_prediction_files_use_the_evaluation_rows(full):
    report, y, p, split = full
    rows = _read(report.checkpoints / "pipeline_predictions_with_probs.csv")
    assert len(rows) == 200
    assert [int(r["y_true"]) for r in rows] == y[400:]
    assert [float(r["p_positive"]) for r in rows] == pytest.approx(p[400:])


def test_class_counts_per_split_and_imbalance_of_train(full):
    report, y, _, split = full
    rows = _read(report.checkpoints / "pipeline_class_counts.csv")
    got = {(r["split"], r["class"]): int(r["count"]) for r in rows}
    assert got[("train", "1")] == sum(y[:300])
    assert sum(got.values()) == 600
    imb = _read(report.checkpoints / "tabular_imbalance.csv")
    assert sum(int(r["support"]) for r in imb) == 300


def test_external_validation_has_cv_validation_and_test_but_not_train(full):
    rows = _read(full[0].checkpoints / "pipeline_external_validation.csv")
    assert [r["split"] for r in rows] == ["cv", "test", "validation"]
    assert float(rows[0]["auc"]) == pytest.approx((0.8 + 0.82 + 0.79) / 3)


def test_constant_feature_has_zero_variance_and_category_is_left_out(full):
    rows = _read(full[0].checkpoints / "pipeline_feature_variance.csv")
    assert {r["feature"]: float(r["variance"]) for r in rows}["const"] == 0.0
    assert "cat" not in {r["feature"] for r in rows}
    drift = {r["feature"]: r for r in _read(full[0].checkpoints / "tabular_drift.csv")}
    assert drift["cat"]["ks"] == "" and float(drift["f1"]["n_reference"]) == 300


def test_item_ids_drive_the_overlap(tmp_path):
    y = [0, 1] * 10
    split = ["train"] * 10 + ["test"] * 10
    ids = [f"a{i}" for i in range(10)] + [f"a{i}" for i in range(8, 18)]   # a8, a9 in both
    capture_evidence(tmp_path, y_true=y, split=split, item_ids=ids)
    rows = _read(tmp_path / "pipeline_split_overlap.csv")
    assert sorted(r["id"] for r in rows if r["train"] == "1" and r["test"] == "1") == ["a8", "a9"]


def test_identical_rows_are_found_without_ids(tmp_path):
    y = [0, 1, 0, 1]
    X = [[1, 2], [3, 4], [1, 2], [5, 6]]
    report = capture_evidence(tmp_path, y_true=y, split=["train", "train", "test", "test"], X=X)
    rows = _read(tmp_path / "pipeline_split_overlap.csv")
    assert sum(1 for r in rows if r["train"] == "1" and r["test"] == "1") == 1
    assert any("identical rows" in n for n in report.notes)


def test_multiclass_scores_in_class_order(tmp_path):
    y = ["a", "b", "c", "a"] * 10
    proba = [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.3, 0.4, 0.3]] * 10
    report = capture_evidence(tmp_path, y_true=y, y_score=proba, classes=["a", "b", "c"])
    assert "binary" in report.skipped["pipeline_predictions_with_probs.csv"]
    bins = _read(tmp_path / "pipeline_reliability_diagram.csv")
    assert sum(int(b["count"]) for b in bins) == 40
    calib = _read(tmp_path / "tabular_calibration.csv")[0]
    assert calib["brier"] == "" and float(calib["ece"]) >= 0


def test_string_labels_with_a_named_positive_class(tmp_path):
    y = ["benign", "malignant"] * 20
    p = [0.2, 0.9] * 20                         # probability of "malignant"
    capture_evidence(tmp_path, y_true=y, y_score=p, positive_label="malignant")
    rows = _read(tmp_path / "pipeline_predictions_with_probs.csv")
    assert [r["y_true"] for r in rows[:2]] == ["0", "1"]


def test_fairness_needs_a_named_attribute_when_there_are_several_keys(tmp_path):
    y = [0, 1] * 100
    p = [0.3, 0.7] * 100
    report = capture_evidence(tmp_path, y_true=y, y_score=p,
                              groups={"sex": ["F", "M"] * 100, "site": ["A"] * 100 + ["B"] * 100})
    assert "sensitive_attribute" in report.skipped["fairness_subgroups.csv"]
    assert "pipeline_subgroup_metrics.csv" in report.written


# ******************************************************************************
# ** REFUSALS
# ******************************************************************************


@pytest.mark.parametrize("kwargs, message", [
    ({"y_true": [0, 1], "y_score": [0.2, 1.7]}, "probabilities"),
    ({"y_true": [0, 1, 1], "y_score": [0.2, 0.8]}, "y_score has 2 values"),
    ({"y_true": [0, 1], "split": ["train", "train"]}, "no evaluation split"),
    ({"y_true": [0, 2], "classes": [0, 1]}, "not among classes"),
    ({}, "give y_true"),
])
def test_refusals(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        capture_evidence(tmp_path, **kwargs)


def test_files_are_replaced_atomically(tmp_path):
    capture_evidence(tmp_path, y_true=[0, 1, 1])
    capture_evidence(tmp_path, y_true=[0, 1])
    assert sum(int(r["count"]) for r in _read(tmp_path / "pipeline_class_counts.csv")) == 2
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]


def test_files_get_the_usual_permissions(tmp_path):
    import os
    import stat
    capture_evidence(tmp_path, y_true=[0, 1])
    mode = stat.S_IMODE((tmp_path / "pipeline_class_counts.csv").stat().st_mode)
    umask = os.umask(0)
    os.umask(umask)
    assert mode == 0o666 & ~umask
