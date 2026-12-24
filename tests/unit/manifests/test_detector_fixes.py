# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/manifests/test_detector_fixes.py
# ║ FUNCTION  Regression tests for the detector corrections of 2.2.0: each
# ║           observed wrong result next to a control of the opposite sign.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from lappato_mcb.manifests import pipeline_health as ph


def _csv(tmp_path, name: str, text: str):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


# ******************************************************************************
# ** CLASS COUNTS ARE SUMMED PER CLASS
# ******************************************************************************


def test_balanced_splits_are_not_imbalanced(tmp_path):
    # 2.1: ratio 9.0 (rows read as classes), minority 100, underpowered by 900.
    p = _csv(tmp_path, "pipeline_class_counts.csv",
             "split,class,count\ntrain,A,900\ntrain,B,900\ntest,A,100\ntest,B,100\n")
    assert ph._severe_imbalance(p) is False
    assert ph._underpowered_cohort_present(p) is False
    assert ph._imbalance_summary(p) == {"rows": 2, "imbalance_ratio": 1.0,
                                        "imbalance_ratio_by_split": {"train": 1.0, "test": 1.0}}
    assert ph._underpowered_cohort_summary(p)["minority_count"] == 1000


def test_imbalance_in_every_split_still_fires(tmp_path):
    p = _csv(tmp_path, "pipeline_class_counts.csv",
             "split,class,count\ntrain,A,900\ntrain,B,100\ntest,A,90\ntest,B,10\n")
    assert ph._severe_imbalance(p) is True
    assert ph._imbalance_summary(p)["imbalance_ratio"] == 9.0


def test_fold_rows_of_one_class_are_summed(tmp_path):
    p = _csv(tmp_path, "pipeline_class_counts.csv", "class,count\nA,90\nB,10\nA,90\nB,10\n")
    assert ph._small_minority_class_summary(p)["min_class_count"] == 20
    assert ph._cohort_size_summary(p)["total_units"] == 200


# ******************************************************************************
# ** ONE METRIC PER STATISTIC
# ******************************************************************************


def test_values_read_one_column(tmp_path):
    from lappato_mcb.manifests._common import column_used, spread, values
    # 2.1: each row took its first available name, mixing auc and f1 in one spread
    p = _csv(tmp_path, "m.csv", "group,auc,f1\na,0.90,\nb,,0.40\nc,0.88,\n")
    assert column_used(p, "auc", "accuracy", "f1") == "auc"
    assert values(p, "auc", "accuracy", "f1") == [0.90, 0.88]
    assert round(spread(p, "auc", "accuracy", "f1"), 4) == 0.02


def test_fairness_gap_is_not_a_mix_of_metrics(tmp_path):
    from lappato_mcb.manifests import fairness
    p = _csv(tmp_path, "fairness_subgroups.csv", "group,auc,f1\na,0.90,\nb,,0.40\nc,0.89,\n")
    assert fairness._subgroup_gap(p) is False          # 2.1: gap 0.50 (0.90 AUC vs 0.40 F1)
    p.write_text("group,auc\na,0.90\nb,0.70\n")
    assert fairness._subgroup_gap(p) is True


def test_external_drop_compares_one_metric(tmp_path):
    # 2.1: internal AUC 0.93 minus external accuracy 0.68 = "drop" 0.25
    p = _csv(tmp_path, "pipeline_external_validation.csv", "split,auc,accuracy\ncv,0.93,\nexternal,,0.68\n")
    assert ph._external_test_calibration_drop(p) is False
    summary = ph._external_test_summary(p)
    assert summary["comparable"] is False and summary["metric"] is None
    p.write_text("split,auc,accuracy\ncv,0.93,0.90\nexternal,0.70,0.68\n")
    assert ph._external_test_calibration_drop(p) is True
    assert ph._external_test_summary(p)["metric"] == "auc"


# ******************************************************************************
# ** DECLARED ALIASES ARE READ
# ******************************************************************************


def test_rmse_alias_is_read(tmp_path):
    from lappato_mcb.manifests import timeseries
    # 2.1: the schema accepted rmse but the detector read only mape (never fired)
    p = _csv(tmp_path, "timeseries_per_horizon.csv", "horizon,rmse\n1,1.0\n2,2.0\n")
    assert timeseries._horizon_degradation(p) is True
    assert timeseries._horizon_summary(p)["metric"] == "rmse"
    p.write_text("horizon,rmse\n1,1.0\n2,1.1\n")
    assert timeseries._horizon_degradation(p) is False


def test_confusion_uses_the_largest_share(tmp_path):
    from lappato_mcb.manifests import nlp
    p = _csv(tmp_path, "nlp_confusion_top.csv", "true,predicted,share\na,b,0.01\nc,d,0.20\n")
    assert nlp._confusion_top_high(p) is True          # 2.1 read only the first row
    p.write_text("true,predicted,share\na,b,0.01\nc,d,0.02\n")
    assert nlp._confusion_top_high(p) is False


# ******************************************************************************
# ** TRAIN/TEST OVERLAP DENOMINATORS
# ******************************************************************************


def test_overlap_share_is_over_the_test_set(tmp_path):
    lines = ["id,train,test"] + [f"tr{i},1,0" for i in range(95)] + [f"te{i},0,1" for i in range(19)] + ["both,1,1"]
    p = _csv(tmp_path, "pipeline_split_overlap.csv", "\n".join(lines) + "\n")
    s = ph._train_test_overlap_summary(p)
    assert (s["n_ids"], s["n_train"], s["n_test"], s["n_overlap"]) == (115, 96, 20, 1)
    assert s["overlap_share"] == 0.05                  # 2.1 reported 1/115
    assert s["overlap_share_of_all_ids"] == round(1 / 115, 4)
    assert ph._train_test_overlap_detected(p) is True
    p.write_text("id,train,test\na,1,0\nb,0,1\n")
    assert ph._train_test_overlap_detected(p) is False
