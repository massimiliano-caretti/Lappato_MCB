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
    assert ph._small_minority_class(p) is False
    assert ph._imbalance_summary(p) == {"rows": 2, "imbalance_ratio": 1.0,
                                        "imbalance_ratio_by_split": {"train": 1.0, "test": 1.0}}
    assert ph._small_minority_class_summary(p)["min_class_count"] == 1000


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
    assert ph._external_test_calibration_drop(p) is None   # not comparable: insufficient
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


# ******************************************************************************
# ** CALIBRATION: ECE, NOT BRIER ALONE; RELIABILITY CURVE
# ******************************************************************************


def _status(domain, folder, files):
    from lappato_mcb import manifests
    from lappato_mcb.detection import detect
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    return {d.weakness: d for d in detect(manifests.get(domain)[0], folder)}


def test_brier_alone_is_not_miscalibration(tmp_path):
    # 2.1: Brier 0.25 with ECE 0 fired probability_calibration
    d = _status("tabular_generic", tmp_path, {"tabular_calibration.csv": "brier,ece\n0.25,0\n"})
    assert d["probability_calibration"].status == "passed"
    d = _status("tabular_generic", tmp_path, {"tabular_calibration.csv": "brier\n0.25\n"})
    assert d["probability_calibration"].status == "insufficient"
    d = _status("tabular_generic", tmp_path, {"tabular_calibration.csv": "brier,ece\n0.05,0.08\n"})
    assert d["probability_calibration"].status == "detected"


def test_subgroup_calibration_gap_needs_ece(tmp_path):
    d = _status("fairness", tmp_path, {"fairness_calibration.csv": "group,brier\na,0.05\nb,0.30\n"})
    assert d["subgroup_calibration_gap"].status == "invalid_input"   # 2.1 read Brier as ECE
    d = _status("fairness", tmp_path, {"fairness_calibration.csv": "group,ece\na,0.01\nb,0.12\n"})
    assert d["subgroup_calibration_gap"].status == "detected"


def test_wilson_interval_reference_values():
    from lappato_mcb.foundation.stats import wilson_interval
    lo, hi = wilson_interval(8, 10)
    assert (round(lo, 4), round(hi, 4)) == (0.4902, 0.9433)
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and round(hi, 4) == 0.2775


def test_murphy_identity_on_binned_forecast():
    from lappato_mcb.foundation.stats import reliability_decomposition
    bins = [(40, 0.1, 0.15), (30, 0.5, 0.40), (30, 0.9, 0.80)]
    d = reliability_decomposition(bins)
    total = sum(n for n, _, _ in bins)
    direct = sum(n * (o * (1 - c) ** 2 + (1 - o) * c ** 2) for n, c, o in bins) / total
    assert abs(d["brier_binned"] - direct) < 1e-12
    assert abs(d["ece"] - (40 * 0.05 + 30 * 0.10 + 30 * 0.10) / 100) < 1e-12


def test_bin_gap_summary_reports_the_curve(tmp_path):
    p = _csv(tmp_path, "pipeline_reliability_diagram.csv",
             "bin_lo,bin_hi,count,mean_confidence,accuracy\n0.0,0.5,200,0.30,0.31\n0.5,1.0,200,0.90,0.70\n")
    s = ph._calibration_bin_gap_summary(p)
    assert s["n_bins"] == 2 and len(s["bins"]) == 2
    assert s["bins"][0]["confidence_outside_ci"] is False
    assert s["bins"][1]["confidence_outside_ci"] is True
    assert s["bins_outside_ci"] == 1
    assert abs(s["ece"] - 0.105) < 1e-9


# ******************************************************************************
# ** DECISION THRESHOLD: GAIN OVER THE CURRENT THRESHOLD, TIES
# ******************************************************************************


def _predictions(tmp_path, pairs):
    lines = ["item_id,y_true,p_positive"] + [f"i{k},{y},{p}" for k, (y, p) in enumerate(pairs)]
    return _csv(tmp_path, "pipeline_predictions_with_probs.csv", "\n".join(lines) + "\n")


def test_perfect_classifier_is_not_told_to_move(tmp_path):
    # 2.1: best threshold 0.15 (first of the J = 1 plateau), distance 0.35, fired
    p = _predictions(tmp_path, [(1, 0.95)] * 50 + [(0, 0.05)] * 50)
    assert ph._decision_threshold_suboptimal(p) is False
    s = ph._decision_threshold_summary(p)
    assert s["best_threshold"] == 0.5 and s["youden_j_gain"] == 0.0


def test_shifted_scores_fire_with_a_gain(tmp_path):
    # positives score 0.35-0.45: at 0.5 they are all missed, at 0.30 all caught
    p = _predictions(tmp_path, [(1, 0.40)] * 40 + [(0, 0.10)] * 40)
    assert ph._decision_threshold_suboptimal(p) is True
    s = ph._decision_threshold_summary(p)
    assert s["youden_j_at_current"] == 0.0 and s["best_youden_j"] == 1.0
    assert s["best_threshold"] == 0.4      # the J = 1 threshold closest to 0.5


# ******************************************************************************
# ** DRIFT: NOT ON LAPPATO'S OWN FILES; KS WITH SAMPLE SIZES
# ******************************************************************************


def test_cross_cycle_drift_ignores_the_meta_log(tmp_path):
    # 2.1: the meta-log's n_papers_kept series (slope 9.97, p 0.0) fired cross_cycle_drift
    meta = "cycle,ts_started_iso,wall_seconds,n_active_weaknesses,n_papers_kept\n" + "".join(
        f"{c},2026-01-01T00:00:{c:02d},1.0,3,{10 * c}\n" for c in range(1, 13))
    d = _status("pipeline_health", tmp_path, {"pipeline_health_lappato_mcb_meta.csv": meta})
    assert d["cross_cycle_drift"].status == "absent"   # it reads pipeline_metric_history.csv
    history = "cycle,primary_metric\n" + "".join(f"{c},{0.90 - 0.02 * c}\n" for c in range(12))
    d = _status("pipeline_health", tmp_path, {"pipeline_metric_history.csv": history})
    assert d["cross_cycle_drift"].status == "detected"


def test_lappato_outputs_are_never_evidence(tmp_path):
    from lappato_mcb.detection import detect
    (tmp_path / "x_lappato_mcb_meta.csv").write_text("v\n1\n")
    rule = {"id": "w", "title": "w", "evidence": "x_lappato_mcb_meta.csv",
            "evidence_check": lambda p: True, "severity": "low", "queries": []}
    d = detect([rule], tmp_path)[0]
    assert d.status == "invalid_input" and "written by LAPPATO_MCB itself" in d.input_problems[0]


def test_ks_needs_significance_when_sizes_are_given(tmp_path):
    from lappato_mcb.manifests import tabular_generic as tg
    # 2.1: KS 0.15 fired whatever the sample size
    p = _csv(tmp_path, "tabular_drift.csv", "feature,ks,n_reference,n_current\nx,0.15,50,50\n")
    assert tg._drift_detected(p) is False                 # p ~ 0.64 with 50 vs 50
    p.write_text("feature,ks,n_reference,n_current\nx,0.15,5000,5000\n")
    assert tg._drift_detected(p) is True
    s = tg._drift_summary(p)
    assert s["ks_rows_with_p_value"] == 1 and s["min_ks_p_value"] < 1e-6
    p.write_text("feature,ks\nx,0.15\n")                  # no sizes: effect size only, as before
    assert tg._drift_detected(p) is True
    assert tg._drift_summary(p)["ks_significance"].startswith("not assessed")


def test_ks_p_value_reference():
    from lappato_mcb.foundation.stats import ks_two_sample_p
    # 1.36 / sqrt(n_e) is the classic 5% critical value of the asymptotic test
    ne = 2000 * 2000 / 4000
    p = ks_two_sample_p(1.36 / ne ** 0.5, 2000, 2000)
    assert 0.045 < p < 0.055


# ******************************************************************************
# ** SUBGROUPS, MULTIPLE TESTS AND SAMPLE SIZE PER SPLIT
# ******************************************************************************


def test_two_subgroup_keys_are_not_summed_together(tmp_path):
    # 200 items described twice (sex and site). 2.1 summed 400 items.
    p = _csv(tmp_path, "pipeline_subgroup_metrics.csv",
             "subgroup_key,subgroup_value,n,n_errors\n"
             "sex,F,100,10\nsex,M,100,10\nsite,A,100,2\nsite,B,100,18\n")
    out = ph._subgroup_disparity_summary(p)
    assert out["items_per_key"] == {"sex": 200, "site": 200}
    assert out["keys_cover_same_items"] is True
    assert out["n_tests"] == 4
    assert out["worst_subgroup"] == "site=B"
    assert out["worst_key_error_rate"] == 0.1
    assert out["worst_p_holm"] >= out["worst_p"]


def test_subgroup_aliases_are_read(tmp_path):
    p = _csv(tmp_path, "pipeline_subgroup_metrics.csv",
             "stratum,level,n,n_errors\nsite,A,100,2\nsite,B,100,18\n")
    assert ph._subgroup_disparity_summary(p)["worst_subgroup"] == "site=B"


def test_holm_removes_a_disparity_found_among_many_tests(tmp_path):
    # One subgroup at p = 0.004 among 20 (Holm 0.076): significant alone, not after Holm.
    lines = ["subgroup_key,subgroup_value,n,n_errors"]
    lines += [f"site,s{i},60,6" for i in range(19)] + ["site,s19,60,14"]
    p = _csv(tmp_path, "pipeline_subgroup_metrics.csv", "\n".join(lines) + "\n")
    out = ph._subgroup_disparity_summary(p)
    assert out["worst_subgroup"] == "site=s19" and out["worst_ratio"] >= 2.0
    assert out["worst_p"] < 0.05 <= out["worst_p_holm"]
    assert ph._subgroup_disparity_present(p) is False


def test_a_strong_disparity_survives_holm(tmp_path):
    lines = ["subgroup_key,subgroup_value,n,n_errors"]
    lines += [f"site,s{i},100,5" for i in range(9)] + ["site,s9,100,40"]
    p = _csv(tmp_path, "pipeline_subgroup_metrics.csv", "\n".join(lines) + "\n")
    assert ph._subgroup_disparity_present(p) is True
    assert ph._subgroup_disparity_summary(p)["flagged"] == ["site=s9"]


def test_minority_count_is_judged_per_split(tmp_path):
    p = _csv(tmp_path, "pipeline_class_counts.csv",
             "split,class,count\ntrain,A,4000\ntrain,B,3000\ntest,A,1000\ntest,B,60\n")
    assert ph._small_minority_class(p) is False          # totals 5000 / 3060
    assert ph._underpowered_cohort_present(p) is True    # test minority 60 < 100
    out = ph._underpowered_cohort_summary(p)
    assert out["smallest_split"] == "test"
    assert out["per_split"]["test"]["minority_count"] == 60
    assert out["per_split"]["test"]["shortfall"] == 40
    assert out["per_split"]["test"]["max_ci95_half_width"] == 0.1226
    entry = next(w for w in ph.MANIFEST if w["id"] == "underpowered_cohort")
    assert "80 %" not in entry["title"] + entry["transplant"] + entry["why_it_matters"]


def test_minority_per_split_needs_a_split_column(tmp_path):
    p = _csv(tmp_path, "pipeline_class_counts.csv", "class,count\nA,50\nB,40\n")
    assert ph._underpowered_cohort_present(p) is None
    assert ph._small_minority_class(p) is True


# ******************************************************************************
# ** UNCERTAINTY IN THE SUMMARIES
# ******************************************************************************


def test_seed_spread_reports_its_interval(tmp_path):
    p = _csv(tmp_path, "pipeline_cv_metrics.csv", "seed,auc\n1,0.80\n2,0.84\n3,0.88\n")
    out = ph._seed_variance_summary(p)
    assert out["metric"] == "auc" and out["metric_std"] == 0.04
    assert out["metric_std_ci95"] == (0.0208, 0.2514)
    assert "chi-square" in out["method"]


def test_label_disagreement_reports_counts_and_interval(tmp_path):
    p = _csv(tmp_path, "pipeline_label_noise.csv",
             "item,annotators_agree\n" + "".join(f"{i},{0 if i < 12 else 1}\n" for i in range(100)))
    out = ph._label_noise_summary(p)
    assert (out["items_disagree"], out["items_flagged"]) == (12, 100)
    low, high = out["disagreement_rate_ci95"]
    assert low < 0.12 < high
    q = _csv(tmp_path, "pipeline_label_noise.csv", "disagreement_rate\n0.2\n")
    assert "no interval" in ph._label_noise_summary(q)["method"]


def test_prevalence_gap_reports_difference_interval_and_effect_size(tmp_path):
    p = _csv(tmp_path, "pipeline_class_counts.csv",
             "split,class,count\ntrain,pos,30\ntrain,neg,70\ntest,pos,10\ntest,neg,90\n")
    gap = ph._prevalence_shift_summary(p)["largest_gap"]
    # Two classes: pos 0.3 vs 0.1 and neg 0.9 vs 0.7 tie; the first class in order is kept.
    assert gap["class"] == "neg" and gap["splits"] == ("test", "train")
    assert gap["difference"] == 0.2
    assert gap["difference_ci95"] == (0.09, 0.3058)
    assert gap["cohens_h"] == 0.5158


def test_drift_slope_reports_its_interval(tmp_path):
    p = _csv(tmp_path, "pipeline_metric_history.csv",
             "cycle,primary_metric\n0,0.0\n1,1.1\n2,1.9\n3,3.2\n4,3.9\n")
    assert ph._cross_cycle_drift_summary(p)["slope_ci95"] == (0.839603, 1.140397)
