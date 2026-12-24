# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/manifests/test_controls.py
# ║ FUNCTION  Positive and negative control cases for every evidence detector
# ║           of the manifests labelled "reviewed": each case is one evidence
# ║           file, the outcome the detector must give, and why.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Control cases of the reviewed manifests (``manifests.REVIEWED``).

A positive case describes a pipeline with the defect and must be
``detected``; a negative case describes one without it and must be
``passed``; an insufficient case lacks what the detector needs and must be
``insufficient``. Negative cases include the inputs that fired by mistake
before 2.2.0 and 2.3.0. Each case runs through :func:`detect` on a folder
holding only its file, so schema validation applies as in a real audit.

A manifest may be labelled "reviewed" only when every detector that reads a
CSV has at least one positive and one negative case here
(``test_every_reviewed_detector_has_both_controls``).
"""
from __future__ import annotations

import pytest

from lappato_mcb import manifests
from lappato_mcb.detection import detect
from lappato_mcb.detection.evaluate import is_composite
from lappato_mcb.foundation.settings import get_settings

EXPECTED = {"positive": "detected", "negative": "passed", "insufficient": "insufficient"}


def _items(rows):
    """``item_id,group_id,y_true,y_pred`` rows: (group, n items, n errors)."""
    out, k = ["item_id,group_id,y_true,y_pred"], 0
    for group, n, errors in rows:
        for i in range(n):
            out.append(f"i{k},{group},1,{0 if i < errors else 1}")
            k += 1
    return "\n".join(out) + "\n"


def _probs(rows):
    """``item_id,y_true,p_positive`` rows: (y, p, how many)."""
    out, k = ["item_id,y_true,p_positive"], 0
    for y, p, n in rows:
        for _ in range(n):
            out.append(f"i{k},{y},{p}")
            k += 1
    return "\n".join(out) + "\n"


def _lines(header, values):
    return header + "\n" + "\n".join(values) + "\n"


# ******************************************************************************
# ** CASES
# ** domain -> weakness -> [(kind, file, content, why)]
# ******************************************************************************

CC = "pipeline_class_counts.csv"
CV = "pipeline_cv_metrics.csv"

CONTROLS: dict[str, dict[str, list[tuple[str, str, str, str]]]] = {
    "pipeline_health": {
        "small_minority_class": [
            ("positive", CC, "class,count\nA,500\nB,60\n", "60 minority cases, below 100 events"),
            ("negative", CC, "class,count\nA,500\nB,300\n", "300 minority cases"),
        ],
        "high_cross_seed_variance": [
            ("positive", CV, _lines("seed,balanced_accuracy", ["0,0.80", "1,0.88", "2,0.72", "3,0.85"]),
             "SD over seeds about 0.07"),
            ("negative", CV, _lines("seed,balanced_accuracy", ["0,0.85", "1,0.86", "2,0.84", "3,0.85"]),
             "SD over seeds about 0.008"),
        ],
        "single_split_used": [
            ("positive", CV, "seed,balanced_accuracy\n0,0.85\n", "one split reported"),
            ("negative", CV, _lines("seed,balanced_accuracy", ["0,0.85", "1,0.84", "2,0.86"]), "three seeds"),
        ],
        "acc_BAC_gap_high": [
            ("positive", CV, _lines("seed,accuracy,balanced_accuracy", ["0,0.95,0.70", "1,0.94,0.72"]),
             "accuracy hides a weak minority class"),
            ("negative", CV, _lines("seed,accuracy,balanced_accuracy", ["0,0.90,0.89", "1,0.91,0.90"]),
             "accuracy and balanced accuracy agree"),
        ],
        "severe_class_imbalance": [
            ("positive", CC, "class,count\nA,900\nB,100\n", "ratio 9"),
            ("negative", CC, "split,class,count\ntrain,A,900\ntrain,B,900\ntest,A,100\ntest,B,100\n",
             "balanced splits (read as ratio 9 before 2.2.0)"),
        ],
        "feature_importance_concentration": [
            ("positive", "pipeline_feature_importance.csv", "feature,gain\nf1,0.6\nf2,0.2\nf3,0.2\n",
             "one feature holds 60 % of the importance"),
            ("negative", "pipeline_feature_importance.csv",
             _lines("feature,gain", [f"f{i},0.1" for i in range(10)]), "ten equal features"),
        ],
        "small_cohort_size": [
            ("positive", CC, "class,count\nA,12\nB,10\n", "22 units"),
            ("negative", CC, "class,count\nA,300\nB,200\n", "500 units"),
        ],
        "external_test_calibration_drop": [
            ("positive", "pipeline_external_validation.csv", "split,auc\ncv,0.92\nexternal,0.70\n",
             "AUC falls by 0.22 on external data"),
            ("negative", "pipeline_external_validation.csv", "split,auc\ncv,0.90\nexternal,0.87\n",
             "AUC falls by 0.03"),
            ("insufficient", "pipeline_external_validation.csv",
             "split,auc,accuracy\ncv,0.93,\nexternal,,0.68\n",
             "no metric on both sides (an AUC-minus-accuracy 'drop' before 2.2.0)"),
        ],
        "train_test_overlap_detected": [
            ("positive", "pipeline_split_overlap.csv", "id,train,test\na,1,0\nb,1,0\nc,0,1\nd,1,1\n",
             "unit d is in both splits"),
            ("negative", "pipeline_split_overlap.csv", "id,train,test\na,1,0\nb,1,0\nc,0,1\nd,0,1\n",
             "disjoint splits"),
        ],
        "label_noise_detected": [
            ("positive", "pipeline_label_noise.csv",
             _lines("item,annotators_agree", [f"i{i},{0 if i < 3 else 1}" for i in range(10)]),
             "annotators disagree on 3 of 10 items"),
            ("negative", "pipeline_label_noise.csv",
             _lines("item,annotators_agree", [f"i{i},{0 if i < 1 else 1}" for i in range(20)]),
             "annotators disagree on 1 of 20 items"),
        ],
        "prediction_confidence_collapsed": [
            ("positive", "pipeline_prediction_distribution.csv", "bin,share\n0.05,0.95\n0.5,0.03\n0.95,0.02\n",
             "95 % of the items get the same probability"),
            ("positive", "pipeline_prediction_distribution.csv", "bin,share\n0.45,0.5\n0.55,0.45\n0.95,0.05\n",
             "95 % of the items get about 0.5"),
            ("negative", "pipeline_prediction_distribution.csv", "bin,share\n0.05,0.50\n0.5,0.05\n0.95,0.45\n",
             "a well-separating model (fired before 2.3.0)"),
            ("negative", "pipeline_prediction_distribution.csv",
             _lines("bin,share", [f"{0.05 + 0.1 * i:.2f},0.1" for i in range(10)]),
             "a flat histogram is not hedging (fired before 2.3.0)"),
        ],
        "train_eval_prevalence_shift": [
            ("positive", CC, "split,class,count\ntrain,A,500\ntrain,B,500\ntest,A,80\ntest,B,20\n",
             "prevalence of B 0.50 in train, 0.20 in test"),
            ("negative", CC, "split,class,count\ntrain,A,900\ntrain,B,900\ntest,A,100\ntest,B,100\n",
             "same prevalence in both splits"),
        ],
        "loss_metric_divergence": [
            ("positive", "pipeline_loss_curve.csv",
             "epoch,train_loss,eval_metric\n0,1.0,0.80\n1,0.6,0.805\n2,0.3,0.81\n",
             "loss falls by 70 %, the metric gains 0.01"),
            ("negative", "pipeline_loss_curve.csv",
             "epoch,train_loss,eval_metric\n0,1.0,0.70\n1,0.6,0.80\n2,0.3,0.85\n",
             "the metric follows the loss"),
        ],
        "hyperparameter_overfit_to_validation": [
            ("positive", "pipeline_hyperparameter_search.csv",
             "trial,score,held_out_score\nt0,0.70,\nt1,0.80,\nt2,0.90,0.80\n",
             "selected setting loses 0.10 on unseen data"),
            ("negative", "pipeline_hyperparameter_search.csv",
             "trial,score,held_out_score\nt0,0.50,\nt1,0.60,\nt2,0.90,0.88\n",
             "large spread among trials, selected setting holds on unseen data (fired before 2.3.0)"),
            ("insufficient", "pipeline_hyperparameter_search.csv",
             _lines("trial,score", ["t0,0.50", "t1,0.51", "t2,0.52", "t3,0.51", "t4,0.95"]),
             "trial scores alone cannot show overfitting"),
        ],
        "constant_or_dead_features": [
            ("positive", "pipeline_feature_variance.csv",
             _lines("feature,variance", [f"f{i},{0.0 if i < 3 else 1.0}" for i in range(10)]),
             "3 of 10 features are constant"),
            ("negative", "pipeline_feature_variance.csv",
             _lines("feature,variance", [f"f{i},{0.5 + i}" for i in range(10)]), "no constant feature"),
        ],
        "threshold_picked_on_test_set": [
            ("positive", "pipeline_threshold_audit.csv", "stage,split\nthreshold_selection,test\nfinal_report,test\n",
             "threshold chosen on the reporting split"),
            ("negative", "pipeline_threshold_audit.csv",
             "stage,split\nthreshold_selection,validation\nfinal_report,test\n",
             "threshold chosen on validation"),
        ],
        "subgroup_disparity": [
            ("positive", "pipeline_subgroup_metrics.csv",
             "subgroup_key,subgroup_value,n,n_errors\nsite,A,100,30\nsite,B,100,5\nsite,C,100,5\n",
             "site A has 30 % errors, the key 13 %"),
            ("negative", "pipeline_subgroup_metrics.csv",
             "subgroup_key,subgroup_value,n,n_errors\nsite,A,100,12\nsite,B,100,10\nsite,C,100,11\n",
             "similar error rates"),
        ],
        "calibration_bin_gap": [
            ("positive", "pipeline_reliability_diagram.csv",
             "bin_lo,bin_hi,count,mean_confidence,accuracy\n0.6,0.7,40,0.65,0.66\n0.8,0.9,50,0.85,0.70\n",
             "confidence 0.85, accuracy 0.70 in a bin of 50"),
            ("negative", "pipeline_reliability_diagram.csv",
             "bin_lo,bin_hi,count,mean_confidence,accuracy\n0.6,0.7,40,0.65,0.66\n0.8,0.9,50,0.85,0.83\n",
             "confidence matches accuracy"),
        ],
        "decision_threshold_suboptimal": [
            ("positive", "pipeline_predictions_with_probs.csv",
             _probs([(1, 0.40, 40), (1, 0.70, 10), (0, 0.10, 48), (0, 0.35, 2)]),
             "40 of 50 positives score 0.40: a threshold of 0.40 separates the classes"),
            ("negative", "pipeline_predictions_with_probs.csv",
             _probs([(1, 0.80, 25), (0, 0.20, 25)]), "0.5 already separates the classes"),
            ("negative", "pipeline_predictions_with_probs.csv",
             _probs([(1, 0.80, 12), (1, 0.45, 1), (1, 0.20, 7), (0, 0.20, 20)]),
             "one positive more at 0.45: a gain within noise (fired before 2.3.0)"),
        ],
        "failure_clustering": [
            ("positive", "pipeline_per_item_predictions.csv", _items([("g1", 20, 15), ("g2", 20, 1), ("g3", 20, 2)]),
             "errors concentrate in group g1"),
            ("negative", "pipeline_per_item_predictions.csv", _items([("g1", 20, 3), ("g2", 20, 3), ("g3", 20, 3)]),
             "errors spread evenly"),
        ],
        "cross_cycle_drift": [
            ("positive", "pipeline_metric_history.csv",
             _lines("cycle,primary_metric", [f"{i + 1},{v}" for i, v in enumerate(
                 [0.90, 0.89, 0.875, 0.87, 0.86, 0.85, 0.84, 0.83])]),
             "the metric falls steadily over 8 cycles"),
            ("negative", "pipeline_metric_history.csv",
             _lines("cycle,primary_metric", [f"{i + 1},{v}" for i, v in enumerate(
                 [0.85, 0.852, 0.849, 0.851, 0.848, 0.852, 0.850, 0.849])]),
             "noise around 0.85"),
            ("insufficient", "pipeline_metric_history.csv", "cycle,primary_metric\n1,0.9\n2,0.8\n3,0.7\n",
             "three cycles: too few for a slope test (passed before 2.3.0)"),
        ],
        "underpowered_cohort": [
            ("positive", CC, "split,class,count\ntrain,A,800\ntrain,B,700\ntest,A,200\ntest,B,40\n",
             "40 minority cases in the test split"),
            ("negative", CC, "split,class,count\ntrain,A,800\ntrain,B,700\ntest,A,300\ntest,B,250\n",
             "at least 250 minority cases in every split"),
            ("insufficient", CC, "class,count\nA,800\nB,40\n", "no split column"),
        ],
    },
    "tabular_generic": {
        "probability_calibration": [
            ("positive", "tabular_calibration.csv", "brier,ece\n0.12,0.09\n", "ECE 0.09"),
            ("negative", "tabular_calibration.csv", "brier,ece\n0.25,0.02\n",
             "high Brier from a hard problem, ECE 0.02 (fired before 2.2.0)"),
            ("insufficient", "tabular_calibration.csv", "brier\n0.2\n", "Brier alone is not a calibration measure"),
        ],
        "class_imbalance": [
            ("positive", "tabular_imbalance.csv", "class,share\nA,0.95\nB,0.05\n", "minority share 5 %"),
            ("negative", "tabular_imbalance.csv", "class,share\nA,0.6\nB,0.4\n", "minority share 40 %"),
        ],
        "feature_drift": [
            ("positive", "tabular_drift.csv", "feature,psi\nx,0.35\n", "PSI 0.35"),
            ("positive", "tabular_drift.csv", "feature,ks,n_reference,n_current\nx,0.15,5000,5000\n",
             "KS 0.15 with 5000 rows per side"),
            ("negative", "tabular_drift.csv", "feature,psi\nx,0.05\n", "PSI 0.05"),
            ("negative", "tabular_drift.csv", "feature,ks,n_reference,n_current\nx,0.15,40,40\n",
             "KS 0.15 with 40 rows per side: within noise (fired before 2.2.0)"),
        ],
    },
    "fairness": {
        "subgroup_performance_gap": [
            ("positive", "fairness_subgroups.csv", "group,n,accuracy\nA,500,0.90\nB,500,0.75\n",
             "accuracy 0.90 vs 0.75 over 500 items each"),
            ("negative", "fairness_subgroups.csv", "group,n,accuracy\nA,40,0.90\nB,40,0.78\n",
             "the same kind of gap over 40 items each: within noise (fired before 2.3.0)"),
            ("negative", "fairness_subgroups.csv", "group,auc\nA,0.85\nB,0.83\n", "AUC gap 0.02"),
        ],
        "equal_opportunity_gap": [
            ("positive", "fairness_equal_opportunity.csv", "group,n,n_positive,tpr\nA,600,300,0.85\nB,600,300,0.65\n",
             "TPR 0.85 vs 0.65 over 300 positives each"),
            ("negative", "fairness_equal_opportunity.csv", "group,n,n_positive,tpr\nA,60,30,0.83\nB,60,30,0.70\n",
             "TPR gap 0.13 over 30 positives each: within noise (fired before 2.3.0)"),
        ],
        "subgroup_calibration_gap": [
            ("positive", "fairness_calibration.csv", "group,n,ece\nA,500,0.02\nB,500,0.12\n", "ECE 0.02 vs 0.12"),
            ("negative", "fairness_calibration.csv", "group,n,ece\nA,500,0.03\nB,500,0.05\n", "ECE 0.03 vs 0.05"),
        ],
    },
}


# ******************************************************************************
# ** TESTS
# ******************************************************************************


def _cases():
    for domain, by_weakness in CONTROLS.items():
        for weakness, cases in by_weakness.items():
            for i, (kind, filename, content, why) in enumerate(cases):
                yield pytest.param(domain, weakness, kind, filename, content, why,
                                   id=f"{domain}.{weakness}.{kind}{i}")


@pytest.mark.parametrize(("domain", "weakness", "kind", "filename", "content", "why"), list(_cases()))
def test_control_case(tmp_path, domain, weakness, kind, filename, content, why):
    (tmp_path / filename).write_text(content, encoding="utf-8")
    manifest, _ = manifests.get(domain)
    by_id = {d.weakness: d for d in detect(manifest, tmp_path, get_settings())}
    detection = by_id[weakness]
    assert detection.status == EXPECTED[kind], (
        f"{why}: expected {EXPECTED[kind]}, got {detection.status} "
        f"{detection.input_problems or detection.error or detection.evidence_summary}")


def test_every_reviewed_detector_has_both_controls():
    assert set(CONTROLS) == set(manifests.REVIEWED)
    for domain in manifests.REVIEWED:
        manifest, _ = manifests.get(domain)
        for w in manifest:
            if not w.get("evidence") or is_composite(w):
                continue
            kinds = {kind for kind, *_ in CONTROLS[domain].get(w["id"], [])}
            assert {"positive", "negative"} <= kinds, f"{domain}.{w['id']} lacks a control case"


def test_maturity_is_exposed_for_every_domain():
    for domain in manifests.DOMAINS:
        expected = "reviewed" if domain in manifests.REVIEWED else "experimental"
        assert manifests.maturity(domain) == expected
        assert all(w["maturity"] == expected for w in manifests.get(domain)[0])


def test_two_groups_use_fisher_exact(tmp_path):
    # 20 and 87 positives with 5 false negatives in all: an expected count below 1,
    # where the chi-square approximation gives p = 0.0003 and Fisher's test 0.0041.
    from lappato_mcb.manifests import fairness
    p = tmp_path / "fairness_equal_opportunity.csv"
    p.write_text("group,n,n_positive,tpr\nlarge,72,20,0.8\nsmall,99,87,0.9885057471\n", encoding="utf-8")
    summary = fairness._equal_opportunity_summary(p)
    assert summary["homogeneity_p"] == pytest.approx(0.004111, abs=1e-6)
    assert "Fisher" in summary["method"]
