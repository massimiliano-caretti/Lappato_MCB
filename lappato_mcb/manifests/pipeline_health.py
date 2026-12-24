# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/manifests/pipeline_health.py
# ║ FUNCTION  Weakness manifest of the 'pipeline_health' domain: detector thresholds,
# ║           evidence checkers over the domain's CSVs, and the weakness entries
# ║           (literature queries and transplant guidance).
# ╚═════════════════════════════════════════════════════════════════════════════
"""Pipeline-health manifest — domain-agnostic methodological diagnostics.

Detects statistical/methodological weaknesses common to *any* ML pipeline
(NLP, vision, recommender, RL, tabular, …) without leaning on a domain-
specific vocabulary. Sixteen detectors cover both the obvious bottlenecks
(class imbalance, cross-seed variance) and the subtle / hidden ones
(train-test overlap, label noise, prediction collapse, threshold tuned
on test, hyper-parameter overfitting, dead features, loss/metric
divergence, prevalence shift).

Expected CSVs in ``checkpoints/``:

  - ``pipeline_class_counts.csv``: ``class,count`` (or ``support``); add
    a ``split`` column to also enable prevalence-shift detection.
  - ``pipeline_cv_metrics.csv``: ``seed,accuracy,balanced_accuracy,f1,auc``.
  - ``pipeline_feature_importance.csv``: ``feature,gain``.
  - ``pipeline_external_validation.csv``: ``split,auc,accuracy,f1``.
  - ``pipeline_split_overlap.csv``: ``id,train,test`` (1/0 membership).
  - ``pipeline_label_noise.csv``: ``item,annotators_agree`` (1/0) or a
    ``disagreement`` rate column.
  - ``pipeline_prediction_distribution.csv``: ``bin,share`` over the
    predicted-probability histogram.
  - ``pipeline_threshold_audit.csv``: ``stage,split`` — flags whether
    the operating threshold was selected on the same split that reports
    final metrics.
  - ``pipeline_hyperparameter_search.csv``: one row per HP trial with
    ``trial,score``.
  - ``pipeline_feature_variance.csv``: ``feature,variance``.
  - ``pipeline_loss_curve.csv``: ``epoch,train_loss,eval_metric``.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from ..foundation.thresholds import ThresholdTable
from ._common import (
    column_used,
    count_rows,
    f,
    mean,
    rows,
    summary,
    text,
    values,
)

RUN_TAG = "pipeline_health"

DEFAULT_THRESHOLDS = {
    "min_minority_n": 100.0,
    "seed_std_warning": 0.03,
    "acc_bac_gap_warning": 0.05,
    "imbalance_ratio_warning": 5.0,
    "top_feature_share_warning": 0.30,
    "cohort_size_warning": 30.0,
    "calibration_drop_warning": 0.15,
    # Hidden-bottleneck thresholds.
    "train_test_overlap_warning": 0.0,           # any overlap is a defect
    "label_noise_disagreement_warning": 0.10,
    "prediction_collapse_share_warning": 0.90,   # share of predictions in one bin / the central band
    "prediction_central_band_halfwidth": 0.10,   # central band = 0.5 ± this
    "prevalence_shift_warning": 0.05,            # absolute prevalence delta
    "loss_metric_divergence_warning": 0.20,
    "hp_validation_held_out_gap_warning": 0.05,  # best trial: validation - held-out score
    "dead_feature_share_warning": 0.10,
    "dead_feature_variance_floor": 1.0e-6,
    # ── v1.6 insight-detector thresholds (introduced 2026-05-10) ──────
    # subgroup-disparity: minimum (error_rate(subgroup)/error_rate(global))
    # ratio at which a subgroup is flagged.  2.0 = "twice as many errors
    # as average" — Fisher exact p-value < α confirms it.
    "subgroup_disparity_ratio_warning": 2.0,
    "subgroup_disparity_p_warning": 0.05,
    "subgroup_min_size": 5,                      # ignore tiny subgroups
    # calibration-bin gap: max |conf - acc| inside any populated bin.
    # 0.10 follows Guo et al. 2017 ("On Calibration of Modern Neural
    # Networks") for "reliably miscalibrated" bins.
    "calibration_bin_gap_warning": 0.10,
    "calibration_bin_min_count": 10,
    # decision-threshold ROC: flag if Youden's-J optimum is more than
    # this distance from 0.5 (i.e. the binary decision rule is
    # operating sub-optimally for the held-out set).
    "decision_threshold_distance_warning": 0.05,
    # operating threshold the pipeline uses; the sweep is compared with it
    "decision_threshold_current": 0.5,
    # the gain in Youden's J must also be significant (Fisher exact test on
    # the items between the two thresholds)
    "decision_threshold_p_warning": 0.05,
    # failure-clustering: chi-square p-value below which we declare
    # the misclassifications are NOT randomly distributed across groups.
    "failure_clustering_p_warning": 0.05,
    # cross-cycle drift: |slope| × N_cycles bigger than this fraction
    # of metric range counts as drift.  0.05 = "5 % of the metric range
    # over the observed cycle window" — generous floor.
    "drift_total_change_warning": 0.05,
    "drift_p_warning": 0.05,
}
# Where each default comes from (kinds: foundation.thresholds.SOURCE_KINDS);
# a threshold not listed here is reported as unsourced.
THRESHOLD_SOURCES = {
    "min_minority_n": ("citation",
        "Collins, Ogundimu & Altman 2016, Statistics in Medicine 35:214-226 "
        "(doi:10.1002/sim.6787): external validation of a prognostic model needs a "
        "minimum of 100 events, ideally 200 or more"),
    "decision_threshold_p_warning": ("convention", "conventional significance level alpha = 0.05"),
    "train_test_overlap_warning": ("definition", "threshold 0: any occurrence is reported"),
    "subgroup_disparity_p_warning": ("convention", "conventional significance level alpha = 0.05"),
    "failure_clustering_p_warning": ("convention", "conventional significance level alpha = 0.05"),
    "drift_p_warning": ("convention", "conventional significance level alpha = 0.05"),
    "calibration_bin_gap_warning": ("citation",
        "'reliably miscalibrated' bins (Guo et al. 2017, On Calibration of "
        "Modern Neural Networks), as cited by the manifest"),
    "decision_threshold_current": ("setting", "operating threshold of your classifier (default 0.5)"),
}
THRESHOLDS = ThresholdTable(__name__.rsplit(".", 1)[-1], DEFAULT_THRESHOLDS, THRESHOLD_SOURCES)


def override_thresholds(overrides: Mapping[str, float]) -> None:
    THRESHOLDS.override(overrides)


def _stdev(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    mu = mean(vals)
    return (sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5


_CLASS_COLUMNS = ("class", "label", "name")
_COUNT_COLUMNS = ("count", "support", "n", "size")


def _class_totals(path: Path) -> dict[str, float]:
    """Count per class, summed over the rows of that class (splits, folds).

    Before 2.2.0 every row was a separate "class": with a ``split`` column,
    train 900/900 and test 100/100 gave an imbalance ratio of 9 and a
    minority of 100 instead of 1 and 1000.
    """
    totals: dict[str, float] = {}
    for row in rows(path):
        label = next((str(row[c]).strip() for c in _CLASS_COLUMNS if (row.get(c) or "").strip()), None)
        count = f(row, *_COUNT_COLUMNS)
        if label is None or count is None:
            continue
        totals[label] = totals.get(label, 0.0) + count
    return totals


def _split_ratios(path: Path) -> dict[str, float]:
    """Majority/minority ratio within each split (empty without a ``split`` column)."""
    by_split: dict[str, dict[str, float]] = {}
    for row in rows(path):
        split = (row.get("split") or row.get("set") or "").strip()
        label = next((str(row[c]).strip() for c in _CLASS_COLUMNS if (row.get(c) or "").strip()), None)
        count = f(row, *_COUNT_COLUMNS)
        if split and label is not None and count is not None:
            by_split.setdefault(split, {})
            by_split[split][label] = by_split[split].get(label, 0.0) + count
    return {split: round(max(c.values()) / min(c.values()), 3)
            for split, c in by_split.items() if len(c) >= 2 and min(c.values()) > 0}


def _class_counts(path: Path) -> list[float]:
    totals = _class_totals(path)
    if totals:
        return list(totals.values())
    counts = values(path, *_COUNT_COLUMNS)
    if counts:
        return counts
    out: list[float] = []
    for row in rows(path):
        for k, v in row.items():
            if k in ("class", "label", "name"):
                continue
            try:
                out.append(float(v))
                break
            except (TypeError, ValueError):
                continue
    return out


# ******************************************************************************
# ** DETECTOR 1 — SMALL MINORITY CLASS
# ******************************************************************************
def _small_minority_class(path: Path) -> bool:
    counts = _class_counts(path)
    return bool(counts) and min(counts) < THRESHOLDS["min_minority_n"]


def _small_minority_class_summary(path: Path) -> dict:
    counts = _class_counts(path)
    return {
        "rows": len(counts),
        "min_class_count": int(min(counts)) if counts else 0,
    }


# ******************************************************************************
# ** DETECTOR 2 — HIGH CROSS-SEED VARIANCE
# ******************************************************************************
_SEED_METRICS = ("balanced_accuracy", "bac", "f1", "auc", "accuracy")


def _seed_metric_values(path: Path) -> list[float]:
    return values(path, *_SEED_METRICS)


def _high_cross_seed_variance(path: Path) -> bool:
    vals = _seed_metric_values(path)
    return len(vals) >= 2 and _stdev(vals) > THRESHOLDS["seed_std_warning"]


def _seed_variance_summary(path: Path) -> dict:
    from ..foundation.stats import stdev_interval
    vals = _seed_metric_values(path)
    sd = _stdev(vals)
    out = {"rows": len(vals), "metric": column_used(path, *_SEED_METRICS),
           "metric_std": round(sd, 4)}
    if len(vals) >= 2:
        low, high = stdev_interval(sd, len(vals))
        out.update({"metric_mean": round(mean(vals), 4),
                    "metric_std_ci95": (round(low, 4), round(high, 4)),
                    "method": "sample SD over seeds; chi-square interval, assumes normal scores"})
    return out


# ******************************************************************************
# ** DETECTOR 3 — SINGLE-SPLIT / NO MULTI-SEED EVAL
# ******************************************************************************
def _single_split_used(path: Path) -> bool:
    return 0 < count_rows(path) < 2


def _single_split_summary(path: Path) -> dict:
    return {"rows": count_rows(path)}


# ******************************************************************************
# ** DETECTOR 4 — ACCURACY / BALANCED-ACCURACY GAP
# ******************************************************************************
def _acc_bac_gaps(path: Path) -> list[float]:
    out: list[float] = []
    for row in rows(path):
        acc = f(row, "accuracy", "acc")
        bac = f(row, "balanced_accuracy", "bac")
        if acc is None or bac is None:
            continue
        out.append(abs(acc - bac))
    return out


def _acc_bac_gap_high(path: Path) -> bool:
    gaps = _acc_bac_gaps(path)
    return bool(gaps) and max(gaps) > THRESHOLDS["acc_bac_gap_warning"]


def _acc_bac_gap_summary(path: Path) -> dict:
    gaps = _acc_bac_gaps(path)
    return {"rows": len(gaps), "max_acc_bac_gap": round(max(gaps), 4) if gaps else 0.0}


# ******************************************************************************
# ** DETECTOR 5 — SEVERE CLASS IMBALANCE (RATIO)
# ******************************************************************************
def _severe_imbalance(path: Path) -> bool:
    counts = _class_counts(path)
    if len(counts) < 2 or min(counts) <= 0:
        return False
    return (max(counts) / min(counts)) > THRESHOLDS["imbalance_ratio_warning"]


def _imbalance_summary(path: Path) -> dict:
    counts = _class_counts(path)
    ratio = (max(counts) / min(counts)) if counts and min(counts) > 0 else 0.0
    out = {"rows": len(counts), "imbalance_ratio": round(ratio, 3)}
    by_split = _split_ratios(path)
    if by_split:
        out["imbalance_ratio_by_split"] = by_split
    return out


# ******************************************************************************
# ** DETECTOR 6 — FEATURE-IMPORTANCE CONCENTRATION
# ******************************************************************************
def _top_feature_share(path: Path) -> float:
    gains = values(path, "gain", "importance", "weight")
    total = sum(gains)
    if total <= 0:
        return 0.0
    return max(gains) / total


def _feature_importance_concentration(path: Path) -> bool:
    return _top_feature_share(path) > THRESHOLDS["top_feature_share_warning"]


def _feature_importance_summary(path: Path) -> dict:
    return summary(path, "top_feature_share", _top_feature_share(path))


# ******************************************************************************
# ** DETECTOR 7 — SMALL COHORT SIZE
# ******************************************************************************
def _small_cohort_size(path: Path) -> bool:
    counts = _class_counts(path)
    if not counts:
        return False
    return sum(counts) < THRESHOLDS["cohort_size_warning"]


def _cohort_size_summary(path: Path) -> dict:
    counts = _class_counts(path)
    return {"rows": len(counts), "total_units": int(sum(counts)) if counts else 0}


# ******************************************************************************
# ** DETECTOR 8 — EXTERNAL-TEST CALIBRATION / PERFORMANCE DROP
# ******************************************************************************
_INTERNAL_SPLITS = ("cv", "internal", "train", "validation")
_EXTERNAL_SPLITS = ("external", "test", "held_out", "held-out")
_DROP_METRICS = ("auc", "balanced_accuracy", "accuracy", "f1")


def _split_metric(path: Path, labels: tuple[str, ...], metric: str) -> float | None:
    target = {label.lower() for label in labels}
    out: list[float] = []
    for row in rows(path):
        split = (row.get("split") or row.get("set") or "").strip().lower()
        if split in target:
            v = f(row, metric)
            if v is not None:
                out.append(v)
    return mean(out) if out else None


def _external_comparison(path: Path) -> tuple[str | None, float]:
    """(metric, internal - external) for the first metric both sides report.

    Before 2.2.0 each row took its first available metric, so an internal
    AUC of 0.93 was compared with an external accuracy of 0.68 (a "drop" of
    0.25). Without a common metric the result is (None, 0.0): not comparable.
    """
    for metric in _DROP_METRICS:
        internal = _split_metric(path, _INTERNAL_SPLITS, metric)
        external = _split_metric(path, _EXTERNAL_SPLITS, metric)
        if internal is not None and external is not None:
            return metric, internal - external
    return None, 0.0


def _external_test_drop(path: Path) -> float:
    return _external_comparison(path)[1]


def _external_test_calibration_drop(path: Path) -> bool | None:
    metric, drop = _external_comparison(path)
    if metric is None:
        return None  # no metric on both sides: insufficient, not passed (before 2.3.0: passed)
    return drop > THRESHOLDS["calibration_drop_warning"]


def _external_test_summary(path: Path) -> dict:
    metric, drop = _external_comparison(path)
    out = summary(path, "internal_minus_external", drop)
    out["metric"] = metric
    out["comparable"] = metric is not None
    return out


# ******************************************************************************
# ** DETECTOR 9 — TRAIN/TEST SAMPLE OVERLAP
# ******************************************************************************
def _overlap_counts(path: Path) -> dict[str, int]:
    """Ids in train, in test, and in both (one row per id, 1/0 membership)."""
    n_ids = n_train = n_test = n_both = 0
    for row in rows(path):
        tr = f(row, "train", "in_train")
        te = f(row, "test", "in_test")
        if tr is None or te is None:
            continue
        n_ids += 1
        n_train += bool(tr)
        n_test += bool(te)
        n_both += bool(tr) and bool(te)
    return {"n_ids": n_ids, "n_train": n_train, "n_test": n_test, "n_overlap": n_both}


def _train_test_overlap_share(path: Path) -> float:
    """Share of the TEST ids also in train (the contaminated part of the test set).

    Before 2.2.0 the denominator was every id listed, so the share fell as
    train ids were added (1 shared id among 119 listed read 0.0084, whatever
    the size of the test set).
    """
    c = _overlap_counts(path)
    return (c["n_overlap"] / c["n_test"]) if c["n_test"] else 0.0


def _train_test_overlap_detected(path: Path) -> bool:
    return _train_test_overlap_share(path) > THRESHOLDS["train_test_overlap_warning"]


def _train_test_overlap_summary(path: Path) -> dict:
    c = _overlap_counts(path)
    return {
        "rows": c["n_ids"],
        **c,
        "overlap_share": round(_train_test_overlap_share(path), 4),
        "overlap_share_of_all_ids": round(c["n_overlap"] / c["n_ids"], 4) if c["n_ids"] else 0.0,
    }


# ******************************************************************************
# ** DETECTOR 10 — LABEL NOISE / INTER-ANNOTATOR DISAGREEMENT
# ******************************************************************************
def _label_disagreement_counts(path: Path) -> tuple[int, int]:
    """(items whose annotators disagree, items with an agreement flag)."""
    bad = 0
    total = 0
    for row in rows(path):
        v = row.get("annotators_agree") or row.get("agree")
        if v is None or v == "":
            continue
        total += 1
        try:
            if int(float(v)) == 0:
                bad += 1
        except (TypeError, ValueError):
            continue
    return bad, total


def _label_disagreement_rate(path: Path) -> float:
    direct = values(path, "disagreement", "disagreement_rate", "noise_rate")
    if direct:
        return max(direct)
    bad, total = _label_disagreement_counts(path)
    return (bad / total) if total else 0.0


def _label_noise_detected(path: Path) -> bool:
    return _label_disagreement_rate(path) > THRESHOLDS["label_noise_disagreement_warning"]


def _label_noise_summary(path: Path) -> dict:
    from ..foundation.stats import wilson_interval
    out = summary(path, "disagreement_rate", _label_disagreement_rate(path))
    if values(path, "disagreement", "disagreement_rate", "noise_rate"):
        out["method"] = "rate supplied by the pipeline; no count, no interval"
        return out
    bad, total = _label_disagreement_counts(path)
    if total:
        low, high = wilson_interval(bad, total)
        out.update({"items_disagree": bad, "items_flagged": total,
                    "disagreement_rate_ci95": (round(low, 4), round(high, 4)),
                    "method": "share of items whose annotators disagree; 95% Wilson interval"})
    return out


# ******************************************************************************
# ** DETECTOR 11 — PREDICTION CONFIDENCE COLLAPSED
# ******************************************************************************
# The histogram is of the predicted probability of the positive class. A
# model that ranks items puts its predictions in several bins (a good one
# near both 0 and 1); a collapsed model puts almost all of them in one bin
# (the same output for every item) or in the band around 0.5 (it hedges on
# every item). Before 2.3.0 the rule fired when 90 % of the mass sat in the
# outermost bins, which is also what a confident, accurate model produces,
# and when the histogram was close to uniform, which is not hedging.

def _prediction_bins(path: Path) -> list[tuple[float, float]]:
    """(bin centre, share) with shares normalised to 1; empty when unusable."""
    bins: list[tuple[float, float]] = []
    for row in rows(path):
        b = f(row, "bin", "bin_center", "p")
        s = f(row, "share", "fraction", "count")
        if b is not None and s is not None and s >= 0:
            bins.append((b, s))
    total = sum(s for _, s in bins)
    return [(b, s / total) for b, s in bins] if total > 0 else []


def _prediction_distribution_features(path: Path) -> tuple[float, float, float]:
    """(largest single-bin share, share in the central band, share in the outer bins)."""
    bins = _prediction_bins(path)
    if not bins:
        return 0.0, 0.0, 0.0
    half = THRESHOLDS["prediction_central_band_halfwidth"]
    central = sum(s for b, s in bins if abs(b - 0.5) <= half + 1e-12)
    outer = sum(s for b, s in bins if b <= 0.1 or b >= 0.9)
    return max(s for _, s in bins), central, outer


def _prediction_confidence_collapsed(path: Path) -> bool | None:
    if not _prediction_bins(path):
        return None
    single, central, _ = _prediction_distribution_features(path)
    limit = THRESHOLDS["prediction_collapse_share_warning"]
    return single >= limit or central >= limit


def _prediction_distribution_summary(path: Path) -> dict:
    single, central, outer = _prediction_distribution_features(path)
    return {
        "rows": count_rows(path),
        "largest_bin_share": round(single, 4),
        "central_band_share": round(central, 4),
        "outer_bins_share": round(outer, 4),
        "note": "histogram of p(positive); outer bins alone are not a defect",
    }


# ******************************************************************************
# ** DETECTOR 12 — TRAIN/EVAL PREVALENCE SHIFT
# ******************************************************************************
def _prevalence_by_split(path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for row in rows(path):
        split = text(row, "split", "set").lower()
        cls = text(row, *_CLASS_COLUMNS)
        cnt = f(row, "count", "support", "n", "size")
        if not split or cls in ("",) or cnt is None:
            continue
        out.setdefault(split, {})[cls] = out.setdefault(split, {}).get(cls, 0.0) + cnt
    return out


def _max_prevalence_delta(path: Path) -> float:
    by_split = _prevalence_by_split(path)
    if len(by_split) < 2:
        return 0.0
    splits = list(by_split.keys())
    classes = set().union(*(d.keys() for d in by_split.values()))
    deltas: list[float] = []
    for cls in classes:
        shares: list[float] = []
        for s in splits:
            d = by_split[s]
            tot = sum(d.values())
            if tot <= 0:
                continue
            shares.append(d.get(cls, 0.0) / tot)
        if len(shares) >= 2:
            deltas.append(max(shares) - min(shares))
    return max(deltas) if deltas else 0.0


def _train_eval_prevalence_shift(path: Path) -> bool:
    return _max_prevalence_delta(path) > THRESHOLDS["prevalence_shift_warning"]


def _largest_prevalence_gap(path: Path) -> dict | None:
    """Class and pair of splits with the largest prevalence difference."""
    from ..foundation.stats import cohens_h, newcombe_difference
    by_split = _prevalence_by_split(path)
    best: dict | None = None
    sizes = {s: sum(d.values()) for s, d in by_split.items()}
    classes = sorted(set().union(*(d.keys() for d in by_split.values()))) if by_split else []
    for cls in classes:
        for a in by_split:
            for b in by_split:
                if a == b or sizes[a] <= 0 or sizes[b] <= 0:
                    continue
                ka, kb = by_split[a].get(cls, 0.0), by_split[b].get(cls, 0.0)
                d, low, high = newcombe_difference(ka, sizes[a], kb, sizes[b])
                if d > 0 and (best is None or d > best["difference"]):
                    best = {"class": cls, "splits": (a, b),
                            "prevalence": (round(ka / sizes[a], 4), round(kb / sizes[b], 4)),
                            "difference": d, "difference_ci95": (round(low, 4), round(high, 4)),
                            "cohens_h": round(cohens_h(ka / sizes[a], kb / sizes[b]), 4)}
    return best


def _prevalence_shift_summary(path: Path) -> dict:
    out = summary(path, "max_prevalence_delta", _max_prevalence_delta(path))
    gap = _largest_prevalence_gap(path)
    if gap:
        gap["difference"] = round(gap["difference"], 4)
        out.update({"largest_gap": gap,
                    "method": "difference of proportions with the Newcombe hybrid score interval; Cohen's h"})
    return out


# ******************************************************************************
# ** DETECTOR 13 — LOSS / METRIC DIVERGENCE
# ******************************************************************************
def _loss_metric_divergence_score(path: Path) -> float:
    """Return how much train_loss improves while eval_metric stagnates.

    The score is the relative loss drop scaled by (1 − metric progress
    fraction). Returns 0 when the metric also progresses meaningfully.
    """
    losses = values(path, "train_loss", "loss", "training_loss")
    metrics = values(path, "eval_metric", "val_metric", "validation_metric", "auc", "f1", "accuracy")
    if len(losses) < 2 or len(metrics) < 2 or losses[0] <= 0:
        return 0.0
    loss_drop_ratio = max((losses[0] - losses[-1]) / abs(losses[0]), 0.0)
    metric_gain = abs(metrics[-1] - metrics[0])
    # Treat any absolute metric gain ≥ 0.05 as "the metric is following".
    metric_progress_fraction = min(metric_gain / 0.05, 1.0)
    return loss_drop_ratio * (1.0 - metric_progress_fraction)


def _loss_metric_divergence(path: Path) -> bool:
    return _loss_metric_divergence_score(path) > THRESHOLDS["loss_metric_divergence_warning"]


def _loss_metric_divergence_summary(path: Path) -> dict:
    return summary(path, "loss_minus_metric_progress", _loss_metric_divergence_score(path))


# ******************************************************************************
# ** DETECTOR 14 — HYPERPARAMETER OVERFIT TO VALIDATION
# ******************************************************************************
# The selected trial's validation score is biased upwards by the selection
# itself; the size of that bias is measured by scoring the selected setting
# on data the search did not see (``held_out_score`` on the best trial's row).
# Before 2.3.0 the rule compared the best trial with the mean of all trials,
# which is large whenever the hyper-parameters matter, overfitted or not.

def _hp_trials(path: Path) -> list[tuple[float, float | None]]:
    """(validation score, held-out score or None) per trial."""
    out = []
    for row in rows(path):
        score = f(row, "score", "validation_score", "metric")
        if score is not None:
            out.append((score, f(row, "held_out_score", "test_score")))
    return out


def _hp_selection_gap(path: Path) -> float | None:
    """Validation minus held-out score of the best trial; None without a held-out score."""
    trials = _hp_trials(path)
    if not trials:
        return None
    best, held_out = max(trials, key=lambda t: t[0])
    return None if held_out is None else best - held_out


def _hyperparameter_overfit_to_validation(path: Path) -> bool | None:
    gap = _hp_selection_gap(path)
    if gap is None:
        return None  # the trial scores alone cannot show overfitting to validation
    return gap > THRESHOLDS["hp_validation_held_out_gap_warning"]


def _hp_summary(path: Path) -> dict:
    trials = _hp_trials(path)
    scores = [s for s, _ in trials]
    gap = _hp_selection_gap(path)
    out = {"rows": len(trials),
           "best_validation_score": round(max(scores), 4) if scores else None,
           "validation_minus_held_out": round(gap, 4) if gap is not None else None,
           # descriptive only: a large spread means the hyper-parameters matter
           "top_minus_mean_score": round(max(scores) - mean(scores), 4) if scores else None}
    if gap is None:
        out["note"] = "no held_out_score on the best trial: overfitting to validation cannot be measured"
    return out


# ******************************************************************************
# ** DETECTOR 15 — CONSTANT / DEAD FEATURES
# ******************************************************************************
def _dead_feature_share(path: Path) -> float:
    vars_ = values(path, "variance", "var", "std")
    if not vars_:
        return 0.0
    floor = THRESHOLDS["dead_feature_variance_floor"]
    return sum(1 for v in vars_ if v <= floor) / len(vars_)


def _constant_or_dead_features(path: Path) -> bool:
    return _dead_feature_share(path) > THRESHOLDS["dead_feature_share_warning"]


def _dead_features_summary(path: Path) -> dict:
    return summary(path, "dead_feature_share", _dead_feature_share(path))


# ******************************************************************************
# ** DETECTOR 16 — THRESHOLD PICKED ON TEST SET
# ******************************************************************************
def _threshold_picked_on_test_set(path: Path) -> bool:
    items = rows(path)
    if not items:
        return False
    pick_split = None
    report_split = None
    for row in items:
        stage = (row.get("stage") or "").strip().lower()
        split = (row.get("split") or row.get("set") or "").strip().lower()
        if not stage or not split:
            continue
        if "threshold" in stage or "operating" in stage or "tune" in stage:
            pick_split = split
        elif "report" in stage or "final" in stage or "evaluation" in stage:
            report_split = split
    if pick_split is None or report_split is None:
        return False
    return pick_split == report_split and pick_split in ("test", "external", "held_out", "held-out")


def _threshold_audit_summary(path: Path) -> dict:
    items = rows(path)
    return {"rows": len(items), "stages_reported": len(items)}


# ******************************************************************************
# ** MANIFEST
# ** Weakness entries: evidence gate, queries and transplant guidance.
# ******************************************************************************
MANIFEST: list[dict] = [
    {
        "id": "small_minority_class",
        "title": "Minority-class support is below the safe-evaluation floor",
        "evidence": "pipeline_class_counts.csv",
        "evidence_check": _small_minority_class,
        "evidence_summary": _small_minority_class_summary,
        "severity": "high",
        "queries": [
            "imbalanced classification minimum sample size statistical power",
            "rare class evaluation metric stability machine learning",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Quantify confidence intervals on minority-class metrics; consider stratified resampling or reweighting.",
        "why_it_matters": "Minority-class scores are noisy and unstable when support is too small to estimate them reliably.",
        "next_checks": [
            "Bootstrap minority-class precision/recall confidence intervals.",
            "Compare cost-sensitive learning against the current loss.",
        ],
        "success_criteria": [
            "Minority-class metric CIs are reported and narrow enough to support claims.",
        ],
        "references": [
            "minimum sample size classification",
            "imbalanced learning",
            "metric stability rare class",
        ],
    },
    {
        "id": "high_cross_seed_variance",
        "title": "Cross-seed metric variance is high",
        "evidence": "pipeline_cv_metrics.csv",
        "evidence_check": _high_cross_seed_variance,
        "evidence_summary": _seed_variance_summary,
        "severity": "high",
        "queries": [
            "deep learning random seed variance reproducibility",
            "machine learning model evaluation seed stability statistical test",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Report mean and standard deviation across seeds and add paired statistical tests against baselines.",
        "why_it_matters": "A single-seed score can over- or under-state model quality when seed-to-seed variance is large.",
        "next_checks": [
            "Run at least 5 seeds with fixed splits.",
            "Report effect sizes and paired comparisons across seeds.",
        ],
        "success_criteria": [
            "Cross-seed standard deviation falls below 0.03 on the headline metric.",
        ],
        "references": [
            "random seed sensitivity",
            "reproducibility crisis machine learning",
            "paired bootstrap comparison",
        ],
    },
    {
        "id": "single_split_used",
        "title": "Only a single split / seed is reported (no multi-seed evaluation)",
        "evidence": "pipeline_cv_metrics.csv",
        "evidence_check": _single_split_used,
        "evidence_summary": _single_split_summary,
        "severity": "info",
        "queries": [
            "cross validation reporting machine learning multiple seeds",
            "single split evaluation pitfalls model selection",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Replace single-split numbers with repeated stratified CV or multi-seed runs and report dispersion.",
        "why_it_matters": "Single-split results have unknown variance and are easy to over-interpret.",
        "next_checks": [
            "Switch to repeated stratified k-fold or nested CV.",
            "Report the seed count and full distribution of fold scores.",
        ],
        "success_criteria": [
            "At least 5 seeds or folds are reported with dispersion statistics.",
        ],
        "references": [
            "repeated cross validation",
            "nested cross validation",
            "evaluation protocol",
        ],
    },
    {
        "id": "acc_BAC_gap_high",
        "title": "Gap between accuracy and balanced accuracy is high",
        "evidence": "pipeline_cv_metrics.csv",
        "evidence_check": _acc_bac_gap_high,
        "evidence_summary": _acc_bac_gap_summary,
        "severity": "high",
        "queries": [
            "balanced accuracy class imbalance evaluation metric",
            "macro F1 micro F1 imbalanced classification",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Report balanced accuracy / macro-F1 alongside accuracy and select models on the imbalance-aware metric.",
        "why_it_matters": "Plain accuracy on imbalanced data can hide systematic minority-class failures.",
        "next_checks": [
            "Inspect per-class precision and recall.",
            "Compare model selection on accuracy vs balanced accuracy.",
        ],
        "success_criteria": [
            "Accuracy / BAC gap shrinks below 0.05.",
        ],
        "references": [
            "balanced accuracy",
            "macro F1",
            "imbalanced classification metrics",
        ],
    },
    {
        "id": "severe_class_imbalance",
        "title": "Majority/minority class ratio exceeds the safety threshold",
        "evidence": "pipeline_class_counts.csv",
        "evidence_check": _severe_imbalance,
        "evidence_summary": _imbalance_summary,
        "severity": "high",
        "queries": [
            "extreme class imbalance learning strategies survey",
            "cost sensitive learning class weighting threshold moving",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Add class-balanced loss, threshold tuning, or resampling and report PR-AUC alongside ROC-AUC.",
        "why_it_matters": "Trivial majority-class baselines can dominate when the imbalance ratio is large.",
        "next_checks": [
            "Compute PR-AUC and operating-point precision/recall.",
            "Compare class weighting, focal loss, and threshold moving.",
        ],
        "success_criteria": [
            "Imbalance-aware metrics improve without degrading aggregate metrics.",
        ],
        "references": [
            "class imbalance survey",
            "PR-AUC vs ROC-AUC",
            "cost-sensitive learning",
        ],
    },
    {
        "id": "feature_importance_concentration",
        "title": "A single feature dominates the model's importance budget",
        "evidence": "pipeline_feature_importance.csv",
        "evidence_check": _feature_importance_concentration,
        "evidence_summary": _feature_importance_summary,
        "severity": "info",
        "queries": [
            "feature importance concentration leakage detection",
            "permutation importance stability machine learning",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Audit the dominant feature for leakage, leave-one-feature-out re-training, and SHAP / permutation cross-checks.",
        "why_it_matters": "When one feature drives most of the gain, the model is fragile to its drift and may be exploiting leakage.",
        "next_checks": [
            "Remove the top feature and re-evaluate.",
            "Cross-check importance via SHAP and permutation.",
        ],
        "success_criteria": [
            "Top-feature share is below 0.30 or its dominance is justified by domain knowledge.",
        ],
        "references": [
            "feature importance leakage",
            "permutation importance",
            "SHAP stability",
        ],
    },
    {
        "id": "small_cohort_size",
        "title": "Total cohort / sample size is below the inference floor",
        "evidence": "pipeline_class_counts.csv",
        "evidence_check": _small_cohort_size,
        "evidence_summary": _cohort_size_summary,
        "severity": "high",
        "queries": [
            "small sample size machine learning generalization risk",
            "learning curve sample size requirement classification",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Plot a learning curve, prefer simple regularised models, and report wide confidence intervals.",
        "why_it_matters": "With small cohorts, complex models overfit and reported metrics carry large uncertainty.",
        "next_checks": [
            "Generate a learning curve over training-set fraction.",
            "Report CIs on every headline metric.",
        ],
        "success_criteria": [
            "Sample size or uncertainty is reported and matches the model complexity.",
        ],
        "references": [
            "learning curve",
            "small sample inference",
            "model complexity sample size",
        ],
    },
    {
        "id": "external_test_calibration_drop",
        "title": "Performance drops sharply between internal CV and external test",
        "evidence": "pipeline_external_validation.csv",
        "evidence_check": _external_test_calibration_drop,
        "evidence_summary": _external_test_summary,
        "severity": "high",
        "queries": [
            "internal external validation generalization gap machine learning",
            "distribution shift held out evaluation transportability",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Investigate covariate / label / prevalence shift between sources and recalibrate on the external split.",
        "why_it_matters": "A large CV-to-external drop signals overfitting to the internal cohort and weak transportability.",
        "next_checks": [
            "Quantify shift via PSI, KS, or label-prevalence delta.",
            "Recalibrate probabilities on a held-out external slice.",
        ],
        "success_criteria": [
            "Internal-to-external drop is below 0.15 or explained by a documented shift.",
        ],
        "references": [
            "transportability",
            "external validation",
            "distribution shift",
        ],
    },
    {
        "id": "train_test_overlap_detected",
        "title": "Same units appear in both training and evaluation splits",
        "evidence": "pipeline_split_overlap.csv",
        "evidence_check": _train_test_overlap_detected,
        "evidence_summary": _train_test_overlap_summary,
        "severity": "high",
        "queries": [
            "data leakage train test split duplicate detection",
            "patient level entity grouped cross validation",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Switch to grouped / entity-level splits and audit the pipeline for duplicate identifiers across folds.",
        "why_it_matters": "Train/test overlap silently inflates every reported metric and is the single most common cause of irreproducible ML results.",
        "next_checks": [
            "Hash entities and verify zero set intersection across splits.",
            "Re-train on grouped CV and compare against the leaky baseline.",
        ],
        "success_criteria": [
            "Reported overlap share is zero on all evaluation splits.",
        ],
        "references": [
            "data leakage",
            "grouped cross validation",
            "entity-level splits",
        ],
    },
    {
        "id": "label_noise_detected",
        "title": "Inter-annotator disagreement exceeds the safe-noise floor",
        "evidence": "pipeline_label_noise.csv",
        "evidence_check": _label_noise_detected,
        "evidence_summary": _label_noise_summary,
        "severity": "high",
        "queries": [
            "label noise robust training deep learning",
            "inter annotator agreement Cohen kappa machine learning labels",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Estimate label-noise rate, compare adjudication strategies, and apply noise-robust losses where appropriate.",
        "why_it_matters": "Noisy labels impose a Bayes-error ceiling that no model can cross; ignoring it makes the pipeline chase phantom gains.",
        "next_checks": [
            "Compute κ / α agreement on a held-out adjudication set.",
            "Run noise-aware training and report the noise-corrected metric.",
        ],
        "success_criteria": [
            "Disagreement rate is reported and below the chosen tolerance.",
        ],
        "references": [
            "label noise",
            "Cohen's kappa",
            "noise-robust training",
        ],
    },
    {
        "id": "prediction_confidence_collapsed",
        "title": "Predicted probabilities have collapsed to one value or to the band around 0.5",
        "evidence": "pipeline_prediction_distribution.csv",
        "evidence_check": _prediction_confidence_collapsed,
        "evidence_summary": _prediction_distribution_summary,
        "severity": "high",
        "queries": [
            "neural network overconfidence calibration miscalibration",
            "uniform prediction degenerate classifier collapse",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Inspect logits histogram, add temperature scaling / label smoothing and verify ranking calibration.",
        "why_it_matters": "A model giving (almost) every item the same probability, or about 0.5 to all, does not rank items: no threshold separates the classes and calibration metrics computed on it mislead.",
        "next_checks": [
            "Plot the predicted-probability histogram per class.",
            "Compare temperature scaling against the raw classifier.",
        ],
        "success_criteria": [
            "Predicted confidence covers a non-degenerate distribution between extremes.",
        ],
        "references": [
            "temperature scaling",
            "label smoothing",
            "miscalibration deep learning",
        ],
    },
    {
        "id": "train_eval_prevalence_shift",
        "title": "Class prevalence differs between training and evaluation splits",
        "evidence": "pipeline_class_counts.csv",
        "evidence_check": _train_eval_prevalence_shift,
        "evidence_summary": _prevalence_shift_summary,
        "severity": "high",
        "queries": [
            "label shift prior shift estimation machine learning",
            "prevalence correction classification calibration",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Apply BBSE / EM-based label-shift correction or recalibrate priors before scoring.",
        "why_it_matters": "Prevalence shift silently biases threshold-dependent metrics even when the conditional p(y|x) is unchanged.",
        "next_checks": [
            "Estimate the test-time prior with BBSE.",
            "Recompute precision / recall under the corrected prior.",
        ],
        "success_criteria": [
            "Maximum prevalence delta across splits is documented and below 0.05.",
        ],
        "references": [
            "label shift",
            "prior shift",
            "BBSE",
        ],
    },
    {
        "id": "loss_metric_divergence",
        "title": "Training loss decreases without matching gain in the evaluation metric",
        "evidence": "pipeline_loss_curve.csv",
        "evidence_check": _loss_metric_divergence,
        "evidence_summary": _loss_metric_divergence_summary,
        "severity": "high",
        "queries": [
            "loss metric mismatch surrogate optimization machine learning",
            "training objective ranking metric mismatch deep learning",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Audit the surrogate loss alignment with the evaluation metric and consider direct-metric optimisation or differentiable approximations.",
        "why_it_matters": "Loss-metric divergence indicates the model is optimising the wrong objective and further training will not help.",
        "next_checks": [
            "Plot loss and eval metric together on the same x-axis.",
            "Try a differentiable surrogate of the eval metric.",
        ],
        "success_criteria": [
            "Loss reductions translate into proportional metric gains.",
        ],
        "references": [
            "surrogate loss",
            "ranking metric optimization",
            "metric-loss alignment",
        ],
    },
    {
        "id": "hyperparameter_overfit_to_validation",
        "title": "Selected hyper-parameters score much lower on data the search did not see",
        "evidence": "pipeline_hyperparameter_search.csv",
        "evidence_check": _hyperparameter_overfit_to_validation,
        "evidence_summary": _hp_summary,
        "severity": "high",
        "queries": [
            "hyperparameter overfitting validation winner curse",
            "nested cross validation hyperparameter selection bias",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Switch to nested CV, hold out a fresh test split, and report the dispersion of hyper-parameter scores.",
        "why_it_matters": "Choosing the best of many trials on one validation set biases its score upwards; the drop on data the search did not see measures that bias, and the validation score should not be reported as the expected performance.",
        "next_checks": [
            "Run nested CV on the search procedure.",
            "Report HP-search trial distribution alongside the chosen point.",
        ],
        "success_criteria": [
            "Top-vs-mean HP gap stays below 0.05 or is justified by a held-out test.",
        ],
        "references": [
            "winner's curse hyperparameter search",
            "nested cross validation",
            "model selection bias",
        ],
    },
    {
        "id": "constant_or_dead_features",
        "title": "Many input features are constant or near-zero variance",
        "evidence": "pipeline_feature_variance.csv",
        "evidence_check": _constant_or_dead_features,
        "evidence_summary": _dead_features_summary,
        "severity": "info",
        "queries": [
            "feature selection low variance pruning machine learning",
            "dead neuron feature collapse representation learning",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Drop or merge constant / near-constant features and re-evaluate; investigate whether they reflect a preprocessing bug.",
        "why_it_matters": "Dead features dilute regularisation, slow training, and often signal an upstream preprocessing or extraction failure.",
        "next_checks": [
            "Audit the feature pipeline for stages that emit constants.",
            "Re-train without dead features and compare metrics.",
        ],
        "success_criteria": [
            "Dead-feature share stays below 0.10 or is explained by domain choice.",
        ],
        "references": [
            "low variance filter",
            "feature selection",
            "preprocessing pipeline audit",
        ],
    },
    {
        "id": "threshold_picked_on_test_set",
        "title": "Operating threshold was selected on the same split that reports final metrics",
        "evidence": "pipeline_threshold_audit.csv",
        "evidence_check": _threshold_picked_on_test_set,
        "evidence_summary": _threshold_audit_summary,
        "severity": "high",
        "queries": [
            "operating point selection test set leakage classifier",
            "threshold tuning held out validation classification",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Tune the operating threshold on a dedicated calibration split that is never used for final reporting.",
        "why_it_matters": "Threshold tuning on the test split silently inflates F1, precision, and recall by a few percentage points.",
        "next_checks": [
            "Add a calibration split and rerun threshold selection.",
            "Report metrics at the calibration-set threshold on the held-out test.",
        ],
        "success_criteria": [
            "Threshold-selection split is disjoint from the final-evaluation split.",
        ],
        "references": [
            "operating point selection",
            "threshold tuning leakage",
            "calibration split",
        ],
    },
]


# ******************************************************************************
# ** DETECTORS D17-D23 (added in v1.6)
# ** D17, D20 and D21 apply a significance test (Fisher exact, chi-square,
# ** regression slope) from lappato_mcb.foundation.stats: SciPy when installed,
# ** otherwise a pure-Python implementation. Same fail-closed convention as
# ** the detectors above: a missing or malformed CSV produces no card.
# ******************************************************************************

# ******************************************************************************
# ** D17 — SUBGROUP-STRATIFIED FAILURE DISPARITY
# ******************************************************************************
# Reads ``pipeline_subgroup_metrics.csv``: rows of
# (subgroup_key, subgroup_value, n, n_errors). Each key (sex, site, …)
# partitions the evaluated items, so every subgroup is compared with the
# rest of ITS OWN key: Fisher's exact test (two-sided) on
# [errors, correct] × [subgroup, rest of the key]. All subgroups with at
# least ``subgroup_min_size`` items form one family, adjusted by Holm.
# Fires when a subgroup's error rate is ≥ ``subgroup_disparity_ratio_warning``
# times its key's rate AND its Holm-adjusted p-value is below α.
# Before 2.2.0 the rows of every key were summed into one total, so two
# keys over the same items counted each item twice, and each subgroup was
# tested at α without correction.

def _subgroup_disparity_records(path: Path) -> list[dict]:
    out: list[dict] = []
    for row in rows(path):
        n  = f(row, "n", "support", "size")
        ne = f(row, "n_errors", "errors", "fail_count")
        if n is None or ne is None or n <= 0:
            continue
        out.append({
            "key":        text(row, "subgroup_key", "key", "stratum") or "?",
            "value":      text(row, "subgroup_value", "value", "group", "level") or "?",
            "n":          float(n),
            "n_errors":   float(ne),
            "error_rate": float(ne) / float(n),
        })
    return out


def _subgroup_tests(recs: list[dict]) -> tuple[dict[str, tuple[float, float]], list[dict]]:
    """Per-key totals and one test per eligible subgroup (Holm-adjusted)."""
    from ..foundation.stats import fisher_exact_2x2, holm_adjust, wilson_interval
    totals: dict[str, tuple[float, float]] = {}
    for r in recs:
        n, e = totals.get(r["key"], (0.0, 0.0))
        totals[r["key"]] = (n + r["n"], e + r["n_errors"])
    min_size = THRESHOLDS["subgroup_min_size"]
    tests: list[dict] = []
    for r in recs:
        key_n, key_e = totals[r["key"]]
        rest_n, rest_e = key_n - r["n"], key_e - r["n_errors"]
        if r["n"] < min_size or rest_n <= 0 or key_e <= 0:
            continue
        p = fisher_exact_2x2([[r["n_errors"], r["n"] - r["n_errors"]],
                              [rest_e, rest_n - rest_e]])
        low, high = wilson_interval(r["n_errors"], r["n"])
        tests.append({**r, "key_error_rate": key_e / key_n,
                      "ratio": r["error_rate"] / (key_e / key_n),
                      "p": p, "error_rate_ci95": (round(low, 4), round(high, 4))})
    for t, adj in zip(tests, holm_adjust([t["p"] for t in tests])):
        t["p_holm"] = adj
    return totals, tests


def _subgroup_flagged(tests: list[dict]) -> list[dict]:
    ratio = THRESHOLDS["subgroup_disparity_ratio_warning"]
    alpha = THRESHOLDS["subgroup_disparity_p_warning"]
    return [t for t in tests if t["ratio"] >= ratio and t["p_holm"] < alpha]


def _subgroup_disparity_present(path: Path) -> bool:
    _, tests = _subgroup_tests(_subgroup_disparity_records(path))
    return bool(_subgroup_flagged(tests))


def _subgroup_disparity_summary(path: Path) -> dict:
    recs = _subgroup_disparity_records(path)
    totals, tests = _subgroup_tests(recs)
    out: dict = {
        "rows": len(recs),
        "items_per_key": {k: int(n) for k, (n, _) in totals.items()},
        "keys_cover_same_items": len({n for n, _ in totals.values()}) <= 1,
        "n_tests": len(tests),
        "method": f"Fisher exact (two-sided), subgroup vs rest of its key; Holm over {len(tests)} tests",
    }
    if tests:
        worst = max(tests, key=lambda t: (t["ratio"], -t["p"]))
        out.update({
            "worst_subgroup": f"{worst['key']}={worst['value']}",
            "worst_error_rate": round(worst["error_rate"], 4),
            "worst_error_rate_ci95": worst["error_rate_ci95"],
            "worst_key_error_rate": round(worst["key_error_rate"], 4),
            "worst_ratio": round(worst["ratio"], 2),
            "worst_p": round(worst["p"], 6),
            "worst_p_holm": round(worst["p_holm"], 6),
        })
    out["flagged"] = [f"{t['key']}={t['value']}" for t in _subgroup_flagged(tests)]
    return out


# ******************************************************************************
# ** D18 — CALIBRATION-BIN GAP
# ******************************************************************************
# Reads ``pipeline_reliability_diagram.csv``: rows of
# (bin_lo, bin_hi, count, mean_confidence, accuracy).
# Fires when ANY populated bin has |conf − acc| ≥ Δ (default 0.10).
# Use case: surfaces the "underconfident-midrange / overconfident-high"
# pattern that uniform temperature scaling cannot fix.

def _calibration_bin_gap_present(path: Path) -> bool:
    min_cnt = int(THRESHOLDS["calibration_bin_min_count"])
    delta   = float(THRESHOLDS["calibration_bin_gap_warning"])
    for row in rows(path):
        cnt  = f(row, "count", "n", "size")
        conf = f(row, "mean_confidence", "mean_conf", "confidence", "conf")
        acc  = f(row, "accuracy", "acc", "fraction_correct")
        if cnt is None or conf is None or acc is None:
            continue
        if cnt < min_cnt:
            continue
        if abs(conf - acc) >= delta:
            return True
    return False


def _reliability_bins(path: Path) -> list[dict]:
    """The reliability curve: one entry per usable bin, with a 95% Wilson
    interval on the observed accuracy."""
    from ..foundation.stats import wilson_interval
    out: list[dict] = []
    for row in rows(path):
        cnt  = f(row, "count", "n", "size")
        conf = f(row, "mean_confidence", "mean_conf", "confidence", "conf")
        acc  = f(row, "accuracy", "acc", "fraction_correct")
        if cnt is None or conf is None or acc is None or cnt <= 0:
            continue
        lo, hi = wilson_interval(acc * cnt, cnt)
        out.append({
            "bin_lo": f(row, "bin_lo", "lo", "low"), "bin_hi": f(row, "bin_hi", "hi", "high"),
            "count": int(cnt), "mean_confidence": round(conf, 4), "accuracy": round(acc, 4),
            "accuracy_ci95": [round(lo, 4), round(hi, 4)],
            "confidence_outside_ci": not (lo <= conf <= hi),
        })
    return out


def _calibration_bin_gap_summary(path: Path) -> dict:
    from ..foundation.stats import reliability_decomposition
    bins = _reliability_bins(path)
    murphy = reliability_decomposition([(b["count"], b["mean_confidence"], b["accuracy"]) for b in bins])
    out_rows = rows(path)
    worst = {"bin": "", "gap": 0.0, "count": 0}
    for row in out_rows:
        cnt  = f(row, "count", "n", "size")
        conf = f(row, "mean_confidence", "mean_conf", "confidence", "conf")
        acc  = f(row, "accuracy", "acc", "fraction_correct")
        if cnt is None or conf is None or acc is None or cnt <= 0:
            continue
        gap = abs(conf - acc)
        if gap > worst["gap"]:
            lo = f(row, "bin_lo", "lo", "low") or 0.0
            hi = f(row, "bin_hi", "hi", "high") or 1.0
            worst = {"bin": f"[{lo:.2f},{hi:.2f}]", "gap": float(gap),
                     "count": int(cnt), "conf": float(conf), "acc": float(acc)}
    return {
        "rows":            len(out_rows),
        "max_bin_gap":     round(worst["gap"], 4),
        "worst_bin":       worst["bin"],
        "worst_bin_count": worst.get("count", 0),
        # reliability curve and binned Murphy (1973) decomposition, added in 2.2.0
        "n_bins":          len(bins),
        "ece":             round(murphy["ece"], 4),
        "reliability":     round(murphy["reliability"], 5),
        "resolution":      round(murphy["resolution"], 5),
        "uncertainty":     round(murphy["uncertainty"], 5),
        "brier_binned":    round(murphy["brier_binned"], 5),
        "bins_outside_ci": sum(b["confidence_outside_ci"] for b in bins),
        "bins":            bins,
    }


# ******************************************************************************
# ** D19 — DECISION-THRESHOLD SUB-OPTIMAL
# ******************************************************************************
# Reads ``pipeline_predictions_with_probs.csv``: rows of
# (item_id, y_true, p_positive).
# Sweeps the binary decision threshold over [0.05, 0.95] and reports the
# one maximising Youden's J = sens(+) + sens(-) − 1.  Fires when the
# optimum is ≥ ``decision_threshold_distance_warning`` away from the
# current threshold (``decision_threshold_current``, default 0.5) and J improves.
# Use case: would have flagged our 0.36 threshold tuning opportunity.

def _decision_threshold_sweep(path: Path) -> dict:
    """Youden's J on the grid 0.05, 0.10, ..., 0.95 and at the current threshold.

    Among thresholds with the maximal J the one closest to the current
    threshold is taken, so a plateau that contains the current threshold
    gives no gain. Before 2.2.0 the first maximum won: a perfect classifier
    (J = 1 from 0.15 to 0.95) was told to move its threshold to 0.15.
    """
    p_pos:  list[float] = []
    y_true: list[int]   = []
    for row in rows(path):
        p = f(row, "p_positive", "p_pos", "p_tumor", "score", "prob")
        y = f(row, "y_true", "true", "label")
        if p is None or y is None:
            continue
        p_pos.append(float(p))
        y_true.append(int(y))
    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = sum(1 for y in y_true if y == 0)
    current = float(THRESHOLDS["decision_threshold_current"])
    out = {"n_pos": n_pos, "n_neg": n_neg, "current": current, "best": current,
           "j_current": 0.0, "j_best": 0.0, "n_at_max": 0, "band": (0, 0), "p": 1.0}
    if len(p_pos) < 10 or n_pos == 0 or n_neg == 0:
        return out

    def youden(t: float) -> float:
        tp = sum(1 for p, y in zip(p_pos, y_true) if y == 1 and p >= t)
        tn = sum(1 for p, y in zip(p_pos, y_true) if y == 0 and p < t)
        return tp / n_pos + tn / n_neg - 1.0

    grid = [k / 20 for k in range(1, 20)]
    js = {t: youden(t) for t in grid}
    j_max = max(js.values())
    at_max = [t for t in grid if js[t] >= j_max - 1e-12]
    j_current = youden(current)
    best = current if j_current >= j_max - 1e-12 else min(at_max, key=lambda t: (abs(t - current), t))
    # Items whose decision changes between the two thresholds: the gain in J is
    # (positives in the band)/n_pos - (negatives in the band)/n_neg. Fisher's
    # exact test asks whether the band takes a different share of positives
    # than of negatives, i.e. whether the gain exceeds sampling noise.
    from ..foundation.stats import fisher_exact_2x2
    lo, hi = min(best, current), max(best, current)
    k_pos = sum(1 for p, y in zip(p_pos, y_true) if y == 1 and lo <= p < hi)
    k_neg = sum(1 for p, y in zip(p_pos, y_true) if y == 0 and lo <= p < hi)
    p_value = fisher_exact_2x2([[k_pos, n_pos - k_pos], [k_neg, n_neg - k_neg]]) if best != current else 1.0
    out.update(best=best, j_current=j_current, j_best=max(j_max, j_current), n_at_max=len(at_max),
               band=(k_pos, k_neg), p=p_value)
    return out


def _decision_threshold_optimum(path: Path) -> tuple[float, float, int, int]:
    """(best_threshold, best_J, n_pos, n_neg); see :func:`_decision_threshold_sweep`."""
    s = _decision_threshold_sweep(path)
    return s["best"], s["j_best"], s["n_pos"], s["n_neg"]


def _decision_threshold_suboptimal(path: Path) -> bool:
    s = _decision_threshold_sweep(path)
    if s["n_pos"] == 0 or s["n_neg"] == 0:
        return False
    delta = float(THRESHOLDS["decision_threshold_distance_warning"])
    return (abs(s["best"] - s["current"]) >= delta and s["j_best"] > s["j_current"]
            and s["p"] < float(THRESHOLDS["decision_threshold_p_warning"]))


def _decision_threshold_summary(path: Path) -> dict:
    s = _decision_threshold_sweep(path)
    return {
        "rows":                s["n_pos"] + s["n_neg"],
        "n_positive":          s["n_pos"],
        "n_negative":          s["n_neg"],
        "current_threshold":   s["current"],
        "youden_j_at_current": round(s["j_current"], 4),
        "best_threshold":      round(s["best"], 3),
        "best_youden_j":       round(s["j_best"], 4),
        "youden_j_gain":       round(s["j_best"] - s["j_current"], 4),
        "thresholds_at_max":   s["n_at_max"],
        "distance_from_current": round(abs(s["best"] - s["current"]), 3),
        "band_positives_negatives": s["band"],
        "gain_p": round(s["p"], 6),
        "method": ("Youden's J on a 0.05 grid; Fisher exact test (two-sided) on the items "
                   "whose decision changes between the current and the best threshold"),
        "note": ("The optimum is chosen on these same rows, which biases the gain upwards; "
                 "confirm it on an independent split before adopting it."),
    }


# ******************************************************************************
# ** D20 — FAILURE CLUSTERING
# ******************************************************************************
# Reads ``pipeline_per_item_predictions.csv``: rows of
# (item_id, group_id, y_true, y_pred, p_top).
# Chi-square test of independence on the (group × correct/incorrect)
# 2-column table.  Fires when p < α and at least one group has ≥ 5
# items.  Use case: surfaces "errors concentrate in patient X /
# scanner Y / annotator Z" patterns automatically.

def _failure_clustering_table(path: Path) -> tuple[dict[str, list[int]], int]:
    """Return ``({group: [n_errors, n_correct]}, total_groups)``.

    Uses explicit None-checks instead of ``or``-fallbacks because a
    valid prediction value of ``0`` is falsy and would otherwise be
    silently replaced by the default sentinel — a classic Python bug
    that would erase every "predicted negative" row from the table.
    """
    table: dict[str, list[int]] = {}
    for row in rows(path):
        gid = text(row, "group_id", "group", "patient_id")
        if not gid:
            continue
        yt_val = f(row, "y_true", "true", "label")
        yp_val = f(row, "y_pred", "pred")
        if yt_val is None or yp_val is None:
            continue
        try:
            yt = int(yt_val)
            yp = int(yp_val)
        except (TypeError, ValueError):
            continue
        cell = table.setdefault(gid, [0, 0])
        if yt != yp:
            cell[0] += 1
        else:
            cell[1] += 1
    return table, len(table)


def _failure_clustering_present(path: Path) -> bool:
    table, n_groups = _failure_clustering_table(path)
    if n_groups < 2:
        return False
    # Drop tiny groups (n < 5) to stabilise the test.
    big_groups = {g: cnt for g, cnt in table.items() if sum(cnt) >= 5}
    if len(big_groups) < 2:
        return False
    contingency = [cnt for cnt in big_groups.values()]
    from ..foundation.stats import chi2_p_value
    p = chi2_p_value(contingency)
    return p < float(THRESHOLDS["failure_clustering_p_warning"])


def _failure_clustering_summary(path: Path) -> dict:
    table, n_groups = _failure_clustering_table(path)
    if n_groups == 0:
        return {"rows": 0}
    n_total_err = sum(c[0] for c in table.values())
    n_total     = sum(sum(c) for c in table.values())
    worst_g, worst_rate = "?", 0.0
    for g, c in table.items():
        if sum(c) >= 5:
            rate = c[0] / sum(c)
            if rate > worst_rate:
                worst_rate, worst_g = rate, g
    return {
        "rows":              n_total,
        "n_groups":          n_groups,
        "global_error_rate": round((n_total_err / n_total) if n_total > 0 else 0.0, 4),
        "worst_group":       worst_g,
        "worst_group_rate":  round(worst_rate, 4),
    }


# ******************************************************************************
# ** D21 — CROSS-CYCLE DRIFT
# ******************************************************************************
# Reads ``pipeline_metric_history.csv``, written by the pipeline: one row
# per monitoring cycle (or evaluation step) with the headline metric.
# Linear regression of the metric on the cycle index; fires when the
# fitted change is large relative to the metric's range AND the slope's
# t-test p-value is below α. Before 2.2.0 it read LAPPATO_MCB's own
# meta-log, whose only series were the harvested-paper and active-weakness
# counts: the audit's growth was reported as model drift.

def _cross_cycle_drift_series(path: Path) -> tuple[list[float], list[float]]:
    out_x: list[float] = []
    out_y: list[float] = []
    metric_col = column_used(path, "primary_metric", "metric_value", "score", "metric")
    for row in rows(path):
        cyc = f(row, "cycle", "cycle_n", "cycle_id", "step", "epoch", "period")
        metric = f(row, metric_col) if metric_col else None
        if cyc is None or metric is None:
            continue
        out_x.append(float(cyc))
        out_y.append(float(metric))
    return out_x, out_y


def _cross_cycle_drift_present(path: Path) -> bool | None:
    xs, ys = _cross_cycle_drift_series(path)
    if len(xs) < 5:
        return None  # too few cycles for a slope test: insufficient, not passed (before 2.3.0: passed)
    metric_range = max(ys) - min(ys) if ys else 0.0
    if metric_range <= 0.0:
        return False
    from ..foundation.stats import linear_regression_slope_p
    slope, _, p = linear_regression_slope_p(xs, ys)
    n_cycles = max(xs) - min(xs)
    total_change = abs(slope) * n_cycles
    rel_change = total_change / metric_range
    return (
        p < float(THRESHOLDS["drift_p_warning"])
        and rel_change >= float(THRESHOLDS["drift_total_change_warning"])
    )


def _cross_cycle_drift_summary(path: Path) -> dict:
    xs, ys = _cross_cycle_drift_series(path)
    if len(xs) < 2:
        return {"rows": len(xs)}
    from ..foundation.stats import linear_regression_slope_p, slope_interval
    slope, intercept, p = linear_regression_slope_p(xs, ys)
    ci = slope_interval(xs, ys)
    return {
        "rows":          len(xs),
        "n_cycles":      int(max(xs) - min(xs)) if xs else 0,
        "slope":         round(slope, 6),
        "slope_ci95":    (round(ci[0], 6), round(ci[1], 6)) if ci else None,
        "p_value":       round(p, 6),
        "metric_range":  round((max(ys) - min(ys)) if ys else 0.0, 4),
    }


# ******************************************************************************
# ** D22 — SMALL MINORITY CLASS IN A SPLIT
# ******************************************************************************
# Re-uses ``pipeline_class_counts.csv`` and needs its ``split`` column.
# ``small_minority_class`` judges the class totals over all splits; this
# rule judges each split, because a metric is estimated on one split and
# its precision depends on that split's minority count. Before 2.2.0 it
# repeated ``small_minority_class`` on the smallest row and its text
# promised the events "required for 80 % power": counts alone fix no
# power, which needs an effect size, α and the planned test. The summary
# reports, per split, the minority count and the widest 95 % Wilson
# interval a proportion estimated on that class can have (at p = 0.5).

def _minority_by_split(path: Path) -> dict[str, tuple[str, float, float]] | None:
    """split → (minority class, its count, split size); None without splits."""
    by_split: dict[str, dict[str, float]] = {}
    for row in rows(path):
        split = text(row, "split", "set")
        label = text(row, *_CLASS_COLUMNS)
        count = f(row, *_COUNT_COLUMNS)
        if split and label and count is not None:
            by_split.setdefault(split, {})
            by_split[split][label] = by_split[split].get(label, 0.0) + count
    if not by_split:
        return None
    out = {}
    for split, counts in by_split.items():
        label = min(counts, key=counts.get)
        out[split] = (label, counts[label], sum(counts.values()))
    return out


def _underpowered_cohort_present(path: Path) -> bool | None:
    splits = _minority_by_split(path)
    if splits is None:
        return None
    return any(count < THRESHOLDS["min_minority_n"] for _, count, _ in splits.values())


def _underpowered_cohort_summary(path: Path) -> dict:
    from ..foundation.stats import wilson_interval
    splits = _minority_by_split(path)
    if splits is None:
        return {"rows": len(rows(path)), "note": "no split column: evaluated per split only"}
    target = THRESHOLDS["min_minority_n"]
    per_split = {}
    for split, (label, count, size) in splits.items():
        low, high = wilson_interval(count / 2.0, count) if count > 0 else (0.0, 1.0)
        per_split[split] = {
            "n": int(size),
            "minority_class": label,
            "minority_count": int(count),
            "shortfall": max(0, int(target - count)),
            "max_ci95_half_width": round((high - low) / 2.0, 4),
        }
    smallest = min(per_split, key=lambda s: per_split[s]["minority_count"])
    return {
        "rows": len(rows(path)),
        "target": int(target),
        "smallest_split": smallest,
        "per_split": per_split,
        "note": "no power statement: power needs an effect size, alpha and the planned test",
    }


# ******************************************************************************
# ** D23 — COMPOSITIONAL SYNDROME DETECTOR
# ******************************************************************************
# Post-processor that fires when ≥ 80 % of a *named syndrome's* trigger
# detectors are active.  Doesn't read its own CSV — it inspects the
# active-card list of the current cycle.  ``LAPPATO_MCB._run_cycle``
# evaluates every detector, then this one looks at the names of the
# fired ones to decide whether a composite syndrome card is also
# emitted.  Encoded as a special "manifest sentinel": its
# ``evidence_check`` is True iff the composition condition holds, given
# a snapshot of all currently-fired detector ids.

SYNDROME_DEFINITIONS: dict[str, dict] = {
    "underpowered_imbalanced_clinical_cohort": {
        "trigger_ids": [
            "small_minority_class",
            "high_cross_seed_variance",
            "acc_BAC_gap_high",
        ],
        "min_active_fraction": 0.66,             # ≥ 2 of 3
        "title": ("Syndrome: underpowered imbalanced clinical cohort "
                  "(Riley 2019/2020 + Steyerberg 2019)"),
        "interpretation": (
            "The combination of small minority class, high cross-seed "
            "variance, and a measurable accuracy / balanced-accuracy "
            "gap is the canonical signature of a clinical-prediction "
            "cohort below the sample size required for stable "
            "evaluation (Riley et al., Stat Med 2019 and BMJ 2020; Steyerberg, Clinical "
            "Prediction Models 2019).  Chasing single-metric "
            "improvements without more data tends to amplify "
            "instability rather than reduce it."
        ),
    },
    "miscalibrated_modern_NN": {
        "trigger_ids": [
            "calibration_bin_gap",
            "prediction_confidence_collapsed",
        ],
        "min_active_fraction": 0.5,
        "title": ("Syndrome: miscalibrated modern neural network "
                  "(Guo et al. 2017)"),
        "interpretation": (
            "Modern neural networks tend to be over-confident; the "
            "combination of a populated calibration bin gap with a "
            "collapsed prediction histogram matches the Guo et al. "
            "2017 ICML diagnosis.  Temperature scaling fixes the "
            "uniform component; isotonic regression is required when "
            "the gap pattern is non-monotone across bins."
        ),
    },
}


def _syndrome_composition(detected: frozenset[str]) -> tuple[bool, dict]:
    """Composite rule: which syndromes the ids detected from evidence form.

    Detection calls it after the elementary rules with the ids whose
    status is ``detected`` in the same cycle (structural reminders are not
    measurements and do not count). Before 2.2.0 it read a set that no
    production code filled, so it never fired, and it named the library's
    own meta-log as its evidence file.
    """
    fired: list[str] = []
    for syndrome_name, sp in SYNDROME_DEFINITIONS.items():
        triggers   = set(sp["trigger_ids"])
        min_frac   = float(sp.get("min_active_fraction", 0.66))
        n_required = int(round(len(triggers) * min_frac))
        if len(triggers & detected) >= max(1, n_required):
            fired.append(syndrome_name)
    return bool(fired), {
        "detected_triggers": sorted(detected & {t for sp in SYNDROME_DEFINITIONS.values() for t in sp["trigger_ids"]}),
        "syndromes":         fired,
    }


# Append the seven v1.6 entries to MANIFEST (extending in place keeps
# the daemon discovery loop unchanged — it iterates ``MANIFEST`` only).
MANIFEST.extend([
    {
        "id": "subgroup_disparity",
        "title": "Failure rate is significantly higher in a subgroup of items",
        "evidence": "pipeline_subgroup_metrics.csv",
        "evidence_check": _subgroup_disparity_present,
        "evidence_summary": _subgroup_disparity_summary,
        "severity": "high",
        "queries": [
            "subgroup performance gap fairness machine learning",
            "stratified evaluation classifier rare subgroup",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Stratify training and evaluation by the offending subgroup; "
                       "consider subgroup-aware loss reweighting or per-subgroup "
                       "calibration before aggregating metrics.",
        "why_it_matters": "Aggregate metrics hide pockets of poor performance; "
                            "subgroup disparities often signal a confounder, a "
                            "labelling shortcut, or an unmodelled covariate.",
        "next_checks": [
            "Inspect feature distribution and class balance within the affected subgroup.",
            "Compare per-subgroup confidence calibration to the global one.",
        ],
        "success_criteria": [
            "No subgroup has an error rate ≥ 2× its key's rate with a Holm-adjusted Fisher p < 0.05.",
        ],
        "references": [
            "subgroup robustness",
            "fairness through awareness",
            "stratified evaluation",
        ],
    },
    {
        "id": "calibration_bin_gap",
        "title": "Reliability-diagram bin shows a confidence-vs-accuracy gap",
        "evidence": "pipeline_reliability_diagram.csv",
        "evidence_check": _calibration_bin_gap_present,
        "evidence_summary": _calibration_bin_gap_summary,
        "severity": "high",
        "queries": [
            "reliability diagram calibration neural network",
            "isotonic regression Platt scaling probability calibration",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Apply isotonic regression or Platt scaling on a held-out "
                       "calibration split.  Single-parameter temperature scaling "
                       "is INSUFFICIENT when the bin-level gap is non-monotone.",
        "why_it_matters": "A monotone temperature is the simplest fix but cannot "
                            "correct bin-specific gaps.  Identifying the worst-bin "
                            "tells you whether temperature scaling will work or "
                            "whether you need a non-parametric calibrator.",
        "next_checks": [
            "Plot the reliability diagram and inspect bin populations.",
            "Compare temperature-scaled ECE against isotonic-regression ECE.",
        ],
        "success_criteria": [
            "All populated bins have |conf − acc| ≤ 0.10.",
        ],
        "references": [
            "Guo et al. 2017 calibration",
            "isotonic regression probability",
            "expected calibration error",
        ],
    },
    {
        "id": "decision_threshold_suboptimal",
        "title": "Binary decision threshold is sub-optimal for the held-out set",
        "evidence": "pipeline_predictions_with_probs.csv",
        "evidence_check": _decision_threshold_suboptimal,
        "evidence_summary": _decision_threshold_summary,
        "severity": "high",
        "queries": [
            "Youden index optimal threshold ROC clinical",
            "decision threshold tuning class imbalance binary",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Replace the default 0.5 cut-off with the Youden's-J optimal "
                       "threshold tuned on a calibration split, never on the test set.",
        "why_it_matters": "The default 0.5 cut-off is rarely optimal under class "
                            "imbalance or asymmetric error costs; tuning the "
                            "threshold can convert false negatives into false "
                            "positives without retraining.",
        "next_checks": [
            "Sweep the threshold on the calibration split and report the chosen value.",
            "Compute the cost of FN vs FP for the deployment context.",
        ],
        "success_criteria": [
            "The deployment threshold is documented and reported alongside metrics.",
        ],
        "references": [
            "Youden J statistic",
            "operating point selection",
            "cost-sensitive classification",
        ],
    },
    {
        "id": "failure_clustering",
        "title": "Misclassifications cluster non-randomly across groups",
        "evidence": "pipeline_per_item_predictions.csv",
        "evidence_check": _failure_clustering_present,
        "evidence_summary": _failure_clustering_summary,
        "severity": "high",
        "queries": [
            "error clustering machine learning batch effect",
            "concentrated failures group level confound",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Investigate group-level confounders (acquisition site, "
                       "annotator, time window).  Consider group-aware "
                       "cross-validation to expose generalisation gaps.",
        "why_it_matters": "Clustered failures usually reveal an unmodelled "
                            "covariate.  Random-fold metrics will over-state "
                            "performance until the confound is accounted for.",
        "next_checks": [
            "Compute per-group precision and recall; inspect the worst group.",
            "Switch to group-aware k-fold and recompute the headline metric.",
        ],
        "success_criteria": [
            "Group-level chi-square p-value ≥ 0.05 on the failure × group table.",
        ],
        "references": [
            "leave-one-group-out CV",
            "batch effect machine learning",
            "subpopulation generalization",
        ],
    },
    {
        "id": "cross_cycle_drift",
        "title": "Headline metric drifts significantly across monitoring cycles",
        "evidence": "pipeline_metric_history.csv",
        "evidence_check": _cross_cycle_drift_present,
        "evidence_summary": _cross_cycle_drift_summary,
        "severity": "info",
        "queries": [
            "machine learning model drift monitoring",
            "performance degradation deployment time",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Investigate environment / data drift before further model "
                       "tuning.  Compare current vs baseline distributions at the "
                       "feature, label, and prediction levels.",
        "why_it_matters": "A linear trend in the headline metric across cycles "
                            "usually points to upstream data drift (acquisition, "
                            "labelling, preprocessing) rather than a model defect.",
        "next_checks": [
            "Run a population-stability index (PSI) on input features.",
            "Re-fit the model on the most recent window and compare metrics.",
        ],
        "success_criteria": [
            "Cross-cycle slope is statistically indistinguishable from zero.",
        ],
        "references": [
            "concept drift",
            "data drift detection",
            "ML monitoring pipelines",
        ],
    },
    {
        "id": "underpowered_cohort",
        "title": "A split has fewer minority-class items than min_minority_n",
        "evidence": "pipeline_class_counts.csv",
        "evidence_check": _underpowered_cohort_present,
        "evidence_summary": _underpowered_cohort_summary,
        "severity": "info",
        "queries": [
            "minimum sample size machine learning clinical prediction",
            "events per variable Riley sample size calculator",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Report the minority count of each split with the confidence "
                       "interval of every metric estimated on it; for a sample-size "
                       "target, use a calculation that states the effect size, α and "
                       "power (for clinical prediction models, Riley et al. 2020).",
        "why_it_matters": "A metric estimated on a split is as precise as that split's "
                            "minority class allows: with 100 minority items a recall "
                            "has a 95 % interval up to about ±0.10 wide.",
        "next_checks": [
            "Report a confidence interval for each metric on each split.",
            "Plan an external-cohort validation as a substitute for size growth.",
        ],
        "success_criteria": [
            "Every split's minority class reaches the target, or each metric's interval is reported.",
        ],
        "references": [
            "Riley 2019 sample size",
            "events per variable",
            "clinical prediction models",
        ],
    },
    {
        "id": "syndrome_composition",
        "title": "Two or more weakness cards combine into a named syndrome",
        # Composite rule: no evidence file; detection evaluates it after the
        # elementary rules, on the ids they detected in the same cycle.
        "evidence": None,
        "evidence_check": None,
        "composite": _syndrome_composition,
        "severity": "info",
        "queries": [
            "machine learning weakness combination diagnosis",
            "clinical prediction model validation checklist TRIPOD-AI",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Treat the combination as a single named syndrome rather "
                       "than three independent alerts; the recommended action is "
                       "the syndrome's collective transplant, not the sum of the "
                       "individual ones.",
        "why_it_matters": "Several weakness cards firing together usually point "
                            "to a single underlying cause; addressing them "
                            "individually wastes effort.",
        "next_checks": [
            "Read the syndrome's interpretation block (lappato_mcb.manifests."
            "pipeline_health.SYNDROME_DEFINITIONS).",
            "Apply the syndrome's collective transplant before the individual ones.",
        ],
        "success_criteria": [
            "After the syndrome's transplant is applied, < 50 % of its trigger "
            "cards remain active in the next cycle.",
        ],
        "references": [
            "diagnostic syndromes",
            "clinical model validation",
            "TRIPOD-AI",
        ],
    },
])


__all__ = ["MANIFEST", "RUN_TAG", "THRESHOLDS", "DEFAULT_THRESHOLDS",
           "override_thresholds", "SYNDROME_DEFINITIONS"]
