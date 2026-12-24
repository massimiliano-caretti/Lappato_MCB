# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/manifests/fairness.py
# ║ FUNCTION  Weakness manifest of the 'fairness' domain: detector thresholds,
# ║           evidence checkers over the domain's CSVs, and the weakness entries
# ║           (literature queries and transplant guidance).
# ╚═════════════════════════════════════════════════════════════════════════════
"""Fairness and subgroup-performance manifest."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from ..foundation.thresholds import ThresholdTable
from ._common import column_used, f, rows, spread, summary

# ******************************************************************************
# ** DOMAIN IDENTITY AND THRESHOLDS
# ** Run tag, default detector thresholds (overridable from configuration).
# ******************************************************************************
RUN_TAG = "fairness"

DEFAULT_THRESHOLDS = {
    "subgroup_metric_gap_warning": 0.10,
    "equal_opportunity_gap_warning": 0.10,
    "calibration_gap_warning": 0.05,
    # significance level of the homogeneity test, applied when counts are given
    "subgroup_p_warning": 0.05,
}
THRESHOLD_SOURCES = {
    "subgroup_p_warning": ("convention", "conventional significance level alpha = 0.05"),
}
THRESHOLDS = ThresholdTable(__name__.rsplit(".", 1)[-1], DEFAULT_THRESHOLDS, THRESHOLD_SOURCES)


def override_thresholds(overrides: Mapping[str, float]) -> None:
    THRESHOLDS.override(overrides)


# ******************************************************************************
# ** EVIDENCE CHECKERS
# ** Detectors, summaries and severity graders over the domain's evidence CSVs.
# ******************************************************************************
# A gap between subgroup metrics is also produced by sampling noise: with
# 30 positives per group, TPRs of 0.70 and 0.83 are compatible with the same
# rate. When the file gives the counts behind a proportion (``n`` for
# accuracy, ``n_positive`` for TPR), the gap must also pass a chi-square test
# of homogeneity over all groups (one test per file, so no selection among
# pairs; Fisher's exact test when there are two groups). AUC and F1 are not proportions of one count: their gap is judged
# without a test. Before 2.3.0 the gap alone decided.

def _homogeneity_p(path: Path, column: str | None, counts: list[float | None]) -> float | None:
    """Homogeneity p over groups x (successes, failures) for a proportion column.

    Fisher's exact test for two groups (small expected counts are common:
    few false negatives), the chi-square test for three or more. None when
    the column is not a proportion of one count or a count is missing.
    """
    from ..foundation.stats import chi2_p_value, fisher_exact_2x2
    if column not in ("accuracy", "tpr", "recall", "sensitivity"):
        return None
    table = []
    for row, n in zip(rows(path), counts):
        rate = f(row, column)
        if rate is None:
            continue
        if n is None or n <= 0:
            return None
        hits = round(rate * n)
        table.append([hits, n - hits])
    if len(table) < 2:
        return None
    return fisher_exact_2x2(table) if len(table) == 2 else chi2_p_value(table)


def _significant(gap: float, p: float | None, limit: float) -> bool:
    return gap > limit and (p is None or p < THRESHOLDS["subgroup_p_warning"])


def _performance(path: Path) -> tuple[str | None, float, float | None]:
    column = column_used(path, "auc", "accuracy", "f1")
    p = _homogeneity_p(path, column, [f(r, "n", "support") for r in rows(path)])
    return column, spread(path, "auc", "accuracy", "f1"), p


def _tpr(path: Path) -> tuple[str | None, float, float | None]:
    column = column_used(path, "tpr", "recall", "sensitivity")
    p = _homogeneity_p(path, column, [f(r, "n_positive", "positives") for r in rows(path)])
    return column, spread(path, "tpr", "recall", "sensitivity"), p


def _gap_summary(path: Path, key: str, measured: tuple[str | None, float, float | None]) -> dict:
    column, gap, p = measured
    out = summary(path, key, gap)
    out["metric"] = column
    if p is None:
        out["method"] = "spread of the metric across groups; no counts (or not a proportion), no test"
    else:
        out.update({"homogeneity_p": round(p, 6),
                    "method": ("spread across groups; homogeneity over all groups: Fisher exact "
                               "for two groups, chi-square for more")})
    return out


def _subgroup_gap(path: Path) -> bool:
    _, gap, p = _performance(path)
    return _significant(gap, p, THRESHOLDS["subgroup_metric_gap_warning"])


def _subgroup_summary(path: Path) -> dict:
    return _gap_summary(path, "subgroup_metric_gap", _performance(path))


def _equal_opportunity_gap(path: Path) -> bool:
    _, gap, p = _tpr(path)
    return _significant(gap, p, THRESHOLDS["equal_opportunity_gap_warning"])


def _equal_opportunity_summary(path: Path) -> dict:
    return _gap_summary(path, "equal_opportunity_gap", _tpr(path))


def _calibration_gap(path: Path) -> bool:
    """Spread of per-subgroup ECE.

    2.1 fell back to the Brier score, whose subgroup differences also reflect
    different base rates (the uncertainty term), not only calibration.
    """
    return spread(path, "ece") > THRESHOLDS["calibration_gap_warning"]


def _calibration_summary(path: Path) -> dict:
    return summary(path, "calibration_gap", spread(path, "ece"))


# ******************************************************************************
# ** MANIFEST
# ** Weakness entries: evidence gate, queries and transplant guidance.
# ******************************************************************************
MANIFEST = [
    {
        "id": "subgroup_performance_gap",
        "title": "Performance differs materially across subgroups",
        "evidence": "fairness_subgroups.csv",
        "evidence_check": _subgroup_gap,
        "evidence_summary": _subgroup_summary,
        "severity": "high",
        "queries": ["subgroup performance disparity machine learning fairness evaluation", "model fairness subgroup analysis performance gaps"],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Report subgroup metrics and inspect data support, labels and thresholds for weak groups.",
        "why_it_matters": "Averages can hide harm concentrated in a subgroup.",
        "next_checks": ["Report confidence intervals by subgroup.", "Inspect weak-subgroup errors."],
        "success_criteria": ["Metric gap falls below 0.10 or is explicitly justified."],
        "references": ["subgroup fairness", "performance disparity", "fairness evaluation"],
    },
    {
        "id": "equal_opportunity_gap",
        "title": "Recall/TPR differs across protected groups",
        "evidence": "fairness_equal_opportunity.csv",
        "evidence_check": _equal_opportunity_gap,
        "evidence_summary": _equal_opportunity_summary,
        "severity": "high",
        "queries": ["equal opportunity fairness machine learning true positive rate gap", "fair classification equal opportunity constraints"],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Evaluate group-specific thresholds or fairness-constrained training after domain review.",
        "why_it_matters": "TPR gaps mean qualified positives are missed unevenly.",
        "next_checks": ["Plot ROC/PR by group.", "Test threshold policies by group."],
        "success_criteria": ["TPR gap falls below 0.10 under approved policy."],
        "references": ["equal opportunity", "fair classification", "thresholding"],
    },
    {
        "id": "subgroup_calibration_gap",
        "title": "Calibration differs across subgroups",
        "evidence": "fairness_calibration.csv",
        "evidence_check": _calibration_gap,
        "evidence_summary": _calibration_summary,
        "severity": "medium",
        "queries": ["subgroup calibration fairness machine learning", "multi calibration algorithm fairness risk prediction"],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Report calibration curves by subgroup and compare multi-calibration or subgroup recalibration.",
        "why_it_matters": "Equal scores should mean comparable risk across groups.",
        "next_checks": ["Plot reliability by group.", "Compare subgroup recalibration."],
        "success_criteria": ["Subgroup ECE gap falls below 0.05."],
        "references": ["calibration fairness", "multi-calibration", "risk prediction"],
    },
    {
        "id": "sensitive_attribute_policy_missing",
        "title": "Sensitive-attribute policy is not represented",
        "evidence": None,
        "evidence_check": None,
        "severity": "info",
        "queries": ["sensitive attributes fairness machine learning governance", "fairness evaluation protected attributes data collection"],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Document which subgroup attributes are available, allowed and appropriate for evaluation.",
        "why_it_matters": "Fairness measurement depends on lawful and context-appropriate subgroup data.",
        "next_checks": ["Document attribute provenance.", "Review policy constraints."],
        "success_criteria": ["Fairness audit scope is documented."],
        "references": ["fairness governance", "protected attributes", "model audit"],
    },
    {
        "id": "intersectional_audit_missing",
        "title": "Intersectional subgroup audit is not represented",
        "evidence": None,
        "evidence_check": None,
        "severity": "info",
        "queries": ["intersectional fairness machine learning subgroup audit", "fairness gerrymandering subgroup machine learning"],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Add intersectional subgroup slices with minimum support rules.",
        "why_it_matters": "Single-axis fairness can miss harms at intersections.",
        "next_checks": ["Generate supported intersectional slices.", "Flag low-support slices separately."],
        "success_criteria": ["Critical intersections have measured metrics or documented support limits."],
        "references": ["intersectional fairness", "fairness gerrymandering", "subgroup audit"],
    },
]

