# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/manifests/survival.py
# ║ FUNCTION  Weakness manifest of the 'survival' domain: detector thresholds,
# ║           evidence checkers over the domain's CSVs, and the weakness entries
# ║           (literature queries and transplant guidance).
# ╚═════════════════════════════════════════════════════════════════════════════
"""Survival-analysis manifest."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from ..foundation.thresholds import ThresholdTable
from ._common import column_used, f, min_value, rows, summary, text, values

# ******************************************************************************
# ** DOMAIN IDENTITY AND THRESHOLDS
# ** Run tag, default detector thresholds (overridable from configuration).
# ******************************************************************************
RUN_TAG = "survival"

DEFAULT_THRESHOLDS = {
    "c_index_warning": 0.65,
    "calibration_slope_gap_warning": 0.20,
    "ph_p_warning": 0.05,
}
# Where each default comes from (kinds: foundation.thresholds.SOURCE_KINDS);
# a threshold not listed here is reported as unsourced.
THRESHOLD_SOURCES = {
    "ph_p_warning": ("convention", "conventional significance level alpha = 0.05"),
}
THRESHOLDS = ThresholdTable(__name__.rsplit(".", 1)[-1], DEFAULT_THRESHOLDS, THRESHOLD_SOURCES)


def override_thresholds(overrides: Mapping[str, float]) -> None:
    THRESHOLDS.override(overrides)


# ******************************************************************************
# ** EVIDENCE CHECKERS
# ** Detectors, summaries and severity graders over the domain's evidence CSVs.
# ******************************************************************************
def _c_index_low(path: Path) -> bool:
    vals = values(path, "c_index", "concordance")
    return bool(vals and min(vals) < THRESHOLDS["c_index_warning"])


def _c_index_summary(path: Path) -> dict:
    return summary(path, "min_c_index", min_value(path, "c_index", "concordance"))


def _calibration_slope_off(path: Path) -> bool:
    slopes = values(path, "calibration_slope", "slope")
    return any(abs(s - 1.0) > THRESHOLDS["calibration_slope_gap_warning"] for s in slopes)


def _calibration_summary(path: Path) -> dict:
    slopes = values(path, "calibration_slope", "slope")
    gap = max((abs(s - 1.0) for s in slopes), default=0.0)
    return summary(path, "max_slope_gap_from_1", gap)


def _ph_tests(path: Path) -> tuple[list[float], float | None]:
    """Per-covariate p-values and the global test's p-value (row ``GLOBAL``)."""
    column = column_used(path, "p", "p_value", "schoenfeld_p")
    per_covariate: list[float] = []
    global_p = None
    for row in rows(path):
        p = f(row, column) if column else None
        if p is None:
            continue
        if text(row, "covariate", "term", "variable").upper() == "GLOBAL":
            global_p = p
        else:
            per_covariate.append(p)
    return per_covariate, global_p


def _ph_violation(path: Path) -> bool:
    """Global test below α, or a per-covariate test below α after Holm.

    Before 2.2.0 the smallest of k per-covariate p-values was compared
    with α, so with 10 covariates and no violation the rule fired with
    probability up to 1 − 0.95^10 ≈ 0.40.
    """
    from ..foundation.stats import holm_adjust
    per_covariate, global_p = _ph_tests(path)
    alpha = THRESHOLDS["ph_p_warning"]
    if global_p is not None and global_p < alpha:
        return True
    return any(p < alpha for p in holm_adjust(per_covariate))


def _ph_summary(path: Path) -> dict:
    from ..foundation.stats import holm_adjust
    per_covariate, global_p = _ph_tests(path)
    adjusted = holm_adjust(per_covariate)
    return {
        "rows": len(rows(path)),
        "n_covariate_tests": len(per_covariate),
        "min_ph_test_p": round(min(per_covariate), 6) if per_covariate else None,
        "min_ph_test_p_holm": round(min(adjusted), 6) if adjusted else None,
        "global_test_p": round(global_p, 6) if global_p is not None else None,
        "method": f"Holm over {len(per_covariate)} covariate tests; GLOBAL row compared with alpha",
    }


# ******************************************************************************
# ** MANIFEST
# ** Weakness entries: evidence gate, queries and transplant guidance.
# ******************************************************************************
MANIFEST = [
    {
        "id": "low_discrimination",
        "title": "Survival discrimination is low",
        "evidence": "survival_discrimination.csv",
        "evidence_check": _c_index_low,
        "evidence_summary": _c_index_summary,
        "severity": "medium",
        "queries": ["survival analysis machine learning C index time dependent AUC", "random survival forest gradient boosting survival prediction"],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Compare Cox, random survival forests and gradient-boosted survival under time-aware validation.",
        "why_it_matters": "Low concordance means the model poorly orders patient risk.",
        "next_checks": ["Report C-index by time horizon.", "Compare time-dependent AUC."],
        "success_criteria": ["C-index exceeds 0.65 or improves over baseline."],
        "references": ["C-index", "time-dependent AUC", "survival prediction"],
    },
    {
        "id": "survival_calibration_slope_off",
        "title": "Survival calibration slope is far from 1",
        "evidence": "survival_calibration.csv",
        "evidence_check": _calibration_slope_off,
        "evidence_summary": _calibration_summary,
        "severity": "high",
        "queries": ["survival model calibration slope prediction", "calibration survival analysis risk prediction"],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Add horizon-specific calibration plots and recalibrate baseline risk if needed.",
        "why_it_matters": "Survival risk estimates are used for timing decisions, not only ranking.",
        "next_checks": ["Plot calibration by horizon.", "Report integrated Brier score."],
        "success_criteria": ["Calibration slope is within 0.20 of 1."],
        "references": ["survival calibration", "Brier score", "risk prediction"],
    },
    {
        "id": "proportional_hazards_violation",
        "title": "Proportional-hazards assumption may be violated",
        "evidence": "survival_ph_test.csv",
        "evidence_check": _ph_violation,
        "evidence_summary": _ph_summary,
        "severity": "medium",
        "queries": ["proportional hazards violation Schoenfeld residuals time varying effects", "Cox model time varying covariates survival"],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Use time-varying effects, stratification or non-PH survival models.",
        "why_it_matters": "PH violations can bias hazard estimates and interpretation.",
        "next_checks": ["Inspect Schoenfeld residuals.", "Fit time-varying coefficient models."],
        "success_criteria": ["PH violations are resolved or model choice changes."],
        "references": ["Schoenfeld residuals", "time-varying effects", "Cox model"],
    },
    {
        "id": "censoring_audit_missing",
        "title": "Censoring mechanism audit is not represented",
        "evidence": None,
        "evidence_check": None,
        "severity": "info",
        "queries": ["informative censoring survival analysis machine learning", "inverse probability censoring weights survival prediction"],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Report censoring by subgroup and consider IPCW sensitivity analysis.",
        "why_it_matters": "Informative censoring can distort survival estimates.",
        "next_checks": ["Plot censoring by subgroup.", "Run IPCW sensitivity analysis."],
        "success_criteria": ["Censoring assumptions are documented and stress-tested."],
        "references": ["informative censoring", "IPCW", "survival analysis"],
    },
    {
        "id": "competing_risks_missing",
        "title": "Competing-risks analysis is not represented",
        "evidence": None,
        "evidence_check": None,
        "severity": "info",
        "queries": ["competing risks survival machine learning cause specific hazard Fine Gray", "competing risk prediction cumulative incidence"],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Check whether competing events exist and compare cause-specific or Fine-Gray models.",
        "why_it_matters": "Ignoring competing risks can overestimate event probabilities.",
        "next_checks": ["Count competing events.", "Report cumulative incidence."],
        "success_criteria": ["Competing-risk handling matches the clinical question."],
        "references": ["competing risks", "Fine Gray", "cumulative incidence"],
    },
]

