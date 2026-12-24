# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/manifests/tabular_generic.py
# ║ FUNCTION  Weakness manifest of the 'tabular_generic' domain: detector thresholds,
# ║           evidence checkers over the domain's CSVs, and the weakness entries
# ║           (literature queries and transplant guidance).
# ╚═════════════════════════════════════════════════════════════════════════════
"""Generic tabular ML manifest.

Expected CSVs:
  - tabular_calibration.csv: brier or ece
  - tabular_imbalance.csv: class, support or share
  - tabular_drift.csv: feature, psi or ks
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from ..foundation.thresholds import ThresholdTable
from ._common import column_used, f, max_value, rows, summary, values

# ******************************************************************************
# ** DOMAIN IDENTITY AND THRESHOLDS
# ** Run tag, default detector thresholds (overridable from configuration).
# ******************************************************************************
RUN_TAG = "tabular_generic"

DEFAULT_THRESHOLDS = {
    "brier_warning": 0.10,
    "ece_warning": 0.05,
    "minority_share_warning": 0.10,
    "psi_warning": 0.20,
    "ks_warning": 0.10,
    # significance level of the KS test, applied when sample sizes are given
    "ks_p_warning": 0.05,
}
# Where each default comes from (kinds: foundation.thresholds.SOURCE_KINDS);
# a threshold not listed here is reported as unsourced.
THRESHOLD_SOURCES = {
    "ks_p_warning": ("convention", "conventional significance level alpha = 0.05"),
}
THRESHOLDS = ThresholdTable(__name__.rsplit(".", 1)[-1], DEFAULT_THRESHOLDS, THRESHOLD_SOURCES)


def override_thresholds(overrides: Mapping[str, float]) -> None:
    THRESHOLDS.override(overrides)


# ******************************************************************************
# ** EVIDENCE CHECKERS
# ** Detectors, summaries and severity graders over the domain's evidence CSVs.
# ******************************************************************************
def _calibration_poor(path: Path) -> bool | None:
    """ECE above ``ece_warning``; None (insufficient) when the file has no ECE.

    The Brier score mixes calibration with discrimination and with the base
    rate (Murphy 1973: Brier = reliability - resolution + uncertainty), so a
    high Brier score alone does not show miscalibration. Before 2.2.0 Brier
    0.25 with ECE 0 fired this detector.
    """
    if not values(path, "ece"):
        return None
    return max_value(path, "ece") > THRESHOLDS["ece_warning"]


def _calibration_summary(path: Path) -> dict:
    brier = max_value(path, "brier", "brier_score")
    return {
        "rows": len(rows(path)),
        "max_ece": round(max_value(path, "ece"), 4),
        "max_brier": round(brier, 4),
        # reported, not used to fire: Brier is not a calibration measure on its own
        "brier_above_brier_warning": brier > THRESHOLDS["brier_warning"],
    }


def _imbalance_present(path: Path) -> bool:
    shares = values(path, "share")
    if shares:
        return min(shares) < THRESHOLDS["minority_share_warning"]
    supports = values(path, "support", "count")
    total = sum(supports)
    return bool(total and min(supports) / total < THRESHOLDS["minority_share_warning"])


def _imbalance_summary(path: Path) -> dict:
    shares = values(path, "share")
    if not shares:
        supports = values(path, "support", "count")
        total = sum(supports)
        shares = [(s / total) for s in supports] if total else []
    return summary(path, "min_class_share", min(shares) if shares else 0.0)


def _ks_rows(path: Path) -> list[tuple[float, float | None]]:
    """(KS statistic, asymptotic p-value or None) per feature row.

    The p-value needs ``n_reference`` and ``n_current``; without them only the
    effect size is known. Before 2.2.0 the statistic alone decided, so the same
    KS = 0.15 fired with 100 and with 100 000 rows.
    """
    from ..foundation.stats import ks_two_sample_p
    column = column_used(path, "ks", "ks_stat")
    out: list[tuple[float, float | None]] = []
    if column is None:
        return out
    for row in rows(path):
        d = f(row, column)
        if d is None:
            continue
        n1, n2 = f(row, "n_reference", "n_ref"), f(row, "n_current", "n_cur")
        out.append((d, ks_two_sample_p(d, n1, n2) if n1 and n2 else None))
    return out


def _ks_holm(ks: list[tuple[float, float | None]]) -> list[float | None]:
    """Holm-adjusted p-values over the features that have one, in row order."""
    from ..foundation.stats import holm_adjust
    adjusted = iter(holm_adjust([p for _, p in ks if p is not None]))
    return [next(adjusted) if p is not None else None for _, p in ks]


def _ks_drift(path: Path) -> bool:
    """KS above ``ks_warning`` and, when sizes are given, Holm-adjusted p below α.

    One KS test per feature: the family is every feature with a p-value.
    """
    alpha = THRESHOLDS["ks_p_warning"]
    ks = _ks_rows(path)
    return any(d > THRESHOLDS["ks_warning"] and (p is None or p < alpha)
               for (d, _), p in zip(ks, _ks_holm(ks)))


def _drift_detected(path: Path) -> bool:
    return max_value(path, "psi") > THRESHOLDS["psi_warning"] or _ks_drift(path)


def _drift_summary(path: Path) -> dict:
    ks = _ks_rows(path)
    tested = [p for _, p in ks if p is not None]
    return {
        "rows": len(rows(path)),
        "max_psi": round(max_value(path, "psi"), 4),
        "max_ks": round(max_value(path, "ks", "ks_stat"), 4),
        "ks_rows_with_p_value": len(tested),
        "min_ks_p_value": round(min(tested), 6) if tested else None,
        "min_ks_p_value_holm": (round(min(p for p in _ks_holm(ks) if p is not None), 6)
                                if tested else None),
        "ks_significance": (f"tested (asymptotic two-sample KS, Holm over {len(tested)} features)" if tested
                            else "not assessed: add n_reference and n_current"),
    }


# ******************************************************************************
# ** MANIFEST
# ** Weakness entries: evidence gate, queries and transplant guidance.
# ******************************************************************************
MANIFEST = [
    {
        "id": "probability_calibration",
        "title": "Tabular probabilities are poorly calibrated",
        "evidence": "tabular_calibration.csv",
        "evidence_check": _calibration_poor,
        "evidence_summary": _calibration_summary,
        "severity": "medium",
        "queries": [
            "tabular machine learning calibration Brier ECE",
            "isotonic Platt calibration gradient boosting tabular",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Add held-out calibration and report ECE with its binning, reliability curves and the Brier decomposition.",
        "why_it_matters": "Poor probability calibration makes threshold-based tabular decisions brittle.",
        "next_checks": ["Plot reliability by fold.", "Compare sigmoid, isotonic and beta calibration."],
        "success_criteria": ["ECE falls below 0.05.", "Brier score improves without AUC loss."],
        "references": ["probability calibration", "Brier score", "expected calibration error"],
    },
    {
        "id": "class_imbalance",
        "title": "Minority class share is low",
        "evidence": "tabular_imbalance.csv",
        "evidence_check": _imbalance_present,
        "evidence_summary": _imbalance_summary,
        "severity": "medium",
        "queries": [
            "class imbalance tabular classification focal loss reweighting",
            "imbalanced learning gradient boosting threshold moving",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Compare class weighting, threshold moving and PR-AUC model selection.",
        "why_it_matters": "Aggregate scores can hide weak minority-class recall.",
        "next_checks": ["Report per-class precision and recall.", "Inspect PR curves by subgroup."],
        "success_criteria": ["Minority recall improves.", "PR-AUC improves under the same split."],
        "references": ["imbalanced learning", "focal loss", "PR-AUC"],
    },
    {
        "id": "feature_drift",
        "title": "Feature drift is visible between train and evaluation data",
        "evidence": "tabular_drift.csv",
        "evidence_check": _drift_detected,
        "evidence_summary": _drift_summary,
        "severity": "high",
        "queries": [
            "dataset shift tabular machine learning population stability index",
            "covariate shift monitoring tabular model drift",
        ],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Add drift-aware validation, PSI/KS monitoring and recent-window retraining checks.",
        "why_it_matters": "Tabular models often fail silently when input distributions move.",
        "next_checks": ["Rank drifting features.", "Compare temporal and random splits."],
        "success_criteria": ["High-PSI features are explained or mitigated.", "Temporal validation gap shrinks."],
        "references": ["dataset shift", "covariate shift", "population stability index"],
    },
    {
        "id": "leakage_audit_missing",
        "title": "No explicit target-leakage audit is represented",
        "evidence": None,
        "evidence_check": None,
        "severity": "info",
        "queries": ["target leakage detection tabular machine learning", "data leakage prevention predictive modeling"],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Add leakage checks for post-outcome features, duplicate entities and split contamination.",
        "why_it_matters": "Leakage can create impressive validation scores that disappear in deployment.",
        "next_checks": ["Audit feature timestamps.", "Check duplicate entity overlap across splits."],
        "success_criteria": ["No post-target fields remain.", "Entity overlap across splits is zero."],
        "references": ["target leakage", "data leakage", "temporal validation"],
    },
    {
        "id": "missingness_audit_missing",
        "title": "Missingness mechanism is not explicitly audited",
        "evidence": None,
        "evidence_check": None,
        "severity": "info",
        "queries": ["missing data imputation tabular machine learning MNAR", "missingness indicators gradient boosting tabular"],
        "sources": ["arXiv", "OpenAlex", "Crossref"],
        "transplant": "Report missingness by feature/class and compare imputation plus missingness indicators.",
        "why_it_matters": "Missingness can encode measurement policy rather than the target process.",
        "next_checks": ["Plot missingness by label.", "Compare simple and model-based imputation."],
        "success_criteria": ["Missingness-sensitive features are documented.", "Imputation choice is stable."],
        "references": ["missing data", "imputation", "MNAR"],
    },
]

