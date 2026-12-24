# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/capture/metrics.py
# ║ FUNCTION  Metrics computed from labels and scores in pure Python: ROC AUC,
# ║           accuracy, balanced accuracy, F1, Brier score, reliability bins
# ║           and ECE, PSI, the two-sample KS statistic, sample variance.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Metrics for evidence capture (standard library only).

Each function follows the definition scikit-learn documents for the metric
of the same name; ``tests/unit/capture`` compares them with scikit-learn.
"""
from __future__ import annotations

import bisect
import math
from collections import Counter
from collections.abc import Sequence
from typing import Any


# ******************************************************************************
# ** CLASSIFICATION METRICS
# ******************************************************************************
def roc_auc(y01: Sequence[int], p: Sequence[float]) -> float | None:
    """Area under the ROC curve (Mann-Whitney U with mid-ranks); None if one class is absent."""
    n_pos = sum(1 for y in y01 if y == 1)
    n_neg = len(y01) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = sorted(range(len(p)), key=p.__getitem__)
    ranks = [0.0] * len(p)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and p[order[j + 1]] == p[order[i]]:
            j += 1
        mid = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = mid
        i = j + 1
    rank_sum = sum(r for r, y in zip(ranks, y01) if y == 1)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def accuracy(y: Sequence[Any], pred: Sequence[Any]) -> float | None:
    return sum(a == b for a, b in zip(y, pred)) / len(y) if y else None


def balanced_accuracy(y: Sequence[Any], pred: Sequence[Any]) -> float | None:
    """Mean recall over the classes present in ``y``."""
    if not y:
        return None
    recalls = []
    for cls in set(y):
        idx = [i for i, v in enumerate(y) if v == cls]
        recalls.append(sum(pred[i] == cls for i in idx) / len(idx))
    return sum(recalls) / len(recalls)


def f1(y: Sequence[Any], pred: Sequence[Any], positive: Any = None) -> float | None:
    """F1 of ``positive`` (binary), or the macro F1 over the classes of ``y`` and ``pred``."""
    if not y:
        return None

    def one(cls: Any) -> float:
        tp = sum(1 for a, b in zip(y, pred) if a == cls and b == cls)
        fp = sum(1 for a, b in zip(y, pred) if a != cls and b == cls)
        fn = sum(1 for a, b in zip(y, pred) if a == cls and b != cls)
        return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0

    if positive is not None:
        return one(positive)
    classes = sorted(set(y) | set(pred), key=repr)
    return sum(one(c) for c in classes) / len(classes)


def recall(y: Sequence[Any], pred: Sequence[Any], positive: Any) -> float | None:
    pos = [i for i, v in enumerate(y) if v == positive]
    return sum(pred[i] == positive for i in pos) / len(pos) if pos else None


def brier(y01: Sequence[int], p: Sequence[float]) -> float | None:
    """Mean squared difference between the positive-class probability and the outcome."""
    return sum((pi - yi) ** 2 for yi, pi in zip(y01, p)) / len(y01) if y01 else None


# ******************************************************************************
# ** CALIBRATION
# ******************************************************************************
def reliability_bins(confidence: Sequence[float], correct: Sequence[bool],
                     n_bins: int = 10) -> list[dict[str, float]]:
    """Equal-width bins of top-label confidence (Guo et al. 2017); empty bins omitted."""
    groups: dict[int, list[int]] = {}
    for i, c in enumerate(confidence):
        b = min(int(c * n_bins), n_bins - 1)
        groups.setdefault(b, []).append(i)
    out = []
    for b in sorted(groups):
        idx = groups[b]
        out.append({
            "bin_lo": round(b / n_bins, 6),
            "bin_hi": round((b + 1) / n_bins, 6),
            "count": len(idx),
            "mean_confidence": sum(confidence[i] for i in idx) / len(idx),
            "accuracy": sum(1 for i in idx if correct[i]) / len(idx),
        })
    return out


def expected_calibration_error(bins: Sequence[dict[str, float]]) -> float | None:
    """Count-weighted mean |accuracy − confidence| over the bins."""
    total = sum(b["count"] for b in bins)
    if not total:
        return None
    return sum(b["count"] * abs(b["accuracy"] - b["mean_confidence"]) for b in bins) / total


def histogram(values: Sequence[float], n_bins: int = 10) -> list[dict[str, float]]:
    """Share of values in each of ``n_bins`` equal-width bins of [0, 1] (bin centres)."""
    counts = [0] * n_bins
    for v in values:
        counts[min(max(int(v * n_bins), 0), n_bins - 1)] += 1
    n = len(values)
    return [{"bin": round((b + 0.5) / n_bins, 6), "share": (c / n if n else 0.0), "count": c}
            for b, c in enumerate(counts)]


# ******************************************************************************
# ** DISTRIBUTION SHIFT
# ******************************************************************************
_PSI_FLOOR = 1e-4   # proportion floor of an empty bin, so that the logarithm is finite


def psi(reference: Sequence[float], current: Sequence[float], n_bins: int = 10) -> float | None:
    """Population stability index over bins cut at the reference deciles."""
    if len(reference) < 2 or not current:
        return None
    ref = sorted(reference)
    edges = sorted({ref[int(len(ref) * k / n_bins)] for k in range(1, n_bins)})

    def shares(values: Sequence[float]) -> list[float]:
        counts = Counter(bisect.bisect_right(edges, v) for v in values)
        return [max(counts.get(b, 0) / len(values), _PSI_FLOOR) for b in range(len(edges) + 1)]

    r, c = shares(reference), shares(current)
    return sum((ci - ri) * math.log(ci / ri) for ri, ci in zip(r, c))


def psi_categorical(reference: Sequence[Any], current: Sequence[Any]) -> float | None:
    """Population stability index over the categories of both samples."""
    if not reference or not current:
        return None
    rc, cc = Counter(reference), Counter(current)
    total = 0.0
    for cat in set(rc) | set(cc):
        ri = max(rc.get(cat, 0) / len(reference), _PSI_FLOOR)
        ci = max(cc.get(cat, 0) / len(current), _PSI_FLOOR)
        total += (ci - ri) * math.log(ci / ri)
    return total


def ks_statistic(reference: Sequence[float], current: Sequence[float]) -> float | None:
    """Two-sample Kolmogorov-Smirnov statistic: largest gap between the two empirical CDFs."""
    if not reference or not current:
        return None
    a, b = sorted(reference), sorted(current)
    d = 0.0
    for v in sorted(set(a) | set(b)):
        d = max(d, abs(bisect.bisect_right(a, v) / len(a) - bisect.bisect_right(b, v) / len(b)))
    return d


def variance(values: Sequence[float]) -> float | None:
    """Sample variance (n − 1); None with fewer than two values."""
    n = len(values)
    if n < 2:
        return None
    mu = sum(values) / n
    return sum((v - mu) ** 2 for v in values) / (n - 1)


__all__ = [
    "accuracy",
    "balanced_accuracy",
    "brier",
    "expected_calibration_error",
    "f1",
    "histogram",
    "ks_statistic",
    "psi",
    "psi_categorical",
    "recall",
    "reliability_bins",
    "roc_auc",
    "variance",
]
