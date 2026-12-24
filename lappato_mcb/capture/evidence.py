# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/capture/evidence.py
# ║ FUNCTION  Compute and write the evidence CSVs of pipeline_health,
# ║           tabular_generic and fairness from objects a pipeline already
# ║           holds: labels, scores, splits, ids, groups, features, cross-
# ║           validation and search results, training history, annotations.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Evidence capture: from in-memory results to schema-valid evidence files.

``capture_evidence`` writes every file it can compute from what it is given
and says, for every other file, what is missing. Each written file is
validated against its schema before the function returns.
"""
from __future__ import annotations

import csv
import hashlib
import os
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..validation import load_schema, spec_for_evidence, validate_file
from . import metrics as m
from .arrays import as_list, as_table, class_scores, column, number, same_length

CAPTURE_DOMAINS = ("pipeline_health", "tabular_generic", "fairness")
EVALUATION_SPLITS = ("test", "external", "held_out", "held-out", "validation")
INTERNAL_SPLITS = ("cv", "internal", "validation")
EXTERNAL_SPLITS = ("test", "external", "held_out", "held-out")
_CV_NAMES = {"roc_auc": "auc", "auc": "auc", "accuracy": "accuracy",
             "balanced_accuracy": "balanced_accuracy", "f1": "f1", "f1_macro": "f1",
             "f1_binary": "f1"}


# ******************************************************************************
# ** RESULT
# ******************************************************************************
@dataclass
class CaptureReport:
    """What ``capture_evidence`` wrote, what it could not write and why."""

    checkpoints: Path
    written: dict[str, int] = field(default_factory=dict)      # file -> data rows
    skipped: dict[str, str] = field(default_factory=dict)      # file -> what is missing
    notes: list[str] = field(default_factory=list)
    problems: dict[str, list[str]] = field(default_factory=dict)

    @property
    def domains(self) -> list[str]:
        """Domains whose schemas list at least one written file."""
        out = []
        for domain in CAPTURE_DOMAINS:
            if set(load_schema(domain).get("evidence_files", {})) & set(self.written):
                out.append(domain)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"checkpoints": str(self.checkpoints), "written": dict(self.written),
                "skipped": dict(self.skipped), "notes": list(self.notes),
                "problems": dict(self.problems), "domains": self.domains}


# ******************************************************************************
# ** WRITING
# ******************************************************************************
def _write(report: CaptureReport, filename: str, columns: list[str], rows: list[dict]) -> None:
    """Write atomically (a reader never sees a half-written file), then validate."""
    path = report.checkpoints / filename
    # a fresh name opened with "x" respects the umask (mkstemp would create the file 0600)
    tmp = report.checkpoints / f".{filename}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        with tmp.open("x", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: _cell(v) for k, v in row.items()})
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    report.written[filename] = len(rows)
    report.skipped.pop(filename, None)
    spec = spec_for_evidence(filename)
    if spec is not None:
        result = validate_file(path, spec)
        problems = list(result["missing_required"]) + list(result["invalid_values"])
        if problems:
            report.problems[filename] = problems


def _cell(value: Any) -> Any:
    if isinstance(value, float):
        return f"{value:.10g}"
    if isinstance(value, bool):
        return int(value)
    return value


def _skip(report: CaptureReport, filename: str, reason: str) -> None:
    if filename not in report.written:
        report.skipped.setdefault(filename, reason)


# ******************************************************************************
# ** LABELS, CLASSES, SPLITS
# ******************************************************************************
def _sorted_classes(values: Sequence[Any]) -> list[Any]:
    unique = list(dict.fromkeys(values))
    try:
        return sorted(unique)
    except TypeError:
        return sorted(unique, key=repr)


def _resolve_classes(y: list[Any], classes: Any, estimator: Any) -> list[Any]:
    if classes is not None:
        return as_list(classes, "classes")
    if estimator is not None and hasattr(estimator, "classes_"):
        return as_list(estimator.classes_, "classes")
    return _sorted_classes(y)


def _evaluation_rows(split: list[str] | None, evaluation_split: str | None) -> tuple[list[int] | None, str]:
    if split is None:
        return None, "all"
    present = set(split)
    if evaluation_split is not None:
        name = evaluation_split.strip().lower()
        if name not in present:
            raise ValueError(f"evaluation_split {evaluation_split!r} is not among the splits {sorted(present)}")
    else:
        name = next((s for s in EVALUATION_SPLITS if s in present), "")
        if not name:
            raise ValueError(f"no evaluation split among {sorted(present)}: name one with evaluation_split "
                             f"(expected one of {list(EVALUATION_SPLITS)})")
    return [i for i, s in enumerate(split) if s == name], name


# ******************************************************************************
# ** CLASS COUNTS
# ******************************************************************************
def _class_counts(report: CaptureReport, y: list[Any], split: list[str] | None) -> None:
    if split is None:
        counts = Counter(y)
        rows = [{"class": c, "count": counts[c]} for c in _sorted_classes(list(counts))]
        _write(report, "pipeline_class_counts.csv", ["class", "count"], rows)
    else:
        counts = Counter(zip(split, y))
        rows = [{"split": s, "class": c, "count": n} for (s, c), n in sorted(counts.items(), key=repr)]
        _write(report, "pipeline_class_counts.csv", ["split", "class", "count"], rows)
    if split is not None and "train" in split:
        train = [v for v, s in zip(y, split) if s == "train"]
    else:
        train = y
    counts = Counter(train)
    total = sum(counts.values())
    rows = [{"class": c, "support": counts[c], "share": counts[c] / total}
            for c in _sorted_classes(list(counts))]
    _write(report, "tabular_imbalance.csv", ["class", "share", "support"], rows)
    if split is not None and "train" in split:
        report.notes.append("tabular_imbalance.csv: class shares of the train split")


# ******************************************************************************
# ** PREDICTIONS
# ******************************************************************************
def _classification_metrics(y: list[Any], pred: list[Any], p_pos: list[float] | None,
                            positive: Any, binary: bool) -> dict[str, float]:
    out: dict[str, float] = {}
    if binary and p_pos is not None:
        auc = m.roc_auc([int(v == positive) for v in y], p_pos)
        if auc is not None:
            out["auc"] = auc
    out["accuracy"] = m.accuracy(y, pred)
    out["balanced_accuracy"] = m.balanced_accuracy(y, pred)
    out["f1"] = m.f1(y, pred, positive if binary else None)
    return {k: v for k, v in out.items() if v is not None}


def _predictions(report: CaptureReport, *, y: list[Any], idx: list[int], eval_name: str,
                 classes: list[Any], positive: Any, scores: dict[str, list] | None,
                 pred: list[Any] | None, ids: list[str], threshold: float) -> None:
    binary = len(classes) == 2
    ye = [y[i] for i in idx]
    if scores is None:
        for fn in ("pipeline_predictions_with_probs.csv", "pipeline_prediction_distribution.csv",
                   "pipeline_reliability_diagram.csv", "tabular_calibration.csv"):
            _skip(report, fn, "needs y_score (class probabilities)")
        return
    p_top = [scores["p_top"][i] for i in idx]
    top_pred = [classes[scores["top_index"][i]] for i in idx]
    if binary:
        p_pos = [scores["p_positive"][i] for i in idx]
        y01 = [int(v == positive) for v in ye]
        _write(report, "pipeline_predictions_with_probs.csv", ["item_id", "y_true", "p_positive"],
               [{"item_id": ids[i], "y_true": t, "p_positive": p} for i, t, p in zip(idx, y01, p_pos)])
        _write(report, "pipeline_prediction_distribution.csv", ["bin", "share", "count"],
               m.histogram(p_pos))
        if threshold != 0.5:
            report.notes.append(f"decision_threshold_current should be set to {threshold} in "
                                "[thresholds.pipeline_health] for decision_threshold_suboptimal")
    else:
        _skip(report, "pipeline_predictions_with_probs.csv", "binary classification only")
        # A top-label histogram cannot tell a confident model from a collapsed one.
        _skip(report, "pipeline_prediction_distribution.csv",
              "binary classification only (histogram of p(positive))")
    bins = m.reliability_bins(p_top, [a == b for a, b in zip(top_pred, ye)])
    _write(report, "pipeline_reliability_diagram.csv",
           ["bin_lo", "bin_hi", "count", "mean_confidence", "accuracy"], bins)
    row: dict[str, Any] = {"split": eval_name, "ece": m.expected_calibration_error(bins)}
    if binary:
        row["brier"] = m.brier(y01, p_pos)
    _write(report, "tabular_calibration.csv", ["split", "brier", "ece", "n"], [{**row, "n": len(idx)}])
    report.notes.append(f"calibration and prediction files use the {eval_name!r} rows "
                        f"({len(idx)} items); ECE is top-label, 10 equal-width bins")


def _per_split_metrics(report: CaptureReport, *, y: list[Any], split: list[str] | None,
                       classes: list[Any], positive: Any, scores: dict[str, list] | None,
                       pred: list[Any] | None, cv_means: dict[str, float] | None) -> None:
    filename = "pipeline_external_validation.csv"
    rows: list[dict[str, Any]] = []
    if cv_means:
        rows.append({"split": "cv", **cv_means})
    if split is not None and pred is not None:
        binary = len(classes) == 2
        for name in _sorted_classes(list(set(split))):
            if name == "train":
                continue          # resubstitution scores would measure overfitting, not transfer
            idx = [i for i, s in enumerate(split) if s == name]
            p_pos = [scores["p_positive"][i] for i in idx] if scores and binary else None
            rows.append({"split": name, **_classification_metrics(
                [y[i] for i in idx], [pred[i] for i in idx], p_pos, positive, binary)})
    names = {r["split"] for r in rows}
    if names & set(INTERNAL_SPLITS) and names & set(EXTERNAL_SPLITS):
        _write(report, filename, ["split", "auc", "accuracy", "balanced_accuracy", "f1"], rows)
    else:
        _skip(report, filename, "needs an internal estimate (cv_results or a 'validation' split) "
                                "and an external one (a 'test' or 'external' split)")


# ******************************************************************************
# ** SUBGROUPS AND CLUSTERS
# ******************************************************************************
def _groups(report: CaptureReport, *, groups: Any, n: int, idx: list[int], y: list[Any],
            pred: list[Any] | None, scores: dict[str, list] | None, classes: list[Any],
            positive: Any, sensitive_attribute: str | None, min_group_size: int) -> None:
    fairness = ("fairness_subgroups.csv", "fairness_equal_opportunity.csv", "fairness_calibration.csv")
    if groups is None:
        _skip(report, "pipeline_subgroup_metrics.csv", "needs groups ({key: values per item})")
        for fn in fairness:
            _skip(report, fn, "needs groups and a sensitive_attribute")
        return
    if pred is None:
        for fn in ("pipeline_subgroup_metrics.csv", *fairness):
            _skip(report, fn, "needs y_pred or y_score")
        return
    if hasattr(groups, "columns") and hasattr(groups, "to_numpy"):
        groups = {str(c): groups[c] for c in groups.columns}
    if not isinstance(groups, Mapping):
        groups = {"group": groups}
    keyed = {str(k): [str(v) for v in as_list(v, f"groups[{k!r}]")] for k, v in groups.items()}
    for k, v in keyed.items():
        same_length(f"groups[{k!r}]", v, n)
    rows = []
    for key, values in keyed.items():
        counts: dict[str, list[int]] = {}
        for i in idx:
            c = counts.setdefault(values[i], [0, 0])
            c[0] += 1
            c[1] += int(pred[i] != y[i])
        for value in _sorted_classes(list(counts)):
            n_items, n_err = counts[value]
            rows.append({"subgroup_key": key, "subgroup_value": value, "n": n_items,
                         "n_errors": n_err, "error_rate": n_err / n_items})
    _write(report, "pipeline_subgroup_metrics.csv",
           ["subgroup_key", "subgroup_value", "n", "n_errors", "error_rate"], rows)

    if sensitive_attribute is None and len(keyed) == 1:
        sensitive_attribute = next(iter(keyed))
    if sensitive_attribute is None:
        for fn in fairness:
            _skip(report, fn, "several group keys: name the sensitive_attribute")
        return
    if sensitive_attribute not in keyed:
        raise ValueError(f"sensitive_attribute {sensitive_attribute!r} is not a key of groups {sorted(keyed)}")
    binary = len(classes) == 2
    values = keyed[sensitive_attribute]
    perf, tpr, cal, small = [], [], [], []
    for value in _sorted_classes(list({values[i] for i in idx})):
        gi = [i for i in idx if values[i] == value]
        if len(gi) < min_group_size:
            small.append(value)
            continue
        yg, pg = [y[i] for i in gi], [pred[i] for i in gi]
        p_pos = [scores["p_positive"][i] for i in gi] if scores and binary else None
        perf.append({"group": value, "n": len(gi),
                     **_classification_metrics(yg, pg, p_pos, positive, binary)})
        if binary and sum(v == positive for v in yg) >= min_group_size // 2:
            tpr.append({"group": value, "n": len(gi), "n_positive": sum(v == positive for v in yg),
                        "tpr": m.recall(yg, pg, positive)})
        if scores is not None and len(gi) >= 100:
            conf = [scores["p_top"][i] for i in gi]
            correct = [classes[scores["top_index"][i]] == y[i] for i in gi]
            row = {"group": value, "n": len(gi),
                   "ece": m.expected_calibration_error(m.reliability_bins(conf, correct))}
            if binary:
                row["brier"] = m.brier([int(v == positive) for v in yg], p_pos)
            cal.append(row)
    if small:
        report.notes.append(f"fairness files: groups of {sensitive_attribute!r} with fewer than "
                            f"{min_group_size} evaluated items left out: {small}")
    for fn, rows_, cols, why in (
            ("fairness_subgroups.csv", perf, ["group", "n", "auc", "accuracy", "f1"], ""),
            ("fairness_equal_opportunity.csv", tpr, ["group", "n", "n_positive", "tpr"],
             f"binary labels and at least {min_group_size // 2} positives in two groups"),
            ("fairness_calibration.csv", cal, ["group", "n", "ece", "brier"],
             "y_score and at least 100 evaluated items in two groups")):
        if len(rows_) >= 2:
            _write(report, fn, cols, rows_)
        else:
            _skip(report, fn, why or f"at least two groups with {min_group_size} evaluated items")
    if "fairness_calibration.csv" in report.written:
        report.notes.append("fairness_calibration.csv: ECE is biased upwards in small groups; "
                            "compare groups of similar size")


def _clusters(report: CaptureReport, *, cluster_ids: Any, n: int, idx: list[int], y: list[Any],
              pred: list[Any] | None, scores: dict[str, list] | None, classes: list[Any],
              ids: list[str]) -> None:
    filename = "pipeline_per_item_predictions.csv"
    if cluster_ids is None or pred is None:
        _skip(report, filename, "needs cluster_ids (patient, site, session...) and predictions")
        return
    clusters = [str(v) for v in as_list(cluster_ids, "cluster_ids")]
    same_length("cluster_ids", clusters, n)
    index = {c: k for k, c in enumerate(classes)}
    rows = [{"item_id": ids[i], "group_id": clusters[i], "y_true": index.get(y[i], -1),
             "y_pred": index.get(pred[i], -1),
             "p_top": scores["p_top"][i] if scores else ""} for i in idx]
    _write(report, filename, ["item_id", "group_id", "y_true", "y_pred", "p_top"], rows)


# ******************************************************************************
# ** FEATURES: VARIANCE, DRIFT, DUPLICATES
# ******************************************************************************
def _numeric_column(values: list[Any]) -> list[float] | None:
    present = [v for v in values if v is not None and not (isinstance(v, str) and not v.strip())]
    nums = [number(v) for v in present]
    if not present or any(x is None for x in nums):
        return None
    return [x for x in nums if x is not None]


def _features(report: CaptureReport, *, X: Any, X_reference: Any, X_current: Any,
              feature_names: Sequence[str] | None, n: int, split: list[str] | None,
              idx: list[int], ids_given: bool) -> None:
    table = as_table(X, feature_names) if X is not None else None
    if table is not None:
        same_length("X", table[1], n)
    train_idx = [i for i, s in enumerate(split) if s == "train"] if split and "train" in split else None

    # variance of each numeric feature, on the training rows when there are any
    if table is not None:
        names, rows = table
        base = [rows[i] for i in train_idx] if train_idx else rows
        out, skipped = [], 0
        for j, name in enumerate(names):
            col = _numeric_column(column(base, j))
            var = m.variance(col) if col is not None else None
            if var is None:
                skipped += 1
                continue
            out.append({"feature": name, "variance": var})
        if out:
            _write(report, "pipeline_feature_variance.csv", ["feature", "variance"], out)
        if skipped:
            report.notes.append(f"pipeline_feature_variance.csv: {skipped} non-numeric or empty "
                                "feature(s) left out")
    else:
        _skip(report, "pipeline_feature_variance.csv", "needs X")

    # drift between a reference sample and a current one
    if X_reference is not None and X_current is not None:
        ref_names, ref_rows = as_table(X_reference, feature_names)
        cur_names, cur_rows = as_table(X_current, feature_names)
        label = "X_reference vs X_current"
    elif table is not None and train_idx and idx:
        ref_names = cur_names = table[0]
        ref_rows = [table[1][i] for i in train_idx]
        cur_rows = [table[1][i] for i in idx]
        label = "train rows vs evaluation rows"
    else:
        ref_names = cur_names = []
        ref_rows = cur_rows = []
        label = ""
    if label:
        cur_index = {name: j for j, name in enumerate(cur_names)}
        out = []
        for j, name in enumerate(ref_names):
            if name not in cur_index:
                continue
            ref_col = column(ref_rows, j)
            cur_col = column(cur_rows, cur_index[name])
            ref_num, cur_num = _numeric_column(ref_col), _numeric_column(cur_col)
            if ref_num is not None and cur_num is not None:
                out.append({"feature": name, "psi": m.psi(ref_num, cur_num),
                            "ks": m.ks_statistic(ref_num, cur_num),
                            "n_reference": len(ref_num), "n_current": len(cur_num)})
            else:
                out.append({"feature": name, "psi": m.psi_categorical(
                    [str(v) for v in ref_col], [str(v) for v in cur_col]),
                    "n_reference": len(ref_col), "n_current": len(cur_col)})
        out = [r for r in out if r["psi"] is not None]
        if out:
            _write(report, "tabular_drift.csv", ["feature", "psi", "ks", "n_reference", "n_current"], out)
            report.notes.append(f"tabular_drift.csv: {label}; PSI on reference deciles "
                                "(categories for non-numeric features), two-sample KS")
    else:
        _skip(report, "tabular_drift.csv", "needs X with a 'train' split and an evaluation split, "
                                           "or X_reference and X_current")

    # identical rows in train and evaluation, when no item ids were given
    if not ids_given:
        if table is not None and train_idx and idx:
            def digest(row: list[Any]) -> str:
                return "row:" + hashlib.sha256(repr([_cell(v) for v in row]).encode()).hexdigest()[:16]
            train_ids = {digest(table[1][i]) for i in train_idx}
            test_ids = {digest(table[1][i]) for i in idx}
            _overlap_rows(report, train_ids, test_ids)
            report.notes.append("pipeline_split_overlap.csv: no item ids given; ids are hashes of "
                                "the feature rows, so the overlap counts identical rows")
        else:
            _skip(report, "pipeline_split_overlap.csv",
                  "needs item_ids (or X) with a 'train' split and an evaluation split")


def _overlap_rows(report: CaptureReport, train_ids: set[str], test_ids: set[str]) -> None:
    rows = [{"id": i, "train": int(i in train_ids), "test": int(i in test_ids)}
            for i in sorted(train_ids | test_ids)]
    _write(report, "pipeline_split_overlap.csv", ["id", "train", "test"], rows)


# ******************************************************************************
# ** CROSS-VALIDATION, SEARCH, IMPORTANCE, HISTORY, ANNOTATIONS
# ******************************************************************************
def _cv(report: CaptureReport, cv_results: Any) -> dict[str, float] | None:
    filename = "pipeline_cv_metrics.csv"
    if cv_results is None:
        _skip(report, filename, "needs cv_results (cross_validate output, or {metric: scores})")
        return None
    if isinstance(cv_results, Mapping):
        per_metric = {}
        for key, vals in cv_results.items():
            name = _CV_NAMES.get(str(key).removeprefix("test_"))
            if name and name not in per_metric:
                per_metric[name] = [float(v) for v in as_list(vals, str(key))]
        if not per_metric:
            raise ValueError("cv_results has none of the metrics "
                             f"{sorted(set(_CV_NAMES))} (optionally prefixed by 'test_')")
        k = min(len(v) for v in per_metric.values())
        rows = [{"fold": i, **{name: vals[i] for name, vals in per_metric.items()}} for i in range(k)]
        label = "fold"
    else:
        rows = []
        for i, entry in enumerate(cv_results):
            row = {"seed": entry.get("seed", i)}
            for key, value in entry.items():
                name = _CV_NAMES.get(str(key).removeprefix("test_"))
                if name:
                    row[name] = float(value)
            rows.append(row)
        label = "seed"
    cols = [label] + [c for c in ("accuracy", "balanced_accuracy", "f1", "auc") if any(c in r for r in rows)]
    _write(report, filename, cols, rows)
    means = {}
    for c in cols[1:]:
        vals = [r[c] for r in rows if c in r]
        means[c] = sum(vals) / len(vals)
    return means


def _search(report: CaptureReport, search_results: Any, held_out: float | None) -> None:
    filename = "pipeline_hyperparameter_search.csv"
    if search_results is None:
        _skip(report, filename, "needs search_results (cv_results_ of a search, or scores per trial)")
        return
    best_index = getattr(search_results, "best_index_", None)
    if hasattr(search_results, "cv_results_"):
        search_results = search_results.cv_results_
    if isinstance(search_results, Mapping):
        key = "mean_test_score" if "mean_test_score" in search_results else next(
            (k for k in search_results if str(k).startswith("mean_test_")), None)
        if key is None:
            raise ValueError("search_results has no mean_test_score")
        scores = as_list(search_results[key], key)
    else:
        scores = as_list(search_results, "search_results")
    rows = [{"trial": i, "score": float(s)} for i, s in enumerate(scores) if number(s) is not None]
    columns = ["trial", "score"]
    if held_out is not None and rows:
        best = (next((r for r in rows if r["trial"] == best_index), None) if best_index is not None
                else max(rows, key=lambda r: r["score"]))
        if best is not None:
            best["held_out_score"] = float(held_out)
            columns.append("held_out_score")
    elif rows:
        report.notes.append(f"{filename}: no search_held_out_score, so overfitting to validation "
                            "cannot be measured")
    _write(report, filename, columns, rows)


def _importance(report: CaptureReport, feature_importances: Any, estimator: Any,
                feature_names: Sequence[str] | None, X: Any) -> None:
    filename = "pipeline_feature_importance.csv"
    names = list(feature_names) if feature_names is not None else None
    if names is None and X is not None:
        names = as_table(X)[0]
    if names is None and estimator is not None and hasattr(estimator, "feature_names_in_"):
        names = as_list(estimator.feature_names_in_, "feature_names_in_")
    values = None
    source = ""
    if isinstance(feature_importances, Mapping):
        names, values = [str(k) for k in feature_importances], list(feature_importances.values())
        source = "given"
    elif feature_importances is not None:
        values, source = as_list(feature_importances, "feature_importances"), "given"
    elif estimator is not None and hasattr(estimator, "feature_importances_"):
        values, source = as_list(estimator.feature_importances_, "feature_importances_"), \
            "estimator.feature_importances_"
    elif estimator is not None and hasattr(estimator, "coef_"):
        coef = as_list(estimator.coef_, "y_score")
        rows = coef if coef and isinstance(coef[0], list) else [coef]
        values = [sum(abs(r[j]) for r in rows) / len(rows) for j in range(len(rows[0]))]
        source = "|estimator.coef_| (comparable only when features share a scale)"
    if values is None:
        _skip(report, filename, "needs feature_importances or an estimator with "
                                "feature_importances_ or coef_")
        return
    if names is None:
        names = [f"x{i}" for i in range(len(values))]
    if len(names) != len(values):
        raise ValueError(f"{len(values)} importances for {len(names)} features")
    _write(report, filename, ["feature", "gain"],
           [{"feature": n_, "gain": float(v)} for n_, v in zip(names, values)])
    report.notes.append(f"pipeline_feature_importance.csv: {source}")


def _history(report: CaptureReport, loss_history: Any, metric_history: Any) -> None:
    if loss_history is not None:
        if hasattr(loss_history, "history"):          # Keras History
            loss_history = loss_history.history
        rows = []
        if isinstance(loss_history, Mapping):
            train = loss_history.get("loss", loss_history.get("train_loss"))
            if "eval_metric" in loss_history:
                metric_key = "eval_metric"
            else:
                metric_key = next((k for k in loss_history if str(k).startswith("val_") and k != "val_loss"),
                                  "val_loss" if "val_loss" in loss_history else None)
            if train is None or metric_key is None:
                raise ValueError("loss_history needs 'loss' (or 'train_loss') and a validation series")
            ev = as_list(loss_history[metric_key], metric_key)
            for i, (a, b) in enumerate(zip(as_list(train, "loss"), ev)):
                rows.append({"epoch": i + 1, "train_loss": float(a), "eval_metric": float(b)})
            report.notes.append(f"pipeline_loss_curve.csv: eval_metric is {metric_key!r}")
        else:
            for i, entry in enumerate(loss_history):
                epoch, loss, metric = entry if len(entry) == 3 else (i + 1, *entry)
                rows.append({"epoch": epoch, "train_loss": float(loss), "eval_metric": float(metric)})
        _write(report, "pipeline_loss_curve.csv", ["epoch", "train_loss", "eval_metric"], rows)
    else:
        _skip(report, "pipeline_loss_curve.csv", "needs loss_history (per-epoch loss and a validation metric)")
    if metric_history is not None:
        if isinstance(metric_history, Mapping):
            pairs = list(metric_history.items())
        else:
            items = as_list(metric_history, "metric_history")
            pairs = [tuple(v) if isinstance(v, (list, tuple)) else (i, v) for i, v in enumerate(items)]
        rows = [{"cycle": c, "primary_metric": float(v)} for c, v in pairs]
        _write(report, "pipeline_metric_history.csv", ["cycle", "primary_metric"], rows)
    else:
        _skip(report, "pipeline_metric_history.csv", "needs metric_history (headline metric per cycle)")


def _missing(value: Any) -> bool:
    if value is None or isinstance(value, str) and not value.strip():
        return True
    return isinstance(value, float) and value != value      # NaN


def _annotations(report: CaptureReport, annotations: Any, ids: list[str] | None) -> None:
    filename = "pipeline_label_noise.csv"
    if annotations is None:
        _skip(report, filename, "needs annotations (one row of labels per item, one column per annotator)")
        return
    _, rows_ = as_table(annotations)
    rows = []
    for i, labels in enumerate(rows_):
        given = [str(v) for v in labels if not _missing(v)]
        if len(given) < 2:
            continue
        item = ids[i] if ids and i < len(ids) else str(i)
        rows.append({"item": item, "annotators_agree": int(len(set(given)) == 1)})
    if rows:
        _write(report, filename, ["item", "annotators_agree"], rows)
    else:
        _skip(report, filename, "no item has two or more annotations")


# ******************************************************************************
# ** ENTRY POINT
# ******************************************************************************
def capture_evidence(
    checkpoints: str | Path,
    *,
    y_true: Any = None,
    y_score: Any = None,
    y_pred: Any = None,
    classes: Any = None,
    positive_label: Any = None,
    split: Any = None,
    evaluation_split: str | None = None,
    item_ids: Any = None,
    groups: Any = None,
    sensitive_attribute: str | None = None,
    cluster_ids: Any = None,
    X: Any = None,
    X_reference: Any = None,
    X_current: Any = None,
    feature_names: Sequence[str] | None = None,
    cv_results: Any = None,
    search_results: Any = None,
    search_held_out_score: float | None = None,
    feature_importances: Any = None,
    estimator: Any = None,
    loss_history: Any = None,
    metric_history: Any = None,
    annotations: Any = None,
    threshold: float = 0.5,
    threshold_selected_on: str | None = None,
    min_group_size: int = 30,
) -> CaptureReport:
    """Compute the evidence files of pipeline_health, tabular_generic and fairness.

    Every argument except ``checkpoints`` is optional: each file is written
    when what it needs is given, and ``CaptureReport.skipped`` says what is
    missing for the others. Arrays may be lists, NumPy arrays or pandas
    objects; nothing outside the standard library is imported.

    Args:
        checkpoints: Folder to write into (created if missing).
        y_true: Label of every item (all splits).
        y_score: Probabilities: one per item for the positive class, or one
            row per item in the order of ``classes`` (``predict_proba``).
        y_pred: Predicted labels; derived from ``y_score`` when omitted
            (positive class at ``threshold`` for two classes, else argmax).
        classes: Class order of ``y_score``; default ``estimator.classes_``,
            else the sorted labels.
        positive_label: Positive class of a binary task; default the second class.
        split: Split of every item: ``train``, ``validation``, ``test``, ``external``...
        evaluation_split: Split whose rows feed the prediction files; default
            the first of test, external, held_out, validation.
        item_ids: Id of every item; used for the train/test overlap.
        groups: ``{key: value per item}`` (or a DataFrame): subgroup error rates.
        sensitive_attribute: Key of ``groups`` used for the fairness files.
        cluster_ids: Patient, site or session of every item: failure clustering.
        X: Features of every item (same rows as ``y_true``): variance of each
            feature, drift between train and evaluation rows, identical rows.
        X_reference, X_current: Two feature samples to compare for drift
            (training data and production data, say), instead of ``X``.
        feature_names: Names of the columns of ``X``.
        cv_results: ``sklearn.model_selection.cross_validate`` output, a
            ``{metric: per-fold scores}`` mapping, or a list of per-seed dicts.
        search_results: A fitted search (``cv_results_``), its ``cv_results_``,
            or one score per trial.
        search_held_out_score: Score of the selected trial, with the search's
            metric, on data the search did not see (for a fitted search:
            ``search.score(X_test, y_test)``); written on the best trial's
            row. Without it ``hyperparameter_overfit_to_validation`` is
            insufficient.
        feature_importances: Importances (mapping or sequence); default from
            ``estimator.feature_importances_`` or ``|estimator.coef_|``.
        estimator: Fitted estimator, used for ``classes_`` and importances.
        loss_history: Keras ``History``, ``{"loss": [...], "val_<metric>": [...]}``
            or ``(epoch, train_loss, eval_metric)`` rows.
        metric_history: Headline metric per monitoring cycle.
        annotations: One row per item with the label of each annotator.
        threshold: Decision threshold of the positive class.
        threshold_selected_on: Split on which ``threshold`` was chosen.
        min_group_size: Smallest evaluated group kept in the fairness files.

    Returns:
        A ``CaptureReport``. ``problems`` lists schema problems of written
        files; it is empty unless the inputs hold invalid values.
    """
    folder = Path(checkpoints)
    folder.mkdir(parents=True, exist_ok=True)
    report = CaptureReport(checkpoints=folder)

    y = as_list(y_true, "y_true") if y_true is not None else None
    if y is None:
        if X_reference is None or X_current is None:
            raise ValueError("give y_true, or X_reference and X_current for drift alone")
        _features(report, X=None, X_reference=X_reference, X_current=X_current,
                  feature_names=feature_names, n=0, split=None, idx=[], ids_given=True)
        _history(report, loss_history, metric_history)
        _annotations(report, annotations, None)
        return report
    n = len(y)
    sp = [str(s).strip().lower() for s in as_list(split, "split")] if split is not None else None
    same_length("split", sp, n)
    ids = [str(v) for v in as_list(item_ids, "item_ids")] if item_ids is not None else None
    same_length("item_ids", ids, n)
    row_ids = ids or [f"i{i}" for i in range(n)]
    classes_ = _resolve_classes(y, classes, estimator)
    unknown = set(y) - set(classes_)
    if unknown:
        raise ValueError(f"labels {sorted(unknown, key=repr)} are not among classes {classes_}")
    if positive_label is None:
        positive = classes_[1] if len(classes_) == 2 else None
    else:
        positive = positive_label
        if positive not in classes_:
            raise ValueError(f"positive_label {positive!r} is not among classes {classes_}")
    idx, eval_name = _evaluation_rows(sp, evaluation_split)
    idx = idx if idx is not None else list(range(n))

    scores = None
    if y_score is not None:
        scores = class_scores(y_score, classes_, positive)
        same_length("y_score", scores["p_top"], n)
    if y_pred is not None:
        pred = as_list(y_pred, "y_pred")
        same_length("y_pred", pred, n)
    elif scores is not None:
        if len(classes_) == 2:
            other = classes_[0] if positive == classes_[1] else classes_[1]
            pred = [positive if p >= threshold else other for p in scores["p_positive"]]
        else:
            pred = [classes_[k] for k in scores["top_index"]]
    else:
        pred = None

    _class_counts(report, y, sp)
    _predictions(report, y=y, idx=idx, eval_name=eval_name, classes=classes_, positive=positive,
                 scores=scores, pred=pred, ids=row_ids, threshold=threshold)
    cv_means = _cv(report, cv_results)
    _per_split_metrics(report, y=y, split=sp, classes=classes_, positive=positive, scores=scores,
                       pred=pred, cv_means=cv_means)
    _groups(report, groups=groups, n=n, idx=idx, y=y, pred=pred, scores=scores, classes=classes_,
            positive=positive, sensitive_attribute=sensitive_attribute, min_group_size=min_group_size)
    _clusters(report, cluster_ids=cluster_ids, n=n, idx=idx, y=y, pred=pred, scores=scores,
              classes=classes_, ids=row_ids)
    if ids is not None and sp is not None and "train" in sp:
        _overlap_rows(report, {ids[i] for i, s in enumerate(sp) if s == "train"}, {ids[i] for i in idx})
    _features(report, X=X, X_reference=X_reference, X_current=X_current, feature_names=feature_names,
              n=n, split=sp, idx=idx if sp is not None else [], ids_given=ids is not None)
    if ids is not None and (sp is None or "train" not in sp):
        _skip(report, "pipeline_split_overlap.csv", "needs a 'train' split")
    _search(report, search_results, search_held_out_score)
    _importance(report, feature_importances, estimator, feature_names, X)
    _history(report, loss_history, metric_history)
    _annotations(report, annotations, ids)
    if threshold_selected_on is not None:
        _write(report, "pipeline_threshold_audit.csv", ["stage", "split"],
               [{"stage": "threshold_selection", "split": threshold_selected_on.strip().lower()},
                {"stage": "final_report", "split": eval_name}])
    else:
        _skip(report, "pipeline_threshold_audit.csv", "needs threshold_selected_on")
    return report


__all__ = ["CAPTURE_DOMAINS", "CaptureReport", "capture_evidence"]
