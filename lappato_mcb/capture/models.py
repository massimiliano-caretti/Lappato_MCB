# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/capture/models.py
# ║ FUNCTION  One call from a scikit-learn classifier to a detection report:
# ║           predictions on every split, repeated cross-validation, feature
# ║           importance, evidence files, then the detectors.
# ╚═════════════════════════════════════════════════════════════════════════════
"""``audit_model``: evidence and detections for a scikit-learn classifier.

scikit-learn is imported inside the function, so the package stays
importable without it (``pip install "lappato_mcb[sklearn]"``).
"""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..detection import Detection, detect
from ..foundation.settings import Settings, get_settings
from .arrays import as_list, as_table
from .evidence import CaptureReport, capture_evidence


# ******************************************************************************
# ** RESULT
# ******************************************************************************
@dataclass
class ModelAudit:
    """Evidence written for a model and the detections run on it."""

    capture: CaptureReport
    detections: dict[str, list[Detection]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def detected(self) -> dict[str, list[str]]:
        """Weakness ids detected from evidence, per domain."""
        return {d: [x.weakness for x in dets if x.status == "detected"] for d, dets in self.detections.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "capture": self.capture.to_dict(),
            "notes": list(self.notes),
            "detections": {d: [{"weakness": x.weakness, "status": x.status, "severity": x.severity,
                                "summary": x.evidence_summary} for x in dets]
                           for d, dets in self.detections.items()},
        }


# ******************************************************************************
# ** HELPERS
# ******************************************************************************
def _sklearn():
    try:
        import sklearn.base
        import sklearn.exceptions
        import sklearn.inspection
        import sklearn.metrics
        import sklearn.model_selection
        import sklearn.utils.validation
    except ImportError as exc:  # pragma: no cover - exercised without scikit-learn
        raise ImportError('audit_model needs scikit-learn: pip install "lappato_mcb[sklearn]"') from exc
    return sklearn


def _parts(named: Sequence[tuple[str, Any, Any]]) -> list[tuple[str, Any, Any]]:
    out = []
    for name, X, y in named:
        if (X is None) != (y is None):
            raise ValueError(f"give both X_{name} and y_{name}, or neither")
        if X is not None:
            out.append((name, X, y))
    return out


def _cv_rows(sk, estimator: Any, X: Any, y: Any, classes: list[Any], positive: Any,
             folds: int, repeats: int, random_state: int) -> list[dict[str, Any]]:
    """Mean scores of each repetition of stratified k-fold CV (one row per seed)."""
    ms = sk.model_selection
    if len(classes) == 2:
        scoring = {"roc_auc": "roc_auc", "accuracy": "accuracy",
                   "balanced_accuracy": "balanced_accuracy",
                   "f1": sk.metrics.make_scorer(sk.metrics.f1_score, pos_label=positive)}
        if positive != classes[1]:
            scoring.pop("roc_auc")       # scikit-learn's roc_auc scores the second class
    else:
        scoring = {"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy", "f1": "f1_macro"}
    rows = []
    for r in range(repeats):
        cv = ms.StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state + r)
        res = ms.cross_validate(sk.base.clone(estimator), X, y, cv=cv, scoring=scoring)
        row: dict[str, Any] = {"seed": random_state + r}
        for name in scoring:
            vals = as_list(res[f"test_{name}"], name)
            row[name] = sum(vals) / len(vals)
        rows.append(row)
    return rows


# ******************************************************************************
# ** ENTRY POINT
# ******************************************************************************
def audit_model(
    estimator: Any,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    *,
    X_validation: Any = None,
    y_validation: Any = None,
    X_external: Any = None,
    y_external: Any = None,
    groups_test: Any = None,
    sensitive_attribute: str | None = None,
    cluster_ids_test: Any = None,
    ids_train: Any = None,
    ids_test: Any = None,
    positive_label: Any = None,
    threshold: float = 0.5,
    threshold_selected_on: str | None = None,
    cv_folds: int | None = 5,
    cv_repeats: int = 3,
    permutation_repeats: int = 5,
    random_state: int = 0,
    checkpoints: str | Path = "checkpoints",
    domains: Sequence[str] | None = None,
    settings: Settings | None = None,
) -> ModelAudit:
    """Write the evidence of a scikit-learn classifier and run the detectors on it.

    An unfitted estimator is cloned and fitted on the training split. Then:
    class probabilities on every split; ``cv_repeats`` repetitions of
    stratified ``cv_folds``-fold cross-validation on the training split (one
    row per repetition, so the spread reflects the random split, and the
    model's own randomness when it has no fixed ``random_state``);
    permutation importance on the test split when the estimator has no
    ``feature_importances_`` or ``coef_``; the search results when the
    estimator is a fitted search. ``capture_evidence`` writes the files and
    the detectors of every domain that has a file are run.

    Args:
        estimator: A classifier with ``predict_proba``, or a fitted search.
        X_train, y_train, X_test, y_test: The splits (``test`` is the evaluation split).
        X_validation, y_validation, X_external, y_external: Optional further splits.
        groups_test: ``{key: value per test item}`` or a DataFrame, for subgroup files.
        sensitive_attribute: Key of ``groups_test`` for the fairness files.
        cluster_ids_test: Patient, site or session of each test item.
        ids_train, ids_test: Item ids, for the overlap check (else identical rows are compared).
        positive_label: Positive class; default ``estimator.classes_[1]``.
        threshold: Decision threshold of the positive class (binary).
        threshold_selected_on: Split on which ``threshold`` was chosen, if it was tuned.
        cv_folds: Folds of the cross-validation; None skips it.
        cv_repeats: Repetitions of the cross-validation (seeds).
        permutation_repeats: Repetitions of the permutation importance; 0 skips it.
        random_state: Seed of the cross-validation splits and the permutations.
        checkpoints: Folder of the evidence files.
        domains: Domains to run; default those with at least one file written.
        settings: Settings for detection; ``threshold`` is passed to
            ``decision_threshold_current`` for this call.

    Returns:
        A ``ModelAudit`` with the capture report and one list of detections per domain.
    """
    sk = _sklearn()
    notes: list[str] = []
    model = estimator
    try:
        sk.utils.validation.check_is_fitted(model)
    except sk.exceptions.NotFittedError:
        model = sk.base.clone(estimator).fit(X_train, y_train)
        notes.append("the estimator was not fitted: a clone was fitted on the training split")
    if not hasattr(model, "predict_proba"):
        raise TypeError("audit_model needs a classifier with predict_proba")
    classes = as_list(model.classes_, "classes")
    positive = positive_label if positive_label is not None else (classes[1] if len(classes) == 2 else None)

    parts = _parts([("train", X_train, y_train), ("validation", X_validation, y_validation),
                    ("test", X_test, y_test), ("external", X_external, y_external)])
    names = None
    X_rows: list[list[Any]] = []
    y_all: list[Any] = []
    scores: list[list[float]] = []
    split: list[str] = []
    for name, X, y in parts:
        cols, rows = as_table(X)
        if names is None:
            names = cols
        elif cols != names:
            raise ValueError(f"X_{name} has different columns from X_train")
        y_list = as_list(y, f"y_{name}")
        if len(y_list) != len(rows):
            raise ValueError(f"X_{name} has {len(rows)} rows, y_{name} has {len(y_list)}")
        X_rows.extend(rows)
        y_all.extend(y_list)
        scores.extend(as_list(model.predict_proba(X), "y_score"))
        split.extend([name] * len(rows))

    n_test = sum(1 for s in split if s == "test")
    groups = None
    if groups_test is not None:
        if hasattr(groups_test, "columns") and hasattr(groups_test, "to_numpy"):
            groups_test = {str(c): groups_test[c] for c in groups_test.columns}
        if not isinstance(groups_test, Mapping):
            groups_test = {"group": groups_test}
        groups = {}
        for key, values in groups_test.items():
            vals = as_list(values, f"groups_test[{key!r}]")
            if len(vals) != n_test:
                raise ValueError(f"groups_test[{key!r}] has {len(vals)} values for {n_test} test items")
            it = iter(vals)
            groups[key] = [next(it) if s == "test" else "" for s in split]
    clusters = None
    if cluster_ids_test is not None:
        it = iter(as_list(cluster_ids_test, "cluster_ids_test"))
        clusters = [next(it) if s == "test" else "" for s in split]
    ids = None
    if ids_train is not None and ids_test is not None:
        tr, te = iter(as_list(ids_train, "ids_train")), iter(as_list(ids_test, "ids_test"))
        ids = [str(next(tr)) if s == "train" else str(next(te)) if s == "test" else f"{s}:{i}"
               for i, s in enumerate(split)]

    cv_results = None
    if cv_folds:
        base = model.best_estimator_ if hasattr(model, "best_estimator_") else estimator
        cv_results = _cv_rows(sk, base, X_train, y_train, classes, positive, cv_folds, cv_repeats, random_state)
        notes.append(f"cross-validation: {cv_repeats} x stratified {cv_folds}-fold on the training split")

    importances = None
    fitted = model.best_estimator_ if hasattr(model, "best_estimator_") else model
    if not hasattr(fitted, "feature_importances_") and not hasattr(fitted, "coef_") and permutation_repeats:
        result = sk.inspection.permutation_importance(model, X_test, y_test, n_repeats=permutation_repeats,
                                                      random_state=random_state)
        means = as_list(result.importances_mean, "importances_mean")
        importances = {n_: max(float(v), 0.0) for n_, v in zip(names or [], means)}
        notes.append(f"feature importance: permutation importance on the test split "
                     f"({permutation_repeats} repeats), negative values set to 0")

    held_out = None
    if hasattr(model, "best_index_") and "mean_test_score" in getattr(model, "cv_results_", {}):
        # Same scorer as mean_test_score, on the test split the search never saw.
        held_out = float(model.score(X_test, y_test))
        notes.append("hyper-parameter search: the selected setting scored on the test split")

    report = capture_evidence(
        checkpoints, y_true=y_all, y_score=scores, classes=classes, positive_label=positive,
        split=split, evaluation_split="test", item_ids=ids, groups=groups,
        sensitive_attribute=sensitive_attribute, cluster_ids=clusters, X=X_rows, feature_names=names,
        cv_results=cv_results, search_results=model if hasattr(model, "cv_results_") else None,
        search_held_out_score=held_out,
        feature_importances=importances, estimator=fitted, threshold=threshold,
        threshold_selected_on=threshold_selected_on,
    )
    s = settings or get_settings()
    tables = {d: dict(t) for d, t in s.thresholds.items()}
    tables.setdefault("pipeline_health", {})["decision_threshold_current"] = threshold
    s = dataclasses.replace(s, thresholds=tables)
    from .. import manifests
    detections = {}
    for domain in (domains or report.domains):
        manifest, _ = manifests.get(domain, s)
        detections[domain] = detect(manifest, report.checkpoints, s)
    return ModelAudit(capture=report, detections=detections, notes=notes)


__all__ = ["ModelAudit", "audit_model"]
