# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/capture/test_models.py
# ║ FUNCTION  audit_model on scikit-learn classifiers: evidence written, the
# ║           cross-validation rows, permutation importance, and detection
# ║           (skipped without scikit-learn).
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import csv

import pytest

sklearn = pytest.importorskip("sklearn")

from sklearn.datasets import make_classification  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GridSearchCV, train_test_split  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

from lappato_mcb import audit_model  # noqa: E402


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(n_samples=400, n_features=6, n_informative=3, random_state=0)
    return train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)


def _read(path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# ******************************************************************************
# ** ONE CALL FROM A MODEL TO DETECTIONS
# ******************************************************************************


def test_unfitted_estimator_is_cloned_fitted_and_audited(tmp_path, data):
    Xtr, Xte, ytr, yte = data
    est = LogisticRegression(max_iter=500)
    audit = audit_model(est, Xtr, ytr, Xte, yte, checkpoints=tmp_path, cv_folds=3, cv_repeats=2)
    assert not hasattr(est, "coef_")                     # the caller's object is untouched
    assert audit.capture.problems == {}
    assert {"pipeline_cv_metrics.csv", "pipeline_reliability_diagram.csv", "tabular_drift.csv",
            "pipeline_feature_importance.csv", "pipeline_external_validation.csv"} <= set(audit.capture.written)
    cv = _read(tmp_path / "pipeline_cv_metrics.csv")
    assert [r["seed"] for r in cv] == ["0", "1"] and float(cv[0]["auc"]) > 0.5
    assert set(audit.detections) == set(audit.capture.domains)
    assert all(d.status != "invalid_input" for ds in audit.detections.values() for d in ds)
    assert any("coef_" in n for n in audit.capture.notes)


def test_permutation_importance_for_models_without_importances(tmp_path, data):
    Xtr, Xte, ytr, yte = data
    audit = audit_model(KNeighborsClassifier(), Xtr, ytr, Xte, yte, checkpoints=tmp_path, cv_folds=None,
                        permutation_repeats=2)
    assert "pipeline_cv_metrics.csv" in audit.capture.skipped
    assert any("permutation importance" in n for n in audit.notes)
    rows = _read(tmp_path / "pipeline_feature_importance.csv")
    assert len(rows) == 6 and all(float(r["gain"]) >= 0 for r in rows)


def test_a_fitted_search_gives_the_search_file(tmp_path, data):
    Xtr, Xte, ytr, yte = data
    search = GridSearchCV(LogisticRegression(max_iter=500), {"C": [0.01, 0.1, 1, 10, 100]}, cv=3).fit(Xtr, ytr)
    audit = audit_model(search, Xtr, ytr, Xte, yte, checkpoints=tmp_path, cv_folds=None)
    assert len(_read(tmp_path / "pipeline_hyperparameter_search.csv")) == 5
    assert "pipeline_hyperparameter_search.csv" in audit.capture.written


def test_threshold_reaches_the_decision_detector(tmp_path, data):
    Xtr, Xte, ytr, yte = data
    audit = audit_model(LogisticRegression(max_iter=500), Xtr, ytr, Xte, yte, checkpoints=tmp_path,
                        cv_folds=None, threshold=0.3, threshold_selected_on="test")
    by_id = {d.weakness: d for d in audit.detections["pipeline_health"]}
    assert by_id["decision_threshold_suboptimal"].evidence_summary["current_threshold"] == 0.3
    assert by_id["threshold_picked_on_test_set"].status == "detected"


def test_groups_feed_subgroup_and_fairness_files(tmp_path, data):
    Xtr, Xte, ytr, yte = data
    sex = ["F" if i % 2 else "M" for i in range(len(yte))]
    audit = audit_model(LogisticRegression(max_iter=500), Xtr, ytr, Xte, yte, checkpoints=tmp_path,
                        cv_folds=None, groups_test={"sex": sex})
    assert {"pipeline_subgroup_metrics.csv", "fairness_subgroups.csv"} <= set(audit.capture.written)
    with pytest.raises(ValueError, match="test items"):
        audit_model(LogisticRegression(), Xtr, ytr, Xte, yte, checkpoints=tmp_path, cv_folds=None,
                    groups_test={"sex": sex[:-1]})
