# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    examples/demos/demo_audit_model.py
# ║ FUNCTION  audit_model on a scikit-learn classifier with two planted defects
# ║           (test rows copied into train, a constant feature): the evidence
# ║           files are computed from the model and the detectors run offline.
# ╚═════════════════════════════════════════════════════════════════════════════
"""One call from a scikit-learn model to a detection report.

The WDBC data set (bundled with scikit-learn; pandas is needed for
``as_frame``) is split 70/30. Two defects are planted on purpose: 15 test rows
are copied into the training split (leakage by duplication) and a constant
feature is added. ``audit_model`` computes the evidence files from the fitted
model and runs the detectors; no evidence file is written by hand and no
network access is used.

With scikit-learn 1.8 the copied rows are found (``train_test_overlap_detected``,
identical rows, since no ids are passed). The constant feature is not reported:
it is 1 of 31 features (3 %), below ``dead_feature_share_warning`` (10 %), and
its zero variance is visible only in ``pipeline_feature_variance.csv``.

Usage:
    python examples/demos/demo_audit_model.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from lappato_mcb import audit_model

# The repository root plays the host project: outputs go to <repo>/checkpoints.
ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / "checkpoints"


# ******************************************************************************
# ** DATA WITH TWO PLANTED DEFECTS
# ******************************************************************************
def data():
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    X = X.assign(constant=1.0)                                     # defect 1: a dead feature
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    X_train = pd.concat([X_train, X_test.iloc[:15]])               # defect 2: test rows in train
    y_train = pd.concat([y_train, y_test.iloc[:15]])
    return X_train, X_test, y_train, y_test


# ******************************************************************************
# ** AUDIT
# ******************************************************************************
def main() -> None:
    X_train, X_test, y_train, y_test = data()
    size = (X_test["mean radius"] > 14).map({True: "large", False: "small"})
    audit = audit_model(RandomForestClassifier(n_estimators=200, random_state=0),
                        X_train, y_train, X_test, y_test,
                        groups_test={"tumour_size": size}, checkpoints=CHECKPOINTS)
    print(f"evidence files written: {len(audit.capture.written)}")
    for name, why in sorted(audit.capture.skipped.items()):
        print(f"  not written  {name}: {why}")
    for domain, detections in audit.detections.items():
        for d in detections:
            if d.status == "detected":
                print(f"[{domain}] {d.weakness} ({d.severity})")


if __name__ == "__main__":
    main()
