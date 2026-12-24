# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/capture/arrays.py
# ║ FUNCTION  Turn the objects a pipeline holds in memory (lists, NumPy arrays,
# ║           pandas Series and DataFrames, mappings) into plain Python lists,
# ║           without importing NumPy or pandas.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Plain-list views of array-like objects (duck typing, standard library only)."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any


# ******************************************************************************
# ** ONE-DIMENSIONAL VALUES
# ******************************************************************************
def as_list(values: Any, name: str) -> list[Any]:
    """A plain list of the values of a sequence, NumPy array or pandas Series."""
    if values is None:
        raise ValueError(f"{name} is required")
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence, not a string")
    if hasattr(values, "tolist"):          # NumPy arrays, pandas Series and Index
        out = values.tolist()
    elif hasattr(values, "to_list"):
        out = values.to_list()
    else:
        out = list(values)
    if out and isinstance(out[0], list) and name not in ("y_score", "annotations"):
        raise ValueError(f"{name} must be one-dimensional")
    return out


def number(value: Any) -> float | None:
    """A finite float, or None for missing, non-numeric or non-finite values."""
    if value is None or isinstance(value, str) and not value.strip():
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def same_length(name: str, values: Sequence[Any] | None, n: int) -> None:
    if values is not None and len(values) != n:
        raise ValueError(f"{name} has {len(values)} values, y_true has {n}")


# ******************************************************************************
# ** TABLES
# ******************************************************************************
def as_table(X: Any, feature_names: Sequence[str] | None = None) -> tuple[list[str], list[list[Any]]]:
    """(column names, rows) of a DataFrame, 2-D array, sparse matrix, mapping or list of rows."""
    names: list[str] | None = None
    if hasattr(X, "columns") and hasattr(X, "to_numpy"):        # pandas DataFrame
        names = [str(c) for c in X.columns]
        rows = X.to_numpy(dtype=object).tolist()
    elif hasattr(X, "toarray"):                                   # SciPy sparse matrix
        rows = X.toarray().tolist()
    elif hasattr(X, "tolist"):                                    # NumPy 2-D array
        rows = X.tolist()
    elif isinstance(X, Mapping):                                  # {column: values}
        names = [str(k) for k in X]
        columns = [as_list(X[k], str(k)) for k in X]
        rows = [list(r) for r in zip(*columns)]
    else:
        rows = [list(r) for r in X]
    if rows and not isinstance(rows[0], (list, tuple)):
        raise ValueError("feature tables must be two-dimensional (rows of features)")
    width = len(rows[0]) if rows else len(names or feature_names or [])
    if feature_names is not None:
        names = [str(n) for n in feature_names]
    if names is None:
        names = [f"x{i}" for i in range(width)]
    if len(names) != width:
        raise ValueError(f"{len(names)} feature names for {width} columns")
    return names, [list(r) for r in rows]


def column(rows: list[list[Any]], j: int) -> list[Any]:
    return [r[j] for r in rows]


# ******************************************************************************
# ** CLASS SCORES
# ******************************************************************************
def class_scores(y_score: Any, classes: list[Any], positive_label: Any) -> dict[str, list[float]]:
    """Probabilities of the positive class (binary) and of the top class.

    ``y_score`` is either one probability per item (of ``positive_label``)
    or one row of class probabilities per item, in the order of ``classes``
    (scikit-learn's ``predict_proba`` with ``estimator.classes_``).

    Returns:
        ``{"p_positive": [...]}`` for two classes (absent otherwise),
        ``{"p_top": [...], "top_index": [...]}`` always.
    """
    raw = as_list(y_score, "y_score")
    if raw and isinstance(raw[0], (list, tuple)):
        matrix = [[float(v) for v in r] for r in raw]
        if any(len(r) != len(classes) for r in matrix):
            raise ValueError(f"y_score rows must have one column per class ({len(classes)})")
    else:
        if len(classes) != 2:
            raise ValueError("a one-dimensional y_score needs exactly two classes")
        pos = classes.index(positive_label)
        p = [float(v) for v in raw]
        matrix = [[1.0 - v, v] if pos == 1 else [v, 1.0 - v] for v in p]
    for r in matrix:
        if any(v < -1e-9 or v > 1 + 1e-9 for v in r):
            raise ValueError("y_score must hold probabilities in [0, 1] (use predict_proba, "
                             "not decision_function)")
    out: dict[str, list] = {
        "p_top": [max(r) for r in matrix],
        "top_index": [max(range(len(r)), key=r.__getitem__) for r in matrix],
    }
    if len(classes) == 2:
        pos = classes.index(positive_label)
        out["p_positive"] = [r[pos] for r in matrix]
    return out


__all__ = ["as_list", "as_table", "class_scores", "column", "number", "same_length"]
