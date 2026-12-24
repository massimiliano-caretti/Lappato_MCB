# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/manifests/_common.py
# ║ FUNCTION  CSV helpers shared by the compact domain manifests: row reading,
# ║           column lookup with aliases, aggregates and summary dictionaries.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Small CSV helpers shared by domain manifests.

The helpers stay stdlib-only and intentionally conservative: malformed
or missing cells are ignored, and empty inputs return neutral values so
evidence checks fail closed rather than firing on bad files.
"""
from __future__ import annotations

import csv
import math
from collections.abc import Iterable
from pathlib import Path


# ******************************************************************************
# ** CSV ACCESS
# ** Rows and numeric columns, looked up under several aliases.
# ******************************************************************************
def rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    try:
        with path.open(newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    except Exception:
        return []


def f(row: dict, *names: str, default: float | None = None) -> float | None:
    """First finite numeric value among ``names`` in ``row``, else ``default``.

    ``nan`` is skipped like an empty cell (evidence validation counts it as
    missing); before 2.2.0 it was returned and made comparisons silently false.
    """
    for name in names:
        raw = row.get(name)
        if raw in (None, ""):
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if not math.isnan(value):
            return value
    return default


def text(row: dict, *names: str) -> str:
    """First non-empty value among ``names`` in ``row``, stripped; else ``""``."""
    for name in names:
        raw = row.get(name)
        if raw is not None and str(raw).strip():
            return str(raw).strip()
    return ""


def column_used(path: Path, *names: str) -> str | None:
    """First of ``names`` that has a finite value in some row of the file.

    The aggregates below read that one column only. ``names`` may list
    aliases of one quantity or alternative metrics in order of preference;
    either way a statistic never mixes two columns.
    """
    items = rows(path)
    for name in names:
        if any(f(row, name) is not None for row in items):
            return name
    return None


def values(path: Path, *names: str) -> list[float]:
    """Finite values of the first of ``names`` present in the file (see :func:`column_used`).

    Before 2.2.0 each row took its own first available name, so a file with
    ``auc`` on some rows and ``f1`` on others mixed the two in one spread.
    """
    column = column_used(path, *names)
    if column is None:
        return []
    out: list[float] = []
    for row in rows(path):
        val = f(row, column)
        if val is not None:
            out.append(val)
    return out


# ******************************************************************************
# ** AGGREGATES
# ** Mean, extremes, spread, trend ratio and card summaries.
# ******************************************************************************
def mean(vals: Iterable[float]) -> float:
    vals = list(vals)
    return sum(vals) / len(vals) if vals else 0.0


def max_value(path: Path, *names: str) -> float:
    vals = values(path, *names)
    return max(vals) if vals else 0.0


def min_value(path: Path, *names: str) -> float:
    vals = values(path, *names)
    return min(vals) if vals else 0.0


def spread(path: Path, *names: str) -> float:
    vals = values(path, *names)
    return (max(vals) - min(vals)) if vals else 0.0


def first_last_ratio(path: Path, *names: str) -> float:
    vals = values(path, *names)
    if len(vals) < 2 or vals[0] == 0:
        return 0.0
    return vals[-1] / vals[0]


def count_rows(path: Path) -> int:
    return len(rows(path))


def summary(path: Path, metric: str, value: float) -> dict:
    return {"rows": count_rows(path), metric: round(value, 4)}


__all__ = [
    "count_rows",
    "f",
    "first_last_ratio",
    "max_value",
    "mean",
    "min_value",
    "rows",
    "spread",
    "summary",
    "text",
    "values",
]
