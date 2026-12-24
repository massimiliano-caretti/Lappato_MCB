# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/manifests/test_schema_reads.py
# ║ FUNCTION  Static check that every column a detector reads is declared in
# ║           the schema of the file it reads, since detection now rejects
# ║           files that do not match their schema.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Columns read by detectors vs columns declared in the evidence schemas.

The column names are collected from the manifest source with ``ast``: string
arguments of the ``_common`` helpers (``f``, ``values``, ``max_value`` ...),
``row.get("...")``, ``row["..."]`` and literal tuples iterated over, following
calls between functions of the same module. Names built at run time are not
seen, so the check can miss reads; it cannot report false ones.
"""
from __future__ import annotations

import ast
import json
from functools import cache
from pathlib import Path

import pytest

from lappato_mcb import manifests
from lappato_mcb.validation import SCHEMA_DIR

_HELPERS = {"f", "values", "max_value", "min_value", "spread", "first_last_ratio", "column_used"}
_ROW_NAMES = {"row", "r", "rec", "item"}
_NOT_ROWS = {"THRESHOLDS", "weakness", "sp", "spec", "SYNDROME_DEFINITIONS", "settings", "context", "out"}
_CALLABLES = ("evidence_check", "evidence_summary", "severity", "severity_check")


# ******************************************************************************
# ** COLUMN NAMES READ BY EACH FUNCTION
# ******************************************************************************

def _string(node: ast.AST) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


@cache
def _reads(domain: str) -> dict[str, frozenset[str]]:
    """Function name -> column names it reads, directly or through module calls."""
    tree = ast.parse(Path(manifests.MODULES[domain].__file__).read_text(encoding="utf-8"))
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    direct: dict[str, set[str]] = {}
    calls: dict[str, set[str]] = {}
    for name, fn in funcs.items():
        cols: set[str] = set()
        called: set[str] = set()
        for node in ast.walk(fn):
            if isinstance(node, ast.Call):
                callee = node.func.id if isinstance(node.func, ast.Name) else None
                if callee in _HELPERS:
                    cols.update(s for a in node.args[1:] if (s := _string(a)))
                elif (isinstance(node.func, ast.Attribute) and node.func.attr == "get"
                      and isinstance(node.func.value, ast.Name) and node.func.value.id not in _NOT_ROWS
                      and node.args and (s := _string(node.args[0]))):
                    cols.add(s)
            elif isinstance(node, (ast.For, ast.comprehension)) and isinstance(node.iter, (ast.Tuple, ast.List)):
                cols.update(s for e in node.iter.elts if (s := _string(e)))
            elif (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                  and node.value.id in _ROW_NAMES and (s := _string(node.slice))):
                cols.add(s)
            elif isinstance(node, ast.Name) and node.id in funcs and node.id != name:
                called.add(node.id)
        direct[name], calls[name] = cols, called

    def closure(name: str, seen: set[str]) -> set[str]:
        if name in seen or name not in direct:
            return set()
        seen.add(name)
        out = set(direct[name])
        for c in calls[name]:
            out |= closure(c, seen)
        return out

    return {name: frozenset(closure(name, set())) for name in funcs}


# ******************************************************************************
# ** READS VS SCHEMA
# ******************************************************************************


def _cases():
    for domain, (manifest, _) in manifests.REGISTRY.items():
        for w in manifest:
            if w.get("evidence") and w.get("evidence_check"):
                yield pytest.param(domain, w, id=f"{domain}.{w['id']}")


@pytest.mark.parametrize(("domain", "weakness"), list(_cases()))
def test_detector_reads_only_declared_columns(domain, weakness):
    schema = json.loads((SCHEMA_DIR / f"{domain}.schema.json").read_text(encoding="utf-8"))
    spec = schema["evidence_files"][weakness["evidence"]]
    declared = {n for c in spec["columns"] for n in (c["name"], *(c.get("aliases") or []))}
    reads = _reads(domain)
    read: set[str] = set()
    for key in _CALLABLES:
        fn = weakness.get(key)
        if callable(fn) and fn.__module__ == manifests.MODULES[domain].__name__:
            read |= reads.get(fn.__name__, frozenset())
    assert sorted(read - declared) == [], f"{weakness['evidence']}: add these names to the schema"


# Columns kept for the reader's information: read by no detector, by design.
# ``error_rate`` is recomputed from ``n``/``n_errors``; the key in the code is
# a record field, not the CSV column.
_INFORMATIONAL = {("pipeline_subgroup_metrics.csv", "error_rate")}


def _file_reads(domain: str) -> dict[str, set[str]]:
    reads = _reads(domain)
    out: dict[str, set[str]] = {}
    for w in manifests.REGISTRY[domain][0]:
        if not w.get("evidence"):
            continue
        acc = out.setdefault(w["evidence"], set())
        for key in _CALLABLES:
            fn = w.get(key)
            if callable(fn) and fn.__module__ == manifests.MODULES[domain].__name__:
                acc |= reads.get(fn.__name__, frozenset())
    return out


@pytest.mark.parametrize("domain", sorted(manifests.REGISTRY))
def test_declared_aliases_and_required_numbers_are_read(domain):
    """An alias the detector ignores lets a file pass validation and then be
    read as empty (2.1: ``rmse`` in timeseries_per_horizon.csv)."""
    schema = json.loads((SCHEMA_DIR / f"{domain}.schema.json").read_text(encoding="utf-8"))
    reads = _file_reads(domain)
    problems = []
    for fname, spec in schema["evidence_files"].items():
        read = reads.get(fname, set())
        for col in spec["columns"]:
            if col["type"] == "string" or (fname, col["name"]) in _INFORMATIONAL:
                continue
            names = [col["name"], *(col.get("aliases") or [])]
            unread = [n for n in names if n not in read]
            if unread and len(unread) < len(names):
                problems.append(f"{fname}: {col['name']} read, alias(es) {unread} not")
            elif unread and col.get("required"):
                problems.append(f"{fname}: required column {col['name']} is read by no detector")
    assert problems == []
