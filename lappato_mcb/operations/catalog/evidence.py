# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/operations/catalog/evidence.py
# ║ FUNCTION  Evidence-contract operations: validate a project's CSVs against
# ║           a manifest's schema, generate the code that writes them, and
# ║           compute them from a predictions file.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from ... import manifests
from ...capture import capture_evidence
from ...foundation.concurrency import offload
from ...foundation.errors import InvalidArgumentError
from ...validation import (
    load_schema,
    render_report,
    suggest_dict_writer_snippet,
    validate_checkpoints,
)
from ..context import OperationContext, resolve_within
from ..registry import Domain, ProjectPath, operation


# ******************************************************************************
# ** VALIDATION
# ******************************************************************************
@operation(category="evidence", title="Validate evidence files", read_only=True,
           examples=({"domain": "wdbc", "project_root": "."},))
async def validate_evidence(ctx: OperationContext, domain: Domain,
                            project_root: ProjectPath = ".") -> dict[str, Any]:
    """Check the evidence CSVs in ``<project_root>/checkpoints/`` against a manifest.

    Missing files are allowed (their detectors stay inactive). A present
    file that lacks a required column, or has an invalid value on any row
    (text in a number column, an infinite value, a value outside the
    column's range), makes ``ok`` false; detection refuses to read such a
    file. Each missing or incomplete file comes with a ready-to-paste
    ``csv.DictWriter`` snippet.

    Args:
        domain: Domain id (see list_manifests).
        project_root: Folder that contains ``checkpoints/``.

    Returns:
        ``{"domain", "schema_version", "checkpoints", "ok", "files", "report_text"}``;
        each file has ``filename``, ``present``, ``ok``, ``rows``,
        ``missing_required``, ``accepted_columns``, ``extra_columns``,
        ``invalid_values``, ``type_warnings`` (same list as ``invalid_values``,
        kept for 2.1 clients), ``used_by_detectors`` and ``suggested_snippet``.
    """
    manifests.get(domain, ctx.settings)
    checkpoints = ctx.checkpoints(Path(project_root))
    report = await offload(validate_checkpoints, domain, checkpoints)
    text, ok = render_report(report, suggest=False)
    return {
        "domain": domain,
        "schema_version": report.get("schema_version"),
        "checkpoints": str(checkpoints),
        "ok": ok,
        "files": [_file_report(r) for r in report["file_results"]],
        "report_text": text,
    }


def _file_report(r: dict) -> dict[str, Any]:
    needs_fix = not r["present"] or bool(r["missing_required"])
    return {
        "filename": r["filename"],
        "present": r["present"],
        "ok": r["ok"],
        "rows": r["rows"],
        "missing_required": r["missing_required"],
        "accepted_columns": r["accepted_columns"],
        "extra_columns": r["extra_columns"],
        "invalid_values": r["invalid_values"],
        "type_warnings": r["type_warnings"],
        "used_by_detectors": r["used_by_detectors"],
        "suggested_snippet": suggest_dict_writer_snippet(r["filename"], r["file_spec"]).strip()
        if needs_fix else "",
    }


# ******************************************************************************
# ** TEMPLATES
# ******************************************************************************
@operation(category="evidence", title="Evidence templates", read_only=True,
           examples=({"domain": "pipeline_health"},))
async def evidence_templates(ctx: OperationContext, domain: Domain) -> dict[str, Any]:
    """Return, for every evidence file of a manifest, the code that writes it.

    Needs no project: use it to instrument a pipeline before any file exists.

    Args:
        domain: Domain id (see list_manifests).

    Returns:
        ``{"domain", "files"}``; each file has ``filename``, ``description``,
        ``columns`` (name, type, required, aliases), ``used_by_detectors`` and
        ``snippet`` (Python ``csv.DictWriter`` code).
    """
    manifests.get(domain, ctx.settings)
    schema = load_schema(domain)
    files = []
    for filename, spec in schema.get("evidence_files", {}).items():
        files.append({
            "filename": filename,
            "description": spec.get("description", ""),
            "columns": spec.get("columns", []),
            "used_by_detectors": spec.get("used_by_detectors", []),
            "snippet": suggest_dict_writer_snippet(filename, spec).strip(),
        })
    return {"domain": domain, "files": files}


# ******************************************************************************
# ** CAPTURE FROM A PREDICTIONS FILE
# ******************************************************************************
def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def _capture_from_files(checkpoints: Path, predictions: Path, features: Path | None,
                        reference: Path | None, current: Path | None, group_columns: list[str] | None,
                        options: dict[str, Any]) -> dict[str, Any]:
    header, rows = _read_csv(predictions)
    if "y_true" not in header:
        raise InvalidArgumentError(f"{predictions.name} has no y_true column",
                                 hint="Columns: y_true, then p_positive or p_<class>, split, item_id, "
                                      "cluster_id, y_pred, group_<key>.")
    prob_cols = [c for c in header if c.startswith("p_") and c != "p_positive"]
    kwargs: dict[str, Any] = {"y_true": [r["y_true"] for r in rows]}
    if "p_positive" in header or "y_score" in header:
        col = "p_positive" if "p_positive" in header else "y_score"
        kwargs["y_score"] = [float(r[col]) for r in rows]
    elif prob_cols:
        kwargs["classes"] = [c[2:] for c in prob_cols]
        kwargs["y_score"] = [[float(r[c]) for c in prob_cols] for r in rows]
    for name, column in (("y_pred", "y_pred"), ("split", "split"), ("item_ids", "item_id"),
                         ("cluster_ids", "cluster_id")):
        if column in header:
            kwargs[name] = [r[column] for r in rows]
    keys = group_columns if group_columns is not None else [c for c in header if c.startswith("group_")]
    missing = [k for k in keys if k not in header]
    if missing:
        raise InvalidArgumentError(f"group columns not in {predictions.name}: {missing}")
    if keys:
        kwargs["groups"] = {k.removeprefix("group_"): [r[k] for r in rows] for k in keys}
    if features is not None:
        names, frows = _read_csv(features)
        names = [n for n in names if n != "item_id"]
        kwargs["X"] = [[r[n] for n in names] for r in frows]
        kwargs["feature_names"] = names
    if reference is not None and current is not None:
        for key, path in (("X_reference", reference), ("X_current", current)):
            names, frows = _read_csv(path)
            kwargs[key] = {n: [r[n] for r in frows] for n in names if n != "item_id"}
    classes = kwargs.get("classes") or sorted(set(kwargs["y_true"]))
    if options.get("positive_label") is None and set(classes) == {"0", "1"}:
        options["positive_label"] = "1"
    try:
        report = capture_evidence(checkpoints, **kwargs, **{k: v for k, v in options.items() if v is not None})
    except ValueError as exc:
        raise InvalidArgumentError(str(exc)) from exc
    return report.to_dict()


@operation(category="evidence", title="Capture evidence from predictions", read_only=False,
           examples=({"project_root": ".", "predictions": "predictions.csv"},
                     {"project_root": ".", "predictions": "predictions.csv", "features": "features.csv",
                      "group_columns": ["group_sex"], "sensitive_attribute": "sex"}))
async def capture_evidence_files(
    ctx: OperationContext,
    predictions: str,
    project_root: ProjectPath = ".",
    features: str | None = None,
    reference_features: str | None = None,
    current_features: str | None = None,
    group_columns: list[str] | None = None,
    sensitive_attribute: str | None = None,
    evaluation_split: str | None = None,
    positive_label: str | None = None,
    threshold: float = 0.5,
    threshold_selected_on: str | None = None,
) -> dict[str, Any]:
    """Compute the evidence CSVs of pipeline_health, tabular_generic and fairness from one predictions file.

    The predictions file has one row per item: ``y_true``; the probability
    of the positive class (``p_positive``) or one ``p_<class>`` column per
    class; optionally ``split`` (train, validation, test, external),
    ``item_id``, ``cluster_id``, ``y_pred`` and ``group_<key>`` columns.
    A features file, in the same row order, adds feature variance, drift
    between train and evaluation rows and identical-row checks. Every
    written file is validated against its schema; the result says, for each
    file not written, what is missing.

    Args:
        predictions: Predictions CSV, relative to ``project_root``.
        project_root: Folder whose ``checkpoints/`` receives the files.
        features: Features CSV with the same rows as ``predictions``.
        reference_features: Reference sample for drift (with ``current_features``).
        current_features: Current sample for drift.
        group_columns: Subgroup columns; default every ``group_<key>`` column.
        sensitive_attribute: Group key used for the fairness files.
        evaluation_split: Split that feeds the prediction files; default test,
            then external, held_out, validation.
        positive_label: Positive class of a binary task; default ``1`` for 0/1 labels.
        threshold: Decision threshold of the positive class.
        threshold_selected_on: Split on which the threshold was chosen.

    Returns:
        ``{"checkpoints", "written", "skipped", "notes", "problems", "domains"}``.
    """
    root = ctx.resolve_path(project_root)
    files = {name: (resolve_within(root, value) if value else None)
             for name, value in (("predictions", predictions), ("features", features),
                                 ("reference", reference_features), ("current", current_features))}
    for name, path in files.items():
        if path is not None and not path.is_file():
            raise InvalidArgumentError(f"{name} file not found: {path}")
    options = {"sensitive_attribute": sensitive_attribute, "evaluation_split": evaluation_split,
               "positive_label": positive_label, "threshold": threshold,
               "threshold_selected_on": threshold_selected_on}
    return await offload(_capture_from_files, ctx.checkpoints(root), files["predictions"], files["features"],
                         files["reference"], files["current"], group_columns, options)
