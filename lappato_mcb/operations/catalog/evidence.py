# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/operations/catalog/evidence.py
# ║ FUNCTION  Evidence-contract operations: validate a project's CSVs against
# ║           a manifest's schema, and generate the code that writes them.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from pathlib import Path
from typing import Any

from ... import manifests
from ...foundation.concurrency import offload
from ...validation import (
    load_schema,
    render_report,
    suggest_dict_writer_snippet,
    validate_checkpoints,
)
from ..context import OperationContext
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
