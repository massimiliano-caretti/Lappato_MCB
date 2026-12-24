# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/operations/catalog/detection.py
# ║ FUNCTION  Detection-only operation: which weaknesses fire on a project's
# ║           evidence and how severe they are, without network or writes.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from pathlib import Path
from typing import Any

from ... import manifests
from ...detection import STATUSES, adetect
from ..context import OperationContext
from ..registry import Domain, ProjectPath, operation


@operation(category="detection", title="Detect weaknesses", read_only=True,
           examples=({"domain": "timeseries", "project_root": "."},))
async def detect_weaknesses(ctx: OperationContext, domain: Domain,
                            project_root: ProjectPath = ".") -> dict[str, Any]:
    """Evaluate every detector of a manifest on a project's evidence CSVs.

    Reads ``<project_root>/checkpoints/`` only: no literature search, no file
    written. Use it to see what an audit would flag before running one.

    Args:
        domain: Domain id (see list_manifests).
        project_root: Folder that contains ``checkpoints/``.

    Returns:
        ``{"domain", "run_tag", "checkpoints", "n_active", "active_weaknesses",
        "detected", "reminders", "status_counts", "detections"}``.
        ``active_weaknesses`` holds the detected weaknesses and the structural
        reminders; ``detected`` only those measured from evidence. Each
        detection has ``weakness``, ``title``, ``evidence``, ``structural``,
        ``evidence_present``, ``active``, ``severity``, ``evidence_summary``,
        ``error`` (a detector raised), ``input_problems`` (the evidence file
        failed its schema) and ``status``: ``detected``, ``passed``,
        ``absent``, ``invalid_input``, ``insufficient``, ``error`` or
        ``reminder``.
    """
    manifest, run_tag = manifests.get(domain, ctx.settings)
    checkpoints = ctx.checkpoints(Path(project_root))
    detections = await adetect(manifest, checkpoints, ctx.settings)
    return {
        "domain": domain,
        "run_tag": run_tag,
        "checkpoints": str(checkpoints),
        "n_active": sum(d.active for d in detections),
        "active_weaknesses": [d.weakness for d in detections if d.active],
        "detected": [d.weakness for d in detections if d.status == "detected"],
        "reminders": [d.weakness for d in detections if d.status == "reminder"],
        "status_counts": {status: sum(d.status == status for d in detections) for status in STATUSES},
        "detections": [d.to_dict() for d in detections],
    }
