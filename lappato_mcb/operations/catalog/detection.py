# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/operations/catalog/detection.py
# ║ FUNCTION  Detection-only operation: which weaknesses fire on a project's
# ║           evidence and how severe they are, without network or writes.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from pathlib import Path
from typing import Any

from ... import manifests
from ...detection import adetect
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
        "detections"}``; each detection has ``weakness``, ``title``,
        ``evidence``, ``structural``, ``evidence_present``, ``active``,
        ``severity``, ``evidence_summary`` and ``error`` (set when a detector raised; the weakness then stays inactive).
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
        "detections": [d.to_dict() for d in detections],
    }
