# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/operations/catalog/reports.py
# ║ FUNCTION  Report operation: build the PDF report of a run (needs the
# ║           [reports] extra; reports a structured error without it).
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from pathlib import Path
from typing import Any

from ... import manifests
from ...foundation.concurrency import offload
from ...foundation.errors import DependencyMissingError
from ...reporting import analysis
from ..context import OperationContext
from ..registry import Domain, ProjectPath, operation


@operation(category="reports", title="Build the PDF report", read_only=False, idempotent=True,
           examples=({"domain": "timeseries", "project_root": "."},))
async def build_report(ctx: OperationContext, domain: Domain,
                       project_root: ProjectPath = ".") -> dict[str, Any]:
    """Write ``checkpoints/<run_tag>_report.pdf`` from a run's files.

    Pages: cover with run statistics, the report pack's pipeline figures,
    severity, papers per weakness and source, deduplication, latency, the
    meta-log table and the ten most-cited papers.

    Args:
        domain: Domain id.
        project_root: Folder that contains ``checkpoints/``.

    Returns:
        ``{"run_tag", "path", "bytes"}``.
    """
    _, run_tag = manifests.get(domain, ctx.settings)
    checkpoints = ctx.checkpoints(Path(project_root))
    try:
        from ...reporting import pdf
    except ImportError as exc:
        raise DependencyMissingError(
            "building the PDF report needs matplotlib",
            hint="pip install 'lappato_mcb[reports]'",
        ) from exc

    def build() -> Path:
        bundle = analysis.load_all(checkpoints, run_tag)
        return pdf.build_pdf(bundle, checkpoints / f"{run_tag}_report.pdf")

    path = await offload(build)
    return {"run_tag": run_tag, "path": str(path), "bytes": path.stat().st_size}
