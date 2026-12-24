# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/operations/catalog/audit.py
# ║ FUNCTION  Audit operations: run one complete cycle (with switchable search
# ║           and outputs), read the latest weakness cards, and summarise the
# ║           files of past runs.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from ... import manifests
from ...engine import LAPPATO_MCB, RunArtefacts, read_latest_cards
from ...foundation.concurrency import offload
from ...foundation.errors import LappatoError
from ...reporting import analysis
from ..context import OperationContext
from ..registry import Domain, ProjectPath, operation

# One audit at a time per (event loop, project, run tag): cycles append to shared files.
# ******************************************************************************
# ** CONCURRENCY GUARD
# ** One audit at a time per (event loop, project, run tag).
# ******************************************************************************
_LOCKS: dict[tuple[int, Path, str], asyncio.Lock] = {}

_NO_OUTPUTS = {
    "write_log": False, "write_cards": False, "write_papers": False,
    "record_corpus": False, "write_meta_log": False,
}


def _lock(root: Path, run_tag: str) -> asyncio.Lock:
    key = (id(asyncio.get_running_loop()), root, run_tag)
    return _LOCKS.setdefault(key, asyncio.Lock())


# ******************************************************************************
# ** AUDIT CYCLE
# ******************************************************************************
@operation(category="audit", title="Run an audit cycle", read_only=False, open_world=True,
           idempotent=False,
           examples=({"domain": "timeseries", "project_root": ".", "offline": True},
                     {"domain": "wdbc", "project_root": ".", "search": False, "write_outputs": False}))
async def run_audit(
    ctx: OperationContext,
    domain: Domain,
    project_root: ProjectPath = ".",
    offline: bool | None = None,
    search: bool = True,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Run one complete audit cycle on a project and return its weakness cards.

    Detects active weaknesses from ``<project_root>/checkpoints/``, retrieves
    literature for each one (unless ``search`` is false), and returns one card
    per active weakness. Online cycles query different hosts in parallel and
    respect each host's rate limit; they take tens of seconds.

    Args:
        domain: Domain id (see list_manifests).
        project_root: Folder that contains ``checkpoints/``.
        offline: Search the local corpus instead of the network; unset uses
            the adapter's default.
        search: Retrieve literature for active weaknesses.
        write_outputs: Append log, cards, papers, corpus and meta-log files;
            false gives a dry run that writes nothing.

    Returns:
        The cycle report: ``domain``, ``run_tag``, ``cycle``, ``offline``,
        ``stopped``, ``active_weaknesses`` (detected plus structural
        reminders), ``detected`` (measured from evidence), ``reminders``
        (structural, never measured), ``status_counts``, ``detections`` (each
        with its ``status``), ``cards``, ``metrics`` and ``artefacts`` (paths
        of the output files).
    """
    manifest, run_tag = manifests.get(domain, ctx.settings)
    root = Path(project_root)
    stages = {"search": search, **({} if write_outputs else _NO_OUTPUTS)}
    async with _lock(root, run_tag):
        auditor = await offload(
            LAPPATO_MCB, root, manifest=manifest, run_tag=run_tag,
            offline=ctx.offline(offline), stages=stages, settings=ctx.settings,
        )
        report = await auditor.arun_once()
    return {"domain": domain, **report.to_dict(), "artefacts": auditor.artefacts.as_dict(),
            "wrote_outputs": write_outputs}


# ******************************************************************************
# ** PAST RESULTS
# ******************************************************************************
@operation(category="audit", title="Read weakness cards", read_only=True,
           examples=({"domain": "timeseries", "project_root": "."},))
async def get_weakness_cards(ctx: OperationContext, domain: Domain,
                             project_root: ProjectPath = ".") -> dict[str, Any]:
    """Return the latest card of every weakness seen by past audits.

    Reads ``<run_tag>_lappato_mcb_weakness_cards.latest.json``: no network, no
    writes. Empty when the project was never audited for this domain.

    Args:
        domain: Domain id.
        project_root: Folder that contains ``checkpoints/``.

    Returns:
        ``{"run_tag", "updated_at", "cards"}``.
    """
    _, run_tag = manifests.get(domain, ctx.settings)
    artefacts = RunArtefacts.for_project(Path(project_root), run_tag, ctx.settings)
    try:
        return await offload(read_latest_cards, artefacts)
    except (OSError, json.JSONDecodeError) as exc:
        raise LappatoError(f"cannot read {artefacts.cards_latest.name}: {exc}") from exc


@operation(category="audit", title="Summarise past runs", read_only=True,
           examples=({"domain": "timeseries", "project_root": "."},))
async def summarise_run(ctx: OperationContext, domain: Domain,
                        project_root: ProjectPath = ".") -> dict[str, Any]:
    """Summarise every past cycle of a domain in a project.

    Args:
        domain: Domain id.
        project_root: Folder that contains ``checkpoints/``.

    Returns:
        ``{"run_tag", "papers", "cycles", "cards", "cumulative_by_cycle",
        "top_papers", "meta_log"}``: paper counts by source, weakness and
        year; cycle metrics (queries, raw hits, errors, deduplication, timing);
        card counts by severity; the ten most-cited papers; the meta-log rows.
    """
    _, run_tag = manifests.get(domain, ctx.settings)
    checkpoints = ctx.checkpoints(Path(project_root))

    def collect() -> dict[str, Any]:
        bundle = analysis.load_all(checkpoints, run_tag)
        cards = bundle["weakness_card_summary"]
        return {
            "run_tag": run_tag,
            "papers": bundle["lappato_mcb_summary"],
            "cycles": bundle["meta_summary"],
            "cards": {k: v for k, v in cards.items() if k != "latest_by_weakness"},
            "cumulative_by_cycle": [list(p) for p in bundle["cumulative_by_cycle"]],
            "top_papers": [
                {k: p.get(k) for k in ("source", "weakness", "title", "year", "url", "cited_by_count")}
                for p in bundle["top_papers"]
            ],
            "meta_log": bundle["meta_log"],
        }

    return await offload(collect)
