# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/detection/evaluate.py
# ║ FUNCTION  Evidence gating without network or writes: for each weakness of
# ║           a manifest, decide whether it is active, grade its severity and
# ║           summarise its evidence file. Fail-closed on any detector error.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..foundation.concurrency import offload
from ..foundation.settings import Settings, get_settings
from ..foundation.structured_logging import get_logger
from ..foundation.thresholds import threshold_scope
from ..foundation.tracing import span

_LOG = get_logger("detection")


@dataclass(frozen=True)
class Detection:
    """Outcome of one weakness detector on one checkpoints folder.

    Attributes:
        weakness: Weakness id.
        title: Human-readable title.
        evidence: Evidence CSV name, or None for a structural weakness.
        structural: True when the weakness is always active (no evidence).
        evidence_present: Whether the evidence file exists.
        active: Whether the weakness fired.
        severity: Grade when active, else an empty string.
        evidence_summary: Statistics the manifest reports for its evidence.
        error: Message of a detector that raised (the weakness then stays inactive).
    """

    weakness: str
    title: str
    evidence: str | None
    structural: bool
    evidence_present: bool
    active: bool
    severity: str = ""
    evidence_summary: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable view."""
        return asdict(self)


# ******************************************************************************
# ** ATOMIC CHECKS
# ** Gate, grade and summary are independent functions of (weakness, folder).
# ******************************************************************************


def evidence_path(weakness: dict, checkpoints: Path) -> Path | None:
    """Path of the weakness's evidence file, or None when structural."""
    name = weakness.get("evidence")
    return Path(checkpoints) / name if name else None


def gate(weakness: dict, checkpoints: Path) -> tuple[bool, str]:
    """Evaluate the evidence check of one weakness.

    Args:
        weakness: Manifest entry.
        checkpoints: Folder holding the evidence CSVs.

    Returns:
        ``(active, error)``: structural weaknesses are always active; a check
        that raises yields ``(False, "<Type>: <message>")`` (fail-closed).
    """
    check = weakness.get("evidence_check")
    path = evidence_path(weakness, checkpoints)
    if check is None or path is None:
        return True, ""
    try:
        return bool(check(path)), ""
    except Exception as exc:
        _LOG.warning("evidence check raised; weakness kept inactive",
                     extra={"event": "detector_error", "weakness": weakness.get("id")},
                     exc_info=True)
        return False, f"{type(exc).__name__}: {exc}"


def grade(weakness: dict, checkpoints: Path, settings: Settings | None = None) -> str:
    """Severity of an active weakness, normalised to ``[severity] levels``.

    A manifest may give ``severity`` (or ``severity_check``) as a string or as
    a callable of the evidence path. Unknown grades and grader errors fall
    back to ``fallback_evidence`` (or ``fallback_structural`` without evidence).
    """
    s = (settings or get_settings()).severity
    path = evidence_path(weakness, checkpoints)
    fallback = s.fallback_structural if path is None else s.fallback_evidence
    rule = weakness.get("severity") or weakness.get("severity_check")
    try:
        raw = rule(path) if callable(rule) else rule
    except Exception:
        _LOG.warning("severity grader raised; fallback used",
                     extra={"event": "grader_error", "weakness": weakness.get("id")},
                     exc_info=True)
        return fallback
    if not raw:
        return fallback
    value = str(raw).strip().lower()
    return value if value in s.levels else s.fallback_evidence


def summarise(weakness: dict, checkpoints: Path) -> dict[str, Any]:
    """Evidence summary shown in cards: the manifest's own, else row/column counts."""
    path = evidence_path(weakness, checkpoints)
    if path is None:
        return {"type": "structural", "active": True}
    summary_fn = weakness.get("evidence_summary")
    if callable(summary_fn):
        try:
            out = summary_fn(path)
        except Exception:
            return {"file": path.name, "present": path.exists(), "summary_error": True}
        if isinstance(out, dict):
            return out
    return csv_shape(path)


def csv_shape(path: Path) -> dict[str, Any]:
    """Generic summary of a CSV: presence, row count and columns."""
    out: dict[str, Any] = {"file": path.name, "present": path.exists()}
    if not path.exists():
        return out
    try:
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            rows = sum(1 for _ in reader)
            out.update(rows=rows, columns=list(reader.fieldnames or []))
    except Exception:
        out["parse_error"] = True
    return out


# ******************************************************************************
# ** MANIFEST-LEVEL DETECTION
# ******************************************************************************


def evaluate(weakness: dict, checkpoints: Path, settings: Settings | None = None) -> Detection:
    """Gate, grade and summarise one weakness.

    The ``[thresholds]`` tables of ``settings`` apply to this call only.
    """
    s = settings or get_settings()
    with threshold_scope(s.thresholds):
        return _evaluate(weakness, Path(checkpoints), s)


def _evaluate(weakness: dict, checkpoints: Path, settings: Settings) -> Detection:
    path = evidence_path(weakness, checkpoints)
    active, error = gate(weakness, checkpoints)
    return Detection(
        weakness=weakness["id"],
        title=weakness.get("title", weakness["id"]),
        evidence=weakness.get("evidence") or None,
        structural=path is None,
        evidence_present=True if path is None else path.exists(),
        active=active,
        severity=grade(weakness, checkpoints, settings) if active else "",
        evidence_summary=summarise(weakness, checkpoints) if active else {},
        error=error,
    )


def detect(
    manifest: Sequence[dict],
    checkpoints: Path,
    settings: Settings | None = None,
) -> list[Detection]:
    """Evaluate every weakness of a manifest (no network, no writes).

    Args:
        manifest: List of weakness entries.
        checkpoints: Folder holding the evidence CSVs.
        settings: Settings to use instead of the process-wide ones.

    Returns:
        One Detection per weakness, in manifest order.

    The ``[thresholds]`` tables of ``settings`` apply to this call only: they
    are not visible to other threads or tasks, nor to later calls.
    """
    s = settings or get_settings()
    with span("detection.detect", n_weaknesses=len(manifest)) as trace, threshold_scope(s.thresholds):
        results = [_evaluate(w, Path(checkpoints), s) for w in manifest]
        trace["n_active"] = sum(d.active for d in results)
    return results


async def adetect(
    manifest: Sequence[dict],
    checkpoints: Path,
    settings: Settings | None = None,
) -> list[Detection]:
    """Async :func:`detect`: CSV reading runs in a worker thread."""
    return await offload(detect, manifest, checkpoints, settings)


__all__ = ["Detection", "adetect", "csv_shape", "detect", "evaluate", "gate", "grade", "summarise"]
