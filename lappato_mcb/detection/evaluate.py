# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/detection/evaluate.py
# ║ FUNCTION  Evidence gating without network or writes: for each weakness of
# ║           a manifest, validate its evidence file, decide whether it is
# ║           active, grade its severity and summarise the evidence.
# ║           Fail-closed on an invalid file and on any detector error.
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
from ..foundation.thresholds import TABLES, record_reads, threshold_scope
from ..foundation.tracing import span
from ..validation.evidence import check_evidence, spec_for_evidence

_LOG = get_logger("detection")


STATUSES: dict[str, str] = {
    "detected": "the evidence file was read and the statistic crossed its threshold",
    "passed": "the evidence file was read and the statistic did not cross its threshold",
    "absent": "the evidence file does not exist, so nothing was measured",
    "invalid_input": "the evidence file failed its schema and no detector read it",
    "insufficient": ("the evidence file is valid but cannot answer the detector's question "
                     "(no data in the schema's columns, or the detector says the measure given is not enough)"),
    "error": "the detector raised; the weakness stays inactive",
    "reminder": "structural weakness with no evidence file: listed every cycle, never measured",
}
"""Outcome of a detector, from :attr:`Detection.status`. Only ``detected`` and
``reminder`` make a weakness active; only ``detected`` rests on a measurement."""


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
        input_problems: Why the evidence file was rejected before any detector
            read it (missing required columns, invalid values); the weakness
            then stays inactive.
        status: One key of :data:`STATUSES`; derived from the other fields
            when not given (``insufficient`` is only set by detection).
        composite: True for a rule over other detections (manifest key
            ``composite``); it has no evidence file and is not structural.
        thresholds: Thresholds the check (and the grader, when it fired)
            read: ``{name: {"value", "default", "overridden", "kind", "source"}}``,
            ``kind`` being where the default comes from
            (:data:`lappato_mcb.foundation.thresholds.SOURCE_KINDS`).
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
    input_problems: list[str] = field(default_factory=list)
    status: str = ""
    composite: bool = False
    thresholds: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.status:
            object.__setattr__(self, "status", self._derived_status())
        elif self.status not in STATUSES:
            raise ValueError(f"unknown detection status {self.status!r}")

    def _derived_status(self) -> str:
        if self.structural:
            return "reminder"
        if self.input_problems:
            return "invalid_input"
        if self.error:
            return "error"
        if not self.evidence_present:
            return "absent"
        return "detected" if self.active else "passed"

    @property
    def measured(self) -> bool:
        """True when a detector read valid evidence (``detected`` or ``passed``)."""
        return self.status in ("detected", "passed")

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable view."""
        return asdict(self)


# ******************************************************************************
# ** ATOMIC CHECKS
# ** Gate, grade and summary are independent functions of (weakness, folder).
# ******************************************************************************


def is_composite(weakness: dict) -> bool:
    """True for a rule over the other detections of the cycle.

    Its ``composite`` entry is a callable of the ids detected from evidence
    (a frozenset) returning ``(fired, summary_dict)``.
    """
    return callable(weakness.get("composite"))


def evidence_path(weakness: dict, checkpoints: Path) -> Path | None:
    """Path of the weakness's evidence file, or None when structural."""
    name = weakness.get("evidence")
    return Path(checkpoints) / name if name else None


def _run_check(weakness: dict, checkpoints: Path) -> tuple[bool | None, str]:
    """Raw result of the evidence check: True, False, or None (cannot judge)."""
    check = weakness.get("evidence_check")
    path = evidence_path(weakness, checkpoints)
    if check is None or path is None:
        return True, ""
    if not path.exists():
        return False, ""
    try:
        result = check(path)
    except Exception as exc:
        _LOG.warning("evidence check raised; weakness kept inactive",
                     extra={"event": "detector_error", "weakness": weakness.get("id")},
                     exc_info=True)
        return False, f"{type(exc).__name__}: {exc}"
    return (None if result is None else bool(result)), ""


def gate(weakness: dict, checkpoints: Path) -> tuple[bool, str]:
    """Evaluate the evidence check of one weakness.

    Args:
        weakness: Manifest entry.
        checkpoints: Folder holding the evidence CSVs.

    Returns:
        ``(active, error)``: structural weaknesses are always active; a
        missing evidence file yields ``(False, "")`` without calling the
        check; a check that raises yields ``(False, "<Type>: <message>")``
        (fail-closed). A check may return None when the file cannot answer
        its question (for example a Brier score without ECE for a
        calibration check): ``gate`` then gives False, and detection reports
        the status ``insufficient``.
    """
    result, error = _run_check(weakness, checkpoints)
    return bool(result), error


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

    The ``[thresholds]`` tables of ``settings`` apply to this call only. A
    composite rule evaluated alone sees no other detection, so it does not
    fire; :func:`detect` evaluates it after the elementary rules.
    """
    s = settings or get_settings()
    with threshold_scope(s.thresholds):
        if is_composite(weakness):
            return _evaluate_composite(weakness, frozenset(), s)
        return _evaluate(weakness, Path(checkpoints), s, {})


def _evaluate_composite(weakness: dict, detected: frozenset[str], settings: Settings) -> Detection:
    """Evaluate a rule over the ids detected from evidence in the same call."""
    base = {"weakness": weakness["id"], "title": weakness.get("title", weakness["id"]),
            "evidence": None, "structural": False, "evidence_present": True, "composite": True}
    try:
        fired, summary = weakness["composite"](detected)
    except Exception as exc:
        _LOG.warning("composite rule raised; weakness kept inactive",
                     extra={"event": "detector_error", "weakness": weakness.get("id")}, exc_info=True)
        return Detection(**base, active=False, error=f"{type(exc).__name__}: {exc}")
    fired = bool(fired)
    return Detection(**base, active=fired,
                     severity=grade(weakness, Path("."), settings) if fired else "",
                     evidence_summary=dict(summary or {}) if fired else {})


def evidence_check(weakness: dict, checkpoints: Path) -> dict[str, Any]:
    """Validate the weakness's evidence file before its detector runs.

    The file is checked against ``weakness["evidence_spec"]`` when given, else
    against the shipped schema that lists the file name; a file no schema
    lists is only checked for being readable.

    Returns:
        ``{"present", "problems", "insufficient"}`` (see
        :func:`lappato_mcb.validation.check_evidence`).
    """
    path = evidence_path(weakness, checkpoints)
    if path is None:
        return {"present": False, "problems": [], "insufficient": False}
    spec = weakness.get("evidence_spec") or spec_for_evidence(path.name)
    return check_evidence(path, spec)


def evidence_problems(weakness: dict, checkpoints: Path) -> list[str]:
    """Reasons to reject the weakness's evidence file before its detector runs."""
    return evidence_check(weakness, checkpoints)["problems"]


def own_output(name: str, settings: Settings) -> bool:
    """True for a file LAPPATO_MCB writes itself (log, cards, papers, meta-log, corpus).

    Such a file describes the audit, not the pipeline, so it is never read as
    evidence. Before 2.2.0 ``cross_cycle_drift`` read the meta-log and
    reported the growth of the harvested-paper count as model drift.
    """
    return f"_{settings.paths.artefact_infix}_" in name or name == settings.paths.corpus_filename


def _evaluate(weakness: dict, checkpoints: Path, settings: Settings,
              checked: dict[str, dict[str, Any]]) -> Detection:
    path = evidence_path(weakness, checkpoints)
    if path is not None and path.exists():
        key = f"{path.name}\0{id(weakness.get('evidence_spec'))}"
        if key not in checked and own_output(path.name, settings):
            checked[key] = {"present": True, "insufficient": False, "problems": [
                f"{path.name} is written by LAPPATO_MCB itself; it is not evidence about the pipeline"]}
        if key not in checked:
            checked[key] = evidence_check(weakness, checkpoints)
        found = checked[key]
        if found["problems"] or found["insufficient"]:
            return Detection(
                weakness=weakness["id"],
                title=weakness.get("title", weakness["id"]),
                evidence=weakness.get("evidence") or None,
                structural=False,
                evidence_present=True,
                active=False,
                input_problems=list(found["problems"]),
                status="invalid_input" if found["problems"] else "insufficient",
            )
    with record_reads() as reads:
        result, error = _run_check(weakness, checkpoints)
        active = bool(result)
        severity = grade(weakness, checkpoints, settings) if active else ""
        summary = summarise(weakness, checkpoints) if active else {}
    used = _thresholds_used(reads)
    if result is None and not error:
        return Detection(
            weakness=weakness["id"],
            title=weakness.get("title", weakness["id"]),
            evidence=weakness.get("evidence") or None,
            structural=False,
            evidence_present=True,
            active=False,
            status="insufficient",
            thresholds=used,
        )
    return Detection(
        weakness=weakness["id"],
        title=weakness.get("title", weakness["id"]),
        evidence=weakness.get("evidence") or None,
        structural=path is None,
        evidence_present=True if path is None else path.exists(),
        active=active,
        severity=severity,
        evidence_summary=summary,
        error=error,
        thresholds=used,
    )


def _thresholds_used(reads: dict[tuple[str, str], Any]) -> dict[str, dict[str, Any]]:
    """Value and provenance of every threshold read, keyed by name."""
    out: dict[str, dict[str, Any]] = {}
    for (domain, name), value in reads.items():
        table = TABLES.get(domain)
        info = table.describe(name) if table is not None else {"default": None, "kind": "unsourced",
                                                                "source": ""}
        out[name] = {**info, "value": value, "overridden": value != info.get("default")}
    return out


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
        One Detection per weakness, in manifest order. Composite rules are
        evaluated last, on the ids detected from evidence in this call.

    The ``[thresholds]`` tables of ``settings`` apply to this call only: they
    are not visible to other threads or tasks, nor to later calls.
    """
    s = settings or get_settings()
    with span("detection.detect", n_weaknesses=len(manifest)) as trace, threshold_scope(s.thresholds):
        checked: dict[str, dict[str, Any]] = {}  # each evidence file is validated once per call
        results: list[Detection | None] = [
            None if is_composite(w) else _evaluate(w, Path(checkpoints), s, checked) for w in manifest
        ]
        # composite rules read the outcome of the elementary ones (measured detections only)
        detected = frozenset(d.weakness for d in results if d is not None and d.status == "detected")
        results = [
            _evaluate_composite(w, detected, s) if d is None else d for w, d in zip(manifest, results)
        ]
        for status in STATUSES:
            trace[f"n_{status}"] = sum(d.status == status for d in results)
        trace["n_active"] = sum(d.active for d in results)
    return results


async def adetect(
    manifest: Sequence[dict],
    checkpoints: Path,
    settings: Settings | None = None,
) -> list[Detection]:
    """Async :func:`detect`: CSV reading runs in a worker thread."""
    return await offload(detect, manifest, checkpoints, settings)


__all__ = ["STATUSES", "Detection", "adetect", "csv_shape", "detect", "evaluate", "evidence_check",
           "evidence_problems", "gate", "grade", "is_composite", "own_output", "summarise"]
