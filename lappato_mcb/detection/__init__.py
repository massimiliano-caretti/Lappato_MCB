# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/detection/__init__.py
# ║ FUNCTION  Public surface of evidence-gated detection (no network, no writes).
# ╚═════════════════════════════════════════════════════════════════════════════
"""Decide which weaknesses are active, and how severe, from evidence CSVs."""
from __future__ import annotations

from .evaluate import (
    STATUSES,
    Detection,
    adetect,
    csv_shape,
    detect,
    evaluate,
    evidence_check,
    evidence_problems,
    gate,
    grade,
    is_composite,
    own_output,
    summarise,
)

__all__ = ["STATUSES", "Detection", "adetect", "csv_shape", "detect", "evaluate", "evidence_check",
           "evidence_problems", "gate", "grade", "is_composite", "own_output", "summarise"]
