# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/detection/__init__.py
# ║ FUNCTION  Public surface of evidence-gated detection (no network, no writes).
# ╚═════════════════════════════════════════════════════════════════════════════
"""Decide which weaknesses are active, and how severe, from evidence CSVs."""
from __future__ import annotations

from .evaluate import Detection, adetect, csv_shape, detect, evaluate, gate, grade, summarise

__all__ = ["Detection", "adetect", "csv_shape", "detect", "evaluate", "gate", "grade", "summarise"]
