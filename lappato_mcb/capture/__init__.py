# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/capture/__init__.py
# ║ FUNCTION  Evidence capture: write the evidence CSVs from results a pipeline
# ║           holds in memory, so that nobody has to write them by hand.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Evidence capture (standard library only; NumPy, pandas and scikit-learn
objects are accepted by duck typing, never imported here)."""
from __future__ import annotations

from .evidence import CAPTURE_DOMAINS, CaptureReport, capture_evidence
from .models import ModelAudit, audit_model

__all__ = ["CAPTURE_DOMAINS", "CaptureReport", "ModelAudit", "audit_model", "capture_evidence"]
