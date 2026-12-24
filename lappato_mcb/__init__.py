# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/__init__.py
# ║ FUNCTION  Public API of the library. Everything a user needs is importable
# ║           from here; sub-packages hold one responsibility each.
# ╚═════════════════════════════════════════════════════════════════════════════
"""LAPPATO_MCB — Literature-Aware Pipeline Partner for Adaptive Transplant Optimization.

Reads the diagnostic CSV files an ML pipeline writes, activates the
weaknesses whose documented thresholds are crossed, and retrieves
literature about each one from arXiv, OpenAlex, Crossref and JOSS.

Layers (each usable on its own):
    foundation/  configuration, errors, structured logging, tracing, async helpers
    manifests/   domain knowledge: detectors, thresholds, queries
    detection/   evidence gating and severity (no network, no writes)
    sources/     literature-source adapters, async gateway, per-host lanes
    retrieval/   scoring, deduplication, offline corpus, reranking, ad-hoc search
    rerankers/   optional rerankers (standard-library trigram baseline)
    engine/      the audit cycle (LAPPATO_MCB) and its output files
    validation/  evidence-CSV contracts
    capture/     evidence files computed from in-memory results (scikit-learn optional)
    reporting/   analysis, figures and PDF report (``[reports]`` extra)
    operations/  catalogue of atomic operations shared by MCP, CLI and GUI
    mcp_server/  Model Context Protocol adapter (``[mcp]`` extra)
    cli/         command-line adapter (``lappato-mcb``)
"""
from __future__ import annotations

# ******************************************************************************
# ** PUBLIC API
# ******************************************************************************
from . import manifests
from .capture import CaptureReport, ModelAudit, audit_model, capture_evidence
from .detection import Detection, adetect, detect
from .engine import LAPPATO_MCB, CycleReport, RunArtefacts
from .foundation.errors import ErrorInfo, LappatoError, describe_error
from .foundation.settings import Settings, get_settings, load_settings, set_settings
from .foundation.structured_logging import configure_logging
from .foundation.version import __version__
from .retrieval import Reranker, ScoreWeights, asearch_literature, score_hit, search_literature

__all__ = [
    "LAPPATO_MCB",
    "CaptureReport",
    "CycleReport",
    "Detection",
    "ErrorInfo",
    "LappatoError",
    "ModelAudit",
    "Reranker",
    "RunArtefacts",
    "ScoreWeights",
    "Settings",
    "__version__",
    "adetect",
    "audit_model",
    "asearch_literature",
    "capture_evidence",
    "configure_logging",
    "describe_error",
    "detect",
    "get_settings",
    "load_settings",
    "manifests",
    "score_hit",
    "search_literature",
    "set_settings",
]
