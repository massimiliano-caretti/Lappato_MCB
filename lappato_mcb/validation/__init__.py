# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/validation/__init__.py
# ║ FUNCTION  Public surface of the evidence-CSV contract checks.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Contract checks between a host pipeline and a manifest.

Stdlib-only. See :mod:`lappato_mcb.validation.evidence`.
"""
from __future__ import annotations

from .evidence import (
    SCHEMA_DIR,
    check_evidence,
    input_problems,
    list_schema_domains,
    load_schema,
    render_report,
    spec_for_evidence,
    suggest_dict_writer_snippet,
    validate_checkpoints,
    validate_file,
)

__all__ = [
    "SCHEMA_DIR",
    "check_evidence",
    "input_problems",
    "list_schema_domains",
    "load_schema",
    "render_report",
    "spec_for_evidence",
    "suggest_dict_writer_snippet",
    "validate_checkpoints",
    "validate_file",
]
