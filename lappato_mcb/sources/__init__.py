# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/sources/__init__.py
# ║ FUNCTION  Public surface of the literature-source layer: adapters for
# ║           arXiv, OpenAlex and Crossref (incl. JOSS), the async gateway
# ║           and the per-host lane scheduler.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Literature sources: configured in ``[sources.*]``, queried asynchronously."""
from __future__ import annotations

from .base import Hit, SourceAdapter
from .gateway import FetchOutcome, Gateway, OnlineGateway
from .http import HttpClient
from .registry import (
    ADAPTER_FACTORIES,
    build_adapters,
    general_source_names,
    source_names,
    validate_source_names,
)
from .scheduler import FetchRequest, fetch_in_order

__all__ = [
    "ADAPTER_FACTORIES",
    "FetchOutcome",
    "FetchRequest",
    "Gateway",
    "Hit",
    "HttpClient",
    "OnlineGateway",
    "SourceAdapter",
    "build_adapters",
    "fetch_in_order",
    "general_source_names",
    "source_names",
    "validate_source_names",
]
