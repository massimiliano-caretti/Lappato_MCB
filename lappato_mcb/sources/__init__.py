# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/sources/__init__.py
# ║ FUNCTION  Public surface of the literature-source layer: scholarly
# ║           adapters (arXiv, OpenAlex, Crossref incl. JOSS, Europe PMC,
# ║           Semantic Scholar), web search adapters (SearXNG, Brave), the
# ║           HTTP transport, cross-source identifiers, the async gateway and
# ║           the per-host lane scheduler.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Literature sources: configured in ``[sources.*]``, queried asynchronously."""
from __future__ import annotations

from .base import Hit, SourceAdapter
from .gateway import FetchOutcome, Gateway, OnlineGateway
from .http import HttpClient, HttpStatusError, shared_client
from .identity import arxiv_id, canonical_id, normalise_doi, normalise_url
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
    "HttpStatusError",
    "OnlineGateway",
    "SourceAdapter",
    "arxiv_id",
    "build_adapters",
    "canonical_id",
    "fetch_in_order",
    "general_source_names",
    "normalise_doi",
    "normalise_url",
    "shared_client",
    "source_names",
    "validate_source_names",
]
