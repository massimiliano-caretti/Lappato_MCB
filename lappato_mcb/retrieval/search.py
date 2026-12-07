# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/retrieval/search.py
# ║ FUNCTION  Ad-hoc literature search outside any manifest: one query sent to
# ║           several sources concurrently (online) or matched against the
# ║           local corpus (offline). A failing source never sinks the others.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..foundation.concurrency import run_sync
from ..foundation.errors import InvalidArgumentError
from ..foundation.settings import Settings, get_settings
from ..foundation.tracing import span
from ..sources import FetchRequest, OnlineGateway, fetch_in_order, validate_source_names
from .corpus import CorpusCache


# ******************************************************************************
# ** ASYNC SEARCH
# ******************************************************************************
async def asearch_literature(
    query: str,
    *,
    sources: Sequence[str] | None = None,
    max_results: int = 5,
    offline: bool = False,
    corpus_path: str | Path | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Search scholarly sources for a free-text query (async).

    Online, every source is queried at the same time (sources sharing a host
    wait for each other) with the configured retries. Offline, the corpus is
    searched once and its rows are split by source.

    Args:
        query: Free text, sent verbatim (arXiv rewrites it into keywords).
        sources: Source names; defaults to the general sources in the config.
        max_results: Hits per source, 1..``literature.max_results_per_source``.
        offline: Search ``corpus_path`` instead of the network.
        corpus_path: Corpus JSONL file; required when ``offline`` is true.
        settings: Settings to use instead of the process-wide ones.

    Returns:
        ``{"query", "sources", "offline", "hits", "errors"}``; each hit has a
        ``source`` key; ``errors`` maps a failed source to its last error.

    Raises:
        InvalidArgumentError: Empty query, unknown source, ``max_results`` out
            of range, or offline mode without ``corpus_path``.
    """
    s = settings or get_settings()
    text = (query or "").strip()
    if not text:
        raise InvalidArgumentError("query must be a non-empty string")
    chosen = validate_source_names(s.general_sources() if sources is None else sources, s)
    limit = s.literature.max_results_per_source
    if not 1 <= max_results <= limit:
        raise InvalidArgumentError(
            f"max_results must be in 1..{limit}, got {max_results}",
            hint="Raise [literature] max_results_per_source to allow more.",
        )
    if offline and corpus_path is None:
        raise InvalidArgumentError("offline search requires corpus_path")

    hits: list[dict] = []
    errors: dict[str, str] = {}
    with span("literature.search", offline=bool(offline), n_sources=len(chosen)) as trace:
        if offline:
            cache = CorpusCache(Path(corpus_path))
            ranked = cache.search(text, k=len(cache))
            for source in chosen:
                rows = [dict(r) for r in ranked if r.get("source") == source]
                hits.extend(rows[:max_results])
        else:
            requests = [FetchRequest(src, text, max_results) for src in chosen]
            gateway = OnlineGateway(s)
            async for request, outcome in fetch_in_order(
                requests, gateway, concurrent=s.engine.concurrent_sources
            ):
                if outcome.error:
                    errors[request.source] = outcome.error
                hits.extend({**h, "source": request.source} for h in outcome.hits[:max_results])
        trace.update(n_hits=len(hits), n_errors=len(errors))
    return {"query": text, "sources": chosen, "offline": bool(offline), "hits": hits, "errors": errors}


# ******************************************************************************
# ** BLOCKING WRAPPER
# ******************************************************************************
def search_literature(query: str, **kwargs: Any) -> dict[str, Any]:
    """Blocking wrapper of :func:`asearch_literature` (same arguments and result).

    Example:
        >>> out = search_literature("conformal prediction", sources=["arXiv"], max_results=3)
        >>> sorted(out)
        ['errors', 'hits', 'offline', 'query', 'sources']
    """
    return run_sync(lambda: asearch_literature(query, **kwargs))


__all__ = ["asearch_literature", "search_literature"]
