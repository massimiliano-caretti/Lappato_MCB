# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/operations/catalog/literature.py
# ║ FUNCTION  Literature operations: ad-hoc search across scholarly sources,
# ║           web search through the configured web search sources, the list
# ║           of configured sources, and statistics of the local corpus.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from ...foundation.concurrency import offload
from ...foundation.errors import InvalidArgumentError
from ...retrieval import asearch_literature, asearch_web
from ...retrieval.corpus import Ranking, shared_corpus
from ..context import OperationContext
from ..registry import ProjectPath, operation


# ******************************************************************************
# ** SEARCH
# ******************************************************************************
@operation(category="literature", title="Search literature", read_only=True, open_world=True,
           examples=({"query": "conformal prediction time series", "sources": ["arXiv", "OpenAlex"],
                      "max_results": 5},))
async def search_literature(
    ctx: OperationContext,
    query: str,
    sources: list[str] | None = None,
    max_results: int = 5,
    offline: bool | None = None,
    project_root: ProjectPath = ".",
    merge: bool = True,
    rank: Literal["score", "source"] = "score",
    min_query_coverage: float | None = None,
) -> dict[str, Any]:
    """Search scholarly literature for a free-text query, independent of any manifest.

    Online, the sources are queried concurrently, one lane per host (requests
    to the same host stay sequential); a failing source is reported in
    ``errors`` while the others still answer. Offline, the corpus harvested
    by earlier audits in ``<project_root>/checkpoints/`` is searched instead
    (``[corpus] ranking``, BM25 by default). Works flagged as retracted are removed, flagged or kept
    per ``[screening] retracted``; the same work found by several sources is
    merged into one hit that lists the others in ``also_in``. Hits whose title
    and abstract contain less than ``min_query_coverage`` of the query's
    informative words are removed and counted in ``stats``.

    Args:
        query: Free text.
        sources: Source names (see list_sources); default: the general sources.
        max_results: Hits per source.
        offline: Search the local corpus; unset uses the adapter's default.
        project_root: Folder whose ``checkpoints/`` holds the corpus (offline only).
        merge: Merge the same work found by several sources.
        rank: ``score``: all hits by local relevance score; ``source``: each
            source's own order.
        min_query_coverage: Share of the query's words a hit must contain,
            0 to 1; unset uses ``[screening] min_query_coverage`` (0.25).

    Returns:
        ``{"query", "sources", "offline", "hits", "errors", "stats"}``; every
        hit has ``source``, ``id``, ``doi``, ``title``, ``abstract``, ``year``,
        ``url``, ``lappato_score`` and ``lappato_query_coverage``.
    """
    use_offline = ctx.offline(offline)
    corpus = ctx.checkpoints(Path(project_root)) / ctx.settings.paths.corpus_filename if use_offline else None
    return await asearch_literature(
        query, sources=sources, max_results=max_results, offline=use_offline,
        corpus_path=corpus, settings=ctx.settings, merge=merge, rank=rank,
        min_query_coverage=_coverage(min_query_coverage),
    )


def _coverage(value: float | None) -> float | None:
    if value is not None and not 0.0 <= value <= 1.0:
        raise InvalidArgumentError(f"min_query_coverage must be in [0, 1], got {value!r}")
    return value


@operation(category="literature", title="Search the web", read_only=True, open_world=True,
           examples=({"query": "probability calibration gradient boosting", "max_results": 10},))
async def search_web(
    ctx: OperationContext,
    query: str,
    sources: list[str] | None = None,
    max_results: int = 10,
    merge: bool = True,
    rank: Literal["source", "score"] = "source",
) -> dict[str, Any]:
    """Search the web through the configured web search sources (SearXNG, Brave).

    Web sources are disabled by default: enable ``[sources.SearXNG]`` with
    the ``/search`` URL of an instance whose JSON format is on, or
    ``[sources.Brave]`` with an API key. The web has no offline mirror: this
    operation always queries the network, also in a context whose default
    is offline.

    Args:
        query: Free text.
        sources: Web source names; default: every enabled web source.
        max_results: Pages per source.
        merge: Merge the same page returned by several engines.
        rank: ``source``: each engine's own order; ``score``: local relevance score.

    Returns:
        ``{"query", "sources", "offline", "hits", "errors", "stats"}``; each hit
        has ``kind = "web"``, ``title``, ``abstract`` (the snippet), ``url``,
        ``venue`` (the site name Brave reports, else the source's configured
        venue) and ``engine``.
    """
    return await asearch_web(query, sources=sources, max_results=max_results,
                             settings=ctx.settings, merge=merge, rank=rank)


# ******************************************************************************
# ** SOURCES AND CORPUS
# ******************************************************************************
@operation(category="literature", title="List sources", read_only=True)
async def list_sources(ctx: OperationContext) -> dict[str, Any]:
    """List the configured literature sources and how they are queried.

    Returns:
        ``{"sources": [...]}``; each has ``name``, ``kind`` (``scholarly`` or
        ``web``), ``adapter``, ``enabled``, ``general`` (queried by default),
        ``lane`` (host; one request at a time per lane), ``delay_s``,
        ``max_results``, ``filter`` and ``has_api_key``.
    """
    return {"sources": [
        {"name": s.name, "kind": s.kind, "adapter": s.adapter, "enabled": s.enabled,
         "general": s.general, "lane": s.lane or s.name, "delay_s": s.delay_s,
         "max_results": s.max_results, "filter": s.filter, "has_api_key": bool(s.api_key)}
        for s in ctx.settings.sources.values()
    ]}


@operation(category="literature", title="Corpus statistics", read_only=True)
async def corpus_stats(ctx: OperationContext, project_root: ProjectPath = ".") -> dict[str, Any]:
    """Describe the local corpus that offline searches and audits replay.

    Args:
        project_root: Folder whose ``checkpoints/`` holds ``corpus.jsonl``.

    Returns:
        ``{"corpus_path", "exists", "n_rows", "by_source"}``.
    """
    path = ctx.checkpoints(Path(project_root)) / ctx.settings.paths.corpus_filename
    stats = await offload(lambda: shared_corpus(path, Ranking.from_settings(ctx.settings.corpus)).stats)
    return {**stats, "exists": path.exists()}
