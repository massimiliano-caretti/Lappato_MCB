# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/operations/catalog/literature.py
# ║ FUNCTION  Literature operations: ad-hoc search across sources, the list of
# ║           configured sources, and statistics of the local corpus.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from pathlib import Path
from typing import Any

from ...foundation.concurrency import offload
from ...retrieval import CorpusCache, asearch_literature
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
) -> dict[str, Any]:
    """Search scholarly literature for a free-text query, independent of any manifest.

    Online, the sources are queried in parallel; a failing source is reported
    in ``errors`` while the others still answer. Offline, the corpus harvested
    by earlier audits in ``<project_root>/checkpoints/`` is searched instead.

    Args:
        query: Free text.
        sources: Source names (see list_sources); default: the general sources.
        max_results: Hits per source.
        offline: Search the local corpus; unset uses the adapter's default.
        project_root: Folder whose ``checkpoints/`` holds the corpus (offline only).

    Returns:
        ``{"query", "sources", "offline", "hits", "errors"}``; every hit has
        ``source``, ``id``, ``title``, ``abstract``, ``year``, ``url``.
    """
    use_offline = ctx.offline(offline)
    corpus = ctx.checkpoints(Path(project_root)) / ctx.settings.paths.corpus_filename if use_offline else None
    return await asearch_literature(
        query, sources=sources, max_results=max_results, offline=use_offline,
        corpus_path=corpus, settings=ctx.settings,
    )


# ******************************************************************************
# ** SOURCES AND CORPUS
# ******************************************************************************
@operation(category="literature", title="List sources", read_only=True)
async def list_sources(ctx: OperationContext) -> dict[str, Any]:
    """List the configured literature sources and how they are queried.

    Returns:
        ``{"sources": [...]}``; each has ``name``, ``adapter``, ``enabled``,
        ``general`` (queried by default), ``lane`` (host; one request at a time
        per lane), ``delay_s``, ``max_results`` and ``filter``.
    """
    return {"sources": [
        {"name": s.name, "adapter": s.adapter, "enabled": s.enabled, "general": s.general,
         "lane": s.lane, "delay_s": s.delay_s, "max_results": s.max_results, "filter": s.filter}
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
    stats = await offload(lambda: CorpusCache(path).stats)
    return {**stats, "exists": path.exists()}
