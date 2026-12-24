# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/operations/catalog/literature.py
# ║ FUNCTION  Literature operations: ad-hoc search across scholarly sources,
# ║           citation chasing from a seed paper, web search through the
# ║           configured web search sources, the list of configured sources,
# ║           the credits services reported, and statistics of the local corpus.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from ...foundation.concurrency import offload
from ...foundation.errors import InvalidArgumentError
from ...retrieval import asearch_literature, asearch_web
from ...retrieval.corpus import Ranking, shared_corpus
from ...sources.http import shared_client
from ...sources.openalex import DIRECTIONS, citation_query, seed_key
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
    rank: Literal["score", "source", "semantic", "hybrid"] = "score",
    min_query_coverage: float | None = None,
    gate: Literal["lexical", "semantic", "both"] | None = None,
) -> dict[str, Any]:
    """Search scholarly literature for a free-text query, independent of any manifest.

    Online, the sources are queried concurrently, one lane per host (requests
    to the same host stay sequential); a failing source is reported in
    ``errors`` while the others still answer. Offline, the corpus harvested
    by earlier audits in ``<project_root>/checkpoints/`` is searched instead
    (``[corpus] ranking``, BM25 by default). Works flagged as retracted are removed, flagged or kept
    per ``[screening] retracted``; the same work found by several sources is
    merged into one hit that lists the others in ``also_in``. Hits that fail
    the relevance gate are removed and counted in ``stats``: lexical by
    default (title and abstract contain less than ``min_query_coverage`` of
    the query's informative words), or semantic (similarity below
    ``[semantic] min_similarity`` with an installed embedding model). The source
    ``OpenAlexSemantic`` ranks works by meaning on OpenAlex's servers.

    Args:
        query: Free text.
        sources: Source names (see list_sources); default: the general sources.
        max_results: Hits per source.
        offline: Search the local corpus; unset uses the adapter's default.
        project_root: Folder whose ``checkpoints/`` holds the corpus (offline only).
        merge: Merge the same work found by several sources.
        rank: ``score``: all hits by local relevance score; ``source``: each
            source's own order; ``semantic``: by similarity with the installed
            model; ``hybrid``: score and similarity fused (needs a model).
        min_query_coverage: Share of the query's words a hit must contain,
            0 to 1; unset uses the source's value, else ``[screening]
            min_query_coverage`` (0.25).
        gate: ``lexical``, ``semantic`` or ``both`` (the last two need an
            installed model); unset uses ``[screening] gate`` (``lexical``).

    Returns:
        ``{"query", "sources", "offline", "hits", "errors", "stats"}``; every
        hit has ``source``, ``id``, ``doi``, ``title``, ``abstract``, ``year``,
        ``url``, ``lappato_score`` and ``lappato_query_coverage`` (and
        ``lappato_semantic_similarity`` with a model); ``stats`` includes
        ``credits_used`` and ``gate``.
    """
    use_offline = ctx.offline(offline)
    corpus = ctx.checkpoints(Path(project_root)) / ctx.settings.paths.corpus_filename if use_offline else None
    return await asearch_literature(
        query, sources=sources, max_results=max_results, offline=use_offline,
        corpus_path=corpus, settings=ctx.settings, merge=merge, rank=rank,
        min_query_coverage=_coverage(min_query_coverage), gate=gate,
    )


@operation(category="literature", title="Find related literature", read_only=True, open_world=True,
           examples=({"seed": "10.1186/s12916-019-1466-7", "directions": ["forward"], "max_results": 10},
                     {"seed": "arxiv:1706.04599", "query": "probability calibration", "max_results": 10}))
async def find_related_literature(
    ctx: OperationContext,
    seed: str,
    directions: list[str] | None = None,
    max_results: int = 10,
    query: str | None = None,
    min_query_coverage: float | None = None,
    offline: bool | None = None,
    project_root: ProjectPath = ".",
) -> dict[str, Any]:
    """Find works linked to a seed paper in the OpenAlex citation graph (citation chasing).

    ``forward`` returns works citing the seed, ``backward`` the works it
    cites, ``related`` the works OpenAlex lists as related; each direction
    returns its candidates most cited first. This finds papers that share no
    word with a keyword query. Online, each direction costs one OpenAlex
    credit (resolving the seed is free); offline, the works earlier audits
    recorded for the same seed and direction are returned from the local
    corpus. With ``query``, hits are ranked by local score for it and gated
    like a search.

    Args:
        seed: DOI, arXiv id (``arxiv:1706.04599``) or OpenAlex id (``W2626967530``).
        directions: Any of ``forward``, ``backward``, ``related``; default all three.
        max_results: Works per direction, 1 to 100.
        query: Optional text to rank and gate the works with.
        min_query_coverage: Lexical gate when ``query`` is given; unset uses
            ``[screening] min_query_coverage``.
        offline: Replay the local corpus; unset uses the adapter's default.
        project_root: Folder whose ``checkpoints/`` holds the corpus (offline only).

    Returns:
        ``{"seed", "directions", "offline", "hits", "errors", "stats"}``; each hit has
        ``relation`` (the direction), ``seed`` (OpenAlex id of the seed) and
        the usual bibliographic fields.
    """
    if not seed_key(seed):
        raise InvalidArgumentError(f"seed {seed!r} is not a DOI, an arXiv id or an OpenAlex id")
    chosen = list(dict.fromkeys(directions or DIRECTIONS))
    wrong = [d for d in chosen if d not in DIRECTIONS]
    if wrong:
        raise InvalidArgumentError(f"directions must be a subset of {list(DIRECTIONS)}, got {wrong}")
    if not 1 <= max_results <= 100:
        raise InvalidArgumentError(f"max_results must be in 1..100, got {max_results}")
    source = ctx.settings.source_with_adapter("openalex_citations")
    if source is None:
        raise InvalidArgumentError("no citation source is enabled",
                                   hint="Enable [sources.OpenAlexCitations].")
    from ...retrieval.corpus import CorpusGateway
    from ...sources import FetchRequest, OnlineGateway, fetch_in_order

    use_offline = ctx.offline(offline)
    if use_offline:
        path = ctx.checkpoints(Path(project_root)) / ctx.settings.paths.corpus_filename
        cache = shared_corpus(path, Ranking.from_settings(ctx.settings.corpus))
        gateway: Any = CorpusGateway(cache, max_results, exact_sources={source})
    else:
        gateway = OnlineGateway(ctx.settings)
    requests = [FetchRequest(source, citation_query(d, seed), max_results) for d in chosen]
    hits: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    credits = 0
    async for request, outcome in fetch_in_order(requests, gateway, concurrent=False):
        credits += outcome.credits
        if outcome.error:
            errors[request.query.split(" ", 1)[0]] = outcome.error
        hits.extend({**h, "source": source} for h in outcome.hits)
    n_raw = len(hits)
    if query and query.strip():
        found = await _gate_and_rank(ctx, query, hits, _coverage(min_query_coverage))
        hits = found
    return {"seed": seed, "directions": chosen, "offline": use_offline, "hits": hits, "errors": errors,
            "stats": {"n_raw": n_raw, "n_hits": len(hits), "credits_used": credits}}


async def _gate_and_rank(ctx: OperationContext, query: str, hits: list[dict[str, Any]],
                            floor: float | None) -> list[dict[str, Any]]:
    """Gate and rank already fetched hits for ``query`` (lexical or semantic gate)."""
    from ...retrieval import ScoreWeights, query_coverage, score_hit
    from ...semantic import active_scorer, gate_mode, needs_model, passes_gate

    s = ctx.settings
    scorer = await offload(active_scorer, s) if needs_model(s) else None
    mode = gate_mode(s, scorer)
    minimum = s.screening.min_query_coverage if floor is None else floor
    weights = ScoreWeights.from_settings(s)
    kept = []
    for hit in hits:
        hit["lappato_query_coverage"] = query_coverage(query, hit, settings=s)
        if scorer is not None:
            hit["lappato_semantic_similarity"] = scorer.similarity([query], hit)
        if passes_gate(mode, hit["lappato_query_coverage"], minimum,
                       hit.get("lappato_semantic_similarity"), s.semantic.min_similarity):
            hit["lappato_score"] = score_hit(query, hit, weights, settings=s)
            kept.append(hit)
    kept.sort(key=lambda h: -h["lappato_score"])
    return kept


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


@operation(category="literature", title="Credit usage", read_only=True)
async def source_usage(ctx: OperationContext) -> dict[str, Any]:
    """Credits the literature services reported for the requests of this process.

    OpenAlex bills requests in credits (keyword or semantic search 10, a
    filtered list 1, one work by id 0) and reports in every answer how many
    credits are left today; without an API key the budget is shared by every
    client behind the same IP address. Cached answers cost nothing.

    Returns:
        ``{"hosts": {host: {"credits_used", "requests_charged", "remaining",
        "limit", "reset_s", "observed_at"}}, "api_keys": {source: bool}}``;
        ``remaining`` is null until a service has answered once.
    """
    return {"hosts": shared_client(ctx.settings.http).usage(),
            "api_keys": {n: bool(s.api_key) for n, s in ctx.settings.sources.items() if s.enabled}}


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
