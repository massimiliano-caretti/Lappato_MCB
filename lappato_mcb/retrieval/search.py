# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/retrieval/search.py
# ║ FUNCTION  Ad-hoc search outside any manifest: one query sent to several
# ║           sources concurrently (online) or matched against the local
# ║           corpus (offline). Answers are screened for retractions, merged
# ║           across sources (same arXiv id, DOI or near-identical title) and
# ║           ranked by the local relevance score. A failing source never
# ║           sinks the others. Web search uses the same path with the
# ║           sources of kind "web".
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
from ..sources.identity import canonical_id
from .corpus import Ranking, shared_corpus
from .fingerprint import TitleDeduper
from .scoring import ScoreWeights, query_coverage, score_hit
from .screening import screen_retracted

RANK_MODES = ("score", "source", "semantic", "hybrid")
GATE_MODES = ("lexical", "semantic", "both")
# Fields a merged hit borrows from a duplicate when its own copy is empty.
_FILLABLE = ("doi", "abstract", "venue", "year", "url")


# ******************************************************************************
# ** MERGE
# ******************************************************************************
def merge_hits(hits: list[dict], tau: float) -> tuple[list[dict], int]:
    """Collapse the same work returned by several sources.

    Two hits are the same work when their canonical identifiers match
    (arXiv id, DOI, URL) or, for hits of different sources, their titles
    reach trigram Jaccard ``tau`` (one source returning two records with
    similar titles, such as an article and its retraction notice, keeps
    both). The
    first hit is kept; it lists the other sources in ``also_in``, fills its
    empty fields from them, keeps the largest ``cited_by_count`` and
    inherits a retraction flag.

    Args:
        hits: Hits with a ``source`` key, in source order.
        tau: Title-similarity threshold.

    Returns:
        The merged hits (order of first occurrence) and the number of hits
        folded into another one.
    """
    kept: list[dict] = []
    by_id: dict[str, int] = {}
    by_title: dict[str, int] = {}
    titles = TitleDeduper(tau=tau)
    folded = 0
    for hit in hits:
        key = canonical_id(hit)
        title = hit.get("title", "")
        target = by_id.get(key) if key else None
        if target is None:
            similar, _, matched = titles.is_near_duplicate(title)
            target = by_title.get(matched) if similar else None
            if target is not None and kept[target].get("source") == hit.get("source"):
                target = None  # one source, two records: distinct works with similar titles
            if target is None:
                if not similar:
                    titles.seen_or_register(title)
                    by_title[title] = len(kept)
                if key:
                    by_id[key] = len(kept)
                kept.append(dict(hit))
                continue
        folded += 1
        base = kept[target]
        if key:
            by_id.setdefault(key, target)
        if hit.get("source") != base.get("source"):
            also = base.setdefault("also_in", [])
            if hit.get("source") not in also:
                also.append(hit.get("source"))
        for name in _FILLABLE:
            if base.get(name) in (None, "", "?") and hit.get(name) not in (None, "", "?"):
                base[name] = hit[name]
        base["cited_by_count"] = max(int(base.get("cited_by_count") or 0),
                                     int(hit.get("cited_by_count") or 0))
        if hit.get("retracted") and not base.get("retracted"):
            base["retracted"] = True
            base["retraction_source"] = hit.get("retraction_source", "")
    return kept, folded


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
    merge: bool = True,
    rank: str = "score",
    min_query_coverage: float | None = None,
    gate: str | None = None,
) -> dict[str, Any]:
    """Search literature (or web) sources for a free-text query (async).

    Online, every source is queried at the same time (sources sharing a host
    wait for each other) with the configured retries. Offline, the corpus is
    searched once per source. Retracted works are handled per ``[screening]``.

    Args:
        query: Free text, sent verbatim (arXiv rewrites it into keywords).
        sources: Source names; defaults to the general sources in the config.
        max_results: Hits per source, 1..``literature.max_results_per_source``.
        offline: Search ``corpus_path`` instead of the network.
        corpus_path: Corpus JSONL file; required when ``offline`` is true.
        settings: Settings to use instead of the process-wide ones.
        merge: Collapse the same work found by several sources.
        rank: ``"score"`` sorts all hits by ``lappato_score`` (ties keep
            source order); ``"source"`` keeps each source's own order;
            ``"semantic"`` sorts by similarity with the active embedding
            model; ``"hybrid"`` fuses the score and similarity rankings
            (reciprocal rank fusion). The last two need an installed model.
        min_query_coverage: Lexical gate: hits covering a smaller share of
            the query's informative tokens are removed; defaults to the
            source's ``min_query_coverage``, else ``[screening]
            min_query_coverage``; 0 keeps every hit.
        gate: ``"lexical"``, ``"semantic"`` (similarity of at least
            ``[semantic] min_similarity``; needs a model) or ``"both"``;
            default ``[screening] gate``.

    Returns:
        ``{"query", "sources", "offline", "hits", "errors", "stats"}``; each
        hit has ``source``, ``lappato_score`` and ``lappato_query_coverage``;
        hits covering less of the query than ``min_query_coverage`` are
        removed; ``errors`` maps a failed source to
        its last error; ``stats`` has ``n_raw``, ``n_merged``,
        ``n_retracted_removed``, ``n_off_query_removed``, ``n_hits``,
        ``credits_used`` and ``gate`` (plus ``model`` when one is in use).

    Raises:
        InvalidArgumentError: Empty query, unknown source, a citation-graph
            source, ``max_results`` out of range, unknown ``rank`` or
            ``gate``, a semantic ``rank`` or ``gate`` argument without a
            model, or offline mode without ``corpus_path``.
        ConfigurationError: ``[screening] gate`` (not overridden by
            ``gate``) asks for a model that is not installed.
    """
    s = settings or get_settings()
    text = _query_text(query)
    chosen = validate_source_names(s.general_sources() if sources is None else sources, s)
    graph = [n for n in chosen if s.sources[n].adapter == "openalex_citations"]
    if graph:
        raise InvalidArgumentError(
            f"{graph} answer '<direction> <seed>' requests, not free text",
            hint="Use find_related_literature with a DOI, arXiv id or OpenAlex id.")
    limit = s.literature.max_results_per_source
    if not 1 <= max_results <= limit:
        raise InvalidArgumentError(
            f"max_results must be in 1..{limit}, got {max_results}",
            hint="Raise [literature] max_results_per_source to allow more.",
        )
    if rank not in RANK_MODES:
        raise InvalidArgumentError(f"rank must be one of {list(RANK_MODES)}, got {rank!r}")
    if gate is not None and gate not in GATE_MODES:
        raise InvalidArgumentError(f"gate must be one of {list(GATE_MODES)}, got {gate!r}")
    if offline and corpus_path is None:
        raise InvalidArgumentError("offline search requires corpus_path")
    if gate is not None:
        s = s.with_overrides({"screening": {"gate": gate}})
    from ..semantic import active_scorer, gate_mode, needs_model, passes_gate

    scorer = active_scorer(s) if needs_model(s, rank=rank, offline=offline) else None
    if gate not in (None, "lexical") and scorer is None:
        raise InvalidArgumentError(
            f"gate = {gate!r} needs an installed embedding model",
            hint="Run `lappato-mcb download-model --model potion-base-8M`, or use gate = 'lexical'.")
    mode = gate_mode(s, scorer)
    if rank in ("semantic", "hybrid") and scorer is None:
        raise InvalidArgumentError(
            f"rank = {rank!r} needs an installed embedding model",
            hint="Run `lappato-mcb download-model --model potion-base-8M`, or use rank = 'score'.")

    hits: list[dict] = []
    errors: dict[str, str] = {}
    credits = 0
    with span("literature.search", offline=bool(offline), n_sources=len(chosen)) as trace:
        if offline:
            cache = shared_corpus(Path(corpus_path), Ranking.from_settings(s.corpus, s.reranker.rrf_k))
            hybrid = scorer if s.corpus.ranking == "hybrid" else None
            for source in chosen:
                hits.extend(dict(r) for r in cache.search(text, k=max_results, source=source, scorer=hybrid))
        else:
            requests = [FetchRequest(src, text, max_results) for src in chosen]
            async for request, outcome in fetch_in_order(
                requests, OnlineGateway(s), concurrent=s.engine.concurrent_sources
            ):
                credits += outcome.credits
                if outcome.error:
                    errors[request.source] = outcome.error
                hits.extend({**h, "source": request.source} for h in outcome.hits[:max_results])
        n_raw = len(hits)
        hits, n_retracted = screen_retracted(hits, s.screening.retracted, s.dedup.jaccard_tau)
        hits, n_merged = merge_hits(hits, s.dedup.jaccard_tau) if merge else (hits, 0)
        weights = ScoreWeights.from_settings(s)
        kept = []
        for hit in hits:
            hit["lappato_query_coverage"] = query_coverage(text, hit, settings=s)
            if scorer is not None:
                hit["lappato_semantic_similarity"] = scorer.similarity([text], hit)
            relevant = passes_gate(mode, hit["lappato_query_coverage"],
                                   _floor(s, hit.get("source", ""), min_query_coverage),
                                   hit.get("lappato_semantic_similarity"), s.semantic.min_similarity)
            if not relevant:
                continue
            hit["lappato_score"] = score_hit(text, hit, weights, settings=s)
            kept.append(hit)
        n_off_query, hits = len(hits) - len(kept), kept
        if rank == "score":
            hits.sort(key=lambda h: -h["lappato_score"])
        elif rank == "semantic":
            hits.sort(key=lambda h: -h["lappato_semantic_similarity"])
        elif rank == "hybrid":
            hits = _fuse_ranks(hits, s.reranker.rrf_k)
        stats = {"n_raw": n_raw, "n_merged": n_merged, "n_retracted_removed": n_retracted,
                 "n_off_query_removed": n_off_query, "n_hits": len(hits), "credits_used": credits,
                 "gate": mode}
        if scorer is not None:
            stats["model"] = scorer.model
        trace.update(n_hits=len(hits), n_errors=len(errors), n_merged=n_merged)
    return {"query": text, "sources": chosen, "offline": bool(offline), "hits": hits,
            "errors": errors, "stats": stats}


def _floor(settings: Settings, source: str, override: float | None) -> float:
    """Lexical gate for a hit of ``source``: the caller's value, the source's, else ``[screening]``."""
    if override is not None:
        return override
    default = settings.screening.min_query_coverage
    config = settings.sources.get(source)
    return config.coverage_floor(default) if config is not None else default


def _fuse_ranks(hits: list[dict], k: int) -> list[dict]:
    """Reciprocal rank fusion of the local-score and similarity rankings.

    Equal values share a rank (the best position of the tie), so the input
    order does not decide between them; ties of the fused score keep input
    order.
    """
    fused = [0.0] * len(hits)
    for key in ("lappato_score", "lappato_semantic_similarity"):
        for i, rank in enumerate(_shared_ranks([float(h[key]) for h in hits])):
            fused[i] += 1.0 / (k + rank)
    return [hits[i] for i in sorted(range(len(hits)), key=lambda i: -fused[i])]


def _shared_ranks(values: list[float]) -> list[int]:
    """1-based rank of each value, highest first; equal values get the same rank."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    ranks = [0] * len(values)
    for position, i in enumerate(order, start=1):
        previous = order[position - 2] if position > 1 else None
        ranks[i] = ranks[previous] if previous is not None and values[previous] == values[i] else position
    return ranks


async def asearch_web(
    query: str,
    *,
    sources: Sequence[str] | None = None,
    max_results: int = 10,
    settings: Settings | None = None,
    merge: bool = True,
    rank: str = "source",
) -> dict[str, Any]:
    """Search the enabled web search sources (``kind = "web"``) for ``query``.

    Args:
        query: Free text.
        sources: Web source names; defaults to every enabled web source.
        max_results: Pages per source.
        settings: Settings to use instead of the process-wide ones.
        merge: Collapse the same page returned by several engines.
        rank: ``"source"`` keeps each engine's order (default: engines rank
            pages with signals this library does not see); ``"score"`` sorts
            by ``lappato_score``.

    Returns:
        Same shape as :func:`asearch_literature`; hits have ``kind = "web"``.

    Raises:
        InvalidArgumentError: No web source is enabled, or ``sources`` names
            a source that is not an enabled web source.
    """
    s = settings or get_settings()
    web = [n for n in s.enabled_sources() if s.sources[n].kind == "web"]
    if not web:
        raise InvalidArgumentError(
            "no web search source is enabled",
            hint=("Enable [sources.SearXNG] (the /search URL of a SearXNG instance with the "
                  "JSON format on) or [sources.Brave] (with api_key), e.g. "
                  "LAPPATO_MCB__SOURCES__SEARXNG__ENABLED=true and "
                  "LAPPATO_MCB__SOURCES__SEARXNG__ENDPOINT=http://localhost:8888/search"),
            details={"web_sources": [n for n, x in s.sources.items() if x.kind == "web"]},
        )
    chosen = list(web if sources is None else sources)
    wrong = [n for n in chosen if n not in web]
    if wrong or not chosen:
        raise InvalidArgumentError(
            f"sources must be a non-empty subset of the enabled web sources {web}, got {chosen!r}",
            details={"unknown": wrong, "known": web},
        )
    # No relevance gate: snippets are short and engines rank with signals not seen here.
    return await asearch_literature(_query_text(query), sources=chosen, max_results=max_results,
                                    settings=s, merge=merge, rank=rank, min_query_coverage=0.0,
                                    gate="lexical")


def _query_text(query: str) -> str:
    text = (query or "").strip()
    if not text:
        raise InvalidArgumentError("query must be a non-empty string")
    return text


# ******************************************************************************
# ** BLOCKING WRAPPERS
# ******************************************************************************
def search_literature(query: str, **kwargs: Any) -> dict[str, Any]:
    """Blocking wrapper of :func:`asearch_literature` (same arguments and result).

    Example:
        >>> out = search_literature("conformal prediction", sources=["arXiv"], max_results=3)
        >>> sorted(out)
        ['errors', 'hits', 'offline', 'query', 'sources', 'stats']
    """
    return run_sync(lambda: asearch_literature(query, **kwargs))


def search_web(query: str, **kwargs: Any) -> dict[str, Any]:
    """Blocking wrapper of :func:`asearch_web` (same arguments and result)."""
    return run_sync(lambda: asearch_web(query, **kwargs))


__all__ = [
    "GATE_MODES",
    "RANK_MODES",
    "asearch_literature",
    "asearch_web",
    "merge_hits",
    "screen_retracted",
    "search_literature",
    "search_web",
]
