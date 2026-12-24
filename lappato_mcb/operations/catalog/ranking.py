# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/operations/catalog/ranking.py
# ║ FUNCTION  Retrieval building blocks as stand-alone operations: score and
# ║           rerank any list of papers for a query, and detect near-duplicate
# ║           titles.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from typing import Any, Literal

from ...foundation.concurrency import offload
from ...foundation.errors import InvalidArgumentError
from ...foundation.settings import RerankerSettings
from ...rerankers.trigram import TrigramJaccardReranker
from ...retrieval import ScoreWeights, TitleDeduper, apply_reranker, score_hit
from ...semantic import EmbeddingReranker, active_scorer
from ..context import OperationContext
from ..registry import operation


# ******************************************************************************
# ** SCORING
# ******************************************************************************
@operation(category="ranking", title="Score papers", read_only=True,
           examples=({"query": "probability calibration",
                      "papers": [{"title": "On calibration of modern neural networks", "year": "2017"}]},))
async def score_papers(
    ctx: OperationContext,
    query: str,
    papers: list[dict[str, Any]],
    reranker: Literal["none", "trigram", "semantic"] = "none",
    blend_mode: Literal["additive", "rrf"] | None = None,
) -> dict[str, Any]:
    """Rank papers for a query with the library's deterministic score.

    Args:
        query: Query text.
        papers: Records with ``title`` and optionally ``abstract``, ``year``,
            ``cited_by_count``.
        reranker: ``"trigram"`` blends a character-trigram reranker in;
            ``"semantic"`` blends similarity with the installed embedding
            model (rank fusion unless ``blend_mode`` says otherwise).
        blend_mode: How the reranker is blended; unset uses the configuration.

    Returns:
        ``{"query", "reranker", "papers"}``: copies of the papers, best first,
        with ``lappato_score`` (and ``lappato_rerank_score`` when reranked);
        with ``"semantic"``, also ``model`` (name, revision, weights SHA-256).
    """
    model: dict[str, Any] | None = None
    weights = ScoreWeights.from_settings(ctx.settings)
    ranked = [dict(p, lappato_score=score_hit(query, p, weights, settings=ctx.settings),
                   lappato_matched_query=query) for p in papers]
    if reranker == "trigram" and ranked:
        base = ctx.settings.reranker
        mode = blend_mode or base.blend_mode
        apply_reranker(ranked, TrigramJaccardReranker(),
                       RerankerSettings(mode, base.weight, base.floor, base.rrf_k))
    elif reranker == "semantic" and ranked:
        scorer = await offload(active_scorer, ctx.settings)
        if scorer is None:
            raise InvalidArgumentError("reranker = 'semantic' needs an installed embedding model",
                                       hint="Run download_model (e.g. potion-base-8M) first.")
        base = ctx.settings.reranker
        mode = blend_mode or "rrf"
        model = scorer.model
        await offload(apply_reranker, ranked, EmbeddingReranker(scorer),
                      RerankerSettings(mode, base.weight if mode == "additive" else 1.0,
                                       base.floor if mode == "additive" else 0.0, base.rrf_k))
    ranked.sort(key=lambda p: float(p["lappato_score"]), reverse=True)
    for p in ranked:
        p.pop("lappato_matched_query", None)
    result: dict[str, Any] = {"query": query, "reranker": reranker, "papers": ranked}
    if model is not None:
        result["model"] = model
    return result


# ******************************************************************************
# ** DEDUPLICATION
# ******************************************************************************
@operation(category="ranking", title="Find duplicate titles", read_only=True,
           examples=({"titles": ["Attention Is All You Need", "Attention is all you need."]},))
async def deduplicate_titles(ctx: OperationContext, titles: list[str],
                             tau: float | None = None) -> dict[str, Any]:
    """Flag near-duplicate titles with character-trigram Jaccard similarity.

    Titles are processed in order; a title is a duplicate when it is at least
    ``tau`` similar to an earlier kept title.

    Args:
        titles: Titles in priority order.
        tau: Similarity threshold in (0, 1]; unset uses ``[dedup] jaccard_tau``.

    Returns:
        ``{"tau", "results", "stats"}``; each result has ``title``,
        ``duplicate``, ``similarity`` and ``matched``.

    Raises:
        InvalidArgumentError: ``tau`` outside (0, 1].
    """
    if tau is None:
        tau = ctx.settings.dedup.jaccard_tau
    if not 0.0 < tau <= 1.0:
        raise InvalidArgumentError(f"tau must be in (0, 1], got {tau}")
    deduper = TitleDeduper(tau=tau)
    results = []
    for title in titles:
        duplicate, similarity, matched = deduper.seen_or_register(title)
        results.append({"title": title, "duplicate": duplicate,
                        "similarity": round(similarity, 4), "matched": matched})
    return {"tau": deduper.stats["tau"], "results": results, "stats": deduper.stats}
