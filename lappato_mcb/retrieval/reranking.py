# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/retrieval/reranking.py
# ║ FUNCTION  Optional reranker contract and the two ways its scores are
# ║           blended into the lexical score: additive (floor-clipped boost)
# ║           or reciprocal rank fusion (Cormack, Clarke & Buettcher 2009).
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from ..foundation.settings import RerankerSettings
from ..foundation.structured_logging import get_logger

_LOG = get_logger("retrieval.reranking")

# ******************************************************************************
# ** CONTRACT
# ******************************************************************************


@runtime_checkable
class Reranker(Protocol):
    """Anything with a deterministic ``score(query, hits)`` method.

    The method returns one float per hit, in the same order, without
    mutating ``hits`` and without network I/O. Non-finite values mean
    "no signal"; an exception makes the engine keep the lexical order.
    Optional attributes ``model_name``, ``model_version`` and ``model_sha``
    are copied into each weakness card.
    """

    def score(self, query: str, hits: list[dict]) -> list[float]:
        """Return one relevance score per hit, higher is better."""
        ...


def audit_metadata(reranker: Any) -> dict[str, str]:
    """Identification attributes of a reranker, for the card audit trail."""
    return {
        attr: str(getattr(reranker, attr))
        for attr in ("model_name", "model_version", "model_sha")
        if getattr(reranker, attr, None) is not None
    }


# ******************************************************************************
# ** BLENDING
# ** Papers are grouped by the query that found them; each group is scored
# ** once and its `lappato_score` updated in place.
# ******************************************************************************


def apply_reranker(
    papers: Sequence[dict],
    reranker: Reranker,
    settings: RerankerSettings,
) -> bool:
    """Blend reranker scores into each paper's ``lappato_score``.

    Args:
        papers: Kept papers; each carries ``lappato_matched_query``.
        reranker: The reranker.
        settings: Blend mode, weight, floor and RRF constant.

    Returns:
        True when the reranker changed at least one score.
    """
    groups: dict[str, list[dict]] = {}
    for paper in papers:
        groups.setdefault(paper.get("lappato_matched_query") or "", []).append(paper)

    contributed = False
    for query, group in groups.items():
        try:
            raw = reranker.score(query, list(group))
        except Exception:
            _LOG.warning("reranker raised; lexical order kept", exc_info=True,
                         extra={"event": "reranker_error"})
            continue
        if not isinstance(raw, list) or len(raw) != len(group):
            continue
        scores = [_finite(v) for v in raw]
        if not any(v is not None for v in scores):
            continue
        clean = [0.0 if v is None else v for v in scores]
        if settings.blend_mode == "rrf":
            contributed |= rrf_blend(group, clean, settings)
        else:
            contributed |= additive_blend(group, clean, settings)
    return contributed


def additive_blend(group: list[dict], rerank: list[float], settings: RerankerSettings) -> bool:
    """``score = lexical + weight * max(rerank - floor, 0)``; never demotes."""
    contributed = False
    for paper, value in zip(group, rerank):
        paper["lappato_rerank_score"] = value
        boost = max(value - settings.floor, 0.0)
        if boost > 0.0:
            paper["lappato_score"] = float(paper.get("lappato_score", 0.0)) + settings.weight * boost
            contributed = True
    return contributed


def rrf_blend(group: list[dict], rerank: list[float], settings: RerankerSettings) -> bool:
    """``score = 1/(k + rank_lexical) + weight / (k + rank_reranker)``."""
    if not group:
        return False
    lexical = rank_positions([float(p.get("lappato_score", 0.0)) for p in group])
    reranked = rank_positions(rerank)
    for paper, lr, rr, value in zip(group, lexical, reranked, rerank):
        paper["lappato_score"] = 1.0 / (settings.rrf_k + lr) + settings.weight / (settings.rrf_k + rr)
        paper["lappato_rerank_score"] = value
    return True


def rank_positions(scores: Sequence[float]) -> list[int]:
    """1-based ranks, best score first; ties keep the input order."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    ranks = [0] * len(scores)
    for rank, index in enumerate(order, start=1):
        ranks[index] = rank
    return ranks


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


__all__ = [
    "Reranker",
    "additive_blend",
    "apply_reranker",
    "audit_metadata",
    "rank_positions",
    "rrf_blend",
]
