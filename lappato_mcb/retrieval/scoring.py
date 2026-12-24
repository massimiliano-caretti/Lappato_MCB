# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/retrieval/scoring.py
# ║ FUNCTION  Deterministic local relevance score of a hit for a query:
# ║           title overlap, abstract overlap, a capped recency bonus and a
# ║           logarithmic citation bonus, with weights from [scoring]; and
# ║           the query coverage used as a relevance gate.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

from ..foundation.settings import QuerySettings, Settings, get_settings


# ******************************************************************************
# ** WEIGHTS
# ******************************************************************************
@dataclass(frozen=True)
class ScoreWeights:
    """Weights of the local relevance score (all non-negative).

    Attributes:
        title_overlap: Points per query token found in the title.
        abstract_overlap: Points per query token found in the abstract.
        recency_per_year: Points per year after ``recency_base_year``.
        recency_max_years: Cap on the number of years rewarded.
        recency_base_year: Year from which recency is counted.
        citation_log_weight: Multiplier of ``log(1 + citations)``.
    """

    title_overlap: float
    abstract_overlap: float
    recency_per_year: float
    recency_max_years: int
    recency_base_year: int
    citation_log_weight: float

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> ScoreWeights:
        """Build the weights from the ``[scoring]`` section."""
        section = (settings or get_settings()).scoring
        return cls(**{f.name: getattr(section, f.name) for f in fields(cls)})


# ******************************************************************************
# ** SCORE
# ** Title and abstract overlap, recency, citations.
# ******************************************************************************
def tokens(text: str, query: QuerySettings) -> set[str]:
    """Lower-case alphanumeric tokens, without stop-words and short tokens.

    Args:
        text: Any text.
        query: The ``[query]`` section.

    Returns:
        The distinct informative tokens.
    """
    stop = set(query.stopwords)
    cleaned = "".join(c.lower() if c.isalnum() else " " for c in (text or ""))
    return {t for t in cleaned.split() if len(t) >= query.min_token_length and t not in stop}


def score_hit(
    query: str,
    hit: Mapping[str, Any],
    weights: ScoreWeights | None = None,
    *,
    settings: Settings | None = None,
) -> float:
    """Score one hit for one query; higher is more relevant.

    Args:
        query: Query text that produced the hit.
        hit: Record with ``title``, ``abstract``, ``year``, ``cited_by_count``.
        weights: Score weights; defaults to the ``[scoring]`` section.
        settings: Settings providing the tokeniser rules.

    Returns:
        The score rounded to three decimals.

    Example:
        >>> score_hit("probability calibration", {"title": "Calibration of probability"})
        8.0
    """
    s = settings or get_settings()
    w = weights or ScoreWeights.from_settings(s)
    q = tokens(query, s.query)
    title_hits = len(q & tokens(hit.get("title", ""), s.query))
    abstract_hits = len(q & tokens(hit.get("abstract", ""), s.query))
    try:
        year = int(str(hit.get("year") or "0"))
    except ValueError:
        year = 0
    recency = (
        max(0, min(w.recency_max_years, year - w.recency_base_year)) * w.recency_per_year
        if year else 0.0
    )
    citations = float(hit.get("cited_by_count") or 0)
    bonus = math.log1p(max(0.0, citations)) * w.citation_log_weight
    return round(
        w.title_overlap * title_hits + w.abstract_overlap * abstract_hits + recency + bonus, 3
    )


def query_coverage(query: str, hit: Mapping[str, Any], *, settings: Settings | None = None) -> float:
    """Share of the query's informative tokens found in the hit's title or abstract.

    A query without informative tokens covers every hit (1.0). The audit and
    :func:`search_literature` drop hits below ``[screening] min_query_coverage``.

    Example:
        >>> query_coverage("probability calibration tabular", {"title": "Calibration of probability"})
        0.667
    """
    s = settings or get_settings()
    q = tokens(query, s.query)
    if not q:
        return 1.0
    found = q & (tokens(hit.get("title", ""), s.query) | tokens(hit.get("abstract", ""), s.query))
    return round(len(found) / len(q), 3)


__all__ = ["ScoreWeights", "query_coverage", "score_hit", "tokens"]
