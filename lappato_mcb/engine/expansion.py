# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/engine/expansion.py
# ║ FUNCTION  Second pass of a cycle: requests that find papers the keyword
# ║           search cannot (no shared words): one semantic query written from
# ║           the weakness, and citation chasing from seed papers (curated
# ║           method references, then the best keyword-search papers).
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from ..foundation.settings import Settings
from ..sources.openalex import SEMANTIC_MAX_CHARS, citation_query, seed_key
from ..sources.scheduler import FetchRequest

# ******************************************************************************
# ** REQUEST TEXT AND IDENTITY
# ******************************************************************************
SEMANTIC_ADAPTER = "openalex_semantic"
CITATIONS_ADAPTER = "openalex_citations"


def semantic_query(weakness: dict[str, Any], queries: Sequence[str] = ()) -> str:
    """Natural-language query of a weakness: its title, why it matters, then its keyword queries.

    The keyword queries give the field ("machine learning", "classification")
    that a title alone often lacks: without them, a title such as "Minority-class
    support is below the safe-evaluation floor" retrieved studies of ethnic
    minorities.

    Args:
        weakness: Manifest entry (``title``, ``why_it_matters``).
        queries: The weakness's keyword queries as rendered for this cycle.

    Example:
        >>> semantic_query({"title": "Probabilities are miscalibrated", "why_it_matters": "Decisions use them."},
        ...                ["classifier calibration"])
        'Probabilities are miscalibrated. Decisions use them. Topics: classifier calibration.'
    """
    parts = [str(weakness.get(k) or "").strip().rstrip(".") for k in ("title", "why_it_matters")]
    text = ". ".join(p for p in parts if p)
    text = text + "." if text else ""
    topics = "; ".join(q.strip() for q in queries if q and q.strip())
    if topics:
        text = f"{text} Topics: {topics}.".strip()
    return text[:SEMANTIC_MAX_CHARS]


def request_key(request: FetchRequest) -> str:
    """Stable identifier of a request (source and text), stored in cards."""
    return f"{request.source}|{request.query}"


def found_by(settings: Settings, source: str) -> str:
    """How a source finds papers: ``semantic``, ``citation`` or ``keyword``."""
    adapter = settings.sources[source].adapter if source in settings.sources else ""
    return {SEMANTIC_ADAPTER: "semantic", CITATIONS_ADAPTER: "citation"}.get(adapter, "keyword")


# ******************************************************************************
# ** SEEDS
# ** Curated method references first, then the best keyword-search papers.
# ******************************************************************************
def seeds(
    weakness: dict[str, Any],
    papers: Iterable[dict[str, Any]],
    settings: Settings,
    previous: Sequence[str] = (),
) -> list[str]:
    """Seed papers of a weakness, best first, at most ``[expansion] max_seeds``.

    The seeds of earlier cycles come first, so the set stays the same from
    one cycle to the next (papers kept before are deduplicated away and would
    otherwise stop being seeds). Then curated method references (their
    identifiers were checked by hand), then the papers of the keyword search
    with the highest local score that carry a DOI, an arXiv id or an
    OpenAlex id; with ``papers_as_seeds = "without_references"`` (default)
    only when the weakness has no curated reference with an identifier.

    Args:
        weakness: Manifest entry (``method_references`` is read).
        papers: Papers kept by the keyword search, any order.
        settings: ``[expansion]`` is read.
        previous: Seed keys recorded by the previous card.

    Returns:
        Seed keys (``W123`` or ``doi:...``), without duplicates.
    """
    e = settings.expansion
    found: list[str] = []
    for key in previous:
        if key and key not in found and len(found) < e.max_seeds:
            found.append(key)

    def add(raw: str) -> None:
        key = seed_key(raw)
        if key and key not in found and len(found) < e.max_seeds:
            found.append(key)

    curated = [r.get("doi") or (f"arxiv:{r['arxiv']}" if r.get("arxiv") else "")
               for r in weakness.get("method_references") or []]
    curated = [c for c in curated if seed_key(c)]
    if e.seeds_from_references:
        for reference in curated:
            add(reference)
    if curated and e.papers_as_seeds == "without_references":
        return found
    ranked = sorted(papers, key=lambda p: -float(p.get("lappato_score") or 0.0))
    taken = 0
    for paper in ranked:
        if taken >= e.seeds_from_papers or len(found) >= e.max_seeds:
            break
        before = len(found)
        add(_paper_identifier(paper))
        taken += len(found) > before
    return found


def _paper_identifier(paper: dict[str, Any]) -> str:
    ident = str(paper.get("id") or "")
    if "openalex.org/W" in ident:
        return ident
    return paper.get("doi") or ident


# ******************************************************************************
# ** REQUESTS
# ******************************************************************************
def requests_for(
    weakness: dict[str, Any],
    papers: Sequence[dict[str, Any]],
    settings: Settings,
    done: set[str],
    previous_seeds: Sequence[str] = (),
    queries: Sequence[str] = (),
) -> tuple[list[FetchRequest], int, list[str]]:
    """Expansion requests of one weakness.

    Args:
        weakness: Manifest entry.
        papers: Papers kept by the keyword search of this cycle.
        settings: ``[expansion]`` and the sources are read.
        done: Keys of requests answered in earlier cycles (``repeat = "once"``).
        previous_seeds: Seeds recorded by the previous card.
        queries: The weakness's keyword queries as rendered for this cycle
            (topics of the semantic query).

    Returns:
        The requests to send, how many were skipped as already done, and
        the seeds used for citation chasing.
    """
    e = settings.expansion
    candidates: list[FetchRequest] = []
    used: list[str] = []
    semantic_source = settings.source_with_adapter(SEMANTIC_ADAPTER)
    if e.semantic and semantic_source:
        text = semantic_query(weakness, queries)
        if text:
            candidates.append(FetchRequest(semantic_source, text, settings.sources[semantic_source].max_results))
    citation_source = settings.source_with_adapter(CITATIONS_ADAPTER)
    if e.citations and citation_source and e.directions:
        limit = settings.sources[citation_source].max_results
        used = seeds(weakness, papers, settings, previous_seeds)
        for seed in used:
            for direction in e.directions:
                candidates.append(FetchRequest(citation_source, citation_query(direction, seed), limit))
    if e.repeat == "always":
        return candidates, 0, used
    kept = [r for r in candidates if request_key(r) not in done]
    return kept, len(candidates) - len(kept), used


__all__ = [
    "CITATIONS_ADAPTER",
    "SEMANTIC_ADAPTER",
    "found_by",
    "request_key",
    "requests_for",
    "seeds",
    "semantic_query",
]
