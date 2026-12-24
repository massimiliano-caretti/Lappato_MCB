# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/sources/openalex.py
# ║ FUNCTION  OpenAlex adapters: keyword search (relevance-ranked works with
# ║           the configured filter), semantic search (search.semantic) and the
# ║           citation graph (works citing, cited by and related to a seed).
# ║           Only the fields used are requested (select), abstracts are
# ║           rebuilt from the inverted index, and the DOI and retraction flag
# ║           are kept for deduplication and screening.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import re
from typing import Any

from ..foundation.settings import SourceSettings
from .base import Hit, clean
from .http import HttpClient
from .identity import arxiv_id, normalise_doi

_SELECT = ("id,doi,title,publication_year,cited_by_count,abstract_inverted_index,"
           "primary_location,is_retracted")


# ******************************************************************************
# ** ABSTRACT RECONSTRUCTION
# ******************************************************************************
def rebuild_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Rebuild plain text from OpenAlex's ``abstract_inverted_index``.

    Args:
        inverted_index: word -> positions mapping, or None.

    Returns:
        The abstract, or an empty string.
    """
    if not inverted_index:
        return ""
    by_position = {p: word for word, positions in inverted_index.items() for p in positions}
    return " ".join(by_position[i] for i in sorted(by_position))


# ******************************************************************************
# ** ADAPTER
# ******************************************************************************
class OpenAlexAdapter:
    """OpenAlex ``/works`` keyword search (10 credits per request).

    Args:
        source: This source's settings (endpoint, filter, optional api_key).
        http: Shared HTTP client (its mailto joins the polite pool).
        api_key: Key to use when the source has none (shared by the OpenAlex sources).
    """

    def __init__(self, source: SourceSettings, http: HttpClient, api_key: str = ""):
        self.name = source.name
        self._source = source
        self._http = http
        self._api_key = source.api_key or api_key

    def search(self, query: str, max_results: int) -> list[Hit]:
        """Return up to ``max_results`` works for ``query``."""
        params: dict[str, Any] = {"search": query, "per-page": max_results, "select": _SELECT}
        if self._source.filter:
            params["filter"] = self._source.filter
        data = self._http.get_json(self._source.endpoint, self._identify(params))
        return [_hit(work) for work in data.get("results", [])]

    def _identify(self, params: dict[str, Any]) -> dict[str, Any]:
        """Add the polite-pool contact and the API key to ``params``."""
        if self._http.mailto:
            params["mailto"] = self._http.mailto
        if self._api_key:
            params["api_key"] = self._api_key
        return params


# ******************************************************************************
# ** SEMANTIC SEARCH
# ** OpenAlex embeds the title, abstract and venue of every work and returns
# ** the works nearest to the embedded query (10 credits, one request per
# ** second, at most 50 results, query of at most 1,500 characters without a
# ** paid plan). It cannot be combined with keyword search; filters apply.
# ******************************************************************************
SEMANTIC_MAX_CHARS = 1500
SEMANTIC_MAX_RESULTS = 50


class OpenAlexSemanticAdapter(OpenAlexAdapter):
    """OpenAlex ``/works?search.semantic=``: works nearest to the query by meaning.

    Each hit carries ``source_score`` (OpenAlex's ``relevance_score``).
    """

    def search(self, query: str, max_results: int) -> list[Hit]:
        """Return up to ``max_results`` works nearest to ``query``."""
        params: dict[str, Any] = {
            "search.semantic": " ".join(query.split())[:SEMANTIC_MAX_CHARS],
            "per-page": min(max_results, SEMANTIC_MAX_RESULTS),
            "select": f"{_SELECT},relevance_score",
        }
        if self._source.filter:
            params["filter"] = self._source.filter
        data = self._http.get_json(self._source.endpoint, self._identify(params))
        hits = []
        for work in data.get("results", []):
            hit = _hit(work)
            if work.get("relevance_score") is not None:
                hit["source_score"] = round(float(work["relevance_score"]), 6)
            hits.append(hit)
        return hits


# ******************************************************************************
# ** CITATION GRAPH
# ** A request is "<direction> <seed>": forward = works citing the seed
# ** (filter cites:, 1 credit), backward = works the seed cites and related =
# ** works OpenAlex lists as related (the seed's referenced_works or
# ** related_works, fetched in one filtered list, 1 credit). Resolving the
# ** seed by id is free. Candidates are returned most cited first.
# ******************************************************************************
DIRECTIONS = ("forward", "backward", "related")
_OPENALEX_ID_RE = re.compile(r"(?:https?://openalex\.org/)?(W\d+)$", re.IGNORECASE)
_ARXIV_ID_RE = re.compile(r"^(?:arxiv:)?(\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?$", re.IGNORECASE)
_MAX_IDS_PER_LIST = 100  # OpenAlex accepts at most 100 values in one OR filter


def seed_key(seed: str) -> str:
    """OpenAlex key of a seed: ``W123``, ``doi:10.x/y`` (arXiv ids become their DataCite DOI).

    Args:
        seed: OpenAlex id or URL, DOI (bare, ``doi:`` or resolver URL), or
            arXiv id (``arxiv:1706.04599`` or ``1706.04599``).

    Returns:
        The key, or an empty string when ``seed`` is none of these.

    Example:
        >>> seed_key("arxiv:1706.04599")
        'doi:10.48550/arxiv.1706.04599'
    """
    text = (seed or "").strip()
    match = _OPENALEX_ID_RE.match(text)
    if match:
        return match.group(1).upper()
    arxiv = _ARXIV_ID_RE.match(text)
    if arxiv:
        return f"doi:10.48550/arxiv.{arxiv.group(1).lower()}"
    doi = normalise_doi(text)
    if doi:
        found = arxiv_id(doi)
        return f"doi:10.48550/arxiv.{found}" if found else f"doi:{doi}"
    return ""


def citation_query(direction: str, seed: str) -> str:
    """Request text of the citation source for ``direction`` and ``seed``.

    Raises:
        ValueError: Unknown direction or unrecognised seed.
    """
    key = seed_key(seed)
    if direction not in DIRECTIONS or not key:
        raise ValueError(f"cannot chase {direction!r} citations of {seed!r}")
    return f"{direction} {key}"


def parse_citation_query(query: str) -> tuple[str, str]:
    """``(direction, seed key)`` of a citation request.

    Raises:
        ValueError: The text is not ``<direction> <seed>``.
    """
    direction, _, seed = (query or "").strip().partition(" ")
    key = seed_key(seed)
    if direction not in DIRECTIONS or not key:
        raise ValueError(
            f"citation request {query!r} must be '<direction> <seed>' with direction in "
            f"{list(DIRECTIONS)} and a DOI, arXiv id or OpenAlex id")
    return direction, key


class OpenAlexCitationsAdapter(OpenAlexAdapter):
    """Works linked to a seed paper in the OpenAlex citation graph.

    Each hit carries ``relation`` (the direction) and ``seed`` (the seed's
    OpenAlex id). ``filter`` is applied to the returned works.
    """

    def search(self, query: str, max_results: int) -> list[Hit]:
        """Return up to ``max_results`` works for ``"<direction> <seed>"``."""
        direction, key = parse_citation_query(query)
        seed = self._http.get_json(
            f"{self._source.endpoint.rstrip('/')}/{key}",
            self._identify({"select": "id,referenced_works,related_works"}))
        seed_id = str(seed.get("id") or "").rsplit("/", 1)[-1]
        if not seed_id:
            return []
        if direction == "forward":
            condition = f"cites:{seed_id}"
        else:
            linked = seed.get("referenced_works" if direction == "backward" else "related_works") or []
            ids = [str(w).rsplit("/", 1)[-1] for w in linked][:_MAX_IDS_PER_LIST]
            if not ids:
                return []
            condition = "openalex:" + "|".join(ids)
        params: dict[str, Any] = {
            "filter": ",".join(x for x in (condition, self._source.filter) if x),
            "sort": "cited_by_count:desc",
            "per-page": min(max(max_results, 1), _MAX_IDS_PER_LIST),
            "select": _SELECT,
        }
        data = self._http.get_json(self._source.endpoint, self._identify(params))
        hits = []
        for work in data.get("results", [])[:max_results]:
            hit = _hit(work)
            hit["relation"] = direction
            hit["seed"] = seed_id
            hits.append(hit)
        return hits


def _hit(work: dict[str, Any]) -> Hit:
    location = (work.get("primary_location") or {}).get("source") or {}
    doi = normalise_doi(work.get("doi"))
    hit: Hit = {
        "id": work.get("id", ""),
        "doi": doi,
        "title": clean(work.get("title")),
        "abstract": rebuild_abstract(work.get("abstract_inverted_index")),
        "year": str(work.get("publication_year", "?")),
        "url": work.get("doi") or work.get("id") or "",
        "venue": location.get("display_name") or "",
        "cited_by_count": int(work.get("cited_by_count") or 0),
    }
    if work.get("is_retracted"):
        hit["retracted"] = True
        hit["retraction_source"] = "openalex"
    return hit


__all__ = [
    "DIRECTIONS",
    "SEMANTIC_MAX_CHARS",
    "OpenAlexAdapter",
    "OpenAlexCitationsAdapter",
    "OpenAlexSemanticAdapter",
    "citation_query",
    "parse_citation_query",
    "rebuild_abstract",
    "seed_key",
]
