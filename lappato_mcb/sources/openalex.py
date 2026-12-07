# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/sources/openalex.py
# ║ FUNCTION  OpenAlex adapter: relevance-ranked works with the configured
# ║           recency filter; abstracts rebuilt from the inverted index.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from typing import Any

from ..foundation.settings import SourceSettings
from .base import Hit, clean
from .http import HttpClient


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
    """OpenAlex ``/works`` search.

    Args:
        source: This source's settings (endpoint, filter, optional api_key).
        http: Shared HTTP client (its mailto joins the polite pool).
    """

    def __init__(self, source: SourceSettings, http: HttpClient):
        self.name = source.name
        self._source = source
        self._http = http

    def search(self, query: str, max_results: int) -> list[Hit]:
        """Return up to ``max_results`` works for ``query``."""
        params: dict[str, Any] = {"search": query, "per-page": max_results}
        if self._source.filter:
            params["filter"] = self._source.filter
        if self._http.mailto:
            params["mailto"] = self._http.mailto
        if self._source.api_key:
            params["api_key"] = self._source.api_key
        data = self._http.get_json(self._source.endpoint, params)
        return [_hit(work) for work in data.get("results", [])]


def _hit(work: dict[str, Any]) -> Hit:
    location = (work.get("primary_location") or {}).get("source") or {}
    return {
        "id": work.get("id", ""),
        "title": clean(work.get("title")),
        "abstract": rebuild_abstract(work.get("abstract_inverted_index")),
        "year": str(work.get("publication_year", "?")),
        "url": work.get("doi") or work.get("id") or "",
        "venue": location.get("display_name") or "",
        "cited_by_count": int(work.get("cited_by_count") or 0),
    }


__all__ = ["OpenAlexAdapter", "rebuild_abstract"]
