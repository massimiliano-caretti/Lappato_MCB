# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/sources/semanticscholar.py
# ║ FUNCTION  Semantic Scholar Academic Graph ``/paper/search`` adapter.
# ║           Without an API key requests share a public pool that often
# ║           answers 429; the key travels in the ``x-api-key`` header.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import urllib.parse
from typing import Any

from ..foundation.settings import SourceSettings
from .base import Hit, clean
from .http import HttpClient
from .identity import normalise_doi

_FIELDS = "title,abstract,year,venue,citationCount,externalIds,url"


# ******************************************************************************
# ** ADAPTER
# ******************************************************************************
class SemanticScholarAdapter:
    """Relevance search over the Semantic Scholar Academic Graph.

    Args:
        source: This source's settings; ``filter`` holds extra query
            parameters (``year=2023-&fieldsOfStudy=Computer Science``).
        http: Shared HTTP client.
    """

    def __init__(self, source: SourceSettings, http: HttpClient):
        self.name = source.name
        self._source = source
        self._http = http

    def search(self, query: str, max_results: int) -> list[Hit]:
        """Return up to ``max_results`` papers for ``query``."""
        params: dict[str, Any] = dict(urllib.parse.parse_qsl(self._source.filter))
        params.update({"query": query, "limit": max_results, "fields": _FIELDS})
        headers = {"x-api-key": self._source.api_key} if self._source.api_key else None
        data = self._http.get_json(self._source.endpoint, params, headers=headers)
        return [self._hit(paper) for paper in (data or {}).get("data") or []][:max_results]

    def _hit(self, paper: dict[str, Any]) -> Hit:
        external = paper.get("externalIds") or {}
        doi = normalise_doi(external.get("DOI"))
        if not doi and external.get("ArXiv"):
            doi = f"10.48550/arxiv.{str(external['ArXiv']).lower()}"
        paper_id = paper.get("paperId") or ""
        return {
            "id": f"s2:{paper_id}" if paper_id else doi,
            "doi": doi,
            "title": clean(paper.get("title")),
            "abstract": clean(paper.get("abstract")),
            "year": str(paper.get("year") or "?"),
            "url": paper.get("url") or (f"https://doi.org/{doi}" if doi else ""),
            "venue": paper.get("venue") or self._source.venue,
            "cited_by_count": int(paper.get("citationCount") or 0),
        }


__all__ = ["SemanticScholarAdapter"]
