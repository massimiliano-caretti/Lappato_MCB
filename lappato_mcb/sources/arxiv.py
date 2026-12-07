# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/sources/arxiv.py
# ║ FUNCTION  arXiv adapter: rewrites a human query into an AND-of-keywords
# ║           Atom API query and widens it step by step when nothing matches.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from collections.abc import Callable

from ..foundation.settings import QuerySettings, SourceSettings
from .base import Hit, clean
from .http import HttpClient
from .identity import arxiv_id

_ATOM = {"a": "http://www.w3.org/2005/Atom"}

# ******************************************************************************
# ** QUERY REWRITING
# ** Distinctive keywords only: short tokens, stop-words and year tokens bloat
# ** arXiv's recall set with off-topic hits.
# ******************************************************************************


def keywords(query: str, settings: QuerySettings) -> list[str]:
    """Return the distinctive keywords of ``query`` in their original order.

    Args:
        query: Human-readable query.
        settings: The ``[query]`` section (stop-words, minimum token length).

    Returns:
        Alphanumeric tokens that are long enough and not stop-words.
    """
    stop = set(settings.stopwords)
    out: list[str] = []
    for token in query.replace("/", " ").replace("-", " ").split():
        word = "".join(c for c in token if c.isalnum())
        if len(word) >= settings.min_token_length and word.lower() not in stop:
            out.append(word)
    return out


def boolean_query(words: list[str], n: int) -> str:
    """AND together the first ``n`` keywords as abstract-field terms."""
    return " AND ".join(f"abs:{w}" for w in words[: max(1, n)])


# ******************************************************************************
# ** ADAPTER
# ******************************************************************************


class ArxivAdapter:
    """arXiv Atom API with adaptive keyword widening.

    The first request ANDs ``initial_keywords`` terms; each empty answer drops
    one term, down to ``min_keywords``, waiting ``delay_s`` between attempts
    (arXiv API terms: one request every 3 seconds).

    Args:
        source: This source's settings.
        query: The ``[query]`` section.
        http: Shared HTTP client.
        sleep: Blocking sleep, injectable for tests.
    """

    def __init__(
        self,
        source: SourceSettings,
        query: QuerySettings,
        http: HttpClient,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.name = source.name
        self._source = source
        self._query = query
        self._http = http
        self._sleep = sleep

    def search(self, query: str, max_results: int) -> list[Hit]:
        """Return up to ``max_results`` arXiv entries for ``query``."""
        words = keywords(query, self._query)
        if not words:
            return self.fetch(f"all:{query}", max_results)
        upper = min(self._source.initial_keywords, len(words))
        lower = min(self._source.min_keywords, upper)
        for n in range(upper, lower - 1, -1):
            hits = self.fetch(boolean_query(words, n), max_results)
            if hits:
                return hits
            if n > lower:
                self._sleep(self._source.delay_s)
        return []

    def fetch(self, search_query: str, max_results: int) -> list[Hit]:
        """Issue one API request with an already-built arXiv query string."""
        raw = self._http.get(self._source.endpoint, {
            "search_query": search_query,
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending",
        })
        return parse_atom(raw)


def parse_atom(raw: bytes) -> list[Hit]:
    """Parse an arXiv Atom feed into hits."""
    hits: list[Hit] = []
    for entry in ET.fromstring(raw).findall("a:entry", _ATOM):
        entry_id = clean(entry.findtext("a:id", default="", namespaces=_ATOM))
        published = entry.findtext("a:published", default="", namespaces=_ATOM) or ""
        ident = arxiv_id(entry_id)
        hits.append({
            "id": entry_id,
            "doi": f"10.48550/arxiv.{ident}" if ident else "",
            "title": clean(entry.findtext("a:title", default="", namespaces=_ATOM)),
            "abstract": clean(entry.findtext("a:summary", default="", namespaces=_ATOM)),
            "year": published[:4] or "?",
            "url": entry_id,
        })
    return hits


__all__ = ["ArxivAdapter", "boolean_query", "keywords", "parse_atom"]
