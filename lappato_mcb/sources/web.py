# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/sources/web.py
# ║ FUNCTION  Web search adapters: a self-hosted SearXNG instance (JSON API)
# ║           and the Brave Search API. Both return pages, not papers: hits
# ║           carry ``kind = "web"``, the page snippet as ``abstract`` and the
# ║           host (or publisher profile) as ``venue``.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import re
import urllib.parse
from typing import Any

from ..foundation.errors import ConfigurationError
from ..foundation.settings import SourceSettings
from .base import Hit, plain_text
from .http import HttpClient
from .identity import normalise_doi, normalise_url

_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
_BRAVE_MAX = 20  # Brave Search API: count is capped at 20 web results


def _year(*candidates: Any) -> str:
    for value in candidates:
        match = _YEAR_RE.search(str(value or ""))
        if match:
            return match.group(0)
    return "?"


def _host(url: str) -> str:
    return normalise_url(url).split("/", 1)[0]


def _web_hit(url: str, title: Any, snippet: Any, year: str, venue: str, engine: str) -> Hit:
    return {
        "id": url,
        "doi": normalise_doi(url) if "doi.org/" in url.lower() else "",
        "kind": "web",
        "title": plain_text(title),
        "abstract": plain_text(snippet),
        "year": year,
        "url": url,
        "venue": venue or _host(url),
        "engine": engine,
    }


# ******************************************************************************
# ** SEARXNG
# ** GET <endpoint>?q=...&format=json; results[] with title, url, content.
# ** The instance must list "json" in search.formats, otherwise it answers 403.
# ******************************************************************************
class SearxngAdapter:
    """Query a SearXNG instance through its JSON output.

    Args:
        source: This source's settings; ``endpoint`` is the instance's
            ``/search`` URL and ``filter`` holds extra parameters
            (``categories=science&time_range=year``).
        http: Shared HTTP client.
    """

    def __init__(self, source: SourceSettings, http: HttpClient):
        self.name = source.name
        self._source = source
        self._http = http

    def search(self, query: str, max_results: int) -> list[Hit]:
        """Return up to ``max_results`` pages (SearXNG has no page-size parameter)."""
        params: dict[str, Any] = dict(urllib.parse.parse_qsl(self._source.filter))
        params.update({"q": query, "format": "json"})
        data = self._http.get_json(self._source.endpoint, params)
        hits = []
        for item in (data or {}).get("results") or []:
            url = item.get("url") or ""
            if not url:
                continue
            engines = item.get("engines") or [item.get("engine") or ""]
            hits.append(_web_hit(url, item.get("title"), item.get("content"),
                                 _year(item.get("publishedDate"), item.get("pubdate")),
                                 self._source.venue, ",".join(e for e in engines if e)))
            if len(hits) >= max_results:
                break
        return hits


# ******************************************************************************
# ** BRAVE SEARCH API
# ** GET <endpoint>?q=...&count=N with X-Subscription-Token; web.results[] with
# ** title, url, description, page_age, profile.name.
# ******************************************************************************
class BraveAdapter:
    """Brave Search API, web results only.

    Args:
        source: This source's settings; ``api_key`` is the subscription token,
            ``filter`` holds extra parameters (``freshness=py&search_lang=en``).
        http: Shared HTTP client.

    Raises:
        ConfigurationError: No ``api_key`` configured.
    """

    def __init__(self, source: SourceSettings, http: HttpClient):
        if not source.api_key:
            raise ConfigurationError(
                f"sources.{source.name} needs api_key (a Brave Search API subscription token)",
                hint=f"Set LAPPATO_MCB__SOURCES__{source.name.upper()}__API_KEY or disable the source.",
            )
        self.name = source.name
        self._source = source
        self._http = http

    def search(self, query: str, max_results: int) -> list[Hit]:
        """Return up to ``max_results`` (at most 20) web pages."""
        params: dict[str, Any] = dict(urllib.parse.parse_qsl(self._source.filter))
        params.update({"q": query, "count": max(1, min(max_results, _BRAVE_MAX))})
        data = self._http.get_json(self._source.endpoint, params,
                                   headers={"X-Subscription-Token": self._source.api_key})
        results = ((data or {}).get("web") or {}).get("results") or []
        hits = []
        for item in results:
            url = item.get("url") or ""
            if not url:
                continue
            profile = (item.get("profile") or {}).get("name") or ""
            hits.append(_web_hit(url, item.get("title"), item.get("description"),
                                 _year(item.get("page_age")), profile or self._source.venue,
                                 "brave"))
        return hits[:max_results]


__all__ = ["BraveAdapter", "SearxngAdapter"]
