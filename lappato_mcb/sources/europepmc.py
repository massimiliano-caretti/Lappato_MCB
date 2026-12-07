# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/sources/europepmc.py
# ║ FUNCTION  Europe PMC REST search adapter (life-science literature:
# ║           PubMed, PubMed Central, Agricola and preprint servers).
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from typing import Any

from ..foundation.settings import SourceSettings
from .base import Hit, plain_text
from .http import HttpClient
from .identity import normalise_doi


# ******************************************************************************
# ** ADAPTER
# ******************************************************************************
class EuropePmcAdapter:
    """Europe PMC ``/search`` with ``resultType=core`` (abstracts included).

    Args:
        source: This source's settings; ``filter`` is AND-ed to the query in
            Europe PMC syntax (e.g. ``PUB_YEAR:[2023 TO 2026]``).
        http: Shared HTTP client.
    """

    def __init__(self, source: SourceSettings, http: HttpClient):
        self.name = source.name
        self._source = source
        self._http = http

    def search(self, query: str, max_results: int) -> list[Hit]:
        """Return up to ``max_results`` records for ``query``."""
        text = f"({query}) AND ({self._source.filter})" if self._source.filter else query
        data = self._http.get_json(self._source.endpoint, {
            "query": text,
            "format": "json",
            "resultType": "core",
            "pageSize": max_results,
        })
        items = ((data or {}).get("resultList") or {}).get("result") or []
        return [self._hit(item) for item in items[:max_results]]

    def _hit(self, item: dict[str, Any]) -> Hit:
        doi = normalise_doi(item.get("doi"))
        source, ident = item.get("source") or "", item.get("id") or ""
        journal = ((item.get("journalInfo") or {}).get("journal") or {}).get("title") or ""
        return {
            "id": f"europepmc:{source}/{ident}" if ident else (doi or ""),
            "doi": doi,
            "title": plain_text(item.get("title")).rstrip("."),
            "abstract": plain_text(item.get("abstractText")),
            "year": str(item.get("pubYear") or "?"),
            "url": f"https://doi.org/{doi}" if doi else (
                f"https://europepmc.org/article/{source}/{ident}" if ident else ""),
            "venue": journal or self._source.venue,
            "cited_by_count": int(item.get("citedByCount") or 0),
        }


__all__ = ["EuropePmcAdapter"]
