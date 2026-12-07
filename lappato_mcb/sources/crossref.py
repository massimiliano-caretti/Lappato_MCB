# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/sources/crossref.py
# ║ FUNCTION  Crossref adapter, used by the general Crossref channel and by
# ║           filtered channels such as JOSS (ISSN filter set in the config).
# ║           Retraction notices (`updated-by`, Retraction Watch included)
# ║           mark a work as retracted; a record that is itself a retraction
# ║           notice (`update-to`) names the work it retracts.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from typing import Any

from ..foundation.settings import SourceSettings
from .base import Hit, clean
from .http import HttpClient
from .identity import normalise_doi

# ******************************************************************************
# ** FIELD EXTRACTION
# ******************************************************************************
_FIELDS = "DOI,title,abstract,issued,container-title,is-referenced-by-count,URL,updated-by,update-to"


def strip_tags(text: str) -> str:
    """Remove the JATS/XML tags Crossref sometimes embeds in abstracts."""
    if not text.startswith("<"):
        return text
    depth, out = 0, []
    for ch in text:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth = max(depth - 1, 0)
        elif depth == 0:
            out.append(ch)
    return clean("".join(out))


def issued_year(work: dict[str, Any]) -> str:
    """Year from ``issued.date-parts``, or ``"?"``."""
    parts = (work.get("issued") or {}).get("date-parts") or []
    if parts and isinstance(parts[0], list) and parts[0]:
        return str(parts[0][0])
    return "?"


# ******************************************************************************
# ** ADAPTER
# ******************************************************************************
class CrossrefAdapter:
    """Crossref ``/works`` query.

    Args:
        source: This channel's settings; ``filter`` restricts the works
            (dates, ISSN) and ``venue`` fills a missing container title.
        http: Shared HTTP client (its mailto joins the polite pool).
    """

    def __init__(self, source: SourceSettings, http: HttpClient):
        self.name = source.name
        self._source = source
        self._http = http

    def search(self, query: str, max_results: int) -> list[Hit]:
        """Return up to ``max_results`` works for ``query``."""
        params: dict[str, Any] = {"query": query, "rows": max_results, "select": _FIELDS}
        if self._source.filter:
            params["filter"] = self._source.filter
        if self._http.mailto:
            params["mailto"] = self._http.mailto
        data = self._http.get_json(self._source.endpoint, params)
        items = (data.get("message") or {}).get("items") or []
        return [self._hit(work) for work in items]

    def _hit(self, work: dict[str, Any]) -> Hit:
        titles = work.get("title") or []
        venues = work.get("container-title") or []
        doi = work.get("DOI", "")
        hit: Hit = {
            "id": doi,
            "doi": normalise_doi(doi),
            "title": clean(titles[0] if titles else ""),
            "abstract": strip_tags(clean(work.get("abstract"))),
            "year": issued_year(work),
            "url": work.get("URL") or (f"https://doi.org/{doi}" if doi else ""),
            "venue": venues[0] if venues else self._source.venue,
            "cited_by_count": int(work.get("is-referenced-by-count") or 0),
        }
        notice = retraction_notice(work)
        if notice:
            hit["retracted"] = True
            hit["retraction_source"] = notice
        retracts = retracted_target(work)
        if retracts:
            hit["retraction_notice_for"] = retracts
        return hit


def retraction_notice(work: dict[str, Any]) -> str:
    """Source of the first retraction notice in ``updated-by`` ("" if none).

    Crossref lists the notices that update a work, each with a ``type``
    (``retraction``, ``correction``, ...) and a ``source`` (``publisher``
    or ``retraction-watch``).
    """
    for update in work.get("updated-by") or []:
        if str(update.get("type", "")).lower() == "retraction":
            return f"crossref:{update.get('source') or 'publisher'}"
    return ""


def retracted_target(work: dict[str, Any]) -> str:
    """DOI retracted by this record when it is a retraction notice ("" otherwise).

    A notice lists the work it retracts in ``update-to`` with ``type``
    ``retraction``; its title usually repeats the retracted title.
    """
    for update in work.get("update-to") or []:
        if str(update.get("type", "")).lower() == "retraction":
            return normalise_doi(update.get("DOI"))
    return ""


__all__ = ["CrossrefAdapter", "issued_year", "retracted_target", "retraction_notice", "strip_tags"]
