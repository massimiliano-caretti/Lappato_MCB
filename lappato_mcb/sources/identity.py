# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/sources/identity.py
# ║ FUNCTION  Source-independent identifiers of a record, so the same work
# ║           reached through arXiv, OpenAlex, Crossref, Europe PMC or
# ║           Semantic Scholar is recognised as one: normalised DOIs, arXiv
# ║           identifiers without version, and normalised web URLs.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

_DOI_RE = re.compile(r"(10\.\d+(?:\.\d+)*/\S+)", re.IGNORECASE)
_ARXIV_URL_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/(.+?)(?:v\d+)?(?:\.pdf)?/?$", re.IGNORECASE)
_ARXIV_DOI_RE = re.compile(r"^10\.48550/arxiv\.(.+?)(?:v\d+)?$", re.IGNORECASE)


# ******************************************************************************
# ** NORMALISERS
# ******************************************************************************
def normalise_doi(raw: Any) -> str:
    """Bare lower-case DOI from ``10.x/...``, ``doi:...`` or a resolver URL.

    Args:
        raw: Any text that may contain a DOI.

    Returns:
        The DOI (``10.1234/abc``), or an empty string.

    Example:
        >>> normalise_doi("https://doi.org/10.1000/ABC.1")
        '10.1000/abc.1'
    """
    match = _DOI_RE.search(str(raw or ""))
    return match.group(1).rstrip(".,;/").lower() if match else ""


def arxiv_id(raw: Any) -> str:
    """arXiv identifier without version from an abs/pdf URL or an arXiv DOI.

    Example:
        >>> arxiv_id("http://arxiv.org/abs/2401.01234v3")
        '2401.01234'
    """
    text = str(raw or "").strip()
    match = _ARXIV_URL_RE.search(text) or _ARXIV_DOI_RE.search(normalise_doi(text))
    return match.group(1).lower() if match else ""


def normalise_url(raw: Any) -> str:
    """URL without scheme, ``www.``, fragment and trailing slash (lower-case host)."""
    text = str(raw or "").strip()
    if not text:
        return ""
    text = re.sub(r"^[a-z][a-z0-9+.-]*://", "", text, flags=re.IGNORECASE).split("#", 1)[0]
    host, _, rest = text.partition("/")
    host = host.lower().removeprefix("www.")
    return (f"{host}/{rest}" if rest else host).rstrip("/")


# ******************************************************************************
# ** CANONICAL IDENTIFIER
# ******************************************************************************
def canonical_id(hit: Mapping[str, Any]) -> str:
    """Identifier comparable across sources.

    Precedence: arXiv identifier (``arxiv:<id>``, from the DOI, ``id`` or
    ``url``), then DOI (``doi`` key, then ``id``/``url``), then the
    normalised ``id``/``url``.

    Args:
        hit: Record from any adapter, or a stored paper row.

    Returns:
        The identifier, or an empty string when the record has none.
    """
    doi = normalise_doi(hit.get("doi"))
    for candidate in (doi, hit.get("id"), hit.get("url")):
        found = arxiv_id(candidate)
        if found:
            return f"arxiv:{found}"
    if doi:
        return doi
    for candidate in (hit.get("id"), hit.get("url")):
        found = normalise_doi(candidate) if "doi" in str(candidate or "").lower() or str(
            candidate or "").startswith("10.") else ""
        if found:
            return found
    raw = hit.get("id") or hit.get("url") or ""
    return normalise_url(raw).lower() if raw else ""


__all__ = ["arxiv_id", "canonical_id", "normalise_doi", "normalise_url"]
