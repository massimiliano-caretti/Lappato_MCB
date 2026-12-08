# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/retrieval/screening.py
# ║ FUNCTION  Retraction screening shared by searches and audits: a record is
# ║           retraction-related when its source marks it (retracted work or
# ║           retraction notice), or when it is a copy of such a record found
# ║           by another source (same arXiv id, DOI or URL, or a title at
# ║           trigram Jaccard >= tau).
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..sources.base import RETRACTION_MARKERS, is_retraction_related
from ..sources.identity import canonical_id, normalise_doi
from .fingerprint import TitleDeduper

SCREENING_POLICIES = ("drop", "flag", "keep")


# ******************************************************************************
# ** RETRACTED WORKS SEEN IN A RUN OR A SEARCH
# ******************************************************************************
class RetractedWorks:
    """Identifiers and titles of the retracted works seen so far.

    A retracted work registers its own identifier and title; a retraction
    notice registers the DOI it retracts (``retraction_notice_for``), not its
    own title, which names the notice.

    Args:
        tau: Title-similarity threshold of the copies.
    """

    def __init__(self, tau: float):
        self._ids: dict[str, str] = {}
        self._titles = TitleDeduper(tau=tau)
        self._title_reason: dict[str, str] = {}

    def __len__(self) -> int:
        return len(self._ids) + len(self._title_reason)

    def add(self, hit: Mapping[str, Any]) -> None:
        """Register a record its source marks as retracted or as a notice."""
        source = hit.get("source", "")
        target = normalise_doi(hit.get("retraction_notice_for"))
        if target:
            self._ids.setdefault(target, f"notice:{source}" if source else "notice")
        if hit.get("retracted"):
            reason = hit.get("retraction_source") or source or "source"
            key = canonical_id(hit)
            if key:
                self._ids.setdefault(key, reason)
            title = str(hit.get("title") or "")
            if title:
                duplicate, _, _ = self._titles.seen_or_register(title)
                if not duplicate:
                    self._title_reason[title] = reason

    def match(self, hit: Mapping[str, Any]) -> str:
        """Reason a record is a copy of a registered retracted work, or ``""``."""
        key = canonical_id(hit)
        if key and key in self._ids:
            return self._ids[key]
        doi = normalise_doi(hit.get("doi"))
        if doi and doi in self._ids:
            return self._ids[doi]
        title = str(hit.get("title") or "")
        if title and self._title_reason:
            similar, _, matched = self._titles.is_near_duplicate(title)
            if similar:
                return self._title_reason.get(matched, "title")
        return ""


# ******************************************************************************
# ** POLICIES
# ******************************************************************************
def mark_copy(hit: dict, reason: str) -> None:
    """Flag ``hit`` as a copy of a retracted work found through ``reason``."""
    hit["retracted"] = True
    hit["retraction_source"] = f"copy:{reason}"


def screen_retracted(hits: list[dict], policy: str, tau: float = 0.8) -> tuple[list[dict], int]:
    """Apply ``[screening] retracted`` (``drop``, ``flag`` or ``keep``) to hits.

    ``drop`` removes retracted works, retraction notices and the copies of a
    retracted work returned by other sources; ``flag`` keeps them, marking a
    copy with ``retracted = true`` and ``retraction_source = "copy:<reason>"``;
    ``keep`` removes every marker.

    Returns:
        The hits to keep and the number removed (non-zero for ``drop`` only).
    """
    if policy == "keep":
        for hit in hits:
            for marker in RETRACTION_MARKERS:
                hit.pop(marker, None)
        return hits, 0
    works = RetractedWorks(tau)
    for hit in hits:
        if is_retraction_related(hit):
            works.add(hit)
    if not len(works):
        return hits, 0
    kept = []
    for hit in hits:
        related = is_retraction_related(hit)
        reason = "" if related else works.match(hit)
        if policy == "drop" and (related or reason):
            continue
        if reason:
            mark_copy(hit, reason)
        kept.append(hit)
    return kept, len(hits) - len(kept)


__all__ = ["SCREENING_POLICIES", "RetractedWorks", "mark_copy", "screen_retracted"]
