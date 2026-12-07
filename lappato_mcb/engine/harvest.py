# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/engine/harvest.py
# ║ FUNCTION  Screening and deduplication state of a run: a hit is kept only
# ║           if it is not retracted (per [screening]) and its identifier and
# ║           title are new (per source, across sources, and across restarts,
# ║           seeded from the papers JSONL).
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ..retrieval.fingerprint import TitleDeduper, normalise_title
from ..sources.base import RETRACTION_MARKERS, is_retraction_related
from ..sources.identity import canonical_id
from .metrics import CycleMetrics


# ******************************************************************************
# ** PAPER IDENTIFIERS
# ******************************************************************************
def canonical_paper_id(row: dict[str, Any]) -> str:
    """Identifier comparable across sources (see :func:`sources.identity.canonical_id`).

    arXiv identifiers without version (``arxiv:2401.01234``) take precedence,
    then the lower-case DOI, then the normalised ``id``/``url``.
    """
    return canonical_id(row)


def paper_key(row: dict[str, Any]) -> str:
    """Key used to compare harvests: canonical id, else normalised title."""
    return canonical_paper_id(row) or normalise_title(row.get("title", ""))


# ******************************************************************************
# ** HARVEST STATE
# ** Identifier gate, then title-similarity gate.
# ******************************************************************************
class HarvestState:
    """Which papers a run has already kept.

    Three gates, in order: retraction screening (``[screening] retracted``;
    retracted works and retraction notices),
    identifiers (per source, and canonical across sources: arXiv id, DOI,
    URL), then near-duplicate titles (trigram Jaccard >= tau).

    Args:
        tau: Title-similarity threshold.
        retracted: ``"drop"``, ``"flag"`` or ``"keep"`` retracted papers.
    """

    def __init__(self, tau: float, retracted: str = "drop"):
        self.seen_ids: dict[str, set[str]] = {}
        self.seen_global: set[str] = set()
        self.titles = TitleDeduper(tau=tau)
        self.retracted = retracted

    def seed(self, rows: Iterable[dict[str, Any]]) -> dict[str, set[str]]:
        """Register papers kept by earlier processes.

        Args:
            rows: Rows of the papers JSONL.

        Returns:
            Weakness id -> paper keys seen before, for the novelty counts of cards.
        """
        by_weakness: dict[str, set[str]] = {}
        for row in rows:
            weakness = row.get("weakness", "")
            if not weakness:
                continue
            source, ident = row.get("source", ""), row.get("id", "")
            if source and ident:
                self.seen_ids.setdefault(source, set()).add(ident)
            canonical = canonical_paper_id(row)
            if canonical:
                self.seen_global.add(canonical)
            if row.get("title"):
                self.titles.seen_or_register(row["title"])
            by_weakness.setdefault(weakness, set()).add(paper_key(row))
        return by_weakness

    def admit(self, source: str, hit: dict[str, Any], metrics: CycleMetrics) -> bool:
        """Return True and register ``hit`` when it passes every gate.

        Blocked hits increment ``n_retracted_blocked``, ``n_id_dedup_blocked``
        or ``n_fp_dedup_blocked``. Under ``retracted = "keep"`` the flag is
        removed from the hit; under ``"flag"`` it is kept.
        """
        if is_retraction_related(hit):
            if self.retracted == "drop":
                metrics.n_retracted_blocked += 1
                return False
            if self.retracted == "keep":
                for marker in RETRACTION_MARKERS:
                    hit.pop(marker, None)
        ident = hit.get("id") or ""
        canonical = canonical_paper_id(hit)
        per_source = self.seen_ids.setdefault(source, set())
        if (canonical and canonical in self.seen_global) or not ident or ident in per_source:
            metrics.n_id_dedup_blocked += 1
            return False
        duplicate, _, _ = self.titles.seen_or_register(hit.get("title", ""))
        if duplicate:
            metrics.n_fp_dedup_blocked += 1
            return False
        per_source.add(ident)
        if canonical:
            self.seen_global.add(canonical)
        return True


__all__ = ["HarvestState", "canonical_paper_id", "paper_key"]
