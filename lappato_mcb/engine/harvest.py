# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/engine/harvest.py
# ║ FUNCTION  Deduplication state of a run: a hit is kept only if its
# ║           identifier and its title are new (per source, across sources,
# ║           and across restarts, seeded from the papers JSONL).
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ..retrieval.fingerprint import TitleDeduper, normalise_title
from .metrics import CycleMetrics


# ******************************************************************************
# ** PAPER IDENTIFIERS
# ******************************************************************************
def canonical_paper_id(row: dict[str, Any]) -> str:
    """Identifier comparable across sources (DOI without resolver prefix, lower-case)."""
    raw = (row.get("id") or row.get("url") or "").strip().lower()
    if not raw:
        return ""
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        raw = raw.removeprefix(prefix)
    if "doi.org/" in raw:
        raw = raw.split("doi.org/", 1)[1]
    return raw.rstrip("/")


def paper_key(row: dict[str, Any]) -> str:
    """Key used to compare harvests: canonical id, else normalised title."""
    return canonical_paper_id(row) or normalise_title(row.get("title", ""))


# ******************************************************************************
# ** HARVEST STATE
# ** Identifier gate, then title-similarity gate.
# ******************************************************************************
class HarvestState:
    """Which papers a run has already kept.

    Two gates, in order: identifiers (per source and canonical across
    sources), then near-duplicate titles (trigram Jaccard >= tau).

    Args:
        tau: Title-similarity threshold.
    """

    def __init__(self, tau: float):
        self.seen_ids: dict[str, set[str]] = {}
        self.seen_global: set[str] = set()
        self.titles = TitleDeduper(tau=tau)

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
        """Return True and register ``hit`` when it passes both gates.

        Blocked hits increment ``n_id_dedup_blocked`` or ``n_fp_dedup_blocked``.
        """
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
