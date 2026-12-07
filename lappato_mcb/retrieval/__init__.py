# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/retrieval/__init__.py
# ║ FUNCTION  Public surface of the retrieval layer: relevance scoring, title
# ║           deduplication, the offline corpus, reranking and ad-hoc search.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Turn raw hits into a ranked, deduplicated list of papers."""
from __future__ import annotations

from .corpus import CorpusCache, CorpusGateway, merge_jsonl_into_corpus
from .fingerprint import TitleDeduper, jaccard, normalise_title, trigrams
from .reranking import Reranker, apply_reranker
from .scoring import ScoreWeights, score_hit
from .search import asearch_literature, search_literature

__all__ = [
    "CorpusCache",
    "CorpusGateway",
    "Reranker",
    "ScoreWeights",
    "TitleDeduper",
    "apply_reranker",
    "asearch_literature",
    "jaccard",
    "merge_jsonl_into_corpus",
    "normalise_title",
    "score_hit",
    "search_literature",
    "trigrams",
]
