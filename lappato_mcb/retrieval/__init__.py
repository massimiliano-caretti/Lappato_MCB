# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/retrieval/__init__.py
# ║ FUNCTION  Public surface of the retrieval layer: relevance scoring, title
# ║           deduplication, the offline corpus (BM25), reranking, ad-hoc
# ║           literature search and web search.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Turn raw hits into a ranked, deduplicated list of papers."""
from __future__ import annotations

from .corpus import CorpusCache, CorpusGateway, Ranking, merge_jsonl_into_corpus, shared_corpus
from .fingerprint import TitleDeduper, jaccard, normalise_title, trigrams
from .reranking import Reranker, apply_reranker
from .scoring import ScoreWeights, query_coverage, score_hit
from .search import (
    asearch_literature,
    asearch_web,
    merge_hits,
    screen_retracted,
    search_literature,
    search_web,
)

__all__ = [
    "CorpusCache",
    "CorpusGateway",
    "Ranking",
    "Reranker",
    "ScoreWeights",
    "TitleDeduper",
    "apply_reranker",
    "asearch_literature",
    "asearch_web",
    "jaccard",
    "merge_hits",
    "merge_jsonl_into_corpus",
    "normalise_title",
    "query_coverage",
    "score_hit",
    "screen_retracted",
    "shared_corpus",
    "search_literature",
    "search_web",
    "trigrams",
]
