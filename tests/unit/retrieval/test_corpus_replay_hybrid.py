# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/retrieval/test_corpus_replay_hybrid.py
# ║ FUNCTION  Offline answers for the expansion sources: exact replay of a
# ║           recorded (source, query) request, and the hybrid ranking that
# ║           fuses BM25 with embedding similarity when a model is installed.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio
import json

from lappato_mcb.retrieval.corpus import CorpusCache, CorpusGateway, Ranking
from lappato_mcb.semantic import active_scorer
from tests.support import install_tiny_model

ROWS = [
    {"id": "a", "source": "OpenAlexCitations", "query": "forward W1", "title": "Soil erosion", "year": "2020"},
    {"id": "b", "source": "OpenAlexCitations", "query": "backward W1", "title": "Alpine meadow", "year": "2021"},
    {"id": "c", "source": "OpenAlexCitations", "query": "forward W1", "title": "Reliability diagram",
     "year": "2022"},
    {"id": "d", "source": "arXiv", "query": "calibration", "title": "Calibration of classifiers", "year": "2023"},
    {"id": "e", "source": "arXiv", "query": "calibration", "title": "Reliability diagram neural",
     "year": "2019"},
    {"id": "f", "source": "arXiv", "query": "soil", "title": "Soil erosion meadow", "year": "2024"},
]


def _corpus(tmp_path, method="bm25"):
    path = tmp_path / "corpus.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in ROWS), encoding="utf-8")
    return CorpusCache(path, Ranking(method))


# ******************************************************************************
# ** EXACT REPLAY
# ******************************************************************************


def test_replay_returns_exactly_the_recorded_request(tmp_path):
    cache = _corpus(tmp_path)
    assert [r["id"] for r in cache.replay("forward W1", 5, source="OpenAlexCitations")] == ["a", "c"]
    assert [r["id"] for r in cache.replay("forward W1", 1, source="OpenAlexCitations")] == ["a"]
    assert cache.replay("forward W2", 5, source="OpenAlexCitations") == []
    assert cache.replay("forward W1", 5, source="arXiv") == []


def test_gateway_replays_exact_sources_and_searches_the_others(tmp_path):
    gateway = CorpusGateway(_corpus(tmp_path), 5, exact_sources={"OpenAlexCitations"})
    replayed = asyncio.run(gateway.fetch("OpenAlexCitations", "forward W1", 10))
    assert [h["id"] for h in replayed.hits] == ["a", "c"]
    searched = asyncio.run(gateway.fetch("arXiv", "calibration classifiers", 10))
    assert [h["id"] for h in searched.hits] == ["d"]


# ******************************************************************************
# ** HYBRID RANKING
# ******************************************************************************


def test_hybrid_ranking_finds_rows_without_shared_words(tmp_path, monkeypatch):
    scorer = active_scorer(install_tiny_model(tmp_path, monkeypatch))
    lexical = _corpus(tmp_path, "bm25").search("probability calibration", 5, source="arXiv")
    assert [r["id"] for r in lexical] == ["d"]  # "e" shares no word with the query
    hybrid = _corpus(tmp_path, "hybrid").search("probability calibration", 3, source="arXiv", scorer=scorer)
    assert [r["id"] for r in hybrid] == ["d", "e", "f"]


def test_hybrid_without_a_model_is_plain_bm25(tmp_path):
    bm25 = _corpus(tmp_path, "bm25").search("reliability diagram", 5)
    hybrid = _corpus(tmp_path, "hybrid").search("reliability diagram", 5)
    assert [r["id"] for r in hybrid] == [r["id"] for r in bm25]
