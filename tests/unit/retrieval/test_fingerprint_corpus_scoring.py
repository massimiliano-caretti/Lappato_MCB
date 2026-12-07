# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/retrieval/test_fingerprint_corpus_scoring.py
# ║ FUNCTION  Title fingerprints and near-duplicate detection, the offline
# ║           corpus (index, ranking, merge, gateway) and the relevance score.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio
import json

import pytest

from lappato_mcb.foundation.settings import get_settings
from lappato_mcb.retrieval.corpus import CorpusCache, CorpusGateway, merge_jsonl_into_corpus
from lappato_mcb.retrieval.fingerprint import TitleDeduper, jaccard, normalise_title, trigrams
from lappato_mcb.retrieval.scoring import ScoreWeights, score_hit

# ******************************************************************************
# ** FINGERPRINT
# ******************************************************************************


def test_normalise_strips_punct_and_accents():
    assert normalise_title("Café: A Study!") == "cafe a study"
    assert normalise_title("") == ""


def test_trigrams_and_jaccard():
    assert trigrams("ab") == {"ab "}  # padded to one trigram
    assert trigrams("") == set()
    assert len(trigrams("abcdef")) == 4
    assert jaccard({"a"}, {"a"}) == 1.0
    assert jaccard({"a"}, {"b"}) == 0.0
    assert jaccard(set(), set()) == 0.0


def test_dedup_blocks_near_duplicates_and_keeps_unrelated():
    d = TitleDeduper()
    assert d.seen_or_register("Decision curve analysis: a novel method for evaluating prediction models")[0] is False
    assert d.seen_or_register("Decision curve analysis - a novel method for evaluating prediction models")[0] is True
    assert d.seen_or_register("Gradient boosting for tabular data")[0] is False


def test_dedup_default_tau_comes_from_settings():
    assert TitleDeduper()._tau == pytest.approx(get_settings().dedup.jaccard_tau)


def test_dedup_stats_track_counts():
    d = TitleDeduper()
    for title in ("alpha beta gamma delta", "alpha beta gamma delta", "epsilon zeta eta theta"):
        d.seen_or_register(title)
    assert d.stats["unique_kept"] == 2
    assert d.stats["duplicates_blocked"] == 1
    assert d.stats["dedup_rate"] == pytest.approx(1 / 3)


# ******************************************************************************
# ** CORPUS
# ******************************************************************************


def _corpus(tmp_path, rows):
    cache = CorpusCache(tmp_path / "corpus.jsonl")
    cache.record_many(rows)
    return cache


def test_search_ranks_by_matched_tokens_then_year(tmp_path):
    cache = _corpus(tmp_path, [
        {"id": "old", "title": "calibration isotonic", "year": 2019, "source": "arXiv"},
        {"id": "new", "title": "calibration isotonic", "year": 2024, "source": "arXiv"},
        {"id": "one", "title": "calibration only", "year": 2026, "source": "arXiv"},
        {"id": "none", "title": "transformers", "year": 2026, "source": "arXiv"},
    ])
    assert [r["id"] for r in cache.search("isotonic calibration", k=5)] == ["new", "old", "one"]


def test_search_edge_cases(tmp_path):
    cache = CorpusCache(tmp_path / "corpus.jsonl")
    assert cache.search("anything", k=3) == []
    cache.record({"id": "a", "title": "calibration"})
    assert cache.search("", k=3) == []
    assert cache.search("calibration", k=0) == []


def test_index_sees_rows_recorded_after_first_search(tmp_path):
    cache = _corpus(tmp_path, [{"id": "a", "title": "alpha topic"}])
    assert cache.search("alpha", k=5)
    cache.record({"id": "b", "title": "beta topic"})
    assert [r["id"] for r in cache.search("beta", k=5)] == ["b"]
    assert len(CorpusCache(cache.path)) == 2  # persisted


def test_malformed_lines_are_skipped(tmp_path):
    path = tmp_path / "corpus.jsonl"
    path.write_text('{"id": "a", "title": "x"}\nnot json\n[1, 2]\n\n', encoding="utf-8")
    assert len(CorpusCache(path)) == 1


def test_stats_counts_rows_per_source(tmp_path):
    cache = _corpus(tmp_path, [{"source": "arXiv"}, {"source": "arXiv"}, {"source": "JOSS"}])
    assert cache.stats["n_rows"] == 3
    assert cache.stats["by_source"] == {"arXiv": 2, "JOSS": 1}


def test_merge_jsonl_into_corpus(tmp_path):
    src = tmp_path / "src.jsonl"
    src.write_text(json.dumps({"id": "x", "title": "t"}) + "\n", encoding="utf-8")
    corpus = tmp_path / "corpus.jsonl"
    assert merge_jsonl_into_corpus([src, tmp_path / "absent.jsonl"], corpus) == 1
    assert len(CorpusCache(corpus)) == 1


def test_corpus_gateway_filters_by_source(tmp_path):
    cache = _corpus(tmp_path, [
        {"id": "a", "title": "calibration", "source": "arXiv"},
        {"id": "o", "title": "calibration", "source": "OpenAlex"},
    ])
    out = asyncio.run(CorpusGateway(cache, search_k=5).fetch("OpenAlex", "calibration", 5))
    assert out.ok and [h["id"] for h in out.hits] == ["o"]


# ******************************************************************************
# ** RELEVANCE SCORE
# ******************************************************************************


def test_score_prefers_title_match_recency_and_citations():
    q = "calibration brier classifier"
    low = score_hit(q, {"title": "unrelated method", "abstract": "classifier calibration",
                        "year": 2024, "cited_by_count": 0})
    high = score_hit(q, {"title": "Brier calibration for classifiers", "abstract": "probability",
                         "year": 2026, "cited_by_count": 50})
    assert high > low


def test_custom_weights_change_score():
    hit = {"title": "calibration of clinical classifiers", "abstract": "isotonic", "year": 2025}
    baseline = score_hit("calibration clinical", hit)
    weights = ScoreWeights.from_settings()
    boosted = score_hit("calibration clinical", hit, ScoreWeights(**{**weights.__dict__, "title_overlap": 10.0}))
    assert boosted > baseline


def test_score_tolerates_missing_and_malformed_fields():
    assert score_hit("q", {}) >= 0
    assert score_hit("calibration", {"title": "calibration", "year": "?", "cited_by_count": None}) > 0
