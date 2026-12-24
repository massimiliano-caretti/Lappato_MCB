# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/retrieval/test_bm25_merge_web.py
# ║ FUNCTION  BM25 corpus ranking (against a direct implementation of the
# ║           formula), per-source corpus search, the indexed title
# ║           deduplicator (against a linear scan), cross-source merging,
# ║           retraction screening and web search through stub adapters.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json
import math
import random

import pytest

from lappato_mcb.foundation.errors import InvalidArgumentError
from lappato_mcb.foundation.settings import load_settings
from lappato_mcb.retrieval import search as search_module
from lappato_mcb.retrieval.corpus import (
    CorpusCache,
    CorpusGateway,
    Ranking,
    shared_corpus,
    token_counts,
)
from lappato_mcb.retrieval.fingerprint import TitleDeduper, jaccard, trigrams
from lappato_mcb.retrieval.search import merge_hits, screen_retracted, search_literature, search_web
from lappato_mcb.sources.gateway import OnlineGateway

SETTINGS = load_settings(environ={})


def _corpus(tmp_path, rows):
    path = tmp_path / "corpus.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


# ******************************************************************************
# ** BM25
# ******************************************************************************
DOCS = [
    {"id": "d0", "source": "A", "title": "Calibration of boosted trees", "abstract": "isotonic calibration calibration", "year": "2020"},
    {"id": "d1", "source": "A", "title": "Isotonic regression", "abstract": "monotone fits for calibration and ranking of many long documents with words", "year": "2024"},
    {"id": "d2", "source": "B", "title": "Conformal prediction", "abstract": "coverage guarantees", "year": "2023"},
    {"id": "d3", "source": "B", "title": "Calibration drift", "abstract": "", "year": "2025"},
]


def _bm25_reference(query, docs, k1=1.2, b=0.75):
    """Okapi BM25 written out term by term, for comparison."""
    tfs = [token_counts(f"{d['title']} {d['abstract']}") for d in docs]
    lengths = [sum(tf.values()) for tf in tfs]
    avg = sum(lengths) / len(docs)
    scores = {}
    for i, tf in enumerate(tfs):
        total = 0.0
        for term in set(token_counts(query)):
            df = sum(1 for t in tfs if term in t)
            if not tf.get(term):
                continue
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            total += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * lengths[i] / avg))
        if total:
            scores[docs[i]["id"]] = total
    return scores


@pytest.mark.parametrize("query", ["isotonic calibration", "calibration", "conformal coverage", "drift"])
def test_bm25_matches_the_reference_formula(tmp_path, query):
    cache = CorpusCache(_corpus(tmp_path, DOCS))
    expected = _bm25_reference(query, DOCS)
    ranked = cache.search(query, k=10)
    assert {r["id"] for r in ranked} == set(expected)
    order = sorted(expected, key=lambda i: (-expected[i], -int(next(d["year"] for d in DOCS if d["id"] == i))))
    assert [r["id"] for r in ranked] == order


def test_bm25_weighs_rare_terms_over_common_ones(tmp_path):
    cache = CorpusCache(_corpus(tmp_path, DOCS))
    assert cache.search("calibration conformal", k=1)[0]["id"] == "d2"


def test_overlap_ranking_is_still_available(tmp_path):
    cache = CorpusCache(_corpus(tmp_path, DOCS), Ranking("overlap"))
    ranked = cache.search("isotonic calibration", k=4)
    assert [r["id"] for r in ranked[:2]] == ["d1", "d0"]  # both match 2 tokens: newer first


def test_search_filters_by_source_before_truncating(tmp_path):
    cache = CorpusCache(_corpus(tmp_path, DOCS))
    assert [r["id"] for r in cache.search("calibration", k=1, source="B")] == ["d3"]


def test_index_stays_consistent_after_appends(tmp_path):
    path = _corpus(tmp_path, DOCS[:2])
    cache = CorpusCache(path)
    assert len(cache) == 2
    cache.record_many(DOCS[2:])
    fresh = CorpusCache(path)
    for query in ("calibration", "conformal coverage"):
        assert [r["id"] for r in cache.search(query, k=5)] == [r["id"] for r in fresh.search(query, k=5)]


def test_index_follows_appends_by_another_writer(tmp_path):
    path = _corpus(tmp_path, DOCS[:2])
    cache = CorpusCache(path)
    assert len(cache) == 2
    CorpusCache(path).record_many(DOCS[2:3])            # another process
    with path.open("a", encoding="utf-8") as fh:        # a line still being written
        fh.write('{"id": "partial", "tit')
    assert len(cache) == 3
    with path.open("a", encoding="utf-8") as fh:
        fh.write('le": "calibration again"}\n')
    assert len(cache) == 4 and "partial" in {r["id"] for r in cache.search("calibration", k=10)}


def test_replaced_corpus_is_reloaded(tmp_path):
    path = _corpus(tmp_path, DOCS)
    cache = CorpusCache(path)
    assert len(cache) == len(DOCS)
    replacement = tmp_path / "new.jsonl"
    replacement.write_text(json.dumps(DOCS[0]) + "\n", encoding="utf-8")
    replacement.replace(path)
    assert len(cache) == 1


def test_shared_corpus_is_one_per_file_and_ranking(tmp_path):
    path = _corpus(tmp_path, DOCS)
    assert shared_corpus(path) is shared_corpus(tmp_path / "." / path.name)
    assert shared_corpus(path) is not shared_corpus(path, Ranking("overlap"))


def test_corpus_gateway_answers_per_source(tmp_path):
    import asyncio
    gateway = CorpusGateway(CorpusCache(_corpus(tmp_path, DOCS)), search_k=5)
    out = asyncio.run(gateway.fetch("B", "calibration conformal", 1))
    assert [h["id"] for h in out.hits] == ["d2"]


def test_ranking_settings_are_validated():
    from lappato_mcb.foundation.errors import ConfigurationError
    with pytest.raises(ConfigurationError):
        SETTINGS.with_overrides({"corpus": {"ranking": "tfidf"}})
    with pytest.raises(ConfigurationError):
        SETTINGS.with_overrides({"corpus": {"bm25_b": 1.5}})


# ******************************************************************************
# ** INDEXED TITLE DEDUPLICATION
# ******************************************************************************
def _linear(titles, tau):
    kept, out = [], []
    for title in titles:
        fp = trigrams(title)
        best, match = 0.0, ""
        for ref, ref_fp in kept:
            sim = jaccard(fp, ref_fp)
            if sim > best:
                best, match = sim, ref
        if fp and best >= tau:
            out.append((True, best, match))
        else:
            if fp:
                kept.append((title, fp))
            out.append((False, best if fp else 0.0, ""))
    return out


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_indexed_dedup_equals_a_linear_scan(seed):
    rng = random.Random(seed)
    words = "deep calibration conformal boosted trees drift shift graph neural survival risk".split()
    titles = []
    for _ in range(300):
        if titles and rng.random() < 0.3:
            base = rng.choice(titles)
            titles.append(base.upper() + rng.choice(["", ".", " (v2)", ": a note"]))
        else:
            titles.append(" ".join(rng.choice(words) for _ in range(rng.randint(1, 7))))
    titles += ["", "ab", "ab"]
    deduper = TitleDeduper(tau=0.8)
    got = [deduper.seen_or_register(t) for t in titles]
    expected = _linear(titles, 0.8)
    assert [g[0] for g in got] == [e[0] for e in expected]
    assert [round(g[1], 12) for g in got] == [round(e[1], 12) for e in expected]
    assert [g[2] for g in got] == [e[2] for e in expected]


# ******************************************************************************
# ** MERGE AND SCREENING
# ******************************************************************************
def test_merge_joins_ids_and_titles_across_sources_and_fills_fields():
    hits = [
        {"source": "arXiv", "id": "http://arxiv.org/abs/2401.00001v1", "doi": "10.48550/arxiv.2401.00001",
         "title": "Isotonic calibration of boosted trees", "abstract": "", "year": "2024", "cited_by_count": 0},
        {"source": "OpenAlex", "id": "https://openalex.org/W1", "doi": "10.48550/arxiv.2401.00001",
         "title": "Isotonic Calibration of Boosted Trees", "abstract": "Full abstract.", "venue": "arXiv",
         "year": "2024", "cited_by_count": 9},
        {"source": "Crossref", "id": "10.1/journal", "doi": "10.1/journal",
         "title": "Isotonic calibration of boosted trees.", "year": "2025"},
        {"source": "Crossref", "id": "10.1/other", "doi": "10.1/other", "title": "Something else"},
    ]
    merged, folded = merge_hits(hits, 0.8)
    assert folded == 2 and len(merged) == 2
    first = merged[0]
    assert first["source"] == "arXiv" and first["also_in"] == ["OpenAlex", "Crossref"]
    assert first["abstract"] == "Full abstract." and first["cited_by_count"] == 9
    assert first["venue"] == "arXiv"
    assert hits[0]["abstract"] == ""  # inputs are not mutated


def test_merge_keeps_same_source_records_with_similar_titles():
    hits = [
        {"source": "Crossref", "id": "10.1/notice", "title": "Retraction: Ileal hyperplasia in children"},
        {"source": "Crossref", "id": "10.1/orig", "title": "RETRACTED: Ileal hyperplasia in children"},
    ]
    merged, folded = merge_hits(hits, 0.8)
    assert folded == 0 and len(merged) == 2


def test_merge_propagates_a_retraction_flag():
    hits = [{"source": "arXiv", "id": "a", "doi": "10.1/x", "title": "T"},
            {"source": "Crossref", "id": "10.1/x", "doi": "10.1/x", "title": "T",
             "retracted": True, "retraction_source": "crossref:publisher"}]
    (merged,), _ = merge_hits(hits, 0.8)
    assert merged["retracted"] is True and merged["retraction_source"] == "crossref:publisher"


@pytest.mark.parametrize("policy, kept, removed", [("drop", ["ok"], 2), ("flag", ["r", "n", "ok"], 0),
                                                   ("keep", ["r", "n", "ok"], 0)])
def test_screening_policies(policy, kept, removed):
    hits = [{"id": "r", "retracted": True, "retraction_source": "openalex"},
            {"id": "n", "retraction_notice_for": "10.1/r"}, {"id": "ok"}]
    out, n = screen_retracted(hits, policy)
    assert [h["id"] for h in out] == kept and n == removed
    if policy == "keep":
        assert not any(k in h for h in out for k in ("retracted", "retraction_notice_for"))
    if policy == "flag":
        assert out[0]["retracted"] is True


# ******************************************************************************
# ** SEARCH WITH STUB ADAPTERS
# ******************************************************************************
class Stub:
    def __init__(self, hits):
        self.hits = hits
        self.calls = 0

    def search(self, query, max_results):
        self.calls += 1
        return [dict(h) for h in self.hits][:max_results]


@pytest.fixture
def stubs(monkeypatch):
    table: dict = {}

    async def no_sleep(_s):
        return None

    monkeypatch.setattr(search_module, "OnlineGateway",
                        lambda s: OnlineGateway(s, adapters=table, sleep=no_sleep))
    return table


def test_search_ranks_by_score_and_reports_stats(stubs):
    stubs["arXiv"] = Stub([{"id": "a1", "title": "Unrelated topic", "year": "2024"}])
    stubs["OpenAlex"] = Stub([
        {"id": "o1", "doi": "10.1/r", "title": "Calibration retracted", "retracted": True},
        {"id": "o2", "title": "Probability calibration of boosted trees", "year": "2025"},
    ])
    out = search_literature("probability calibration", sources=["arXiv", "OpenAlex"], settings=SETTINGS)
    assert [h["id"] for h in out["hits"]] == ["o2"]  # "Unrelated topic" covers none of the query
    assert out["stats"] == {"n_raw": 3, "n_merged": 0, "n_retracted_removed": 1,
                            "n_off_query_removed": 1, "n_hits": 1, "credits_used": 0,
                            "gate": "lexical"}
    every = search_literature("probability calibration", sources=["arXiv", "OpenAlex"],
                              settings=SETTINGS, min_query_coverage=0)
    assert [h["id"] for h in every["hits"]] == ["o2", "a1"]
    assert every["hits"][0]["lappato_score"] > every["hits"][1]["lappato_score"]


def test_search_flag_policy_keeps_marked_hits(stubs):
    stubs["OpenAlex"] = Stub([{"id": "o1", "title": "T", "retracted": True}])
    flagged = SETTINGS.with_overrides({"screening": {"retracted": "flag"}})
    out = search_literature("t", sources=["OpenAlex"], settings=flagged)
    assert out["hits"][0]["retracted"] is True


def test_rank_must_be_known():
    with pytest.raises(InvalidArgumentError):
        search_literature("q", sources=["arXiv"], rank="best")


WEB = SETTINGS.with_overrides({"sources": {"SearXNG": {"enabled": True,
                                                       "endpoint": "http://localhost:8888/search"}}})


def test_web_search_needs_an_enabled_web_source():
    with pytest.raises(InvalidArgumentError, match="no web search source") as info:
        search_web("q", settings=SETTINGS)
    assert "SearXNG" in info.value.details["web_sources"]


def test_web_search_rejects_scholarly_sources():
    with pytest.raises(InvalidArgumentError):
        search_web("q", sources=["arXiv"], settings=WEB)


def test_web_search_keeps_engine_order_and_merges_same_page(stubs):
    stubs["SearXNG"] = Stub([
        {"id": "https://b.org/x", "url": "https://b.org/x", "kind": "web", "title": "Second best", "abstract": ""},
        {"id": "https://www.b.org/x/", "url": "https://www.b.org/x/", "kind": "web", "title": "Same page", "abstract": ""},
        {"id": "https://a.org/y", "url": "https://a.org/y", "kind": "web", "title": "calibration calibration", "abstract": ""},
    ])
    out = search_web("calibration", settings=WEB)
    assert out["sources"] == ["SearXNG"]
    assert [h["url"] for h in out["hits"]] == ["https://b.org/x", "https://a.org/y"]
    assert out["stats"]["n_merged"] == 1


def test_screening_removes_copies_from_other_sources():
    hits = [{"source": "arXiv", "id": "2401.1", "title": "A retracted calibration study"},
            {"source": "Crossref", "id": "10.1/r", "doi": "10.1/r", "title": "A retracted calibration study",
             "retracted": True, "retraction_source": "crossref:publisher"},
            {"source": "EuropePMC", "id": "x", "doi": "10.1/t", "title": "Unrelated wording"},
            {"source": "Crossref", "id": "10.1/n", "title": "Retraction notice", "retraction_notice_for": "10.1/T"},
            {"source": "OpenAlex", "id": "y", "title": "Fine paper"}]
    kept, removed = screen_retracted([dict(h) for h in hits], "drop")
    assert [h["id"] for h in kept] == ["y"] and removed == 4
    flagged, removed = screen_retracted([dict(h) for h in hits], "flag")
    assert removed == 0
    marks = {h["id"]: h.get("retraction_source") for h in flagged}
    assert marks["2401.1"] == "copy:crossref:publisher" and marks["x"] == "copy:notice:Crossref"
    assert marks["y"] is None
