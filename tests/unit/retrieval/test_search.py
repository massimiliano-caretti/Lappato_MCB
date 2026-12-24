# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/retrieval/test_search.py
# ║ FUNCTION  Ad-hoc literature search: online through stub adapters (no
# ║           network), offline through a corpus file, argument validation.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio
import json

import pytest

from lappato_mcb.foundation.errors import InvalidArgumentError
from lappato_mcb.foundation.settings import get_settings
from lappato_mcb.retrieval import search as search_module
from lappato_mcb.retrieval.search import asearch_literature, search_literature
from lappato_mcb.sources.gateway import OnlineGateway


def _stub(source, n=3):
    class Stub:
        calls = 0

        def search(self, query, max_results):
            Stub.calls += 1
            return [{"id": f"{source}-{i}", "title": f"{query} paper {i}", "year": "2025"}
                    for i in range(n)][:max_results]
    return Stub()


class _Boom:
    def search(self, query, max_results):
        raise TimeoutError("upstream timed out")


@pytest.fixture
def adapters(monkeypatch):
    """Route OnlineGateway to the adapters placed in the returned dict."""
    table: dict = {}

    async def no_sleep(_s):
        return None

    monkeypatch.setattr(
        search_module, "OnlineGateway",
        lambda s: OnlineGateway(s, adapters=table, sleep=no_sleep),
    )
    return table


# ******************************************************************************
# ** ONLINE
# ******************************************************************************


def test_hits_are_tagged_with_source_and_capped(adapters):
    adapters.update(arXiv=_stub("arXiv", 9), OpenAlex=_stub("OpenAlex", 9))
    out = search_literature("calibration", sources=["arXiv", "OpenAlex"], max_results=2,
                            merge=False, rank="source")
    assert out["errors"] == {}
    assert out["offline"] is False
    assert [h["source"] for h in out["hits"]] == ["arXiv"] * 2 + ["OpenAlex"] * 2
    assert out["stats"] == {"n_raw": 4, "n_merged": 0, "n_retracted_removed": 0,
                            "n_off_query_removed": 0, "n_hits": 4, "credits_used": 0,
                            "gate": "lexical"}


def test_failing_source_is_reported_without_sinking_others(adapters):
    adapters.update(arXiv=_Boom(), Crossref=_stub("Crossref"))
    out = search_literature("drift", sources=["arXiv", "Crossref"])
    assert "TimeoutError" in out["errors"]["arXiv"]
    assert {h["source"] for h in out["hits"]} == {"Crossref"}


def test_duplicate_sources_are_queried_once(adapters):
    spy = _stub("arXiv", 0)
    adapters.update(arXiv=spy)
    out = search_literature("x", sources=["arXiv", "arXiv"])
    assert out["sources"] == ["arXiv"]
    assert type(spy).calls == 1


def test_default_sources_are_the_general_ones(adapters):
    for name in get_settings().general_sources():
        adapters[name] = _stub(name, 1)
    out = search_literature("x")
    assert out["sources"] == list(get_settings().general_sources())


def test_async_api_inside_running_loop(adapters):
    adapters.update(arXiv=_stub("arXiv", 1))

    async def main():
        return await asearch_literature("q", sources=["arXiv"])

    assert len(asyncio.run(main())["hits"]) == 1


# ******************************************************************************
# ** OFFLINE
# ******************************************************************************


def test_offline_reads_corpus_filtered_by_source(tmp_path):
    rows = [
        {"source": "arXiv", "id": "a1", "title": "Temperature scaling calibration"},
        {"source": "OpenAlex", "id": "o1", "title": "Calibration of neural networks"},
        {"source": "arXiv", "id": "a2", "title": "Unrelated topic"},
    ]
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = search_literature("calibration", sources=["arXiv"], offline=True, corpus_path=corpus)
    assert out["offline"] is True
    assert [h["id"] for h in out["hits"]] == ["a1"]


def test_offline_missing_corpus_yields_no_hits(tmp_path):
    out = search_literature("anything", offline=True, corpus_path=tmp_path / "absent.jsonl")
    assert out["hits"] == []


# ******************************************************************************
# ** VALIDATION
# ******************************************************************************


@pytest.mark.parametrize("kwargs", [
    dict(query="  "),
    dict(query="q", sources=["Scholar"]),
    dict(query="q", sources=[]),
    dict(query="q", max_results=0),
    dict(query="q", max_results=10_000),
    dict(query="q", offline=True),
])
def test_rejects_bad_arguments(kwargs):
    with pytest.raises(InvalidArgumentError):
        search_literature(**kwargs)
