# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/retrieval/test_search_semantic.py
# ║ FUNCTION  Direct literature search with the new sources and options: the
# ║           citation source refused for free text, the per-source lexical
# ║           floor, semantic and hybrid ranks, the semantic gate, and the
# ║           errors when no model is installed.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import pytest

from lappato_mcb.foundation.errors import ConfigurationError, InvalidArgumentError
from lappato_mcb.foundation.settings import get_settings
from lappato_mcb.retrieval import search as search_module
from lappato_mcb.retrieval.search import search_literature
from lappato_mcb.sources.gateway import OnlineGateway

PARAPHRASE = {"id": "s1", "title": "Reliability diagram for neural classifiers", "year": "2024"}
OFF_TOPIC = {"id": "s2", "title": "Soil erosion in alpine meadow", "year": "2024"}
LITERAL = {"id": "s3", "title": "Probability calibration study", "year": "2020"}


class Fixed:
    def __init__(self, hits):
        self.hits = hits

    def search(self, query, max_results):
        return [dict(h) for h in self.hits][:max_results]


@pytest.fixture
def adapters(monkeypatch):
    table: dict = {}

    async def no_sleep(_s):
        return None

    monkeypatch.setattr(search_module, "OnlineGateway", lambda s: OnlineGateway(s, adapters=table, sleep=no_sleep))
    return table


# ******************************************************************************
# ** SOURCES AND FLOORS
# ******************************************************************************


def test_citation_source_is_refused_for_free_text():
    with pytest.raises(InvalidArgumentError, match="not free text") as info:
        search_literature("calibration", sources=["OpenAlexCitations"])
    assert "find_related_literature" in info.value.hint


def test_semantic_source_keeps_hits_without_shared_words(adapters):
    adapters.update(OpenAlexSemantic=Fixed([PARAPHRASE]), arXiv=Fixed([PARAPHRASE | {"id": "a1"}]))
    out = search_literature("probability calibration", sources=["OpenAlexSemantic", "arXiv"], merge=False)
    assert [h["source"] for h in out["hits"]] == ["OpenAlexSemantic"]  # arXiv's copy fails its 0.25 floor
    assert out["stats"]["n_off_query_removed"] == 1 and out["stats"]["gate"] == "lexical"


# ******************************************************************************
# ** SEMANTIC GATE AND RANKS
# ******************************************************************************


def test_semantic_options_without_a_model_fail_clearly():
    for options in ({"rank": "semantic"}, {"rank": "hybrid"}, {"gate": "semantic"}, {"gate": "both"}):
        with pytest.raises(InvalidArgumentError, match="needs an installed embedding model"):
            search_literature("calibration", sources=["arXiv"], **options)
    configured = get_settings().with_overrides({"screening": {"gate": "semantic"}})
    with pytest.raises(ConfigurationError, match="needs an installed embedding model"):
        search_literature("calibration", sources=["arXiv"], settings=configured)


def test_semantic_gate_and_ranks_with_an_installed_model(adapters, tmp_path, monkeypatch):
    from tests.support import install_tiny_model

    settings = install_tiny_model(tmp_path, monkeypatch)
    adapters.update(arXiv=Fixed([OFF_TOPIC, LITERAL, PARAPHRASE]))
    gated = search_literature("probability calibration", sources=["arXiv"], settings=settings,
                              gate="semantic", rank="semantic")
    assert [h["id"] for h in gated["hits"]] == ["s3", "s1"]
    assert all(h["lappato_semantic_similarity"] >= 0.35 for h in gated["hits"])
    assert gated["stats"]["gate"] == "semantic" and gated["stats"]["model"]["model_name"] == "tiny-test"
    hybrid = search_literature("probability calibration", sources=["arXiv"], settings=settings,
                               rank="hybrid", min_query_coverage=0.0)
    # s1 and s2 tie on the local score; s1 is closer in meaning, so it ranks first
    assert [h["id"] for h in hybrid["hits"]] == ["s3", "s1", "s2"]
    assert hybrid["stats"]["gate"] == "lexical"


def test_tied_values_share_a_rank():
    assert search_module._shared_ranks([0.5, 8.0, 0.5, 0.1]) == [2, 1, 2, 4]
    assert search_module._shared_ranks([]) == []
