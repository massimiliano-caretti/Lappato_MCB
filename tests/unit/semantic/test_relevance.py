# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/semantic/test_relevance.py
# ║ FUNCTION  Similarity between queries and papers, the three relevance gates,
# ║           when a model is needed, and the embedding reranker.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import pytest

from lappato_mcb.foundation.errors import ConfigurationError
from lappato_mcb.foundation.settings import get_settings
from lappato_mcb.semantic import (
    EmbeddingReranker,
    active_scorer,
    gate_mode,
    needs_model,
    paper_text,
    passes_gate,
)
from tests.support import install_tiny_model

ON_TOPIC = {"title": "Reliability diagram", "abstract": "for neural classifiers"}
OFF_TOPIC = {"title": "Soil erosion", "abstract": "in alpine meadow"}


@pytest.fixture
def scorer(tmp_path, monkeypatch):
    return active_scorer(install_tiny_model(tmp_path, monkeypatch))


# ******************************************************************************
# ** SIMILARITY
# ******************************************************************************


def test_paper_text_joins_title_and_abstract():
    assert paper_text(ON_TOPIC) == "Reliability diagram. for neural classifiers"
    assert paper_text({"title": "Only title"}) == "Only title"
    assert paper_text({}) == ""


def test_similarity_is_the_best_match_over_the_given_texts(scorer):
    calibration = scorer.similarity(["probability calibration"], ON_TOPIC)
    assert calibration > 0.9
    assert scorer.similarity(["probability calibration"], OFF_TOPIC) < 0.2
    assert scorer.similarity(["soil erosion", "probability calibration"], ON_TOPIC) == calibration
    assert scorer.similarity([], ON_TOPIC) == 0.0


def test_same_settings_give_the_same_scorer(tmp_path, monkeypatch):
    settings = install_tiny_model(tmp_path, monkeypatch)
    assert active_scorer(settings) is active_scorer(settings)
    assert active_scorer(settings.with_overrides({"semantic": {"model": ""}})) is None


def test_reranker_scores_hits_in_order_and_names_the_model(scorer):
    reranker = EmbeddingReranker(scorer)
    low, high = reranker.score("probability calibration", [OFF_TOPIC, ON_TOPIC])
    assert high > 0.9 > 0.2 > low
    assert reranker.model_name == "tiny-test" and len(reranker.model_sha) == 64


# ******************************************************************************
# ** GATES
# ******************************************************************************


@pytest.mark.parametrize(("mode", "coverage", "similarity", "expected"), [
    ("lexical", 0.5, None, True), ("lexical", 0.1, 0.99, False),
    ("semantic", 0.0, 0.40, True), ("semantic", 0.9, 0.30, False), ("semantic", 0.9, None, False),
    ("both", 0.5, 0.40, True), ("both", 0.5, 0.30, False), ("both", 0.1, 0.99, False),
])
def test_gate_modes(mode, coverage, similarity, expected):
    assert passes_gate(mode, coverage, 0.25, similarity, 0.35) is expected


def test_a_semantic_gate_without_a_model_is_a_configuration_error():
    settings = get_settings().with_overrides({"screening": {"gate": "both"}})
    with pytest.raises(ConfigurationError, match="needs an installed embedding model"):
        gate_mode(settings, None)
    assert gate_mode(get_settings(), None) == "lexical"


def test_the_model_is_needed_only_by_features_that_use_it():
    s = get_settings()
    assert not needs_model(s) and not needs_model(s, rank="score") and not needs_model(s, offline=True)
    assert needs_model(s, rank="hybrid") and needs_model(s, rank="semantic")
    assert needs_model(s.with_overrides({"screening": {"gate": "semantic"}}))
    hybrid = s.with_overrides({"corpus": {"ranking": "hybrid"}})
    assert needs_model(hybrid, offline=True) and not needs_model(hybrid)
