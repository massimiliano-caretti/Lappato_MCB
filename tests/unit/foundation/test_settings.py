# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/foundation/test_settings.py
# ║ FUNCTION  Configuration loading: defaults, user file, environment variables,
# ║           precedence, strict validation and derived copies.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import pytest

from lappato_mcb.foundation.errors import ConfigurationError
from lappato_mcb.foundation.settings import get_settings, load_settings, set_settings

# ******************************************************************************
# ** DEFAULTS
# ******************************************************************************


def test_defaults_load_without_user_file():
    s = load_settings(environ={})
    assert s.engine.default_domain == "wdbc"
    assert s.enabled_sources() == (
        "arXiv", "OpenAlex", "OpenAlexSemantic", "OpenAlexCitations", "Crossref", "JOSS",
        "EuropePMC", "SemanticScholar")
    assert s.general_sources() == ("arXiv", "OpenAlex", "Crossref")
    assert s.dedup.jaccard_tau == pytest.approx(0.80)
    assert s.reranker.blend_mode == "additive"
    assert s.origin[0].endswith("defaults.toml")


def test_default_score_weights_match_documented_values():
    w = load_settings(environ={}).scoring
    assert (w.title_overlap, w.abstract_overlap, w.recency_per_year,
            w.recency_max_years, w.citation_log_weight) == (4.0, 1.5, 0.25, 4, 0.15)


# ******************************************************************************
# ** PRECEDENCE: defaults < user file < environment
# ******************************************************************************


def test_user_file_overrides_defaults(tmp_path):
    cfg = tmp_path / "custom.toml"
    cfg.write_text("[engine]\npoll_interval_s = 5\n[dedup]\njaccard_tau = 0.9\n")
    s = load_settings(cfg, environ={})
    assert s.engine.poll_interval_s == 5
    assert s.dedup.jaccard_tau == pytest.approx(0.9)
    assert str(cfg) in s.origin


def test_environment_overrides_user_file(tmp_path):
    cfg = tmp_path / "custom.toml"
    cfg.write_text("[engine]\npoll_interval_s = 5\n")
    s = load_settings(cfg, environ={"LAPPATO_MCB__ENGINE__POLL_INTERVAL_S": "7"})
    assert s.engine.poll_interval_s == 7
    assert s.origin[-1] == "environment"


def test_environment_reaches_case_sensitive_source_tables():
    s = load_settings(environ={"LAPPATO_MCB__SOURCES__ARXIV__ENABLED": "false"})
    assert "arXiv" not in s.enabled_sources()


def test_config_file_from_environment_variable(tmp_path):
    cfg = tmp_path / "via_env.toml"
    cfg.write_text("[corpus]\nsearch_k = 9\n")
    assert load_settings(environ={"LAPPATO_MCB_CONFIG": str(cfg)}).corpus.search_k == 9


def test_legacy_mailto_variable_is_honoured():
    s = load_settings(environ={"LAPPATO_MCB_MAILTO": "someone@example.org"})
    assert s.http.mailto == "someone@example.org"


def test_new_source_can_be_declared_in_user_file(tmp_path):
    cfg = tmp_path / "extra.toml"
    cfg.write_text(
        '[sources.MyCrossref]\nadapter = "crossref"\nenabled = true\ngeneral = false\n'
        'endpoint = "https://api.crossref.org/works"\nlane = "api.crossref.org"\n'
        'delay_s = 1.0\nmax_results = 5\nfilter = ""\nvenue = ""\napi_key = ""\n'
        "initial_keywords = 4\nmin_keywords = 2\n"
    )
    assert "MyCrossref" in load_settings(cfg, environ={}).enabled_sources()


# ******************************************************************************
# ** STRICT VALIDATION
# ******************************************************************************


def test_unknown_key_is_rejected(tmp_path):
    cfg = tmp_path / "typo.toml"
    cfg.write_text("[engine]\npoll_intervall_s = 5\n")
    with pytest.raises(ConfigurationError):
        load_settings(cfg, environ={})


def test_wrong_type_is_rejected(tmp_path):
    cfg = tmp_path / "bad.toml"
    cfg.write_text('[engine]\npoll_interval_s = "soon"\n')
    with pytest.raises(ConfigurationError):
        load_settings(cfg, environ={})


def test_unknown_environment_key_is_rejected():
    with pytest.raises(ConfigurationError):
        load_settings(environ={"LAPPATO_MCB__ENGINE__NOPE": "1"})


def test_missing_user_file_is_reported(tmp_path):
    with pytest.raises(ConfigurationError):
        load_settings(tmp_path / "absent.toml", environ={})


def test_invalid_toml_is_reported(tmp_path):
    cfg = tmp_path / "broken.toml"
    cfg.write_text("[engine\n")
    with pytest.raises(ConfigurationError):
        load_settings(cfg, environ={})


# ******************************************************************************
# ** DERIVED COPIES AND PROCESS-WIDE INSTANCE
# ******************************************************************************


def test_with_overrides_returns_new_validated_copy():
    base = load_settings(environ={})
    derived = base.with_overrides({"stages": {"search": False}})
    assert derived.stages.search is False
    assert base.stages.search is True
    with pytest.raises(ConfigurationError):
        base.with_overrides({"stages": {"serach": False}})


def test_to_dict_masks_api_keys():
    s = load_settings(environ={"LAPPATO_MCB__SOURCES__OPENALEX__API_KEY": "secret"})
    assert s.sources["OpenAlex"].api_key == "secret"
    assert s.to_dict()["sources"]["OpenAlex"]["api_key"] == "***"


def test_set_settings_replaces_process_wide_instance():
    custom = load_settings(environ={"LAPPATO_MCB__CORPUS__SEARCH_K": "11"})
    try:
        set_settings(custom)
        assert get_settings().corpus.search_k == 11
    finally:
        set_settings(None)
    assert get_settings().corpus.search_k == load_settings(environ={}).corpus.search_k


def test_threshold_tables_accept_new_keys_from_environment():
    s = load_settings(environ={"LAPPATO_MCB__THRESHOLDS__WDBC__BRIER_WARNING": "0.42"})
    assert s.thresholds["wdbc"]["brier_warning"] == 0.42


# ******************************************************************************
# ** SOURCE TEMPLATE AND NEW SECTIONS
# ******************************************************************************


def test_a_new_source_only_lists_what_differs_from_the_template(tmp_path):
    user = tmp_path / "lappato_mcb.toml"
    user.write_text('[sources.MyCrossref]\nadapter = "crossref"\nendpoint = "https://api.crossref.org/works"\n'
                    'filter = "issn:1234-5678"\n', encoding="utf-8")
    s = load_settings(user, environ={})
    mine = s.sources["MyCrossref"]
    assert mine.kind == "scholarly" and mine.enabled and not mine.general
    assert mine.max_results == s.raw["source_defaults"]["max_results"]
    assert mine.filter == "issn:1234-5678"


def test_template_keys_are_addressable_by_environment_variables():
    s = load_settings(environ={"LAPPATO_MCB__SOURCES__CROSSREF__MAX_RESULTS": "7",
                               "LAPPATO_MCB__SOURCES__SEARXNG__ENABLED": "true",
                               "LAPPATO_MCB__SOURCES__SEARXNG__ENDPOINT": '"http://localhost:8888/search"'})
    assert s.sources["Crossref"].max_results == 7
    assert "SearXNG" in s.enabled_sources() and s.sources["SearXNG"].kind == "web"


def test_enabled_source_without_endpoint_is_rejected():
    with pytest.raises(ConfigurationError, match="no endpoint"):
        load_settings(environ={"LAPPATO_MCB__SOURCES__SEARXNG__ENABLED": "true"})


@pytest.mark.parametrize("override", [
    {"screening": {"retracted": "hide"}},
    {"sources": {"Crossref": {"kind": "news"}}},
    {"http": {"cache_ttl_s": -1}},
    {"sources": {"Brave": {"enabled": True}}},          # no api_key
    {"mcp": {"transport": "streamable-http"}},          # no authentication: stdio only
])
def test_new_keys_are_validated(override):
    with pytest.raises(ConfigurationError):
        load_settings(environ={}).with_overrides(override)


def test_api_keys_are_masked_in_the_dump():
    s = load_settings(environ={"LAPPATO_MCB__SOURCES__BRAVE__API_KEY": "secret"})
    assert s.sources["Brave"].api_key == "secret"
    assert s.to_dict()["sources"]["Brave"]["api_key"] == "***"


@pytest.mark.parametrize("raw, expected", [("1", True), ("0", False), ("yes", True), ("off", False)])
def test_boolean_variables_accept_the_1x_spellings(raw, expected):
    assert load_settings(environ={"LAPPATO_MCB_MCP_ONLINE": raw}).mcp.online is expected
    assert load_settings(environ={"LAPPATO_MCB__MCP__ONLINE": raw}).mcp.online is expected


def test_numeric_variables_stay_numbers():
    s = load_settings(environ={"LAPPATO_MCB__ENGINE__POLL_INTERVAL_S": "1",
                               "LAPPATO_MCB__HTTP__MAX_RETRIES": "0"})
    assert s.engine.poll_interval_s == 1.0 and s.http.max_retries == 0


# ******************************************************************************
# ** EXPANSION AND SEMANTIC SECTIONS
# ******************************************************************************
@pytest.mark.parametrize(("toml", "message"), [
    ('[screening]\ngate = "auto"\n', "screening.gate"),
    ("[semantic]\nmin_similarity = 1.5\n", "semantic.min_similarity"),
    ("[semantic]\nmax_tokens = 0\n", "semantic.max_tokens"),
    ('[expansion]\ndirections = ["sideways"]\n', "expansion.directions"),
    ("[expansion]\nmax_seeds = -1\n", "expansion.max_seeds"),
    ('[expansion]\nweaknesses = "some"\n', "expansion.weaknesses"),
    ('[expansion]\nrepeat = "daily"\n', "expansion.repeat"),
    ("[sources.OpenAlexSemantic]\nmin_query_coverage = 0.5\n[sources.OpenAlex]\nmin_query_coverage = 2.0\n",
     "sources.OpenAlex.min_query_coverage"),
    ('[sources.OpenAlexCitations]\nreplay = "fuzzy"\n', "sources.OpenAlexCitations.replay"),
    ('[corpus]\nranking = "neural"\n', "corpus.ranking"),
])
def test_new_keys_are_validated(tmp_path, toml, message):
    cfg = tmp_path / "bad.toml"
    cfg.write_text(toml)
    with pytest.raises(ConfigurationError, match=message.replace(".", r"\.")):
        load_settings(cfg, environ={})


def test_expansion_defaults_and_per_source_coverage():
    s = load_settings(environ={})
    assert s.expansion.enabled and s.expansion.repeat == "once" and s.expansion.weaknesses == "detected"
    assert s.screening.gate == "lexical" and s.semantic.model == "auto" and not s.semantic.rerank
    assert s.sources["OpenAlexSemantic"].coverage_floor(0.25) == 0.0
    assert s.sources["OpenAlexCitations"].coverage_floor(0.25) == 0.25
    assert s.sources["OpenAlexCitations"].replay == "exact" and s.sources["arXiv"].replay == "search"
    assert s.source_with_adapter("openalex_citations") == "OpenAlexCitations"
    assert s.source_with_adapter("nothing") is None
    assert "OpenAlexSemantic" not in s.general_sources()
