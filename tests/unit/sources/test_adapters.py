# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/sources/test_adapters.py
# ║ FUNCTION  Source adapters with a scripted HTTP client: arXiv keyword
# ║           rewriting and adaptive widening, Atom parsing, OpenAlex abstract
# ║           reconstruction, Crossref field extraction, adapter registry.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import pytest

from lappato_mcb.foundation.errors import ConfigurationError, InvalidArgumentError
from lappato_mcb.foundation.settings import load_settings
from lappato_mcb.sources.arxiv import ArxivAdapter, boolean_query, keywords, parse_atom
from lappato_mcb.sources.crossref import CrossrefAdapter, issued_year, strip_tags
from lappato_mcb.sources.openalex import OpenAlexAdapter, rebuild_abstract
from lappato_mcb.sources.registry import build_adapters, validate_source_names

SETTINGS = load_settings(environ={})

ATOM_ONE_ENTRY = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2501.00001v1</id>
    <published>2025-01-02T00:00:00Z</published>
    <title>Isotonic   calibration
      of boosted trees</title>
    <summary>We study calibration.</summary>
  </entry>
</feed>"""
ATOM_EMPTY = b'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>'


class ScriptedHttp:
    """Stand-in for HttpClient that records requests and replays answers."""

    mailto = "tests@example.org"

    def __init__(self, answer):
        self.answer = answer
        self.requests: list[dict] = []

    def get(self, url, params=None):
        self.requests.append(dict(params or {}))
        return self.answer(params) if callable(self.answer) else self.answer

    def get_json(self, url, params=None):
        return self.get(url, params)


# ******************************************************************************
# ** ARXIV
# ******************************************************************************


def test_keywords_drop_stopwords_short_tokens_and_years():
    kws = keywords("the GARCH heteroscedasticity time series 2025", SETTINGS.query)
    assert "the" not in kws
    assert "2025" not in kws
    assert kws[0] == "GARCH"
    assert "heteroscedasticity" in kws


def test_boolean_query_caps_and_preserves_order():
    words = ["alpha", "bravo", "charlie", "delta"]
    assert boolean_query(words, 3) == "abs:alpha AND abs:bravo AND abs:charlie"
    assert boolean_query(words, 0) == "abs:alpha"


def test_parse_atom_extracts_clean_fields():
    (hit,) = parse_atom(ATOM_ONE_ENTRY)
    assert hit["title"] == "Isotonic calibration of boosted trees"
    assert hit["year"] == "2025"
    assert "2501.00001" in hit["id"]


def test_arxiv_widens_query_until_hits_with_polite_delay():
    def answer(params):
        return ATOM_ONE_ENTRY if params["search_query"].count("AND") <= 1 else ATOM_EMPTY

    http, sleeps = ScriptedHttp(answer), []
    adapter = ArxivAdapter(SETTINGS.sources["arXiv"], SETTINGS.query, http, sleep=sleeps.append)
    hits = adapter.search("alpha bravo charlie delta echo", 5)
    assert len(hits) == 1
    and_counts = [r["search_query"].count("AND") for r in http.requests]
    assert and_counts == sorted(and_counts, reverse=True)
    assert and_counts[-1] == 1
    assert sleeps and all(s == SETTINGS.sources["arXiv"].delay_s for s in sleeps)


def test_arxiv_stops_at_min_keywords():
    http = ScriptedHttp(ATOM_EMPTY)
    adapter = ArxivAdapter(SETTINGS.sources["arXiv"], SETTINGS.query, http, sleep=lambda s: None)
    assert adapter.search("alpha bravo charlie delta echo", 5) == []
    widest = min(r["search_query"].count("AND") for r in http.requests) + 1
    assert widest == SETTINGS.sources["arXiv"].min_keywords


# ******************************************************************************
# ** OPENALEX
# ******************************************************************************


def test_rebuild_abstract_from_inverted_index():
    assert rebuild_abstract({"calibration": [1], "Isotonic": [0]}) == "Isotonic calibration"
    assert rebuild_abstract(None) == ""


def test_openalex_maps_work_to_hit():
    work = {
        "id": "https://openalex.org/W1", "title": "A title",
        "abstract_inverted_index": {"word": [0]}, "publication_year": 2024,
        "cited_by_count": 12, "doi": "https://doi.org/10.1/x",
    }
    http = ScriptedHttp({"results": [work]})
    (hit,) = OpenAlexAdapter(SETTINGS.sources["OpenAlex"], http).search("q", 3)
    assert hit["title"] == "A title"
    assert hit["abstract"] == "word"
    assert hit["cited_by_count"] == 12
    assert http.requests[0]["mailto"] == "tests@example.org"


# ******************************************************************************
# ** CROSSREF / JOSS
# ******************************************************************************


def test_issued_year_extraction():
    assert issued_year({"issued": {"date-parts": [[2025, 4, 1]]}}) == "2025"
    assert issued_year({}) == "?"
    assert issued_year({"issued": {"date-parts": []}}) == "?"


def test_strip_tags_removes_jats_markup():
    assert strip_tags("<jats:p>Hello <jats:i>world</jats:i></jats:p>") == "Hello world"
    assert strip_tags("plain") == "plain"


def test_joss_channel_uses_crossref_filter_and_venue_fallback():
    work = {"DOI": "10.21105/joss.00001", "title": ["Tool"], "issued": {"date-parts": [[2023]]}}
    http = ScriptedHttp({"message": {"items": [work]}})
    joss = SETTINGS.sources["JOSS"]
    (hit,) = CrossrefAdapter(joss, http).search("software", 2)
    assert hit["venue"] == joss.venue
    assert hit["url"] == "https://doi.org/10.21105/joss.00001"
    assert http.requests[0]["filter"] == joss.filter


# ******************************************************************************
# ** REGISTRY
# ******************************************************************************


def test_build_adapters_follows_enabled_sources():
    s = load_settings(environ={"LAPPATO_MCB__SOURCES__JOSS__ENABLED": "false"})
    adapters = build_adapters(s, http=ScriptedHttp(b""))
    assert list(adapters) == ["arXiv", "OpenAlex", "OpenAlexSemantic", "OpenAlexCitations",
                              "Crossref", "EuropePMC", "SemanticScholar"]


def test_unknown_adapter_kind_is_a_configuration_error():
    s = load_settings(environ={"LAPPATO_MCB__SOURCES__JOSS__ADAPTER": "gopher"})
    with pytest.raises(ConfigurationError):
        build_adapters(s, http=ScriptedHttp(b""))


def test_validate_source_names():
    assert validate_source_names(["arXiv", "arXiv", "JOSS"], SETTINGS) == ["arXiv", "JOSS"]
    with pytest.raises(InvalidArgumentError):
        validate_source_names(["arxiv"], SETTINGS)
    with pytest.raises(InvalidArgumentError):
        validate_source_names([], SETTINGS)
