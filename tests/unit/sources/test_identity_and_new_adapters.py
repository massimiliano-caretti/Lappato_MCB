# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/sources/test_identity_and_new_adapters.py
# ║ FUNCTION  Cross-source identifiers (DOI, arXiv id, URL); Europe PMC,
# ║           Semantic Scholar, SearXNG and Brave adapters with a scripted
# ║           HTTP client; retraction markers from Crossref and OpenAlex;
# ║           the gateway's retry policy (Retry-After, non-retryable
# ║           errors) and the delay widened to the advertised interval.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio

import pytest

from lappato_mcb.foundation.errors import ConfigurationError
from lappato_mcb.foundation.settings import load_settings
from lappato_mcb.sources.arxiv import parse_atom
from lappato_mcb.sources.crossref import CrossrefAdapter
from lappato_mcb.sources.europepmc import EuropePmcAdapter
from lappato_mcb.sources.gateway import OnlineGateway, retry_delay
from lappato_mcb.sources.http import HttpStatusError
from lappato_mcb.sources.identity import arxiv_id, canonical_id, normalise_doi, normalise_url
from lappato_mcb.sources.openalex import OpenAlexAdapter
from lappato_mcb.sources.semanticscholar import SemanticScholarAdapter
from lappato_mcb.sources.web import BraveAdapter, SearxngAdapter

SETTINGS = load_settings(environ={})


class ScriptedHttp:
    """Stand-in for HttpClient that records requests and replays one answer."""

    mailto = ""

    def __init__(self, answer):
        self.answer = answer
        self.calls: list[dict] = []

    def get(self, url, params=None, *, headers=None):
        self.calls.append({"url": url, "params": dict(params or {}), "headers": dict(headers or {})})
        return self.answer

    def get_json(self, url, params=None, *, headers=None):
        return self.get(url, params, headers=headers)


def _source(name, **override):
    return load_settings(environ={}).with_overrides({"sources": {name: override}}).sources[name] \
        if override else SETTINGS.sources[name]


# ******************************************************************************
# ** IDENTIFIERS
# ******************************************************************************
@pytest.mark.parametrize("raw, expected", [
    ("https://doi.org/10.1000/ABC.1", "10.1000/abc.1"),
    ("doi:10.1000/xyz", "10.1000/xyz"),
    ("http://dx.doi.org/10.5555/12345678.", "10.5555/12345678"),
    ("10.1/abc", "10.1/abc"),
    ("no doi here", ""),
    (None, ""),
])
def test_normalise_doi(raw, expected):
    assert normalise_doi(raw) == expected


@pytest.mark.parametrize("raw, expected", [
    ("http://arxiv.org/abs/2401.01234v3", "2401.01234"),
    ("https://arxiv.org/pdf/2401.01234v1.pdf", "2401.01234"),
    ("http://arxiv.org/abs/cs/0101001v2", "cs/0101001"),
    ("10.48550/arXiv.2401.01234", "2401.01234"),
    ("https://doi.org/10.48550/arxiv.2401.01234", "2401.01234"),
    ("https://openalex.org/W1", ""),
])
def test_arxiv_id(raw, expected):
    assert arxiv_id(raw) == expected


def test_normalise_url():
    assert normalise_url("HTTPS://WWW.Example.org/Path/?q=1#frag") == "example.org/Path/?q=1"
    assert normalise_url("http://example.org/") == "example.org"
    assert normalise_url("") == ""


def test_same_work_from_four_sources_has_one_canonical_id():
    arxiv = {"id": "http://arxiv.org/abs/2401.01234v2", "doi": "10.48550/arxiv.2401.01234"}
    openalex = {"id": "https://openalex.org/W9", "doi": "10.48550/arxiv.2401.01234",
                "url": "https://doi.org/10.48550/arxiv.2401.01234"}
    s2 = {"id": "s2:abc", "doi": "10.48550/arxiv.2401.01234"}
    bare = {"id": "http://arxiv.org/abs/2401.01234v1"}
    assert {canonical_id(h) for h in (arxiv, openalex, s2, bare)} == {"arxiv:2401.01234"}


def test_canonical_id_prefers_doi_over_source_identifier():
    assert canonical_id({"id": "https://openalex.org/W1", "doi": "10.1000/X"}) == "10.1000/x"
    assert canonical_id({"id": "10.1000/X"}) == "10.1000/x"
    assert canonical_id({"id": "", "url": "https://doi.org/10.1000/X"}) == "10.1000/x"
    assert canonical_id({"id": "https://www.example.org/page/"}) == "example.org/page"
    assert canonical_id({}) == ""


# ******************************************************************************
# ** SCHOLARLY ADAPTERS
# ******************************************************************************
def test_arxiv_hits_carry_the_arxiv_doi():
    atom = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry>
      <id>http://arxiv.org/abs/2501.00001v2</id><published>2025-01-02T00:00:00Z</published>
      <title>T</title><summary>S</summary></entry></feed>"""
    (hit,) = parse_atom(atom)
    assert hit["doi"] == "10.48550/arxiv.2501.00001"


def test_openalex_requests_only_used_fields_and_marks_retractions():
    http = ScriptedHttp({"results": [
        {"id": "https://openalex.org/W1", "doi": "https://doi.org/10.1/A", "title": "T",
         "publication_year": 2025, "is_retracted": True, "cited_by_count": 3},
        {"id": "https://openalex.org/W2", "doi": None, "title": "U", "publication_year": 2024},
    ]})
    first, second = OpenAlexAdapter(SETTINGS.sources["OpenAlex"], http).search("q", 2)
    assert "select" in http.calls[0]["params"] and "is_retracted" in http.calls[0]["params"]["select"]
    assert first["doi"] == "10.1/a" and first["retracted"] is True
    assert first["retraction_source"] == "openalex"
    assert second["doi"] == "" and "retracted" not in second


def test_crossref_marks_retracted_works_and_retraction_notices():
    http = ScriptedHttp({"message": {"items": [
        {"DOI": "10.1/orig", "title": ["RETRACTED: X"], "updated-by": [
            {"type": "correction", "source": "retraction-watch", "DOI": "10.1/c"},
            {"type": "retraction", "source": "retraction-watch", "DOI": "10.1/n"}]},
        {"DOI": "10.1/n", "title": ["Retraction—X"], "update-to": [
            {"type": "retraction", "source": "retraction-watch", "DOI": "10.1/ORIG"}]},
        {"DOI": "10.1/fine", "title": ["Y"], "updated-by": [{"type": "correction", "DOI": "10.1/c"}]},
    ]}})
    orig, notice, fine = CrossrefAdapter(SETTINGS.sources["Crossref"], http).search("q", 3)
    assert "updated-by" in http.calls[0]["params"]["select"]
    assert orig["retracted"] is True and orig["retraction_source"] == "crossref:retraction-watch"
    assert notice["retraction_notice_for"] == "10.1/orig" and "retracted" not in notice
    assert "retracted" not in fine and "retraction_notice_for" not in fine


def test_europepmc_parses_core_results_and_ands_the_filter():
    http = ScriptedHttp({"resultList": {"result": [
        {"id": "123", "source": "MED", "doi": "10.1/E", "title": "Calibration in trials.",
         "abstractText": "<p>We study <i>calibration</i>.</p>", "pubYear": "2024", "citedByCount": 7,
         "journalInfo": {"journal": {"title": "Trials"}}},
        {"id": "PPR9", "source": "PPR", "title": "Preprint"},
    ]}})
    source = _source("EuropePMC", filter="PUB_YEAR:[2023 TO 2026]")
    journal, preprint = EuropePmcAdapter(source, http).search("calibration", 2)
    params = http.calls[0]["params"]
    assert params["query"] == "(calibration) AND (PUB_YEAR:[2023 TO 2026])"
    assert params["resultType"] == "core" and params["pageSize"] == 2
    assert journal == {
        "id": "europepmc:MED/123", "doi": "10.1/e", "title": "Calibration in trials",
        "abstract": "We study calibration.", "year": "2024", "url": "https://doi.org/10.1/e",
        "venue": "Trials", "cited_by_count": 7,
    }
    assert preprint["url"] == "https://europepmc.org/article/PPR/PPR9" and preprint["year"] == "?"


def test_semantic_scholar_sends_key_header_and_maps_external_ids():
    http = ScriptedHttp({"data": [
        {"paperId": "p1", "title": "A", "abstract": None, "year": 2023, "venue": "NeurIPS",
         "citationCount": 12, "externalIds": {"ArXiv": "2301.00001"}, "url": "https://s2/p1"},
        {"paperId": "p2", "title": "B", "externalIds": {"DOI": "10.1/B"}},
    ]})
    source = _source("SemanticScholar", api_key="KEY", filter="year=2023-")
    first, second = SemanticScholarAdapter(source, http).search("q", 2)
    call = http.calls[0]
    assert call["headers"] == {"x-api-key": "KEY"}
    assert call["params"]["year"] == "2023-" and call["params"]["limit"] == 2
    assert first["doi"] == "10.48550/arxiv.2301.00001" and canonical_id(first) == "arxiv:2301.00001"
    assert first["cited_by_count"] == 12 and first["abstract"] == ""
    assert second["doi"] == "10.1/b" and second["year"] == "?"


def test_semantic_scholar_without_key_sends_no_header():
    http = ScriptedHttp({"data": []})
    SemanticScholarAdapter(SETTINGS.sources["SemanticScholar"], http).search("q", 1)
    assert http.calls[0]["headers"] == {}


# ******************************************************************************
# ** WEB SEARCH ADAPTERS
# ******************************************************************************
def test_searxng_maps_results_and_passes_extra_parameters():
    http = ScriptedHttp({"query": "q", "results": [
        {"url": "https://www.example.org/a", "title": "Page <b>A</b>", "content": "Snippet",
         "engine": "duckduckgo", "engines": ["duckduckgo", "brave"], "publishedDate": "2025-03-01T00:00:00"},
        {"url": "", "title": "no url"},
        {"url": "https://doi.org/10.1/W", "title": "Paper", "content": "", "engine": "crossref"},
        {"url": "https://example.net/c", "title": "C"},
    ]})
    source = _source("SearXNG", enabled=True, endpoint="http://localhost:8888/search",
                     filter="categories=science")
    a, paper = SearxngAdapter(source, http).search("q", 2)
    params = http.calls[0]["params"]
    assert params == {"categories": "science", "q": "q", "format": "json"}
    assert a == {"id": "https://www.example.org/a", "doi": "", "kind": "web", "title": "Page A",
                 "abstract": "Snippet", "year": "2025", "url": "https://www.example.org/a",
                 "venue": "example.org", "engine": "duckduckgo,brave"}
    assert paper["doi"] == "10.1/w" and paper["year"] == "?"


def test_brave_requires_a_key():
    with pytest.raises(ConfigurationError, match="api_key"):
        BraveAdapter(_source("Brave", enabled=True), ScriptedHttp({}))


def test_brave_sends_token_caps_count_and_maps_results():
    http = ScriptedHttp({"web": {"results": [
        {"url": "https://site.org/x", "title": "X", "description": "About <strong>x</strong>",
         "page_age": "2024-05-01T00:00:00", "profile": {"name": "Site"}},
        {"title": "no url"},
    ]}})
    source = _source("Brave", enabled=True, api_key="TOKEN", filter="freshness=py")
    (hit,) = BraveAdapter(source, http).search("q", 50)
    call = http.calls[0]
    assert call["headers"] == {"X-Subscription-Token": "TOKEN"}
    assert call["params"] == {"freshness": "py", "q": "q", "count": 20}
    assert hit["title"] == "X" and hit["abstract"] == "About x" and hit["year"] == "2024"
    assert hit["venue"] == "Site" and hit["kind"] == "web" and hit["engine"] == "brave"


# ******************************************************************************
# ** GATEWAY RETRY POLICY
# ******************************************************************************
class Failing:
    def __init__(self, *errors):
        self.errors = list(errors)
        self.calls = 0

    def search(self, query, max_results):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return [{"id": "ok", "title": "ok"}]


def _gateway(adapter, sleeps, **http):
    settings = SETTINGS.with_overrides({"http": {"max_retries": 2, "backoff_base_s": 1.0, **http}})
    async def sleep(seconds):
        sleeps.append(seconds)
    return OnlineGateway(settings, adapters={"arXiv": adapter}, sleep=sleep)


def test_retry_after_raises_the_backoff():
    sleeps, adapter = [], Failing(HttpStatusError(429, "u", retry_after_s=5.0))
    out = asyncio.run(_gateway(adapter, sleeps).fetch("arXiv", "q", 1))
    assert out.ok and out.attempts == 2 and sleeps == [5.0]


def test_retry_after_beyond_the_cap_gives_up_at_once():
    sleeps, adapter = [], Failing(HttpStatusError(429, "u", retry_after_s=3600.0))
    out = asyncio.run(_gateway(adapter, sleeps, max_retry_after_s=60.0).fetch("arXiv", "q", 1))
    assert not out.ok and out.attempts == 1 and sleeps == [] and "429" in out.error


@pytest.mark.parametrize("error", [HttpStatusError(404, "u"), HttpStatusError(401, "u"),
                                   ValueError("bad JSON"), KeyError("results")])
def test_non_retryable_failures_are_not_repeated(error):
    sleeps, adapter = [], Failing(error)
    out = asyncio.run(_gateway(adapter, sleeps).fetch("arXiv", "q", 1))
    assert not out.ok and adapter.calls == 1 and sleeps == []


@pytest.mark.parametrize("error", [HttpStatusError(503, "u"), TimeoutError("t"),
                                   ConnectionResetError("r")])
def test_transient_failures_are_retried(error):
    sleeps, adapter = [], Failing(error)
    out = asyncio.run(_gateway(adapter, sleeps).fetch("arXiv", "q", 1))
    assert out.ok and adapter.calls == 2 and sleeps == [1.0]


def test_retry_delay_doubles():
    http = SETTINGS.with_overrides({"http": {"backoff_base_s": 0.5}}).http
    assert [retry_delay(TimeoutError(), n, http) for n in (1, 2, 3)] == [0.5, 1.0, 2.0]


def test_lane_delay_is_widened_to_the_advertised_interval():
    class Http:
        def min_interval(self, host):
            return 1.0 if host == "api.crossref.org" else 0.0

    gw = OnlineGateway(SETTINGS, adapters={}, http=Http())
    assert gw.delay("Crossref") == 1.0          # configured 0.25 s, advertised 1 s
    assert gw.delay("arXiv") == 3.0             # configured 3 s wins
    assert gw.lane("Crossref") == gw.lane("JOSS") == "api.crossref.org"


def test_empty_lane_defaults_to_the_source_name():
    s = SETTINGS.with_overrides({"sources": {"Mine": {"adapter": "crossref",
                                                      "endpoint": "https://api.crossref.org/works"}}})
    assert s.sources["Mine"].lane == ""
    assert OnlineGateway(s, adapters={}).lane("Mine") == "Mine"


def test_gateway_registers_each_source_delay_as_host_spacing():
    class Http:
        def __init__(self):
            self.spacing = {}

        def space_requests(self, host, seconds):
            self.spacing[host] = max(self.spacing.get(host, 0.0), seconds)

    http = Http()
    stub = object()
    OnlineGateway(SETTINGS, adapters={"arXiv": stub, "Crossref": stub, "JOSS": stub}, http=http)
    assert http.spacing == {"export.arxiv.org": 3.0, "api.crossref.org": 0.25}
