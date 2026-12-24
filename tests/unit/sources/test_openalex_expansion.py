# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/sources/test_openalex_expansion.py
# ║ FUNCTION  OpenAlex semantic search and citation graph adapters with a
# ║           scripted HTTP client; seed keys; one API key shared by the three
# ║           OpenAlex sources; credits read from the rate-limit headers and
# ║           carried by the gateway's outcomes.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lappato_mcb.foundation.settings import load_settings
from lappato_mcb.sources import http as http_module
from lappato_mcb.sources.gateway import OnlineGateway
from lappato_mcb.sources.http import HttpClient, usage_from_headers
from lappato_mcb.sources.openalex import (
    OpenAlexCitationsAdapter,
    OpenAlexSemanticAdapter,
    citation_query,
    parse_citation_query,
    seed_key,
)
from lappato_mcb.sources.registry import build_adapters, openalex_key

SETTINGS = load_settings(environ={})
WORK = {"id": "https://openalex.org/W9", "doi": "https://doi.org/10.1/x", "title": "Calibration survey",
        "publication_year": 2023, "cited_by_count": 7, "relevance_score": 0.8123456789,
        "abstract_inverted_index": {"Calibrated": [0], "probabilities": [1]}}


class RoutedHttp:
    """Answers by URL suffix; records every request."""

    mailto = ""

    def __init__(self, routes):
        self.routes = routes
        self.calls: list[tuple[str, dict]] = []

    def get_json(self, url, params=None, *, headers=None):
        self.calls.append((url, dict(params or {})))
        for suffix, answer in self.routes.items():
            if url.endswith(suffix):
                return answer
        raise AssertionError(f"unexpected request {url}")


def _source(name, **override):
    settings = SETTINGS.with_overrides({"sources": {name: override}}) if override else SETTINGS
    return settings.sources[name]


# ******************************************************************************
# ** SEMANTIC SEARCH
# ******************************************************************************


def test_semantic_search_sends_the_query_as_meaning_and_keeps_openalex_score():
    http = RoutedHttp({"/works": {"results": [WORK]}})
    hits = OpenAlexSemanticAdapter(_source("OpenAlexSemantic"), http, "k3y").search(
        "  probability \n calibration  " + "x" * 2000, 80)
    url, params = http.calls[0]
    assert url == "https://api.openalex.org/works"
    assert params["search.semantic"].startswith("probability calibration x")
    assert len(params["search.semantic"]) == 1500
    assert params["per-page"] == 50
    assert params["filter"] == "publication_year:>2018"
    assert params["select"].endswith(",relevance_score")
    assert params["api_key"] == "k3y"
    assert "search" not in params
    assert hits[0]["source_score"] == 0.812346
    assert hits[0]["abstract"] == "Calibrated probabilities"


def test_semantic_search_without_filter_sends_none():
    http = RoutedHttp({"/works": {"results": []}})
    OpenAlexSemanticAdapter(_source("OpenAlexSemantic", filter=""), http).search("q", 5)
    assert "filter" not in http.calls[0][1] and "api_key" not in http.calls[0][1]


# ******************************************************************************
# ** SEED KEYS
# ******************************************************************************


@pytest.mark.parametrize(("seed", "key"), [
    ("W2741809807", "W2741809807"),
    ("https://openalex.org/w2741809807", "W2741809807"),
    ("10.1002/sim.6787", "doi:10.1002/sim.6787"),
    ("https://doi.org/10.1002/SIM.6787", "doi:10.1002/sim.6787"),
    ("arxiv:1706.04599", "doi:10.48550/arxiv.1706.04599"),
    ("1706.04599v2", "doi:10.48550/arxiv.1706.04599"),
    ("10.48550/arXiv.1706.04599", "doi:10.48550/arxiv.1706.04599"),
    ("calibration", ""),
    ("", ""),
])
def test_seed_keys(seed, key):
    assert seed_key(seed) == key


def test_citation_requests_round_trip_and_reject_bad_input():
    assert citation_query("forward", "arxiv:1706.04599") == "forward doi:10.48550/arxiv.1706.04599"
    assert parse_citation_query("related W1") == ("related", "W1")
    for bad in ("sideways W1", "forward calibration", "forward", ""):
        with pytest.raises(ValueError):
            parse_citation_query(bad)
    with pytest.raises(ValueError):
        citation_query("up", "W1")


# ******************************************************************************
# ** CITATION GRAPH
# ******************************************************************************


def _seed(**extra):
    return {"id": "https://openalex.org/W1", "referenced_works": [], "related_works": [], **extra}


def test_forward_lists_works_that_cite_the_seed_most_cited_first():
    http = RoutedHttp({"/works/doi:10.1/s": _seed(), "/works": {"results": [WORK, WORK, WORK]}})
    hits = OpenAlexCitationsAdapter(_source("OpenAlexCitations"), http).search("forward 10.1/s", 2)
    (seed_url, seed_params), (_, params) = http.calls
    assert seed_params["select"] == "id,referenced_works,related_works"
    assert params["filter"] == "cites:W1"
    assert params["sort"] == "cited_by_count:desc" and params["per-page"] == 2
    assert len(hits) == 2 and hits[0]["relation"] == "forward" and hits[0]["seed"] == "W1"


def test_backward_and_related_list_the_seed_links_in_one_request():
    links = [f"https://openalex.org/W{i}" for i in range(2, 150)]
    http = RoutedHttp({"/works/W1": _seed(referenced_works=links, related_works=links[:3]),
                       "/works": {"results": [WORK]}})
    adapter = OpenAlexCitationsAdapter(_source("OpenAlexCitations", filter="publication_year:>2015"), http)
    adapter.search("backward W1", 10)
    ids = http.calls[1][1]["filter"].split(",")[0].removeprefix("openalex:").split("|")
    assert len(ids) == 100 and ids[0] == "W2"
    assert http.calls[1][1]["filter"].endswith(",publication_year:>2015")
    hits = adapter.search("related W1", 10)
    assert http.calls[3][1]["filter"].startswith("openalex:W2|W3|W4,")
    assert hits[0]["relation"] == "related"


def test_seed_without_links_costs_one_free_lookup_and_returns_nothing():
    http = RoutedHttp({"/works/W1": _seed()})
    assert OpenAlexCitationsAdapter(_source("OpenAlexCitations"), http).search("backward W1", 5) == []
    assert len(http.calls) == 1


def test_one_api_key_serves_every_openalex_source():
    settings = SETTINGS.with_overrides({"sources": {"OpenAlexCitations": {"api_key": "shared"}}})
    assert openalex_key(settings) == "shared"
    http = RoutedHttp({"/works": {"results": []}})
    adapters = build_adapters(settings, http=http)
    for name in ("OpenAlex", "OpenAlexSemantic"):
        adapters[name].search("calibration", 1)
    assert [params.get("api_key") for _, params in http.calls] == ["shared", "shared"]
    assert openalex_key(SETTINGS) == ""


# ******************************************************************************
# ** CREDITS
# ******************************************************************************
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    remaining = 100

    def log_message(self, *args):
        pass

    def do_GET(self):  # noqa: N802 (http.server API)
        cost = 10 if "search" in self.path else 1
        Handler.remaining -= cost
        body = json.dumps({"results": [WORK]}).encode()
        self.send_response(200)
        for name, value in {"x-ratelimit-credits-used": cost, "x-ratelimit-remaining": Handler.remaining,
                            "x-ratelimit-limit": 100, "x-ratelimit-reset": 3600,
                            "Content-Length": len(body)}.items():
            self.send_header(name, str(value))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(http_module.urllib.request, "getproxies", lambda: {})
    Handler.remaining = 100
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def test_usage_headers_are_parsed():
    assert usage_from_headers({"x-ratelimit-credits-used": "10", "x-ratelimit-remaining": "990",
                               "x-ratelimit-limit": "1000", "x-ratelimit-reset": "x"}) == (10, 990, 1000, None)
    assert usage_from_headers({}) == (None, None, None, None)


def test_client_totals_credits_per_host_and_meters_one_block(server):
    client = HttpClient(SETTINGS.with_overrides({"http": {"cache_ttl_s": 60.0}}).http)
    client.get_json(f"{server}/works", {"search": "a"})
    with client.metering() as meter:
        client.get_json(f"{server}/works", {"filter": "cites:W1"})
        client.get_json(f"{server}/works", {"search": "a"})  # cached: free and not counted
    usage = client.usage()["127.0.0.1"]
    assert meter.credits == 1 and meter.remaining == {"127.0.0.1": 89}
    assert usage["credits_used"] == 11 and usage["requests_charged"] == 2
    assert usage["remaining"] == 89 and usage["limit"] == 100 and usage["reset_s"] == 3600


def test_gateway_outcome_carries_the_credits_of_its_request(server):
    settings = SETTINGS.with_overrides({
        "http": {"cache_ttl_s": 0.0},
        "sources": {"OpenAlexSemantic": {"endpoint": f"{server}/works", "delay_s": 0.0}}})
    client = HttpClient(settings.http)
    gateway = OnlineGateway(settings, http=client,
                            adapters={"OpenAlexSemantic": OpenAlexSemanticAdapter(
                                settings.sources["OpenAlexSemantic"], client)})
    outcome = asyncio.run(gateway.fetch("OpenAlexSemantic", "calibration", 5))
    assert outcome.error == "" and len(outcome.hits) == 1
    assert outcome.credits == 10 and outcome.credits_remaining == 90  # search.semantic costs 10
