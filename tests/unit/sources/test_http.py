# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/sources/test_http.py
# ║ FUNCTION  HTTP transport against a local server (no network): keep-alive
# ║           reuse, re-send on a stale socket, gzip and deflate bodies,
# ║           redirects (credentials stay on their host), typed status
# ║           errors with Retry-After, advertised request intervals, the
# ║           response cache, per-host request spacing, header
# ║           forwarding, proxy detection and credential redaction.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import email.utils
import gzip
import json
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lappato_mcb.foundation.settings import load_settings
from lappato_mcb.sources import http as http_module
from lappato_mcb.sources.http import (
    HttpClient,
    HttpStatusError,
    ResponseCache,
    advertised_interval,
    parse_retry_after,
    shared_client,
)

SETTINGS = load_settings(environ={})


def _settings(**http):
    return SETTINGS.with_overrides({"http": http}).http


# ******************************************************************************
# ** LOCAL SERVER
# ******************************************************************************
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    log: list[dict] = []

    def log_message(self, *args):  # keep pytest output clean
        pass

    def _send(self, status, body=b"", headers=None):
        self.send_response(status)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802 (http.server API)
        Handler.log.append({"path": self.path, "headers": dict(self.headers),
                            "port": self.client_address[1]})
        path = self.path.split("?", 1)[0]
        payload = json.dumps({"path": self.path}).encode()
        if path == "/json":
            self._send(200, payload, {"Content-Type": "application/json"})
        elif path == "/gzip":
            self._send(200, gzip.compress(payload), {"Content-Encoding": "gzip"})
        elif path == "/deflate":
            self._send(200, zlib.compress(payload), {"Content-Encoding": "deflate"})
        elif path == "/redirect":
            self._send(302, b"", {"Location": "/json?moved=1"})
        elif path == "/elsewhere":  # same server, other host name: another origin
            self._send(302, b"", {"Location": f"http://localhost:{self.server.server_address[1]}/json"})
        elif path == "/loop":
            self._send(302, b"", {"Location": "/loop"})
        elif path == "/limited":
            self._send(429, b'{"message": "slow down"}', {"Retry-After": "7"})
        elif path == "/missing":
            self._send(404, b"not here")
        elif path == "/advertised":
            self._send(200, payload, {"X-Rate-Limit-Limit": "2", "X-Rate-Limit-Interval": "1s"})
        elif path == "/drop-after":
            self._send(200, payload)
            self.close_connection = True  # closes without telling the client
        else:
            self._send(500, b"boom")


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch):
    monkeypatch.setattr(http_module.urllib.request, "getproxies", lambda: {})
    Handler.log.clear()


# ******************************************************************************
# ** TRANSPORT
# ******************************************************************************
def test_keep_alive_reuses_one_connection(server):
    client = HttpClient(_settings(cache_ttl_s=0.0))
    for i in range(3):
        assert client.get_json(f"{server}/json", {"i": i})["path"] == f"/json?i={i}"
    assert client.stats.requests == 3
    assert client.stats.connections_opened == 1
    assert len({entry["port"] for entry in Handler.log}) == 1


def test_keep_alive_off_opens_one_connection_per_request(server):
    client = HttpClient(_settings(cache_ttl_s=0.0, keep_alive=False))
    for i in range(2):
        client.get(f"{server}/json", {"i": i})
    assert client.stats.connections_opened == 2


def test_stale_pooled_socket_is_resent_on_a_new_connection(server):
    client = HttpClient(_settings(cache_ttl_s=0.0))
    client.get(f"{server}/drop-after")
    assert client.get_json(f"{server}/json")["path"] == "/json"
    assert client.stats.connections_opened == 2


@pytest.mark.parametrize("path", ["/gzip", "/deflate"])
def test_compressed_bodies_are_decoded(server, path):
    client = HttpClient(_settings(cache_ttl_s=0.0))
    assert client.get_json(f"{server}{path}") == {"path": path}
    assert client.stats.bytes_wire != client.stats.bytes_body
    assert Handler.log[-1]["headers"]["Accept-Encoding"] == "gzip, deflate"


def test_compression_can_be_switched_off(server):
    HttpClient(_settings(cache_ttl_s=0.0, compression=False)).get(f"{server}/json")
    assert "Accept-Encoding" not in Handler.log[-1]["headers"] or \
        Handler.log[-1]["headers"]["Accept-Encoding"] == "identity"


def test_redirects_are_followed_and_bounded(server):
    client = HttpClient(_settings(cache_ttl_s=0.0, max_redirects=3))
    assert client.get_json(f"{server}/redirect")["path"] == "/json?moved=1"
    with pytest.raises(HttpStatusError, match="too many redirects"):
        client.get(f"{server}/loop")


def test_rate_limit_answer_is_a_retryable_error_with_retry_after(server):
    with pytest.raises(HttpStatusError) as info:
        HttpClient(_settings(cache_ttl_s=0.0)).get(f"{server}/limited")
    assert info.value.status == 429
    assert info.value.retryable
    assert info.value.retry_after_s == 7.0
    assert "slow down" in str(info.value)


def test_client_errors_are_not_retryable(server):
    with pytest.raises(HttpStatusError) as info:
        HttpClient(_settings(cache_ttl_s=0.0)).get(f"{server}/missing")
    assert info.value.status == 404 and not info.value.retryable


def test_server_errors_are_retryable(server):
    with pytest.raises(HttpStatusError) as info:
        HttpClient(_settings(cache_ttl_s=0.0)).get(f"{server}/other")
    assert info.value.status == 500 and info.value.retryable


def test_advertised_interval_is_recorded_per_host(server):
    client = HttpClient(_settings(cache_ttl_s=0.0))
    client.get(f"{server}/advertised")
    assert client.min_interval("127.0.0.1") == pytest.approx(0.5)
    assert client.min_interval("elsewhere.org") == 0.0


def test_advertised_interval_can_be_ignored(server):
    client = HttpClient(_settings(cache_ttl_s=0.0, respect_rate_limit_headers=False))
    client.get(f"{server}/advertised")
    assert client.min_interval("127.0.0.1") == 0.0


@pytest.mark.parametrize("via_urllib", [False, True])
def test_credentials_do_not_follow_a_redirect_to_another_host(server, via_urllib):
    client = HttpClient(_settings(cache_ttl_s=0.0))
    if via_urllib:  # the proxy path must not let urllib follow the redirect itself
        client._uses_proxy = lambda parts: True
    client.get_json(f"{server}/redirect", headers={"X-Api-Key": "k"})
    assert Handler.log[-1]["headers"].get("X-Api-Key") == "k"  # same host: kept
    client.get_json(f"{server}/elsewhere", headers={"X-Api-Key": "k", "X-Subscription-Token": "t"})
    first, moved = Handler.log[-2], Handler.log[-1]
    assert first["headers"]["X-Api-Key"] == "k"
    assert moved["path"] == "/json"
    assert "X-Api-Key" not in moved["headers"] and "X-Subscription-Token" not in moved["headers"]
    assert moved["headers"]["Accept"] == "application/json"


class FakeTime:
    def __init__(self):
        self.now, self.slept = 100.0, []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(round(seconds, 6))
        self.now += seconds


def test_requests_to_a_spaced_host_start_apart_across_calls(server):
    fake = FakeTime()
    client = HttpClient(_settings(cache_ttl_s=0.0), clock=fake.clock, sleep=fake.sleep)
    client.space_requests("127.0.0.1", 3.0)
    for i in range(3):  # three separate calls, as consecutive MCP or GUI searches would make
        client.get(f"{server}/json", {"i": i})
    assert fake.slept == [3.0, 3.0]
    fake.now += 10.0  # a quiet period earns no credit beyond one immediate request
    client.get(f"{server}/json", {"i": 9})
    client.get(f"{server}/json", {"i": 10})
    assert fake.slept == [3.0, 3.0, 3.0]


def test_cached_answers_and_unspaced_hosts_do_not_wait(server):
    fake = FakeTime()
    client = HttpClient(_settings(), clock=fake.clock, sleep=fake.sleep)
    client.get(f"{server}/json", {"i": 1})
    client.get(f"{server}/json", {"i": 2})
    assert fake.slept == []  # no spacing registered for this host
    client.space_requests("127.0.0.1", 2.0)
    client.get(f"{server}/json", {"i": 3})
    client.get(f"{server}/json", {"i": 3})  # cached: nothing is sent
    assert fake.slept == [] and client.stats.cache_hits == 1


def test_extra_headers_and_identity_are_sent(server):
    client = HttpClient(_settings(cache_ttl_s=0.0, mailto="ops@example.org"))
    client.get(f"{server}/json", headers={"X-Api-Key": "k"})
    sent = Handler.log[-1]["headers"]
    assert sent["X-Api-Key"] == "k"
    assert "ops@example.org" not in sent["User-Agent"]  # sent only to OpenAlex and Crossref, as mailto
    assert client.mailto == "ops@example.org"


def test_response_cache_serves_repeated_requests(server):
    client = HttpClient(_settings(cache_ttl_s=60.0))
    first = client.get(f"{server}/json", {"q": "a"})
    assert client.get(f"{server}/json", {"q": "a"}) == first
    client.get(f"{server}/json", {"q": "a"}, headers={"X-Other": "1"})  # other headers, other key
    assert client.stats.requests == 2 and client.stats.cache_hits == 1


def test_errors_are_not_cached(server):
    client = HttpClient(_settings(cache_ttl_s=60.0))
    for _ in range(2):
        with pytest.raises(HttpStatusError):
            client.get(f"{server}/missing")
    assert client.stats.requests == 2


def test_unsupported_scheme_is_rejected():
    with pytest.raises(ValueError, match="scheme"):
        HttpClient(_settings()).get("ftp://example.org/file")


def test_proxy_environment_routes_through_urllib(monkeypatch, server):
    monkeypatch.setattr(http_module.urllib.request, "getproxies", lambda: {"http": "http://proxy:1"})
    monkeypatch.setattr(http_module.urllib.request, "proxy_bypass", lambda host: True)
    client = HttpClient(_settings(cache_ttl_s=0.0))
    assert client.get_json(f"{server}/json")["path"] == "/json"  # bypassed: direct pool
    monkeypatch.setattr(http_module.urllib.request, "proxy_bypass", lambda host: False)
    assert client._uses_proxy(http_module.urllib.parse.urlsplit(f"{server}/json"))


def test_shared_client_is_one_per_settings():
    a, b = _settings(timeout_s=5.0), _settings(timeout_s=6.0)
    assert shared_client(a) is shared_client(a)
    assert shared_client(a) is not shared_client(b)


# ******************************************************************************
# ** PURE HELPERS
# ******************************************************************************
def test_parse_retry_after_seconds_date_and_garbage():
    assert parse_retry_after("12") == 12.0
    when = email.utils.formatdate(1_000_030.0, usegmt=True)
    assert parse_retry_after(when, now=1_000_000.0) == pytest.approx(30.0)
    assert parse_retry_after(email.utils.formatdate(10.0, usegmt=True), now=1_000.0) == 0.0
    assert parse_retry_after("soon") is None
    assert parse_retry_after(None) is None


@pytest.mark.parametrize("headers, expected", [
    ({"x-rate-limit-limit": "1", "x-rate-limit-interval": "1s"}, 1.0),
    ({"x-rate-limit-limit": "50", "x-rate-limit-interval": "1s"}, 0.02),
    ({"x-rate-limit-limit": "10", "x-rate-limit-interval": "1m"}, 6.0),
    ({"x-rate-limit-limit": "4", "x-rate-limit-interval": "2"}, 0.5),
    ({"x-rate-limit-limit": "0", "x-rate-limit-interval": "1s"}, None),
    ({"x-rate-limit-limit": "x", "x-rate-limit-interval": "1s"}, None),
    ({}, None),
])
def test_advertised_interval_parsing(headers, expected):
    result = advertised_interval(headers)
    assert result == (pytest.approx(expected) if expected is not None else None)


def test_response_cache_expires_and_evicts():
    now = [0.0]
    cache = ResponseCache(ttl_s=10.0, max_entries=2, clock=lambda: now[0])
    cache.put("a", b"1")
    cache.put("b", b"2")
    assert cache.get("a") == b"1"          # "a" becomes most recently used
    cache.put("c", b"3")                   # evicts "b"
    assert cache.get("b") is None and cache.get("c") == b"3"
    now[0] = 11.0
    assert cache.get("a") is None          # expired


def test_disabled_cache_stores_nothing():
    cache = ResponseCache(ttl_s=0.0, max_entries=10)
    cache.put("a", b"1")
    assert cache.get("a") is None and len(cache) == 0


def test_credentials_are_redacted_from_error_messages():
    error = HttpStatusError(401, "https://api.example.org/x?q=a&api_key=SECRET&mailto=me%40x.org")
    assert "SECRET" not in str(error) and "me%40x.org" not in str(error)
    assert "q=a" in str(error)
