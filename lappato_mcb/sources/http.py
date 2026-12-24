# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/sources/http.py
# ║ FUNCTION  Blocking HTTP client shared by the source adapters (standard
# ║           library only): persistent keep-alive connections per host,
# ║           gzip/deflate bodies, typed status errors carrying Retry-After,
# ║           server-advertised request intervals, usage (credits) reported
# ║           in response headers, and a bounded in-memory response cache.
# ║           Identity, timeout and every limit come from the [http] settings.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import email.utils
import gzip
import http.client
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from ..foundation.settings import HttpSettings
from ..foundation.version import __version__

# Statuses worth retrying: rate limiting and transient server-side failures.
RETRYABLE_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})
_REDIRECTS = frozenset({301, 302, 303, 307, 308})
# Extra headers that may follow a redirect to another host; all others are dropped.
_SAFE_ON_REDIRECT = frozenset({"accept"})
# Errors of a reused keep-alive socket that the server closed while idle; the
# request never reached the application, so it is re-sent once on a new socket.
_STALE_SOCKET = (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError,
                 http.client.CannotSendRequest, http.client.BadStatusLine)


# ******************************************************************************
# ** ERRORS
# ******************************************************************************
class HttpStatusError(OSError):
    """The server answered with a status other than 2xx.

    Attributes:
        status: HTTP status code.
        url: Requested URL (query string included).
        retry_after_s: Seconds the server asked to wait, or None.
        body: First 300 characters of the answer, for the error message.
    """

    def __init__(self, status: int, url: str, *, retry_after_s: float | None = None, body: str = ""):
        self.status = status
        self.url = url
        self.retry_after_s = retry_after_s
        self.body = body
        detail = f": {body}" if body else ""
        super().__init__(f"HTTP {status} for {_redact(url)}{detail}")

    @property
    def retryable(self) -> bool:
        """True for rate limiting (429) and transient server failures."""
        return self.status in RETRYABLE_STATUSES


def parse_retry_after(value: str | None, now: float | None = None) -> float | None:
    """Seconds to wait from a ``Retry-After`` header (RFC 9110 §10.2.3).

    Args:
        value: Header value: delay in seconds or an HTTP date.
        now: Current UNIX time (tests); defaults to ``time.time()``.

    Returns:
        Non-negative seconds, or None when the header is absent or malformed.
    """
    if not value:
        return None
    text = value.strip()
    if text.isdigit():
        return float(text)
    try:
        when = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None
    if when is None or when.tzinfo is None:
        return None
    return max(0.0, when.timestamp() - (time.time() if now is None else now))


def advertised_interval(headers: Mapping[str, str]) -> float | None:
    """Minimum seconds between requests advertised by the server, if any.

    Crossref sends ``X-Rate-Limit-Limit: 1`` with ``X-Rate-Limit-Interval: 1s``
    (one request per second for anonymous clients); the interval is
    ``interval / limit``.

    Args:
        headers: Response headers with lower-case names.

    Returns:
        Seconds per request, or None when the headers are absent or invalid.
    """
    limit, interval = headers.get("x-rate-limit-limit"), headers.get("x-rate-limit-interval")
    if not limit or not interval:
        return None
    try:
        count = float(limit)
        unit = interval.strip()[-1:].lower()
        scale = {"s": 1.0, "m": 60.0, "h": 3600.0}.get(unit)
        span_s = float(interval.strip()[:-1]) * scale if scale else float(interval)
    except ValueError:
        return None
    return span_s / count if count > 0 and span_s > 0 else None


def _int_header(headers: Mapping[str, str], name: str) -> int | None:
    try:
        return int(float(headers[name]))
    except (KeyError, ValueError):
        return None


# ******************************************************************************
# ** USAGE (CREDITS)
# ** Services that bill requests in credits report them in response headers;
# ** OpenAlex sends X-RateLimit-Credits-Used (this request), -Remaining and
# ** -Limit (today's budget) and -Reset (seconds until it refills).
# ******************************************************************************
@dataclass
class HostUsage:
    """Usage of one host as reported by its last answers.

    Attributes:
        credits_used: Credits charged to the requests of this client.
        requests_charged: Requests whose answer reported a charge (0 included).
        remaining: Credits left today, from the last answer that said so.
        limit: Daily budget, from the last answer that said so.
        reset_s: Seconds until the budget refills, at ``observed_at``.
        observed_at: UNIX time of the last answer with usage headers.
    """

    credits_used: int = 0
    requests_charged: int = 0
    remaining: int | None = None
    limit: int | None = None
    reset_s: int | None = None
    observed_at: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class UsageMeter:
    """Credits charged to the requests made inside one :meth:`HttpClient.metering` block."""

    credits: int = 0
    remaining: dict[str, int] = field(default_factory=dict)


def usage_from_headers(headers: Mapping[str, str]) -> tuple[int | None, int | None, int | None, int | None]:
    """``(credits_used, remaining, limit, reset_s)`` from lower-case response headers."""
    return (_int_header(headers, "x-ratelimit-credits-used"),
            _int_header(headers, "x-ratelimit-remaining"),
            _int_header(headers, "x-ratelimit-limit"),
            _int_header(headers, "x-ratelimit-reset"))


# ******************************************************************************
# ** RESPONSE CACHE
# ** Least-recently-used, time-bounded, in memory only: repeated cycles of a
# ** daemon audit ask the same queries every poll interval.
# ******************************************************************************
class ResponseCache:
    """LRU cache of successful response bodies with a time-to-live.

    Args:
        ttl_s: Lifetime of an entry; ``0`` disables the cache.
        max_entries: Entries kept before the least recently used is evicted.
        clock: Monotonic clock, injectable for tests.
    """

    def __init__(self, ttl_s: float, max_entries: int, clock: Callable[[], float] = time.monotonic):
        self._ttl = float(ttl_s)
        self._max = int(max_entries)
        self._clock = clock
        self._entries: OrderedDict[str, tuple[float, bytes]] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self._ttl > 0 and self._max > 0

    def get(self, key: str) -> bytes | None:
        if not self.enabled:
            return None
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if self._clock() - entry[0] > self._ttl:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return entry[1]

    def put(self, key: str, body: bytes) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._entries[key] = (self._clock(), body)
            self._entries.move_to_end(key)
            while len(self._entries) > self._max:
                self._entries.popitem(last=False)

    def __len__(self) -> int:
        return len(self._entries)


# ******************************************************************************
# ** TRANSPORT STATISTICS
# ******************************************************************************
@dataclass
class HttpStats:
    """Counters of one client (monotonically increasing).

    Attributes:
        requests: Requests sent on the network (redirects and re-sends included).
        cache_hits: Answers served from the response cache.
        connections_opened: TCP/TLS connections established.
        bytes_wire: Body bytes received, before decompression.
        bytes_body: Body bytes after decompression.
    """

    requests: int = 0
    cache_hits: int = 0
    connections_opened: int = 0
    bytes_wire: int = 0
    bytes_body: int = 0

    def as_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


# ******************************************************************************
# ** CLIENT
# ******************************************************************************
class HttpClient:
    """Blocking GET requests with the configured identity, timeout and limits.

    Connections are kept alive and reused per (scheme, host, port); a pool
    holds the idle ones, so concurrent worker threads never share a socket.
    When a proxy is configured in the environment (``HTTPS_PROXY`` ...),
    requests go through ``urllib`` instead, which honours it (without
    keep-alive).

    Requests to a host registered with :meth:`space_requests` start at least
    that many seconds apart, whoever sends them: consecutive operation calls,
    retries and redirects included. Cached answers send nothing and wait for
    nothing.

    Args:
        settings: The ``[http]`` section.
        clock: Monotonic clock for the response cache and the spacing (tests).
        sleep: Blocking sleep used for the spacing (tests).
    """

    def __init__(self, settings: HttpSettings, *, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self._settings = settings
        # the contact e-mail is not put in the User-Agent: only the OpenAlex and
        # Crossref adapters send it, as their mailto parameter (polite pools)
        self.user_agent = settings.user_agent.format(version=__version__)
        self.cache = ResponseCache(settings.cache_ttl_s, settings.cache_max_entries, clock)
        self.stats = HttpStats()
        self._idle: dict[tuple[str, str, int], list[http.client.HTTPConnection]] = {}
        self._intervals: dict[str, float] = {}
        self._spacing: dict[str, float] = {}
        self._next_start: dict[str, float] = {}
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._usage: dict[str, HostUsage] = {}
        self._local = threading.local()

    @property
    def mailto(self) -> str:
        """Contact e-mail for the OpenAlex and Crossref polite pools, or an empty string."""
        return self._settings.mailto

    def min_interval(self, host: str) -> float:
        """Seconds per request last advertised by ``host`` (0 when unknown)."""
        return self._intervals.get(host.lower(), 0.0)

    def usage(self) -> dict[str, dict[str, Any]]:
        """Host -> usage reported by its answers to this client (credits, budget left)."""
        with self._lock:
            return {host: u.as_dict() for host, u in self._usage.items()}

    @contextmanager
    def metering(self) -> Iterator[UsageMeter]:
        """Count the credits charged to the requests this thread sends inside the block.

        Cached answers cost nothing and are not counted.
        """
        meter = UsageMeter()
        previous = getattr(self._local, "meter", None)
        self._local.meter = meter
        try:
            yield meter
        finally:
            self._local.meter = previous

    def space_requests(self, host: str, seconds: float) -> None:
        """Start requests to ``host`` at least ``seconds`` apart (the largest value registered wins)."""
        if host and seconds > 0:
            with self._lock:
                key = host.lower()
                self._spacing[key] = max(self._spacing.get(key, 0.0), float(seconds))

    def _wait_turn(self, host: str) -> None:
        """Reserve the next start time of ``host`` and sleep until it."""
        key = host.lower()
        with self._lock:
            gap = max(self._spacing.get(key, 0.0), self._intervals.get(key, 0.0))
            if gap <= 0:
                return
            now = self._clock()
            start = max(now, self._next_start.get(key, now))
            self._next_start[key] = start + gap
        if start > now:
            self._sleep(start - now)

    # -- public API ------------------------------------------------------------
    def get(
        self,
        url: str,
        params: Mapping[str, Any] | None = None,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> bytes:
        """Fetch ``url`` with ``params`` URL-encoded; return the decoded body.

        Args:
            url: Absolute http(s) URL.
            params: Query parameters, appended to the URL.
            headers: Extra request headers (an API key, ``Accept`` ...).

        Returns:
            The body, decompressed when the server used gzip or deflate.

        Raises:
            HttpStatusError: Non-2xx answer (``retryable`` tells 429/5xx apart).
            OSError: Network failure (``TimeoutError`` after ``http.timeout_s``).
        """
        full = f"{url}?{urllib.parse.urlencode(params, doseq=True)}" if params else url
        extra = dict(headers or {})
        key = full + "\n" + "\n".join(f"{k.lower()}:{v}" for k, v in sorted(extra.items()))
        cached = self.cache.get(key)
        if cached is not None:
            with self._lock:
                self.stats.cache_hits += 1
            return cached
        body = self._get(full, extra)
        self.cache.put(key, body)
        return body

    def get_json(
        self,
        url: str,
        params: Mapping[str, Any] | None = None,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        """Fetch ``url`` and decode the body as JSON."""
        merged = {"Accept": "application/json", **(headers or {})}
        return json.loads(self.get(url, params, headers=merged).decode("utf-8", errors="replace"))

    def close(self) -> None:
        """Close every idle connection."""
        with self._lock:
            pools, self._idle = self._idle, {}
        for pool in pools.values():
            for conn in pool:
                conn.close()

    # -- transport -------------------------------------------------------------
    def _headers(self, extra: Mapping[str, str]) -> dict[str, str]:
        base = {"User-Agent": self.user_agent, "Connection": "keep-alive"}
        if self._settings.compression:
            base["Accept-Encoding"] = "gzip, deflate"
        return {**base, **extra}

    def _get(self, url: str, extra: Mapping[str, str]) -> bytes:
        for _ in range(self._settings.max_redirects + 1):
            parts = urllib.parse.urlsplit(url)
            if parts.scheme not in ("http", "https"):
                raise ValueError(f"unsupported URL scheme in {_redact(url)}")
            self._wait_turn(parts.hostname or "")
            if self._uses_proxy(parts):
                status, headers, raw = self._via_urllib(url, extra)
            else:
                status, headers, raw = self._via_pool(parts, extra)
            self._observe(parts.hostname or "", headers)
            if status in _REDIRECTS and headers.get("location"):
                url = urllib.parse.urljoin(url, headers["location"])
                target = urllib.parse.urlsplit(url)
                if (target.scheme, target.hostname, target.port) != (parts.scheme, parts.hostname, parts.port):
                    # credentials (x-api-key, X-Subscription-Token) stay with the host they belong to
                    extra = {k: v for k, v in extra.items() if k.lower() in _SAFE_ON_REDIRECT}
                continue
            body = _decode(raw, headers.get("content-encoding", ""))
            with self._lock:
                self.stats.bytes_wire += len(raw)
                self.stats.bytes_body += len(body)
            if not 200 <= status < 300:
                raise HttpStatusError(
                    status, url,
                    retry_after_s=parse_retry_after(headers.get("retry-after")),
                    body=" ".join(body[:300].decode("utf-8", errors="replace").split()),
                )
            return body
        raise HttpStatusError(310, url, body="too many redirects")

    def _uses_proxy(self, parts: urllib.parse.SplitResult) -> bool:
        proxies = urllib.request.getproxies()
        if parts.scheme not in proxies:
            return False
        return not urllib.request.proxy_bypass(parts.hostname or "")

    def _via_pool(self, parts: urllib.parse.SplitResult, extra: Mapping[str, str]):
        host = parts.hostname or ""
        port = parts.port or (443 if parts.scheme == "https" else 80)
        key = (parts.scheme, host, port)
        target = urllib.parse.urlunsplit(("", "", parts.path or "/", parts.query, ""))
        headers = self._headers(extra)
        if not self._settings.keep_alive:
            headers["Connection"] = "close"
        for attempt in range(2):
            conn, reused = self._acquire(key)
            try:
                conn.request("GET", target, headers=headers)
                response = conn.getresponse()
                raw = response.read()
            except _STALE_SOCKET:
                conn.close()
                if reused and attempt == 0:
                    continue  # the idle socket had been closed by the server
                raise
            except BaseException:
                conn.close()
                raise
            with self._lock:
                self.stats.requests += 1
            answer = {k.lower(): v for k, v in response.getheaders()}
            if self._settings.keep_alive and not response.will_close:
                self._release(key, conn)
            else:
                conn.close()
            return response.status, answer, raw
        raise AssertionError("unreachable")  # pragma: no cover

    def _acquire(self, key: tuple[str, str, int]) -> tuple[http.client.HTTPConnection, bool]:
        with self._lock:
            pool = self._idle.get(key)
            if pool:
                return pool.pop(), True
            self.stats.connections_opened += 1
        scheme, host, port = key
        factory = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        return factory(host, port, timeout=self._settings.timeout_s), False

    def _release(self, key: tuple[str, str, int], conn: http.client.HTTPConnection) -> None:
        with self._lock:
            self._idle.setdefault(key, []).append(conn)

    def _via_urllib(self, url: str, extra: Mapping[str, str]):
        headers = self._headers(extra)
        headers.pop("Connection", None)
        request = urllib.request.Request(url, headers=headers)
        with self._lock:
            self.stats.requests += 1
            self.stats.connections_opened += 1
        try:
            with _NO_REDIRECT_OPENER.open(request, timeout=self._settings.timeout_s) as response:
                return response.status, {k.lower(): v for k, v in response.getheaders()}, response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, {k.lower(): v for k, v in (exc.headers or {}).items()}, exc.read()

    def _observe(self, host: str, headers: Mapping[str, str]) -> None:
        self._record_usage(host, headers)
        if not self._settings.respect_rate_limit_headers or not host:
            return
        interval = advertised_interval(headers)
        if interval is not None:
            with self._lock:
                self._intervals[host.lower()] = min(interval, self._settings.max_retry_after_s)

    def _record_usage(self, host: str, headers: Mapping[str, str]) -> None:
        used, remaining, limit, reset = usage_from_headers(headers)
        if used is None and remaining is None:
            return
        key = host.lower()
        with self._lock:
            usage = self._usage.setdefault(key, HostUsage())
            if used is not None:
                usage.credits_used += used
                usage.requests_charged += 1
            if remaining is not None:
                usage.remaining = remaining
            if limit is not None:
                usage.limit = limit
            if reset is not None:
                usage.reset_s = reset
            usage.observed_at = time.time()
        meter = getattr(self._local, "meter", None)
        if meter is not None:
            meter.credits += used or 0
            if remaining is not None:
                meter.remaining[key] = remaining


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Hand 3xx answers back to :meth:`HttpClient._get`, which applies the
    redirect limit and the credential rule itself (urllib would follow them
    with every header, to any host)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirect)


# ******************************************************************************
# ** SHARED CLIENTS
# ** One client per distinct [http] section and process, so keep-alive
# ** connections and cached answers survive across cycles, searches and
# ** operation calls (MCP server, web GUI).
# ******************************************************************************
_SHARED: dict[HttpSettings, HttpClient] = {}
_SHARED_LOCK = threading.Lock()


def shared_client(settings: HttpSettings) -> HttpClient:
    """Return the process-wide client for ``settings`` (created on first use)."""
    with _SHARED_LOCK:
        client = _SHARED.get(settings)
        if client is None:
            client = _SHARED[settings] = HttpClient(settings)
        return client


def reset_shared_clients() -> None:
    """Close and forget every shared client (tests, settings reload)."""
    with _SHARED_LOCK:
        clients = list(_SHARED.values())
        _SHARED.clear()
    for client in clients:
        client.close()


def _decode(raw: bytes, encoding: str) -> bytes:
    encoding = encoding.strip().lower()
    if encoding == "gzip":
        return gzip.decompress(raw)
    if encoding == "deflate":
        try:
            return zlib.decompress(raw)
        except zlib.error:  # raw deflate stream without zlib header
            return zlib.decompress(raw, -zlib.MAX_WBITS)
    return raw


def _redact(url: str) -> str:
    """Hide credential-like query parameters in error messages and logs."""
    parts = urllib.parse.urlsplit(url)
    if not parts.query:
        return url
    pairs = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    safe = [(k, "***" if k.lower() in {"api_key", "apikey", "key", "token", "mailto"} else v)
            for k, v in pairs]
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(safe)))


__all__ = [
    "RETRYABLE_STATUSES",
    "HostUsage",
    "HttpClient",
    "HttpStats",
    "HttpStatusError",
    "ResponseCache",
    "advertised_interval",
    "parse_retry_after",
    "reset_shared_clients",
    "shared_client",
    "usage_from_headers",
    "UsageMeter",
]
