# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/sources/gateway.py
# ║ FUNCTION  Async access to the online sources: each request runs the
# ║           blocking adapter in a worker thread, is retried when the failure
# ║           is transient (exponential back-off, Retry-After honoured), timed,
# ║           and reported as a FetchOutcome instead of raising.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio
import http.client as http_client
import time
import urllib.parse
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from ..foundation.concurrency import offload
from ..foundation.settings import HttpSettings, Settings
from ..foundation.tracing import span
from .base import Hit, SourceAdapter
from .http import HttpClient, HttpStatusError, shared_client
from .registry import build_adapters

# ******************************************************************************
# ** CONTRACT
# ** Anything that can answer (source, query) asynchronously: the online
# ** gateway below, or the offline corpus gateway in retrieval/corpus.py.
# ******************************************************************************


@dataclass(frozen=True)
class FetchOutcome:
    """Result of one (source, query) request.

    Attributes:
        source: Source name.
        query: Query text as sent.
        hits: Records returned (empty on failure).
        error: ``"<ExceptionType>: <message>"`` after the last failed attempt.
        attempts: Requests issued, retries included.
        duration_ms: Wall time spent, retries and back-off included.
        credits: Credits the service reported charging (retries included;
            0 for services that report none and for cached answers).
        credits_remaining: Budget left today as last reported, or None.
    """

    source: str
    query: str
    hits: list[Hit] = field(default_factory=list)
    error: str = ""
    attempts: int = 1
    duration_ms: float = 0.0
    credits: int = 0
    credits_remaining: int | None = None

    @property
    def ok(self) -> bool:
        """True when the request eventually succeeded."""
        return not self.error


class Gateway(Protocol):
    """What the scheduler needs from a source backend."""

    offline: bool

    def lane(self, source: str) -> str:
        """Requests in the same lane are never concurrent."""
        ...

    def delay(self, source: str) -> float:
        """Seconds to wait between two requests of the same lane."""
        ...

    async def fetch(self, source: str, query: str, max_results: int) -> FetchOutcome:
        """Answer one request; never raises for source failures."""
        ...


# ******************************************************************************
# ** ONLINE GATEWAY
# ******************************************************************************


class OnlineGateway:
    """Query the configured online sources.

    Retries follow the error: rate limiting (429), transient server failures
    (5xx) and network errors are retried with exponential back-off, waiting
    at least the server's ``Retry-After``; other client errors (400, 401,
    403, 404 ...) and malformed answers fail at once, since repeating them
    cannot succeed. A ``Retry-After`` longer than ``http.max_retry_after_s``
    ends the retries.

    Args:
        settings: Full settings (sources and http sections).
        adapters: Pre-built adapters (tests); built from settings when omitted.
        sleep: Async sleep used for back-off, injectable for tests.
        http: HTTP client; the process-wide client of ``settings.http`` when omitted.
        retry_policy: ``(exception, attempt, http_settings) -> seconds | None``
            deciding whether and when to retry; :func:`retry_delay` by default.
    """

    offline = False

    def __init__(
        self,
        settings: Settings,
        *,
        adapters: Mapping[str, SourceAdapter] | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        http: HttpClient | None = None,
        retry_policy: Callable[[BaseException, int, HttpSettings], float | None] | None = None,
    ):
        self._settings = settings
        self._retry_policy = retry_policy or retry_delay
        self.http = http or shared_client(settings.http)
        self._adapters = (
            dict(adapters) if adapters is not None else build_adapters(settings, http=self.http)
        )
        self._sleep = sleep
        space = getattr(self.http, "space_requests", None)  # absent on custom clients written for 2.1.0
        for name in self._adapters if space else ():  # the spacing holds across calls and retries
            config = settings.sources.get(name)
            if config is not None:
                space(urllib.parse.urlsplit(config.endpoint).hostname or "", config.delay_s)

    def lane(self, source: str) -> str:
        return self._settings.sources[source].lane or source

    def delay(self, source: str) -> float:
        """Configured delay, widened to the interval the host last advertised."""
        config = self._settings.sources[source]
        host = urllib.parse.urlsplit(config.endpoint).hostname or ""
        return max(config.delay_s, self.http.min_interval(host))

    async def fetch(self, source: str, query: str, max_results: int) -> FetchOutcome:
        adapter = self._adapters.get(source)
        if adapter is None:
            return FetchOutcome(source, query, error=f"KeyError: source {source!r} is not enabled")
        http = self._settings.http
        started = time.perf_counter()
        attempts = http.max_retries + 1
        credits, remaining = 0, None
        with span("sources.fetch", source=source) as trace:
            for attempt in range(1, attempts + 1):
                hits, exc, used, left = await offload(self._metered, adapter, query, max_results)
                credits += used
                remaining = left if left is not None else remaining
                if exc is not None:  # transport and parsing failures alike
                    error = f"{type(exc).__name__}: {exc}"
                    wait = self._retry_policy(exc, attempt, http)
                    if attempt < attempts and wait is not None:
                        await self._sleep(wait)
                        continue
                    trace.update(attempts=attempt, n_hits=0, failed=True, credits=credits)
                    return FetchOutcome(source, query, [], error, attempt, _ms(started), credits, remaining)
                trace.update(attempts=attempt, n_hits=len(hits or []), credits=credits)
                return FetchOutcome(source, query, list(hits or []), "", attempt, _ms(started),
                                    credits, remaining)
        raise AssertionError("unreachable")  # pragma: no cover

    def _metered(self, adapter: SourceAdapter, query: str, max_results: int):
        """Run one adapter call in this worker thread and meter its credits."""
        metering = getattr(self.http, "metering", None)  # absent on custom clients
        if metering is None:
            try:
                return adapter.search(query, max_results), None, 0, None
            except Exception as exc:
                return None, exc, 0, None
        with metering() as meter:
            try:
                hits, exc = adapter.search(query, max_results), None
            except Exception as error:
                hits, exc = None, error
        left = min(meter.remaining.values()) if meter.remaining else None
        return hits, exc, meter.credits, left


def retry_delay(exc: BaseException, attempt: int, http: HttpSettings) -> float | None:
    """Seconds to wait before retrying after ``exc``, or None to give up.

    Args:
        exc: Failure of attempt number ``attempt`` (1-based).
        attempt: Attempts made so far.
        http: The ``[http]`` section (back-off base, Retry-After cap).

    Returns:
        ``backoff_base_s * 2**(attempt-1)``, raised to the server's
        Retry-After when larger; None for non-retryable failures or a
        Retry-After beyond ``max_retry_after_s``.
    """
    backoff = http.backoff_base_s * 2 ** (attempt - 1)
    if isinstance(exc, HttpStatusError):
        if not exc.retryable:
            return None
        if exc.retry_after_s is not None:
            if exc.retry_after_s > http.max_retry_after_s:
                return None
            return max(backoff, exc.retry_after_s)
        return backoff
    if isinstance(exc, (OSError, http_client.HTTPException)):
        return backoff  # timeouts, refused or reset connections, DNS failures
    return None  # malformed answers (JSON, XML) and adapter bugs: retrying repeats them


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 3)


__all__ = ["FetchOutcome", "Gateway", "OnlineGateway", "retry_delay"]
