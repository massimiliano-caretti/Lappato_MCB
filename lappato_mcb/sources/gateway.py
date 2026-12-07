# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/sources/gateway.py
# ║ FUNCTION  Async access to the online sources: each request runs the
# ║           blocking adapter in a worker thread, is retried with exponential
# ║           back-off, timed, and reported as a FetchOutcome instead of raising.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from ..foundation.concurrency import offload
from ..foundation.settings import Settings
from ..foundation.tracing import span
from .base import Hit, SourceAdapter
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
    """

    source: str
    query: str
    hits: list[Hit] = field(default_factory=list)
    error: str = ""
    attempts: int = 1
    duration_ms: float = 0.0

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

    Args:
        settings: Full settings (sources and http sections).
        adapters: Pre-built adapters (tests); built from settings when omitted.
        sleep: Async sleep used for back-off, injectable for tests.
    """

    offline = False

    def __init__(
        self,
        settings: Settings,
        *,
        adapters: Mapping[str, SourceAdapter] | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self._settings = settings
        self._adapters = dict(adapters) if adapters is not None else build_adapters(settings)
        self._sleep = sleep

    def lane(self, source: str) -> str:
        return self._settings.sources[source].lane

    def delay(self, source: str) -> float:
        return self._settings.sources[source].delay_s

    async def fetch(self, source: str, query: str, max_results: int) -> FetchOutcome:
        adapter = self._adapters.get(source)
        if adapter is None:
            return FetchOutcome(source, query, error=f"KeyError: source {source!r} is not enabled")
        http = self._settings.http
        started = time.perf_counter()
        attempts = http.max_retries + 1
        with span("sources.fetch", source=source) as trace:
            for attempt in range(1, attempts + 1):
                try:
                    hits = await offload(adapter.search, query, max_results)
                except Exception as exc:  # transport and parsing failures alike
                    error = f"{type(exc).__name__}: {exc}"
                    if attempt < attempts:
                        await self._sleep(http.backoff_base_s * 2 ** (attempt - 1))
                        continue
                    trace.update(attempts=attempt, n_hits=0, failed=True)
                    return FetchOutcome(source, query, [], error, attempt, _ms(started))
                trace.update(attempts=attempt, n_hits=len(hits or []))
                return FetchOutcome(source, query, list(hits or []), "", attempt, _ms(started))
        raise AssertionError("unreachable")  # pragma: no cover


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 3)


__all__ = ["FetchOutcome", "Gateway", "OnlineGateway"]
