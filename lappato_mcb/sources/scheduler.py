# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/sources/scheduler.py
# ║ FUNCTION  Run a list of (source, query) requests concurrently across lanes
# ║           (one lane per host, sequential and rate-limited inside a lane)
# ║           and yield the outcomes in the original request order, so results
# ║           are identical to a sequential run for the same responses.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass

from .gateway import FetchOutcome, Gateway


# ******************************************************************************
# ** REQUEST
# ******************************************************************************
@dataclass(frozen=True)
class FetchRequest:
    """One request of a fetch plan.

    Attributes:
        source: Source name.
        query: Query text.
        max_results: Hits requested.
    """

    source: str
    query: str
    max_results: int


# ******************************************************************************
# ** ORDERED CONCURRENT EXECUTION
# ******************************************************************************
async def fetch_in_order(
    requests: Sequence[FetchRequest],
    gateway: Gateway,
    *,
    concurrent: bool = True,
    should_stop: Callable[[], bool] = lambda: False,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> AsyncIterator[tuple[FetchRequest, FetchOutcome]]:
    """Execute ``requests`` and yield ``(request, outcome)`` in input order.

    Lanes run in parallel when ``concurrent`` is true; otherwise everything
    shares one lane (the v1 sequential behaviour). Inside a lane, requests
    are issued one at a time with ``gateway.delay(source)`` seconds between
    two consecutive requests. Iteration ends early once ``should_stop()``
    returns true.

    Args:
        requests: The fetch plan, in canonical order.
        gateway: Online or offline backend.
        concurrent: Overlap lanes (different hosts).
        should_stop: Polled before every request.
        sleep: Async sleep, injectable for tests.

    Yields:
        Each request with its outcome, in the order of ``requests``.
    """
    loop = asyncio.get_running_loop()
    futures = [loop.create_future() for _ in requests]
    lanes: dict[str, list[int]] = {}
    for index, request in enumerate(requests):
        key = gateway.lane(request.source) if concurrent else "sequential"
        lanes.setdefault(key, []).append(index)

    async def run_lane(indices: list[int]) -> None:
        try:
            for position, index in enumerate(indices):
                request = requests[index]
                if should_stop():
                    break
                if position and not gateway.offline:
                    await sleep(gateway.delay(requests[indices[position - 1]].source))
                outcome = await gateway.fetch(request.source, request.query, request.max_results)
                futures[index].set_result(outcome)
        except Exception as exc:  # a bug in a gateway must not hang the consumer
            for index in indices:
                if not futures[index].done():
                    futures[index].set_exception(exc)
            return
        finally:
            for index in indices:
                if not futures[index].done():
                    futures[index].cancel()

    tasks = [asyncio.create_task(run_lane(indices)) for indices in lanes.values()]
    try:
        for request, future in zip(requests, futures):
            try:
                outcome = await future
            except asyncio.CancelledError:
                if future.cancelled():
                    return
                raise
            yield request, outcome
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


__all__ = ["FetchRequest", "fetch_in_order"]
