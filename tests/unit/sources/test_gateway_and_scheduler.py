# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/sources/test_gateway_and_scheduler.py
# ║ FUNCTION  Online gateway retries and back-off; scheduler ordering, lane
# ║           concurrency, intra-lane delays, early stop and failure isolation.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio
import time

import pytest

from lappato_mcb.foundation.settings import load_settings
from lappato_mcb.sources.gateway import FetchOutcome, OnlineGateway
from lappato_mcb.sources.scheduler import FetchRequest, fetch_in_order
from tests.support import FakeGateway

SETTINGS = load_settings(environ={"LAPPATO_MCB__HTTP__MAX_RETRIES": "2"})


class CountingAdapter:
    def __init__(self, fail_times, hits=None):
        self.fail_times = fail_times
        self.calls = 0
        self.hits = hits or [{"id": "x", "title": "ok"}]

    def search(self, query, max_results):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise TimeoutError("transient")
        return self.hits


def _record_sleep(log):
    async def sleep(seconds):
        log.append(seconds)
    return sleep


# ******************************************************************************
# ** ONLINE GATEWAY
# ******************************************************************************


def test_gateway_retries_with_exponential_backoff_then_reports_error():
    adapter, sleeps = CountingAdapter(fail_times=99), []
    gw = OnlineGateway(SETTINGS, adapters={"arXiv": adapter}, sleep=_record_sleep(sleeps))
    out = asyncio.run(gw.fetch("arXiv", "q", 5))
    assert not out.ok
    assert out.hits == []
    assert out.attempts == 3 and adapter.calls == 3
    base = SETTINGS.http.backoff_base_s
    assert sleeps == [base, 2 * base]
    assert "TimeoutError" in out.error


def test_gateway_recovers_after_transient_failure():
    adapter = CountingAdapter(fail_times=1)
    gw = OnlineGateway(SETTINGS, adapters={"arXiv": adapter}, sleep=_record_sleep([]))
    out = asyncio.run(gw.fetch("arXiv", "q", 5))
    assert out.ok and out.attempts == 2 and len(out.hits) == 1


def test_gateway_reports_disabled_source_without_raising():
    gw = OnlineGateway(SETTINGS, adapters={}, sleep=_record_sleep([]))
    out = asyncio.run(gw.fetch("Nowhere", "q", 5))
    assert not out.ok and "not enabled" in out.error


# ******************************************************************************
# ** SCHEDULER
# ******************************************************************************


async def _collect(requests, gateway, **kw):
    return [pair async for pair in fetch_in_order(requests, gateway, **kw)]


def test_outcomes_follow_request_order():
    gw = FakeGateway({("A", "q1"): [{"id": "1"}], ("B", "q2"): [{"id": "2"}]})
    reqs = [FetchRequest("B", "q2", 5), FetchRequest("A", "q1", 5), FetchRequest("B", "q3", 5)]
    pairs = asyncio.run(_collect(reqs, gw))
    assert [r for r, _ in pairs] == reqs
    assert [len(o.hits) for _, o in pairs] == [1, 1, 0]


class SlowGateway(FakeGateway):
    async def fetch(self, source, query, max_results):
        await asyncio.sleep(0.15)
        return FetchOutcome(source, query, [], "", 1, 150.0)


def test_lanes_overlap_when_concurrent():
    reqs = [FetchRequest(s, "q", 1) for s in ("A", "B", "C", "D")]

    def elapsed(concurrent):
        started = time.perf_counter()
        asyncio.run(_collect(reqs, SlowGateway(), concurrent=concurrent))
        return time.perf_counter() - started

    assert elapsed(True) < 0.4 < elapsed(False)


def test_delay_applies_between_requests_of_the_same_lane_only():
    gw = FakeGateway(lanes={"A": "host", "B": "host", "C": "other"}, delays={"A": 3.0, "B": 1.0, "C": 9.0})
    sleeps = []
    reqs = [FetchRequest("A", "q", 1), FetchRequest("B", "q", 1), FetchRequest("C", "q", 1)]
    asyncio.run(_collect(reqs, gw, sleep=_record_sleep(sleeps)))
    assert sleeps == [3.0]  # A -> B share "host"; C is alone in its lane


def test_no_delay_for_offline_gateway():
    gw = FakeGateway(delays={"A": 5.0})
    gw.offline = True
    sleeps = []
    asyncio.run(_collect([FetchRequest("A", "q", 1)] * 3, gw, sleep=_record_sleep(sleeps)))
    assert sleeps == []


def test_should_stop_ends_iteration_early():
    gw = FakeGateway()
    reqs = [FetchRequest("A", f"q{i}", 1) for i in range(5)]
    pairs = asyncio.run(_collect(reqs, gw, concurrent=False, should_stop=lambda: len(gw.calls) >= 2))
    assert len(pairs) == 2


class BrokenGateway(FakeGateway):
    async def fetch(self, source, query, max_results):
        raise RuntimeError("gateway bug")


def test_gateway_exception_propagates_instead_of_hanging():
    async def main():
        return await asyncio.wait_for(_collect([FetchRequest("A", "q", 1)], BrokenGateway()), 2)

    with pytest.raises(RuntimeError, match="gateway bug"):
        asyncio.run(main())
