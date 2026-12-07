# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/foundation/test_concurrency.py
# ║ FUNCTION  Sync/async bridges: run_sync with and without a running loop,
# ║           and offload of blocking calls to the thread pool.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio
import threading
import time

import pytest

from lappato_mcb.foundation.concurrency import offload, run_sync


async def _value(x):
    await asyncio.sleep(0)
    return x


def test_run_sync_without_loop():
    assert run_sync(lambda: _value(5)) == 5


def test_run_sync_inside_running_loop():
    async def outer():
        return run_sync(lambda: _value(7))

    assert asyncio.run(outer()) == 7


def test_run_sync_propagates_exceptions():
    async def fail():
        raise KeyError("k")

    with pytest.raises(KeyError):
        run_sync(fail)


def test_offload_runs_off_the_event_loop_thread():
    async def main():
        loop_thread = threading.get_ident()
        worker_thread = await offload(threading.get_ident)
        return loop_thread, worker_thread

    loop_thread, worker_thread = asyncio.run(main())
    assert loop_thread != worker_thread


def test_offloaded_blocking_calls_overlap():
    async def main():
        started = time.perf_counter()
        await asyncio.gather(*(offload(time.sleep, 0.2) for _ in range(4)))
        return time.perf_counter() - started

    assert asyncio.run(main()) < 0.6
