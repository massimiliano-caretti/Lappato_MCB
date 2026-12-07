# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    examples/benchmarks/performance/measure_overheads.py
# ║ FUNCTION  Measure, on this machine and without network, three costs the
# ║           documentation quotes: per-host lane scheduling against the
# ║           sequential plan, the cost of a tracing span, and offline corpus
# ║           search on a synthetic corpus.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Synthetic performance measurements (no network, no project files).

Usage:
    python examples/benchmarks/performance/measure_overheads.py [--scale 0.1]

The scheduling test replaces the network with a simulated gateway: each
request sleeps ``--latency`` seconds and each lane waits the configured
``delay_s`` of its source multiplied by ``--scale``. Real latencies depend on
the remote services; only the ratio between the two plans is meaningful.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import statistics
import tempfile
import time
from pathlib import Path

from lappato_mcb import get_settings
from lappato_mcb.foundation.tracing import span
from lappato_mcb.retrieval.corpus import CorpusCache
from lappato_mcb.sources.gateway import FetchOutcome
from lappato_mcb.sources.scheduler import FetchRequest, fetch_in_order

# ******************************************************************************
# ** 1. LANE SCHEDULING
# ** Same plan, same simulated latency: one lane per host vs a single lane.
# ******************************************************************************


class SimulatedGateway:
    """Gateway that sleeps instead of calling the network."""

    offline = False

    def __init__(self, latency: float, scale: float):
        self._sources = get_settings().sources
        self._latency = latency
        self._scale = scale

    def lane(self, source: str) -> str:
        return self._sources[source].lane

    def delay(self, source: str) -> float:
        return self._sources[source].delay_s * self._scale

    async def fetch(self, source: str, query: str, max_results: int) -> FetchOutcome:
        await asyncio.sleep(self._latency)
        return FetchOutcome(source, query, [])


async def _wall(requests: list[FetchRequest], gateway: SimulatedGateway, concurrent: bool) -> float:
    started = time.perf_counter()
    async for _ in fetch_in_order(requests, gateway, concurrent=concurrent):
        pass
    return time.perf_counter() - started


def scheduling(n_queries: int, latency: float, scale: float) -> dict:
    sources = list(get_settings().enabled_sources())
    requests = [FetchRequest(s, f"query {q}", 5) for q in range(n_queries) for s in sources]
    gateway = SimulatedGateway(latency, scale)
    sequential = asyncio.run(_wall(requests, gateway, concurrent=False))
    lanes = asyncio.run(_wall(requests, gateway, concurrent=True))
    return {
        "requests": len(requests),
        "sources": sources,
        "lanes": sorted({gateway.lane(s) for s in sources}),
        "latency_s": latency,
        "delay_scale": scale,
        "sequential_s": round(sequential, 3),
        "lanes_s": round(lanes, 3),
        "speedup": round(sequential / lanes, 2),
    }


# ******************************************************************************
# ** 2. TRACING SPANS
# ** Cost of `with span(...)` when INFO records are dropped (default level
# ** WARNING) and when they are emitted to a handler that discards them.
# ******************************************************************************


def _per_call_us(n: int) -> float:
    started = time.perf_counter()
    for _ in range(n):
        with span("bench.noop", value=1):
            pass
    return (time.perf_counter() - started) / n * 1e6


def tracing(n: int) -> dict:
    logger = logging.getLogger("lappato_mcb")
    saved = (logger.level, logger.handlers[:], logger.propagate)
    try:
        logger.handlers[:] = [logging.NullHandler()]
        logger.propagate = False
        logger.setLevel(logging.WARNING)
        disabled = statistics.median(_per_call_us(n) for _ in range(5))
        logger.setLevel(logging.INFO)
        emitted = statistics.median(_per_call_us(n) for _ in range(5))
    finally:
        logger.setLevel(saved[0])
        logger.handlers[:] = saved[1]
        logger.propagate = saved[2]
    return {"calls": n, "span_us_level_warning": round(disabled, 2), "span_us_level_info": round(emitted, 2)}


# ******************************************************************************
# ** 3. OFFLINE CORPUS SEARCH
# ** Synthetic rows of random words; index built on first search.
# ******************************************************************************


def corpus(n_rows: int, n_queries: int, seed: int = 7) -> dict:
    rng = random.Random(seed)
    vocabulary = [f"term{i}" for i in range(5000)]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "corpus.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for i in range(n_rows):
                row = {"id": str(i), "source": "arXiv", "year": str(2015 + i % 10),
                       "title": " ".join(rng.choices(vocabulary, k=10)),
                       "abstract": " ".join(rng.choices(vocabulary, k=120))}
                fh.write(json.dumps(row) + "\n")
        cache = CorpusCache(path)
        started = time.perf_counter()
        cache.search("term1 term2", k=5)
        first = time.perf_counter() - started
        timings = []
        for _ in range(n_queries):
            query = " ".join(rng.choices(vocabulary, k=6))
            started = time.perf_counter()
            cache.search(query, k=20)
            timings.append(time.perf_counter() - started)
    return {"rows": n_rows, "first_search_with_index_build_ms": round(first * 1000, 1),
            "search_ms_median": round(statistics.median(timings) * 1000, 3),
            "search_ms_p95": round(sorted(timings)[int(0.95 * len(timings)) - 1] * 1000, 3)}


# ******************************************************************************
# ** ENTRY POINT
# ******************************************************************************


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--queries", type=int, default=9, help="queries per source in the plan")
    parser.add_argument("--latency", type=float, default=0.2, help="simulated seconds per request")
    parser.add_argument("--scale", type=float, default=0.1, help="multiplier of the configured delay_s")
    parser.add_argument("--rows", type=int, default=20000, help="synthetic corpus rows")
    args = parser.parse_args()
    report = {
        "scheduling": scheduling(args.queries, args.latency, args.scale),
        "tracing": tracing(100_000),
        "corpus": corpus(args.rows, 200),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
