# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    examples/benchmarks/performance/measure_online_cycle.py
# ║ FUNCTION  Time one ONLINE audit cycle on the demo evidence with
# ║           the current HTTP transport and with a re-implementation of the
# ║           2.0 transport (one urllib connection per request, no
# ║           compression, no advertised-interval adaptation, every failure
# ║           retried), alternating the two to spread network drift.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Online cycle timing: current transport vs the 2.0 transport.

Usage:
    python examples/benchmarks/performance/measure_online_cycle.py [--domain timeseries] [--rounds 2]

The evidence is not shipped: run ``python examples/demos/demo_<domain>.py``
first, which writes ``checkpoints/<domain>_*.csv``. Each cycle runs in a
temporary copy of those files and of the domain's context file, so earlier harvests do not suppress hits through
deduplication and nothing is written to the repository. This sends real
requests to arXiv, OpenAlex and Crossref, JOSS included (about 30-40 per cycle) without a
contact e-mail unless ``LAPPATO_MCB_MAILTO`` is set. Network latency varies
from run to run; report every round, not only the best.
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

from lappato_mcb import LAPPATO_MCB, get_settings
from lappato_mcb.manifests import get as get_manifest
from lappato_mcb.sources.gateway import OnlineGateway
from lappato_mcb.sources.http import HttpClient

REPO = Path(__file__).resolve().parents[3]


# ******************************************************************************
# ** 2.0 TRANSPORT
# ** urlopen per request, identity encoding, no rate-limit headers, and the
# ** 2.0 retry rule (every exception retried with exponential back-off).
# ******************************************************************************
class LegacyHttp:
    """The 2.0 HttpClient, kept here for comparison only."""

    def __init__(self, settings):
        self._settings = settings
        self.user_agent = settings.user_agent.format(version="2.0.0")
        self.requests = 0
        self.bytes_received = 0

    @property
    def mailto(self) -> str:
        return self._settings.mailto

    def min_interval(self, host: str) -> float:
        return 0.0

    def space_requests(self, host: str, seconds: float) -> None:
        """2.0 spaced requests only inside a lane (the gateway's delay)."""

    def get(self, url, params=None, *, headers=None):
        full = f"{url}?{urllib.parse.urlencode(params)}" if params else url
        request = urllib.request.Request(full, headers={"User-Agent": self.user_agent, **(headers or {})})
        self.requests += 1
        with urllib.request.urlopen(request, timeout=self._settings.timeout_s) as response:
            body = response.read()
        self.bytes_received += len(body)
        return body

    def get_json(self, url, params=None, *, headers=None):
        return json.loads(self.get(url, params, headers=headers).decode("utf-8", errors="replace"))


def legacy_retry(exc, attempt, http):
    """2.0 rule: every failure is retried with exponential back-off."""
    return http.backoff_base_s * 2 ** (attempt - 1)


# ******************************************************************************
# ** ONE CYCLE
# ******************************************************************************
def one_cycle(domain: str, mode: str) -> dict:
    settings = get_settings()
    manifest, run_tag = get_manifest(domain)
    source_dir = REPO / "checkpoints"
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        target = project / "checkpoints"
        target.mkdir()
        for path in source_dir.glob(f"{run_tag}_*"):
            evidence = path.suffix == ".csv" and "lappato_mcb" not in path.name
            if evidence or path.name.endswith("_lappato_context.json"):
                shutil.copy(path, target / path.name)
        if not any(target.glob("*.csv")):
            raise SystemExit(f"no evidence in {source_dir} for {domain!r}: "
                             f"run python examples/demos/demo_{domain}.py first")
        if mode == "legacy":
            http = LegacyHttp(settings.http)
            gateway = OnlineGateway(settings, http=http, retry_policy=legacy_retry)
        else:
            http = HttpClient(settings.http)  # fresh client: no cache carried over between rounds
            gateway = OnlineGateway(settings, http=http)
        auditor = LAPPATO_MCB(project_root=project, manifest=manifest, run_tag=run_tag,
                              offline=False, gateway=gateway)
        started = time.perf_counter()
        report = auditor.run_once()
        wall = time.perf_counter() - started
    m = report.metrics
    hits = {k[2:-9]: v for k, v in m.items() if k.startswith("n_") and k.endswith("_hits_raw")}
    errors = {k[2:-7]: v for k, v in m.items() if k.startswith("n_") and k.endswith("_errors") and v}
    out = {"mode": mode, "wall_s": round(wall, 2), "queries": m["n_queries_executed"],
           "raw_hits": sum(int(v or 0) for v in hits.values()), "kept": m["n_papers_kept"],
           "retracted_blocked": m.get("n_retracted_blocked", 0),
           "failed_requests": errors}
    if mode == "legacy":
        out["requests"] = http.requests
        out["bytes_received"] = http.bytes_received
    else:
        out["transport"] = http.stats.as_dict()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--domain", default="timeseries")
    parser.add_argument("--rounds", type=int, default=2, help="pairs of cycles, order alternated")
    parser.add_argument("--pause", type=float, default=20.0, help="seconds between cycles")
    args = parser.parse_args()
    results = []
    for round_no in range(args.rounds):
        order = ("legacy", "current") if round_no % 2 == 0 else ("current", "legacy")
        for mode in order:
            if results:
                time.sleep(args.pause)
            results.append(one_cycle(args.domain, mode))
            print(json.dumps(results[-1]), flush=True)
    summary = {mode: statistics.median(r["wall_s"] for r in results if r["mode"] == mode)
               for mode in ("legacy", "current")}
    print(json.dumps({"median_wall_s": summary}))


if __name__ == "__main__":
    main()
