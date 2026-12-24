# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    examples/benchmarks/expansion/measure_expansion.py
# ║ FUNCTION  One online audit cycle on six weaknesses of the reviewed
# ║           manifests, forced active, then a seeded random sample of the
# ║           kept papers per weakness and method (keyword, semantic,
# ║           citation) for relevance judgement by hand, and a summary of
# ║           what each judged method adds.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Measure what the expansion pass adds to the keyword search.

Usage:
    python examples/benchmarks/expansion/measure_expansion.py run --out DIR
    python examples/benchmarks/expansion/measure_expansion.py summarise docs/evaluation/expansion_2026-12-24.json

``run`` writes ``DIR/checkpoints/`` (papers, cards, meta-log) and
``DIR/sample.json``: every paper found by semantic search, and 8 papers per
weakness found by keyword search and by citation chasing (``random.Random(1)``).
Add a ``judgement`` (``R`` on topic, ``P`` adjacent, ``N`` off-topic) to each
sample entry by hand, then ``summarise`` gives the share judged ``R`` per
method with a Wilson 95 % interval and the estimated number of on-topic
papers each method adds.

Cost: about 200 OpenAlex credits (12 keyword queries x 10, 6 semantic queries
x 10, 24 citation requests x 1) out of the 1,000 a day of a keyless client
(10,000 with a free key). The detectors are bypassed on purpose: this
measures retrieval, not detection. The judgements of 2026-12-24 are in
``docs/evaluation/expansion_2026-12-24.json``; they were made by one person
who knew which method had found each paper.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from lappato_mcb import LAPPATO_MCB, manifests
from lappato_mcb.foundation.settings import get_settings
from lappato_mcb.foundation.stats import wilson_interval

WEAKNESSES = {
    "pipeline_health": ["train_test_overlap_detected", "high_cross_seed_variance",
                        "train_eval_prevalence_shift", "hyperparameter_overfit_to_validation"],
    "tabular_generic": ["probability_calibration"],
    "fairness": ["equal_opportunity_gap"],
}
METHODS = ("keyword", "semantic", "citation")


# ******************************************************************************
# ** RUN
# ******************************************************************************
def forced_manifest() -> list[dict]:
    """The six weaknesses with their queries and references, active whatever the evidence."""
    chosen = []
    for domain, ids in WEAKNESSES.items():
        for weakness in manifests.get(domain)[0]:
            if weakness["id"] in ids:
                entry = dict(weakness, evidence="forced.csv", evidence_check=lambda p: True,
                             evidence_summary=lambda p: {}, severity=lambda p: "high")
                entry.pop("evidence_schema", None)
                entry.pop("thresholds", None)
                chosen.append(entry)
    return chosen


def run(out: Path, per_method: int = 8) -> None:
    checkpoints = out / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    (checkpoints / "forced.csv").write_text("x\n1\n", encoding="utf-8")
    report = LAPPATO_MCB(out, manifest=forced_manifest(), run_tag="m", settings=get_settings(),
                         offline=False).run_once()
    rows = [json.loads(line) for line in (checkpoints / "m_lappato_mcb_papers.jsonl").open(encoding="utf-8")]
    rng = random.Random(1)
    sample = []
    for weakness in dict.fromkeys(r["weakness"] for r in rows):
        for method in METHODS:
            pool = [r for r in rows if r["weakness"] == weakness and r["found_by"] == method]
            picked = pool if method == "semantic" or len(pool) <= per_method else rng.sample(pool, per_method)
            sample += [{k: r.get(k, "") for k in ("weakness", "found_by", "id", "title", "query")} for r in picked]
    (out / "sample.json").write_text(json.dumps(sample, indent=1, ensure_ascii=False), encoding="utf-8")
    kept = {m: sum(r["found_by"] == m for r in rows) for m in METHODS}
    print(json.dumps({"kept": kept, "credits": report.metrics.get("n_credits_used"),
                      "credits_remaining": report.metrics.get("credits_remaining"),
                      "sample": len(sample)}, indent=1))


# ******************************************************************************
# ** SUMMARY
# ******************************************************************************
def summarise(sample: list[dict], kept: dict[str, int]) -> dict[str, dict]:
    """Share judged on topic per method, Wilson 95 % interval, estimated on-topic papers."""
    result = {}
    for method in METHODS:
        judged = [r["judgement"] for r in sample if r["found_by"] == method and r.get("judgement")]
        if not judged:
            continue
        on_topic = judged.count("R")
        low, high = wilson_interval(on_topic, len(judged))
        result[method] = {"judged": len(judged), "on_topic": on_topic, "adjacent": judged.count("P"),
                          "share": round(on_topic / len(judged), 3), "wilson95": [round(low, 3), round(high, 3)],
                          "kept": kept.get(method, 0),
                          "estimated_on_topic": [round(low * kept.get(method, 0)), round(high * kept.get(method, 0))]}
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run")
    run_p.add_argument("--out", type=Path, required=True)
    sum_p = sub.add_parser("summarise")
    sum_p.add_argument("judgements", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.out)
        return 0
    data = json.loads(args.judgements.read_text(encoding="utf-8"))
    for name in ("run_1", "run_2"):
        block = data[name]
        sample = list(block["sample"])
        if name == "run_2":  # same keyword papers as run 1: reuse its keyword judgements
            sample += [r for r in data["run_1"]["sample"] if r["found_by"] == "keyword"]
        print(name, json.dumps(summarise(sample, block["kept"]), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
