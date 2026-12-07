# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    examples/benchmarks/baseline/compare_targeted_vs_naive.py
# ║ FUNCTION  Runs one domain twice on the same evidence (weakness-targeted
# ║           manifest vs a single naive query) and reports the overlap of
# ║           the two harvested paper sets.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Targeted-vs-naive baseline example for LAPPATO_MCB.

Runs LAPPATO_MCB twice on the SAME diagnostic CSVs, once with the
domain manifest (e.g. WDBC's 5 weakness-targeted entries) and once
with a single-entry naive manifest (a generic "<domain> machine
learning" query). Then computes set-precision / set-recall / overlap
between the two harvested sets, treating the targeted run as the
"reference" set.

This converts the qualitative claim ("targeted queries surface
different literature than naive queries") into a measurable artefact:
the Jaccard overlap of the two harvest sets, broken down by source.

The script is deliberately offline-friendly: pass --use-corpus to make
both arms search the local corpus (lappato_mcb.retrieval.corpus) instead of hitting the
network. This is the path used in CI / reproducibility runs where
network access is undesirable.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from lappato_mcb import LAPPATO_MCB
from lappato_mcb.engine.artefacts import iter_jsonl
from lappato_mcb.manifests import get as get_manifest
from lappato_mcb.manifests import naive_baseline_manifest
from lappato_mcb.retrieval.corpus import CorpusCache
from lappato_mcb.retrieval.fingerprint import TitleDeduper, normalise_title

# ******************************************************************************
# ** PATHS
# ** The repository root plays the host project: evidence and outputs live in
# ** <repo>/checkpoints.
# ******************************************************************************
ROOT = Path(__file__).resolve().parents[3]
CHECKPOINTS = ROOT / "checkpoints"


# ******************************************************************************
# ** ARMS
# ** One audit run per manifest, then set comparison of the harvested papers.
# ******************************************************************************
def _set_keys(rows: list[dict]) -> set[str]:
    """Stable per-paper key — id when available, else normalised title."""
    keys: set[str] = set()
    for r in rows:
        eid = (r.get("id") or "").strip()
        if eid:
            keys.add(eid)
        else:
            keys.add(normalise_title(r.get("title", "")))
    return keys


def _run_one_arm(arm_tag: str, manifest: list[dict], *, offline: bool,
                 max_cycles: int) -> Path:
    """Run ``max_cycles`` audit cycles synchronously for one arm.

    Returns:
        The papers JSONL written by the arm.
    """
    print(f"  arm={arm_tag}  manifest_entries={len(manifest)}  offline={offline}")
    auditor = LAPPATO_MCB(
        project_root=ROOT, manifest=manifest, run_tag=arm_tag, offline=offline,
    )
    for _ in range(max_cycles):
        auditor.run_once()
    return auditor.artefacts.papers_jsonl


def _comparison_report(targeted: list[dict], naive: list[dict]) -> dict:
    t_keys = _set_keys(targeted)
    n_keys = _set_keys(naive)
    inter = t_keys & n_keys
    union = t_keys | n_keys
    return {
        "n_targeted": len(t_keys),
        "n_naive": len(n_keys),
        "n_intersection": len(inter),
        "n_union": len(union),
        "jaccard": (len(inter) / len(union)) if union else 0.0,
        "targeted_only": len(t_keys - n_keys),
        "naive_only": len(n_keys - t_keys),
    }


# ******************************************************************************
# ** ENTRY POINT
# ******************************************************************************
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain", default="wdbc",
                   choices=["wdbc", "nlp", "timeseries"])
    p.add_argument("--use-corpus", action="store_true",
                   help="Run both arms in offline mode against checkpoints/corpus.jsonl.")
    p.add_argument("--cycles", type=int, default=2,
                   help="Number of cycles per arm (default 2).")
    args = p.parse_args()

    manifest, run_tag = get_manifest(args.domain)
    if args.use_corpus:
        n_corpus = len(CorpusCache(CHECKPOINTS / "corpus.jsonl"))
        if n_corpus == 0:
            print("⚠️  --use-corpus set but corpus.jsonl is empty. "
                  "Run a domain demo at least once online first.")
            return
        print(f"Using local corpus: {n_corpus} rows")

    # Targeted arm.
    targeted_path = _run_one_arm(
        f"{run_tag}_targeted", manifest,
        offline=args.use_corpus, max_cycles=args.cycles,
    )
    # Naive arm.
    naive_path = _run_one_arm(
        f"{run_tag}_naive", naive_baseline_manifest(run_tag),
        offline=args.use_corpus, max_cycles=args.cycles,
    )

    targeted = list(iter_jsonl(targeted_path))
    naive = list(iter_jsonl(naive_path))
    report = _comparison_report(targeted, naive)

    out_csv = CHECKPOINTS / f"{run_tag}_baseline_comparison.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        for k, v in report.items():
            w.writerow([k, v])

    # Trigram dedup overlap report — how many naive hits the
    # cross-source title dedup would have suppressed if both arms had
    # been run inside one LAPPATO_MCB. This re-uses the production
    # fingerprint module to keep semantics consistent.
    dedup = TitleDeduper()
    for r in targeted:
        dedup.seen_or_register(r.get("title", ""))
    naive_dups = sum(
        1 for r in naive
        if dedup.is_near_duplicate(r.get("title", ""))[0]
    )
    print()
    print(f"  targeted     : {report['n_targeted']:5d}")
    print(f"  naive        : {report['n_naive']:5d}")
    print(f"  ∩            : {report['n_intersection']:5d}")
    print(f"  Jaccard      : {report['jaccard']:.3f}")
    print(f"  targeted-only: {report['targeted_only']}")
    print(f"  naive-only   : {report['naive_only']}")
    print(f"  trigram-dedup naive hits ⊂ targeted: {naive_dups}")
    print(f"\n  written -> {out_csv}")


if __name__ == "__main__":
    main()
