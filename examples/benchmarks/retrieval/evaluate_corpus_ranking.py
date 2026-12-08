# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    examples/benchmarks/retrieval/evaluate_corpus_ranking.py
# ║ FUNCTION  Retrieval quality and speed of the offline corpus ranking (BM25
# ║           vs distinct-token overlap) and of title deduplication (indexed
# ║           vs the linear scan of 2.0, same decisions required), on the
# ║           public BEIR SciFact test collection (5,183 abstracts, 300 test
# ║           queries with relevance judgements).
# ╚═════════════════════════════════════════════════════════════════════════════
"""Evaluate CorpusCache ranking on BEIR SciFact.

Usage:
    python examples/benchmarks/retrieval/evaluate_corpus_ranking.py [--data-dir DIR]

The collection is downloaded once (2.8 MB) from the BEIR distribution
server into ``--data-dir`` (default ``~/.cache/lappato_mcb/beir``); it is not
part of this repository. SciFact: Wadden et al., "Fact or Fiction: Verifying
Scientific Claims", EMNLP 2020 (CC BY-NC 2.0); BEIR: Thakur et al., NeurIPS
2021 Datasets and Benchmarks.

Metrics: nDCG@10 (binary gains, log2 discount, ideal DCG from all relevant
documents) and Recall@100, averaged over the test queries; median and p95
search latency; corpus load time. The same tokeniser serves both rankings,
so the comparison isolates the ranking function.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

from lappato_mcb.retrieval.corpus import CorpusCache, Ranking
from lappato_mcb.retrieval.fingerprint import TitleDeduper, jaccard, trigrams

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"


# ******************************************************************************
# ** DATA
# ******************************************************************************
def fetch(data_dir: Path) -> Path:
    """Download and unpack SciFact once; return its folder."""
    folder = data_dir / "scifact"
    if (folder / "corpus.jsonl").exists():
        return folder
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "scifact.zip"
    request = urllib.request.Request(URL, headers={"User-Agent": "lappato_mcb-benchmark"})
    with urllib.request.urlopen(request, timeout=120) as response:
        archive.write_bytes(response.read())
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():  # refuse absolute paths and parent references
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError(f"unsafe member in archive: {name}")
        zf.extractall(data_dir)
    return folder


def load(folder: Path) -> tuple[list[dict], dict[str, str], dict[str, set[str]]]:
    docs = [json.loads(line) for line in (folder / "corpus.jsonl").open(encoding="utf-8")]
    queries = {q["_id"]: q["text"] for q in map(json.loads, (folder / "queries.jsonl").open(encoding="utf-8"))}
    qrels: dict[str, set[str]] = {}
    with (folder / "qrels" / "test.tsv").open(encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            qid, did, score = line.rstrip("\n").split("\t")
            if int(score) > 0:
                qrels.setdefault(qid, set()).add(did)
    return docs, queries, qrels


# ******************************************************************************
# ** METRICS
# ******************************************************************************
def ndcg_at(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / ideal if ideal else 0.0


def recall_at(ranked: list[str], relevant: set[str], k: int = 100) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def evaluate(corpus_file: Path, ranking: Ranking, queries: dict, qrels: dict) -> dict:
    cache = CorpusCache(corpus_file, ranking)
    started = time.perf_counter()
    n_rows = len(cache)
    load_s = time.perf_counter() - started
    ndcg, recall, latency = [], [], []
    for qid, relevant in qrels.items():
        t0 = time.perf_counter()
        rows = cache.search(queries[qid], k=100)
        latency.append((time.perf_counter() - t0) * 1000)
        ranked = [r["id"] for r in rows]
        ndcg.append(ndcg_at(ranked, relevant))
        recall.append(recall_at(ranked, relevant))
    latency.sort()
    return {
        "ranking": ranking.method,
        "n_rows": n_rows,
        "n_queries": len(qrels),
        "ndcg@10": round(statistics.fmean(ndcg), 4),
        "recall@100": round(statistics.fmean(recall), 4),
        "search_ms_median": round(statistics.median(latency), 3),
        "search_ms_p95": round(latency[int(0.95 * (len(latency) - 1))], 3),
        "load_s": round(load_s, 3),
    }


class LinearScanDeduper:
    """The title deduplication of 2.0: every new title against every kept one."""

    def __init__(self, tau: float):
        self.tau, self.kept = tau, []

    def seen_or_register(self, title: str) -> tuple[bool, float, str]:
        fp = trigrams(title)
        if not fp:
            return False, 0.0, ""
        best, match = 0.0, ""
        for ref_title, ref_fp in self.kept:
            sim = jaccard(fp, ref_fp)
            if sim > best:
                best, match = sim, ref_title
                if sim >= 1.0:
                    break
        if best >= self.tau:
            return True, best, match
        self.kept.append((title, fp))
        return False, best, ""


def dedup_timing(titles: list[str], tau: float = 0.8) -> dict:
    """Time both deduplicators on the same title stream and compare their answers."""
    out, answers = {"n_titles": len(titles)}, {}
    for name, deduper in (("indexed", TitleDeduper(tau=tau)), ("linear_scan_2_0", LinearScanDeduper(tau))):
        started = time.perf_counter()
        answers[name] = [deduper.seen_or_register(t) for t in titles]
        out[f"{name}_seconds"] = round(time.perf_counter() - started, 3)
    out["duplicates_blocked"] = sum(1 for dup, _, _ in answers["indexed"] if dup)
    out["identical_answers"] = all(
        a[0] == b[0] and abs(a[1] - b[1]) < 1e-12 and a[2] == b[2]
        for a, b in zip(answers["indexed"], answers["linear_scan_2_0"]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path.home() / ".cache" / "lappato_mcb" / "beir")
    args = parser.parse_args()
    docs, queries, qrels = load(fetch(args.data_dir))
    with tempfile.TemporaryDirectory() as tmp:
        corpus_file = Path(tmp) / "corpus.jsonl"
        with corpus_file.open("w", encoding="utf-8") as fh:
            for doc in docs:
                fh.write(json.dumps({"id": doc["_id"], "title": doc.get("title", ""),
                                     "abstract": doc.get("text", ""), "source": "scifact"}) + "\n")
        results = [evaluate(corpus_file, Ranking(method), queries, qrels) for method in ("overlap", "bm25")]
    print(json.dumps({"collection": "BEIR SciFact (test split)", "rankings": results,
                      "title_dedup": dedup_timing([d.get("title", "") for d in docs])}, indent=2))


if __name__ == "__main__":
    main()
