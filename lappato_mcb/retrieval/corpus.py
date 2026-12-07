# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/retrieval/corpus.py
# ║ FUNCTION  Append-only local corpus of harvested papers (one JSON object per
# ║           line) with an in-memory inverted index ranked by Okapi BM25 (or
# ║           by distinct-token overlap), and a gateway that lets an audit
# ║           replay the corpus instead of the network.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..foundation.files import append_text
from ..foundation.tracing import span
from ..sources.gateway import FetchOutcome
from .fingerprint import normalise_title

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9-]{2,}")


def corpus_tokens(text: str) -> set[str]:
    """Distinct lower-case tokens of at least three characters."""
    return set(token_counts(text))


def token_counts(text: str) -> Counter[str]:
    """Term frequencies of the lower-case tokens of at least three characters."""
    if not text:
        return Counter()
    return Counter(m.group(0) for m in _TOKEN_RE.finditer(normalise_title(text)))


# ******************************************************************************
# ** RANKING
# ** Okapi BM25 (Robertson & Zaragoza, 2009) with the non-negative IDF used by
# ** Lucene, log(1 + (N - df + 0.5) / (df + 0.5)); or the distinct-token overlap
# ** count of version 2.0. Ties: year (newest first), then file order.
# ******************************************************************************
@dataclass(frozen=True)
class Ranking:
    """How corpus rows are ranked for a query.

    Attributes:
        method: ``"bm25"`` or ``"overlap"``.
        k1: BM25 term-frequency saturation.
        b: BM25 document-length normalisation (0 = none, 1 = full).
    """

    method: str = "bm25"
    k1: float = 1.2
    b: float = 0.75

    @classmethod
    def from_settings(cls, settings: Any) -> Ranking:
        """Build from a ``[corpus]`` section."""
        return cls(settings.ranking, settings.bm25_k1, settings.bm25_b)


# ******************************************************************************
# ** CORPUS STORE
# ** Rows are loaded once; each row's term frequencies are indexed
# ** (token -> [(row id, tf)]), so a search touches only rows sharing a token
# ** with the query.
# ******************************************************************************


class CorpusCache:
    """Append-only JSONL corpus with offline search.

    Args:
        corpus_path: The ``corpus.jsonl`` file (created on first write).
        ranking: Ranking function; BM25 with k1 = 1.2, b = 0.75 by default.
    """

    def __init__(self, corpus_path: Path, ranking: Ranking | None = None):
        self._path = Path(corpus_path)
        self._ranking = ranking or Ranking()
        self._lock = threading.RLock()
        self._rows: list[dict] | None = None
        self._index: dict[str, list[tuple[int, int]]] = {}
        self._lengths: list[int] = []
        self._total_length = 0

    @property
    def path(self) -> Path:
        """Location of the corpus file."""
        return self._path

    def record(self, paper: dict) -> None:
        """Append one paper row to the file (and to the index, if loaded).

        Args:
            paper: Record with at least ``id``, ``title``, ``abstract``; extra
                keys are stored verbatim. No deduplication is done here.
        """
        self.record_many([paper])

    def record_many(self, papers: list[dict]) -> None:
        """Append several rows with a single write."""
        if not papers:
            return
        text = "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in papers)
        with self._lock:
            append_text(self._path, text)
            if self._rows is not None:
                for paper in papers:
                    self._add(paper)

    def __len__(self) -> int:
        return len(self._load())

    def search(self, query: str, k: int = 5, *, source: str | None = None) -> list[dict]:
        """Return up to ``k`` rows ranked for ``query``.

        Args:
            query: Free text.
            k: Maximum number of rows.
            source: Keep only rows whose ``source`` equals this name.

        Returns:
            Matching rows, best first (the stored dicts; do not mutate them).
        """
        wanted = corpus_tokens(query)
        if not wanted or k <= 0:
            return []
        with span("corpus.search") as trace:
            with self._lock:
                rows = self._load()
                scores = self._score(wanted, len(rows))
            if source is not None:
                scores = {i: v for i, v in scores.items() if rows[i].get("source") == source}
            ranked = sorted(scores, key=lambda i: (-scores[i], -_year(rows[i]), i))
            trace.update(n_rows=len(rows), n_candidates=len(scores))
            return [rows[i] for i in ranked[:k]]

    def _score(self, wanted: set[str], n_rows: int) -> dict[int, float]:
        index = self._index
        if self._ranking.method == "overlap":
            counts: Counter[int] = Counter()
            for token in wanted:
                counts.update(i for i, _ in index.get(token, ()))
            return dict(counts)
        k1, b = self._ranking.k1, self._ranking.b
        average = (self._total_length / n_rows) if n_rows else 0.0
        lengths = self._lengths
        scores: dict[int, float] = {}
        for token in wanted:
            postings = index.get(token)
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1.0 + (n_rows - df + 0.5) / (df + 0.5))
            for i, tf in postings:
                norm = k1 * (1.0 - b + b * lengths[i] / average) if average else k1
                scores[i] = scores.get(i, 0.0) + idf * tf * (k1 + 1.0) / (tf + norm)
        return scores

    @property
    def stats(self) -> dict[str, Any]:
        """Corpus size and rows per source."""
        rows = self._load()
        return {
            "corpus_path": str(self._path),
            "n_rows": len(rows),
            "by_source": dict(Counter(r.get("source", "?") for r in rows)),
        }

    def _load(self) -> list[dict]:
        with self._lock:
            if self._rows is not None:
                return self._rows
            self._rows, self._index, self._lengths, self._total_length = [], {}, [], 0
            if self._path.exists():
                with self._path.open(encoding="utf-8") as fh:
                    for line in fh:
                        row = _parse(line)
                        if row is not None:
                            self._add(row)
            return self._rows

    def _add(self, row: dict) -> None:
        assert self._rows is not None
        position = len(self._rows)
        self._rows.append(row)
        counts = token_counts(f"{row.get('title', '') or ''} {row.get('abstract', '') or ''}")
        length = sum(counts.values())
        self._lengths.append(length)
        self._total_length += length
        for token, tf in counts.items():
            self._index.setdefault(token, []).append((position, tf))


def _parse(line: str) -> dict | None:
    line = line.strip()
    if not line:
        return None
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return None
    return row if isinstance(row, dict) else None


def _year(row: dict) -> int:
    try:
        return int(str(row.get("year", "0")) or "0")
    except ValueError:
        return 0


def merge_jsonl_into_corpus(jsonl_paths: Iterable[Path], corpus_path: Path) -> int:
    """Append every row of past ``*_papers.jsonl`` files to a corpus.

    Args:
        jsonl_paths: Paper files written by earlier audits.
        corpus_path: Corpus to extend.

    Returns:
        Number of rows appended (no deduplication).
    """
    cache = CorpusCache(corpus_path)
    added = 0
    for path in map(Path, jsonl_paths):
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                row = _parse(line)
                if row is not None:
                    cache.record(row)
                    added += 1
    return added


# ******************************************************************************
# ** OFFLINE GATEWAY
# ** Same interface as sources.OnlineGateway; answers from the corpus.
# ******************************************************************************


class CorpusGateway:
    """Answer (source, query) requests from a local corpus.

    Args:
        cache: The corpus.
        search_k: Corpus rows returned per (source, query) request, at most.
    """

    offline = True

    def __init__(self, cache: CorpusCache, search_k: int):
        self._cache = cache
        self._k = search_k

    def lane(self, source: str) -> str:
        return "corpus"

    def delay(self, source: str) -> float:
        return 0.0

    async def fetch(self, source: str, query: str, max_results: int) -> FetchOutcome:
        rows = self._cache.search(query, k=min(self._k, max_results), source=source)
        return FetchOutcome(source, query, [dict(r) for r in rows])


__all__ = [
    "CorpusCache",
    "CorpusGateway",
    "Ranking",
    "corpus_tokens",
    "merge_jsonl_into_corpus",
    "token_counts",
]
