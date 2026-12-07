# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/retrieval/corpus.py
# ║ FUNCTION  Append-only local corpus of harvested papers (one JSON object per
# ║           line) with an in-memory inverted index for offline search, and a
# ║           gateway that lets an audit replay the corpus instead of the network.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json
import re
import threading
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..foundation.tracing import span
from ..sources.gateway import FetchOutcome
from .fingerprint import normalise_title

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9-]{2,}")


def corpus_tokens(text: str) -> set[str]:
    """Distinct lower-case tokens of at least three characters."""
    if not text:
        return set()
    return {m.group(0) for m in _TOKEN_RE.finditer(normalise_title(text))}


# ******************************************************************************
# ** CORPUS STORE
# ** Rows are loaded once; each row's tokens are indexed (token -> row ids), so
# ** a search touches only rows sharing a token with the query. Ranking is the
# ** same as a full scan: distinct query tokens matched, then year, then order.
# ******************************************************************************


class CorpusCache:
    """Append-only JSONL corpus with offline search.

    Args:
        corpus_path: The ``corpus.jsonl`` file (created on first write).
    """

    def __init__(self, corpus_path: Path):
        self._path = Path(corpus_path)
        self._lock = threading.RLock()
        self._rows: list[dict] | None = None
        self._index: dict[str, list[int]] = {}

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
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(text)
            if self._rows is not None:
                for paper in papers:
                    self._add(paper)

    def __len__(self) -> int:
        return len(self._load())

    def search(self, query: str, k: int = 5) -> list[dict]:
        """Return up to ``k`` rows ranked by distinct query tokens matched.

        Ties are broken by year (newest first), then by file order.

        Args:
            query: Free text.
            k: Maximum number of rows.

        Returns:
            Matching rows, best first (the stored dicts; do not mutate them).
        """
        wanted = corpus_tokens(query)
        if not wanted or k <= 0:
            return []
        with span("corpus.search") as trace:
            rows = self._load()
            matches: Counter[int] = Counter()
            for token in wanted:
                matches.update(self._index.get(token, ()))
            ranked = sorted(matches, key=lambda i: (-matches[i], -_year(rows[i]), i))
            trace.update(n_rows=len(rows), n_candidates=len(matches))
            return [rows[i] for i in ranked[:k]]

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
            self._rows, self._index = [], {}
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
        haystack = f"{row.get('title', '') or ''} {row.get('abstract', '') or ''}"
        for token in corpus_tokens(haystack):
            self._index.setdefault(token, []).append(position)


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
        search_k: Corpus rows considered per request before the source filter.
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
        hits = [dict(r) for r in self._cache.search(query, k=self._k) if r.get("source") == source]
        return FetchOutcome(source, query, hits[:max_results])


__all__ = ["CorpusCache", "CorpusGateway", "corpus_tokens", "merge_jsonl_into_corpus"]
