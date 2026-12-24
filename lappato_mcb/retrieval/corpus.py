# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/retrieval/corpus.py
# ║ FUNCTION  Append-only local corpus of harvested papers (one JSON object per
# ║           line) with an in-memory inverted index ranked by Okapi BM25 (or
# ║           by distinct-token overlap, or hybrid with an embedding model), and
# ║           a gateway that lets an audit replay the corpus instead of the
# ║           network (ranked search, or the exact rows a request returned).
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter, OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..foundation.files import append_text
from ..foundation.tracing import span
from ..sources.gateway import FetchOutcome
from .fingerprint import normalise_title

if TYPE_CHECKING:  # pragma: no cover
    from ..semantic import SemanticScorer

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
        method: ``"bm25"``, ``"overlap"`` or ``"hybrid"`` (BM25 fused with
            embedding similarity when a scorer is given, else BM25).
        k1: BM25 term-frequency saturation.
        b: BM25 document-length normalisation (0 = none, 1 = full).
        rrf_k: Constant of the reciprocal rank fusion of the hybrid ranking.
    """

    method: str = "bm25"
    k1: float = 1.2
    b: float = 0.75
    rrf_k: int = 60

    @classmethod
    def from_settings(cls, settings: Any, rrf_k: int = 60) -> Ranking:
        """Build from a ``[corpus]`` section."""
        return cls(settings.ranking, settings.bm25_k1, settings.bm25_b, rrf_k)


# ******************************************************************************
# ** CORPUS STORE
# ** Rows are loaded once; each row's term frequencies are indexed
# ** (token -> [(row id, tf)]), so a search touches only rows sharing a token
# ** with the query. Before each search the file is checked (one stat):
# ** lines appended by another writer are read incrementally; a file that
# ** shrank or was replaced is reloaded.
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
        self._inode: int | None = None
        self._offset = 0  # bytes of the file already indexed
        self._vectors: dict[str, list] = {}  # model sha -> embedding per row (hybrid ranking)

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
            up_to_date = self._rows is not None and self._file_state() == (self._inode, self._offset)
            append_text(self._path, text)
            if up_to_date:  # nobody else wrote in between: index the rows without re-reading
                for paper in papers:
                    self._add(json.loads(json.dumps(paper, ensure_ascii=False)))
                self._inode, self._offset = self._file_state()

    def __len__(self) -> int:
        return len(self._load())

    def search(self, query: str, k: int = 5, *, source: str | None = None,
               scorer: SemanticScorer | None = None) -> list[dict]:
        """Return up to ``k`` rows ranked for ``query``.

        Args:
            query: Free text.
            k: Maximum number of rows.
            source: Keep only rows whose ``source`` equals this name.
            scorer: With the ``hybrid`` ranking, the embedding model: the BM25
                ranking and the similarity ranking of the rows are fused by
                reciprocal rank fusion, so rows without a shared word can rank.

        Returns:
            Matching rows, best first (the stored dicts; do not mutate them).
        """
        wanted = corpus_tokens(query)
        hybrid = scorer is not None and self._ranking.method == "hybrid"
        if (not wanted and not hybrid) or k <= 0:
            return []
        with span("corpus.search", hybrid=hybrid) as trace:
            with self._lock:
                rows = self._load()
                scores = self._score(wanted, len(rows)) if wanted else {}
                if source is not None:
                    scores = {i: v for i, v in scores.items() if rows[i].get("source") == source}
                ranked = sorted(scores, key=lambda i: (-scores[i], -_year(rows[i]), i))
                if hybrid:
                    ranked = self._fuse(query, ranked, rows, source, scorer)
            trace.update(n_rows=len(rows), n_candidates=len(ranked))
            return [rows[i] for i in ranked[:k]]

    def replay(self, query: str, k: int = 5, *, source: str) -> list[dict]:
        """Rows recorded for exactly this ``(source, query)`` request, in file order."""
        with self._lock:
            rows = self._load()
            found = [r for r in rows if r.get("source") == source and r.get("query") == query]
        return found[:k] if k > 0 else []

    def _fuse(self, query: str, lexical: list[int], rows: list[dict], source: str | None,
              scorer: SemanticScorer) -> list[int]:
        """Reciprocal rank fusion of the lexical ranking and the similarity ranking."""
        from ..semantic import paper_text

        vectors = self._vectors.setdefault(scorer.embedder.model_sha, [])
        while len(vectors) < len(rows):
            vectors.append(None)
        target = scorer.vector(query)
        similarity: dict[int, float] = {}
        for i, row in enumerate(rows):
            if source is not None and row.get("source") != source:
                continue
            if vectors[i] is None:
                vectors[i] = scorer.embedder.embed_one(paper_text(row))
            similarity[i] = sum(a * b for a, b in zip(target, vectors[i]))
        semantic = sorted(similarity, key=lambda i: (-similarity[i], -_year(rows[i]), i))
        k = self._ranking.rrf_k
        fused: dict[int, float] = {}
        for ranking in (lexical, semantic):
            for rank, i in enumerate(ranking, start=1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (k + rank)
        return sorted(fused, key=lambda i: (-fused[i], -_year(rows[i]), i))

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
            inode, size = self._file_state()
            if self._rows is not None and inode == self._inode and size >= self._offset:
                if size > self._offset:
                    self._read_from(self._offset)
                return self._rows
            self._rows, self._index, self._lengths, self._total_length = [], {}, [], 0
            self._inode, self._offset = inode, 0
            self._vectors = {}
            self._read_from(0)
            return self._rows

    def _file_state(self) -> tuple[int | None, int]:
        try:
            st = self._path.stat()
        except FileNotFoundError:
            return None, 0
        return st.st_ino, st.st_size

    def _read_from(self, offset: int) -> None:
        """Index the lines after ``offset``.

        An unterminated last line is indexed when it is complete JSON; a
        truncated one (a write in progress) is left for the next check.
        """
        if not self._path.exists():
            return
        with self._path.open("rb") as fh:
            fh.seek(offset)
            data = fh.read()
        end = data.rfind(b"\n") + 1
        lines = data[:end].decode("utf-8", errors="replace").splitlines()
        tail = data[end:].decode("utf-8", errors="replace")
        if tail.strip() and _parse(tail) is not None:
            lines.append(tail)
            end = len(data)
        for line in lines:
            row = _parse(line)
            if row is not None:
                self._add(row)
        self._offset = offset + end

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


# ******************************************************************************
# ** SHARED CORPORA
# ** Offline searches from the CLI, the MCP server and the GUI reuse one
# ** index per (file, ranking) instead of re-reading the corpus on every call.
# ******************************************************************************
_SHARED_CORPORA: OrderedDict[tuple[str, Ranking], CorpusCache] = OrderedDict()
_SHARED_LOCK = threading.Lock()
_SHARED_MAX = 8


def shared_corpus(corpus_path: Path, ranking: Ranking | None = None) -> CorpusCache:
    """The process-wide :class:`CorpusCache` of ``corpus_path`` (at most 8 kept)."""
    key = (str(Path(corpus_path).resolve()), ranking or Ranking())
    with _SHARED_LOCK:
        cache = _SHARED_CORPORA.get(key)
        if cache is None:
            cache = _SHARED_CORPORA[key] = CorpusCache(Path(corpus_path), key[1])
            while len(_SHARED_CORPORA) > _SHARED_MAX:
                _SHARED_CORPORA.popitem(last=False)
        _SHARED_CORPORA.move_to_end(key)
        return cache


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
        exact_sources: Sources replayed exactly (``replay = "exact"``): a
            request gets the rows recorded for the same source and text.
        scorer: Embedding model for the ``hybrid`` corpus ranking.
    """

    offline = True

    def __init__(self, cache: CorpusCache, search_k: int, *, exact_sources: Iterable[str] = (),
                 scorer: SemanticScorer | None = None):
        self._cache = cache
        self._k = search_k
        self._exact = frozenset(exact_sources)
        self._scorer = scorer

    def lane(self, source: str) -> str:
        return "corpus"

    def delay(self, source: str) -> float:
        return 0.0

    async def fetch(self, source: str, query: str, max_results: int) -> FetchOutcome:
        if source in self._exact:
            rows = self._cache.replay(query, k=max_results, source=source)
        else:
            rows = self._cache.search(query, k=min(self._k, max_results), source=source,
                                      scorer=self._scorer)
        return FetchOutcome(source, query, [dict(r) for r in rows])


__all__ = [
    "CorpusCache",
    "CorpusGateway",
    "Ranking",
    "corpus_tokens",
    "merge_jsonl_into_corpus",
    "shared_corpus",
    "token_counts",
]
