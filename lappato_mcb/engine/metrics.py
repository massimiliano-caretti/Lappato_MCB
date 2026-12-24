# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/engine/metrics.py
# ║ FUNCTION  Per-cycle self-measurement (queries, raw hits and errors per
# ║           source, deduplication, papers kept, wall time, time to first
# ║           paper) and the append-only meta-log CSV that stores it.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import csv
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ******************************************************************************
# ** COLUMNS
# ** Per-source columns are derived from the configured source names, in the
# ** order of the configuration: n_<name>_hits_raw, then n_<name>_errors.
# ******************************************************************************


def hits_column(source: str) -> str:
    """Meta-log column counting raw hits of ``source``."""
    return f"n_{source.lower()}_hits_raw"


def errors_column(source: str) -> str:
    """Meta-log column counting failed requests of ``source``."""
    return f"n_{source.lower()}_errors"


def meta_log_columns(sources: Sequence[str]) -> list[str]:
    """Full meta-log header for the given source names."""
    return [
        "cycle", "ts_started_iso", "wall_seconds",
        "n_active_weaknesses", "n_queries_executed",
        *(hits_column(s) for s in sources),
        *(errors_column(s) for s in sources),
        "n_id_dedup_blocked", "n_fp_dedup_blocked", "n_retracted_blocked",
        "n_off_query_blocked", "n_papers_kept", "first_paper_seconds",
        "n_expansion_requests", "n_expansion_kept", "n_credits_used", "credits_remaining",
    ]


# ******************************************************************************
# ** CYCLE COUNTERS
# ******************************************************************************


@dataclass
class CycleMetrics:
    """Counters incremented while one cycle runs.

    Attributes:
        cycle: Cycle number (1-based).
        ts_started_iso: Start time, ISO 8601.
        hits_raw: Source -> hits received before deduplication.
        errors: Source -> requests that failed after every retry.
    """

    cycle: int
    ts_started_iso: str
    hits_raw: dict[str, int] = field(default_factory=dict)
    errors: dict[str, int] = field(default_factory=dict)
    n_active_weaknesses: int = 0
    n_queries_executed: int = 0
    n_id_dedup_blocked: int = 0
    n_fp_dedup_blocked: int = 0
    n_retracted_blocked: int = 0
    n_off_query_blocked: int = 0
    n_papers_kept: int = 0
    first_paper_seconds: float | None = None
    n_expansion_requests: int = 0
    n_expansion_kept: int = 0
    n_credits_used: int = 0
    credits_remaining: int | None = None
    _t0: float = field(default_factory=time.monotonic, repr=False)

    def add_source_hits(self, source: str, n: int) -> None:
        """Add ``n`` raw hits for ``source``."""
        self.hits_raw[source] = self.hits_raw.get(source, 0) + int(n)

    def add_source_error(self, source: str, n: int = 1) -> None:
        """Count a request of ``source`` that failed after all retries."""
        self.errors[source] = self.errors.get(source, 0) + int(n)

    def add_credits(self, credits: int, remaining: int | None) -> None:
        """Add the credits one request was charged; keep the smallest budget left reported."""
        self.n_credits_used += int(credits or 0)
        if remaining is not None:
            self.credits_remaining = (remaining if self.credits_remaining is None
                                      else min(self.credits_remaining, remaining))

    def mark_first_paper(self) -> None:
        """Record the latency to the first kept paper (first call only)."""
        if self.first_paper_seconds is None:
            self.first_paper_seconds = round(time.monotonic() - self._t0, 3)

    def finalise(self) -> dict[str, Any]:
        """Return the row to append (wall time measured now)."""
        row: dict[str, Any] = {
            "cycle": self.cycle,
            "ts_started_iso": self.ts_started_iso,
            "wall_seconds": round(time.monotonic() - self._t0, 3),
            "n_active_weaknesses": self.n_active_weaknesses,
            "n_queries_executed": self.n_queries_executed,
            "n_id_dedup_blocked": self.n_id_dedup_blocked,
            "n_fp_dedup_blocked": self.n_fp_dedup_blocked,
            "n_retracted_blocked": self.n_retracted_blocked,
            "n_off_query_blocked": self.n_off_query_blocked,
            "n_papers_kept": self.n_papers_kept,
            "first_paper_seconds": "" if self.first_paper_seconds is None else self.first_paper_seconds,
            "n_expansion_requests": self.n_expansion_requests,
            "n_expansion_kept": self.n_expansion_kept,
            "n_credits_used": self.n_credits_used,
            "credits_remaining": "" if self.credits_remaining is None else self.credits_remaining,
        }
        row.update({hits_column(s): n for s, n in self.hits_raw.items()})
        row.update({errors_column(s): n for s, n in self.errors.items()})
        return row


# ******************************************************************************
# ** META-LOG WRITER
# ******************************************************************************


class MetaLogWriter:
    """Append-only, thread-safe writer of ``<run_tag>_lappato_mcb_meta.csv``.

    The header is written once. When a file created earlier (other sources,
    older version) lacks some of the current columns, it is rewritten once
    with those columns added at the end, empty in its old rows; columns it
    has and the current version does not are kept, 0 in new rows.

    Args:
        csv_path: Target file.
        sources: Source names that define the per-source columns.
    """

    def __init__(self, csv_path: Path, sources: Sequence[str]):
        self._path = Path(csv_path)
        self._columns = meta_log_columns(sources)
        self._lock = threading.Lock()

    def append(self, row: dict[str, Any]) -> None:
        """Append one cycle row."""
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            columns = self._existing_header() or self._columns
            missing = [c for c in self._columns if c not in columns]
            if missing:
                columns = self._widen(columns, missing)
            new_file = not self._path.exists() or self._path.stat().st_size == 0
            with self._path.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore", restval=0)
                if new_file:
                    writer.writeheader()
                writer.writerow(row)

    def _widen(self, columns: list[str], missing: list[str]) -> list[str]:
        """Rewrite the file with ``missing`` columns appended (atomic replace)."""
        widened = [*columns, *missing]
        with self._path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        tmp = self._path.with_name(self._path.name + ".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=widened, extrasaction="ignore", restval="")
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(self._path)
        return widened

    def _existing_header(self) -> list[str] | None:
        if not self._path.exists() or self._path.stat().st_size == 0:
            return None
        with self._path.open(newline="", encoding="utf-8") as fh:
            return next(csv.reader(fh), None)


__all__ = ["CycleMetrics", "MetaLogWriter", "errors_column", "hits_column", "meta_log_columns"]
