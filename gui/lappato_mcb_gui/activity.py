# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    gui/lappato_mcb_gui/activity.py
# ║ FUNCTION  In-memory activity feed: library log records (including the
# ║           latency spans of every operation) numbered for incremental polling.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import itertools
import logging
import threading
from collections import deque
from typing import Any

from lappato_mcb.foundation.structured_logging import record_fields


class ActivityFeed(logging.Handler):
    """Keep the last ``capacity`` records with an increasing ``seq`` number.

    Args:
        capacity: Records retained.
        level: Lowest level retained.
    """

    def __init__(self, capacity: int, level: str = "INFO"):
        super().__init__(level=level)
        self._records: deque[dict[str, Any]] = deque(maxlen=capacity)
        self._seq = itertools.count(1)
        self._guard = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        row = record_fields(record)
        with self._guard:
            row["seq"] = next(self._seq)
            self._records.append(row)

    def since(self, after: int = 0, limit: int = 200) -> list[dict[str, Any]]:
        """Records with ``seq > after``, oldest first, at most ``limit``."""
        with self._guard:
            rows = [r for r in self._records if r["seq"] > after]
        return rows[-limit:] if limit > 0 else rows
