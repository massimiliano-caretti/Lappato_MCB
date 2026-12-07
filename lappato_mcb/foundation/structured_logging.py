# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/foundation/structured_logging.py
# ║ FUNCTION  Centralised, structured (JSON) logging. Records are handed to a
# ║           background thread through a queue, so emitting a log line never
# ║           blocks on I/O. The library stays silent until configured.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import atexit
import json
import logging
import logging.handlers
import queue
import sys
import threading
from collections import deque
from datetime import UTC, datetime
from typing import Any

from .settings import LoggingSettings, get_settings

ROOT_LOGGER = "lappato_mcb"
# Attributes every LogRecord has; anything else was passed through `extra=`.
_STANDARD_ATTRS = frozenset(vars(logging.makeLogRecord({}))) | {"message", "asctime"}

logging.getLogger(ROOT_LOGGER).addHandler(logging.NullHandler())


def get_logger(name: str) -> logging.Logger:
    """Return a logger in the ``lappato_mcb`` hierarchy.

    Args:
        name: Dotted component name, e.g. ``"engine.auditor"``.

    Returns:
        ``logging.getLogger("lappato_mcb.<name>")``.
    """
    return logging.getLogger(f"{ROOT_LOGGER}.{name}" if name else ROOT_LOGGER)


# ******************************************************************************
# ** FORMATTERS
# ** One JSON object per line: timestamp, level, logger, message and every
# ** structured field passed with `extra=`; or a compact human-readable line.
# ******************************************************************************


def record_fields(record: logging.LogRecord) -> dict[str, Any]:
    """Return the structured content of a record as a JSON-ready dict."""
    out: dict[str, Any] = {
        "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
        "level": record.levelname,
        "logger": record.name,
        "message": record.getMessage(),
    }
    for key, value in vars(record).items():
        if key not in _STANDARD_ATTRS and not key.startswith("_"):
            out[key] = value
    if record.exc_info and record.exc_info[0] is not None:
        out["exception"] = logging.Formatter().formatException(record.exc_info)
    return out


class JsonFormatter(logging.Formatter):
    """Format each record as one line of JSON."""

    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(record_fields(record), ensure_ascii=False, default=str)


class TextFormatter(logging.Formatter):
    """Format each record as ``time level logger message key=value ...``."""

    def format(self, record: logging.LogRecord) -> str:
        data = record_fields(record)
        head = f"{data.pop('ts')} {data.pop('level'):<7} {data.pop('logger')} {data.pop('message')}"
        tail = " ".join(f"{k}={v}" for k, v in data.items() if k != "exception")
        text = f"{head} {tail}".rstrip()
        return f"{text}\n{data['exception']}" if "exception" in data else text


# ******************************************************************************
# ** IN-MEMORY BUFFER
# ** Keeps the most recent records as dicts, for adapters that display
# ** activity (the web GUI) without parsing log files.
# ******************************************************************************


class RingBufferHandler(logging.Handler):
    """Keep the last ``capacity`` records as structured dicts.

    Args:
        capacity: Number of records retained.
    """

    def __init__(self, capacity: int = 500):
        super().__init__()
        self._records: deque[dict[str, Any]] = deque(maxlen=capacity)
        self._lock_records = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        fields = record_fields(record)
        with self._lock_records:
            self._records.append(fields)

    def snapshot(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Return up to ``limit`` most recent records, oldest first."""
        with self._lock_records:
            items = list(self._records)
        return items[-limit:] if limit else items


# ******************************************************************************
# ** NON-BLOCKING HAND-OFF
# ** The emitting thread only snapshots the record into a queue; formatting
# ** and writing happen on the listener thread.
# ******************************************************************************


class _StructuredQueueHandler(logging.handlers.QueueHandler):
    """QueueHandler that keeps structured fields and the traceback separate."""

    def prepare(self, record: logging.LogRecord) -> logging.LogRecord:
        prepared = logging.makeLogRecord(vars(record))
        prepared.msg = record.getMessage()
        prepared.args = None
        if record.exc_info and record.exc_info[0] is not None:
            prepared.exception = logging.Formatter().formatException(record.exc_info)
        prepared.exc_info = None
        prepared.exc_text = None
        return prepared


# ******************************************************************************
# ** CONFIGURATION
# ** Attach a QueueHandler to the `lappato_mcb` logger; a QueueListener thread
# ** formats and writes. Idempotent: calling it again replaces the previous setup.
# ******************************************************************************

_LISTENER: logging.handlers.QueueListener | None = None
_QUEUE_HANDLER: logging.Handler | None = None
_CONFIG_LOCK = threading.Lock()


def configure_logging(
    settings: LoggingSettings | None = None,
    *,
    extra_handlers: tuple[logging.Handler, ...] = (),
) -> logging.Logger:
    """Route ``lappato_mcb`` logs to the destination named in the settings.

    Args:
        settings: Logging section; defaults to ``get_settings().logging``.
        extra_handlers: Additional handlers fed by the same queue (for example
            a :class:`RingBufferHandler`). A handler with its own level (e.g.
            INFO to collect latency spans) receives records down to that level
            while the main destination keeps ``settings.level``.

    Returns:
        The configured ``lappato_mcb`` root logger.
    """
    global _LISTENER, _QUEUE_HANDLER
    cfg = settings or get_settings().logging
    root = logging.getLogger(ROOT_LOGGER)
    with _CONFIG_LOCK:
        _shutdown_locked(root)
        formatter = JsonFormatter() if cfg.format == "json" else TextFormatter()
        if cfg.destination == "file" and cfg.file:
            sink: logging.Handler = logging.FileHandler(cfg.file, encoding="utf-8")
        else:
            sink = logging.StreamHandler(sys.stderr)
        sink.setFormatter(formatter)
        sink.setLevel(cfg.level.upper())
        records: queue.SimpleQueue = queue.SimpleQueue()
        _QUEUE_HANDLER = _StructuredQueueHandler(records)
        _LISTENER = logging.handlers.QueueListener(
            records, sink, *extra_handlers, respect_handler_level=True
        )
        root.addHandler(_QUEUE_HANDLER)
        levels = [sink.level, *(h.level for h in extra_handlers if h.level > logging.NOTSET)]
        root.setLevel(min(levels))
        root.propagate = False  # our handler owns these records; no duplicates via the root logger
        _LISTENER.start()
    return root


def shutdown_logging() -> None:
    """Flush pending records and detach the handlers installed by configure_logging."""
    with _CONFIG_LOCK:
        _shutdown_locked(logging.getLogger(ROOT_LOGGER))


def _shutdown_locked(root: logging.Logger) -> None:
    global _LISTENER, _QUEUE_HANDLER
    if _LISTENER is not None:
        _LISTENER.stop()
        for handler in _LISTENER.handlers:
            handler.close()
    if _QUEUE_HANDLER is not None:
        root.removeHandler(_QUEUE_HANDLER)
        root.propagate = True
    _LISTENER = None
    _QUEUE_HANDLER = None


atexit.register(shutdown_logging)

__all__ = [
    "JsonFormatter",
    "ROOT_LOGGER",
    "RingBufferHandler",
    "TextFormatter",
    "configure_logging",
    "get_logger",
    "record_fields",
    "shutdown_logging",
]
