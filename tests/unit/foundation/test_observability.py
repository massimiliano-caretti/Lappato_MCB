# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/foundation/test_observability.py
# ║ FUNCTION  Structured logging (JSON lines, ring buffer, queue hand-off) and
# ║           latency spans for sync and async code.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio
import json
import logging

import pytest

from lappato_mcb.foundation.errors import InvalidArgumentError
from lappato_mcb.foundation.settings import load_settings
from lappato_mcb.foundation.structured_logging import (
    JsonFormatter,
    RingBufferHandler,
    configure_logging,
    get_logger,
    shutdown_logging,
)
from lappato_mcb.foundation.tracing import span, traced


@pytest.fixture
def ring():
    """Capture lappato_mcb records at INFO through the real queue pipeline."""
    buffer = RingBufferHandler(capacity=50)
    cfg = load_settings(environ={"LAPPATO_MCB__LOGGING__LEVEL": "INFO"}).logging
    configure_logging(cfg, extra_handlers=(buffer,))
    yield buffer
    shutdown_logging()


def _flush():
    shutdown_logging()  # stops the listener after draining the queue


# ******************************************************************************
# ** LOGGING
# ******************************************************************************


def test_library_is_silent_by_default():
    root = logging.getLogger("lappato_mcb")
    assert any(isinstance(h, logging.NullHandler) for h in root.handlers)


def test_json_formatter_emits_one_object_with_extra_fields():
    record = logging.LogRecord("lappato_mcb.x", logging.INFO, __file__, 1, "hello", None, None)
    record.source = "arXiv"
    data = json.loads(JsonFormatter().format(record))
    assert data["message"] == "hello"
    assert data["level"] == "INFO"
    assert data["source"] == "arXiv"


def test_ring_buffer_receives_structured_records(ring):
    get_logger("test").info("event", extra={"n_hits": 3})
    _flush()
    rows = ring.snapshot()
    assert rows[-1]["logger"] == "lappato_mcb.test"
    assert rows[-1]["n_hits"] == 3


def test_ring_buffer_capacity_and_limit():
    buffer = RingBufferHandler(capacity=3)
    for i in range(5):
        buffer.emit(logging.LogRecord("x", logging.INFO, __file__, 1, f"m{i}", None, None))
    assert [r["message"] for r in buffer.snapshot()] == ["m2", "m3", "m4"]
    assert [r["message"] for r in buffer.snapshot(limit=1)] == ["m4"]


def test_exception_traceback_survives_queue(ring):
    try:
        raise ValueError("bad")
    except ValueError:
        get_logger("test").exception("failed")
    _flush()
    assert "ValueError: bad" in ring.snapshot()[-1]["exception"]


# ******************************************************************************
# ** SPANS
# ******************************************************************************


def test_span_records_duration_and_fields(ring):
    with span("unit.block", query="q") as fields:
        fields["n_hits"] = 2
    _flush()
    row = ring.snapshot()[-1]
    assert row["span"] == "unit.block"
    assert row["status"] == "ok"
    assert row["n_hits"] == 2
    assert row["duration_ms"] >= 0


def test_span_reports_failure_with_error_code(ring):
    with pytest.raises(InvalidArgumentError):
        with span("unit.fail"):
            raise InvalidArgumentError("nope")
    _flush()
    row = ring.snapshot()[-1]
    assert row["status"] == "error"
    assert row["level"] == "WARNING"
    assert row["error_code"] == InvalidArgumentError.code


def test_traced_wraps_sync_and_async_functions(ring):
    @traced("unit.sync")
    def double(x):
        """Doc kept."""
        return 2 * x

    @traced("unit.async")
    async def triple(x):
        return 3 * x

    assert double(2) == 4
    assert asyncio.run(triple(2)) == 6
    assert double.__doc__ == "Doc kept."
    _flush()
    assert {r["span"] for r in ring.snapshot()} >= {"unit.sync", "unit.async"}


def test_extra_handler_level_is_independent_of_destination_level():
    buffer = RingBufferHandler(capacity=10)
    buffer.setLevel(logging.INFO)
    cfg = load_settings(environ={"LAPPATO_MCB__LOGGING__LEVEL": "ERROR"}).logging
    root = configure_logging(cfg, extra_handlers=(buffer,))
    try:
        assert root.level == logging.INFO
        get_logger("test").info("kept by the buffer only")
    finally:
        shutdown_logging()
    assert buffer.snapshot()[-1]["message"] == "kept by the buffer only"
