# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/foundation/tracing.py
# ║ FUNCTION  Latency spans for functions and code blocks, sync or async.
# ║           Each span emits one structured log record (name, duration,
# ║           outcome, error code). When the level is disabled the cost is
# ║           two clock reads and one level check.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import functools
import inspect
import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, TypeVar

from .errors import describe_error
from .structured_logging import get_logger

F = TypeVar("F", bound=Callable[..., Any])
_LOG = get_logger("trace")

# ******************************************************************************
# ** SPAN EMISSION
# ** Success is logged at INFO, failure at WARNING with the structured error.
# ******************************************************************************


def _emit(name: str, started: float, error: BaseException | None, fields: dict) -> None:
    level = logging.INFO if error is None else logging.WARNING
    if not _LOG.isEnabledFor(level):
        return
    payload = {
        "event": "span",
        "span": name,
        "duration_ms": round((time.perf_counter() - started) * 1000.0, 3),
        "status": "ok" if error is None else "error",
        **fields,
    }
    if error is not None:
        info = describe_error(error)
        payload.update(error_code=info.code, error_message=info.message)
    _LOG.log(level, name, extra=payload)


@contextmanager
def span(name: str, **fields: Any) -> Iterator[dict[str, Any]]:
    """Measure a block of code.

    Args:
        name: Span name, e.g. ``"sources.fetch"``.
        **fields: Structured fields added to the record.

    Yields:
        A dict the block may fill with more fields (e.g. result counts).

    Example:
        >>> with span("corpus.search", query="x") as s:
        ...     s["n_hits"] = 3
    """
    started = time.perf_counter()
    extra = dict(fields)
    try:
        yield extra
    except BaseException as exc:
        _emit(name, started, exc, extra)
        raise
    _emit(name, started, None, extra)


# ******************************************************************************
# ** DECORATOR
# ** Same span semantics for plain functions and coroutine functions.
# ******************************************************************************


def traced(name: str) -> Callable[[F], F]:
    """Decorate a function (sync or async) so every call emits a span.

    Args:
        name: Span name.

    Returns:
        The decorator; the wrapped function keeps its signature and docstring.
    """

    def decorate(func: F) -> F:
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                started = time.perf_counter()
                try:
                    result = await func(*args, **kwargs)
                except BaseException as exc:
                    _emit(name, started, exc, {})
                    raise
                _emit(name, started, None, {})
                return result

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                result = func(*args, **kwargs)
            except BaseException as exc:
                _emit(name, started, exc, {})
                raise
            _emit(name, started, None, {})
            return result

        return sync_wrapper  # type: ignore[return-value]

    return decorate


__all__ = ["span", "traced"]
