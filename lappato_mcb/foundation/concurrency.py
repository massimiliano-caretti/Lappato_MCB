# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/foundation/concurrency.py
# ║ FUNCTION  Bridges between the async core and synchronous callers: run a
# ║           coroutine from plain code (even when an event loop is already
# ║           running in the thread, as in Jupyter) and offload blocking calls.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

T = TypeVar("T")

# ******************************************************************************
# ** SYNC -> ASYNC BRIDGE
# ******************************************************************************


def run_sync(coro_factory: Callable[[], Coroutine[Any, Any, T]]) -> T:
    """Run a coroutine to completion from synchronous code.

    Without a running event loop the coroutine runs with ``asyncio.run``.
    Inside a running loop (a notebook, an async server) it runs on a fresh
    loop in a helper thread, so the call does not raise ``RuntimeError``;
    async callers should await the coroutine directly instead.

    Args:
        coro_factory: Zero-argument callable returning the coroutine. A factory,
            not a coroutine object, so nothing is created on the wrong loop.

    Returns:
        The coroutine's result; its exception propagates unchanged.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_factory())

    box: dict[str, Any] = {}

    def runner() -> None:
        try:
            box["value"] = asyncio.run(coro_factory())
        except BaseException as exc:  # re-raised in the caller's thread
            box["error"] = exc

    worker = threading.Thread(target=runner, name="lappato_mcb-run-sync")
    worker.start()
    worker.join()
    if "error" in box:
        raise box["error"]
    return box["value"]


# ******************************************************************************
# ** ASYNC -> BLOCKING BRIDGE
# ******************************************************************************


async def offload(func: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """Run a blocking function in the default thread pool and await it.

    Args:
        func: Blocking callable (file or network I/O, CPU-light parsing).
        *args: Positional arguments for ``func``.
        **kwargs: Keyword arguments for ``func``.

    Returns:
        Whatever ``func`` returns.
    """
    return await asyncio.to_thread(func, *args, **kwargs)


__all__ = ["offload", "run_sync"]
