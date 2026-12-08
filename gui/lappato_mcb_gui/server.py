# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    gui/lappato_mcb_gui/server.py
# ║ FUNCTION  ASGI application of the GUI: serves the static front end and a
# ║           JSON API that runs the library's operations in a sandboxed
# ║           context, with structured errors and a live activity feed.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json
import platform
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from lappato_mcb.foundation.errors import ErrorInfo, InvalidArgumentError, describe_error
from lappato_mcb.foundation.settings import Settings, get_settings
from lappato_mcb.foundation.structured_logging import (
    configure_logging,
    get_logger,
    shutdown_logging,
)
from lappato_mcb.foundation.version import __version__ as library_version
from lappato_mcb.operations import OperationContext, catalogue, invoke

from . import __version__ as gui_version
from .activity import ActivityFeed
from .settings import GuiSettings, load_gui_settings

STATIC = Path(__file__).with_name("static")
CLIENT_HEADER = "x-lappato-client"  # custom header: browsers block it cross-site without CORS
_LOG = get_logger("gui")

# ******************************************************************************
# ** RESPONSES
# ** Every answer is JSON; errors carry the library's ErrorInfo and an HTTP
# ** status derived from its code.
# ******************************************************************************

STATUS_BY_CODE = {
    "invalid_argument": 400,
    "unknown_domain": 404,
    "unknown_operation": 404,
    "schema_not_found": 404,
    "project_not_found": 404,
    "path_outside_root": 403,
    "forbidden": 403,
    "payload_too_large": 413,
    "dependency_missing": 501,
    "source_error": 502,
    "configuration_error": 500,
    "internal_error": 500,
}


class JSON(Response):
    """JSON response that tolerates paths and other non-JSON values."""

    media_type = "application/json"

    def render(self, content: Any) -> bytes:
        return json.dumps(content, ensure_ascii=False, default=str).encode("utf-8")


def error_response(info: ErrorInfo) -> JSON:
    """``{"ok": false, "error": {...}}`` with the matching HTTP status."""
    return JSON({"ok": False, "error": info.to_dict()}, status_code=STATUS_BY_CODE.get(info.code, 400))


def _refusal(code: str, message: str, hint: str) -> JSON:
    return error_response(ErrorInfo(code=code, message=message, type="RequestRejected", hint=hint))


# ******************************************************************************
# ** API HANDLERS
# ******************************************************************************


async def health(request: Request) -> JSON:
    """Versions, sandbox root and literature default."""
    ctx: OperationContext = request.app.state.ctx
    return JSON({
        "ok": True,
        "library_version": library_version,
        "gui_version": gui_version,
        "python": platform.python_version(),
        "root": str(ctx.allowed_root),
        "home": str(Path.home()),
        "default_offline": ctx.default_offline,
        "sources": list(ctx.settings.enabled_sources()),
    })


async def operations(request: Request) -> JSON:
    """The operation catalogue (names, schemas, descriptions, examples)."""
    return JSON({"ok": True, "operations": [op.describe() for op in catalogue()]})


async def run_operation(request: Request) -> JSON:
    """Run one operation with the JSON body ``{"arguments": {...}}``."""
    if request.headers.get(CLIENT_HEADER) != "gui":
        return _refusal("forbidden", "request without the GUI client header",
                        f"Send the header '{CLIENT_HEADER}: gui' (the bundled front end does).")
    limit = request.app.state.gui.max_body_bytes
    body = bytearray()
    async for chunk in request.stream():  # stop reading as soon as the limit is passed
        body.extend(chunk)
        if len(body) > limit:
            return _refusal("payload_too_large", f"request body above {limit} bytes",
                            "Raise [server] max_body_bytes in the GUI settings.")
    body = bytes(body)
    name = request.path_params["name"]
    started = time.perf_counter()
    try:
        payload = json.loads(body or b"{}")
        if not isinstance(payload, dict) or not isinstance(payload.get("arguments", {}), dict):
            raise InvalidArgumentError('body must be {"arguments": {...}}')
        result = await invoke(name, request.app.state.ctx, payload.get("arguments", {}))
    except json.JSONDecodeError as exc:
        return error_response(describe_error(InvalidArgumentError(f"body is not JSON: {exc}")))
    except Exception as exc:  # every failure becomes a structured answer
        info = describe_error(exc)
        if info.code == "internal_error":
            _LOG.exception("operation failed", extra={"event": "gui_error", "operation": name})
        return error_response(info)
    duration = round((time.perf_counter() - started) * 1000.0, 1)
    return JSON({"ok": True, "operation": name, "duration_ms": duration, "result": result})


async def activity(request: Request) -> JSON:
    """Activity records after ``?after=<seq>`` (at most ``?limit=``)."""
    try:
        after = int(request.query_params.get("after", "0"))
        limit = max(1, min(int(request.query_params.get("limit", "200")), 1000))
    except ValueError:
        return error_response(describe_error(InvalidArgumentError("after and limit must be integers")))
    return JSON({"ok": True, "records": request.app.state.activity.since(after, limit)})


async def index(request: Request) -> FileResponse:
    """The single-page front end."""
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


# ******************************************************************************
# ** APPLICATION FACTORY
# ******************************************************************************


def create_app(gui: GuiSettings | None = None, *, settings: Settings | None = None,
               configure_logs: bool = True) -> Starlette:
    """Build the GUI application.

    Args:
        gui: GUI settings (default: :func:`load_gui_settings`).
        settings: Library settings (default: the process-wide ones).
        configure_logs: Install the library's log pipeline with the activity
            feed while the app runs (disable when the host already did).

    Returns:
        The Starlette application.

    Raises:
        ProjectNotFoundError: The sandbox root is not a directory.
    """
    gui = gui or load_gui_settings()
    lib = settings or get_settings()
    ctx = OperationContext.sandboxed(gui.root or ".", lib, default_offline=not gui.online)
    feed = ActivityFeed(gui.activity_capacity, gui.activity_level)

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        if configure_logs:
            configure_logging(lib.logging, extra_handlers=(feed,))
        try:
            yield
        finally:
            if configure_logs:
                shutdown_logging()

    app = Starlette(
        routes=[
            Route("/", index),
            Route("/api/health", health),
            Route("/api/operations", operations),
            Route("/api/operations/{name:str}", run_operation, methods=["POST"]),
            Route("/api/activity", activity),
            Mount("/static", StaticFiles(directory=STATIC), name="static"),
        ],
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=list(gui.allowed_hosts))],
        lifespan=lifespan,
    )
    app.state.gui = gui
    app.state.ctx = ctx
    app.state.activity = feed
    return app


__all__ = ["CLIENT_HEADER", "STATUS_BY_CODE", "create_app", "error_response"]
