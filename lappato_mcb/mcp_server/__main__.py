# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/mcp_server/__main__.py
# ║ FUNCTION  Command-line entry point `lappato-mcb-mcp`: parse flags, enable
# ║           JSON logging on stderr (stdout carries only protocol messages)
# ║           and serve over stdio.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from ..foundation.errors import LappatoError
from ..foundation.settings import get_settings
from ..foundation.structured_logging import configure_logging


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse ``--root``, ``--online`` and ``--log-level``."""
    p = argparse.ArgumentParser(
        prog="lappato-mcb-mcp",
        description="Run the LAPPATO_MCB Model Context Protocol server over stdio.",
    )
    p.add_argument("--root", default=None,
                   help="Directory every project_root must stay inside (default: [mcp] root, else cwd).")
    p.add_argument("--online", action="store_true", default=None,
                   help="Query the online sources by default (default: [mcp] online, else offline).")
    p.add_argument("--log-level", default=None, help="Override [logging] level (DEBUG, INFO, ...).")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Start the server; return a process exit code."""
    args = parse_args(argv)
    try:
        settings = get_settings()
        if args.log_level:
            settings = settings.with_overrides({"logging": {"level": args.log_level.upper()}})
        configure_logging(settings.logging)
        from .app import build_server

        server = build_server(settings, root=args.root, online=args.online)
    except (ImportError, LappatoError) as exc:
        print(f"lappato-mcb-mcp: {exc}", file=sys.stderr)
        return 2
    server.run(settings.mcp.transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
