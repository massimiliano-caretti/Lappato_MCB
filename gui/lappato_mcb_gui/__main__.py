# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    gui/lappato_mcb_gui/__main__.py
# ║ FUNCTION  Command-line entry point `lappato-mcb-gui`: read settings and
# ║           flags, start the local web server, optionally open the browser.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import argparse
import sys
import threading
import webbrowser
from collections.abc import Sequence

from .settings import load_gui_settings


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Flags override the GUI settings file and environment."""
    p = argparse.ArgumentParser(prog="lappato-mcb-gui",
                                description="Local web interface for LAPPATO_MCB.")
    p.add_argument("--root", help="Folder every project path must stay inside (default: cwd).")
    p.add_argument("--host", help="Listening address (default 127.0.0.1).")
    p.add_argument("--port", type=int, help="Listening port (default 8765).")
    p.add_argument("--online", action="store_true", default=None,
                   help="Query online literature sources by default.")
    p.add_argument("--no-browser", action="store_true", help="Do not open a browser window.")
    p.add_argument("--config", help="GUI settings file (TOML).")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Start the server; return a process exit code."""
    args = parse_args(argv)
    try:
        import uvicorn

        from .server import create_app

        gui = load_gui_settings(args.config).replace(
            root=args.root, host=args.host, port=args.port, online=args.online,
            open_browser=False if args.no_browser else None,
        )
        if gui.host not in gui.allowed_hosts:
            gui = gui.replace(allowed_hosts=(*gui.allowed_hosts, gui.host))
        app = create_app(gui)
    except Exception as exc:  # configuration problems are reported, not raised
        print(f"lappato-mcb-gui: {exc}", file=sys.stderr)
        return 2
    url = f"http://{gui.host}:{gui.port}/"
    print(f"LAPPATO_MCB GUI on {url}  (sandbox: {app.state.ctx.allowed_root})", file=sys.stderr)
    if gui.open_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host=gui.host, port=gui.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
