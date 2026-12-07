# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/foundation/files.py
# ║ FUNCTION  Safe appends to line-oriented files (JSONL, CSV, Markdown): a
# ║           row is never glued onto an unterminated last line left by an
# ║           interrupted writer or a manual edit.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from pathlib import Path


def ends_with_newline(path: Path) -> bool:
    """True when ``path`` is missing, empty, or its last byte is a newline."""
    try:
        with Path(path).open("rb") as fh:
            fh.seek(0, 2)
            if fh.tell() == 0:
                return True
            fh.seek(-1, 2)
            return fh.read(1) == b"\n"
    except FileNotFoundError:
        return True


def append_text(path: Path, text: str) -> None:
    """Append ``text`` to ``path``, first terminating an unterminated last line.

    Args:
        path: Target file; parent folders are created.
        text: Text to append (normally one or more complete lines).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = "" if ends_with_newline(path) else "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(prefix + text)


__all__ = ["append_text", "ends_with_newline"]
