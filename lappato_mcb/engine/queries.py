# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/engine/queries.py
# ║ FUNCTION  Build the query text of each active weakness: read the optional
# ║           context JSON files and fill the {placeholders} of the manifest's
# ║           query templates (unknown placeholders become empty).
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..foundation.settings import PathSettings


# ******************************************************************************
# ** CONTEXT FILES
# ** Optional JSON files whose keys fill query placeholders.
# ******************************************************************************
class _BlankMissing(dict):
    """``str.format_map`` mapping that renders unknown keys as ``""``."""

    def __missing__(self, key: str) -> str:
        return ""


def context_files(checkpoints: Path, run_tag: str, paths: PathSettings) -> tuple[Path, Path]:
    """The shared and the run-specific context file, in merge order."""
    name = paths.context_filename
    return checkpoints / name, checkpoints / f"{run_tag}_{name}"


def load_context(checkpoints: Path, run_tag: str, paths: PathSettings) -> tuple[dict[str, Any], list[str]]:
    """Merge the context files that exist.

    Args:
        checkpoints: The checkpoints folder.
        run_tag: Run tag of the audit.
        paths: The ``[paths]`` section.

    Returns:
        ``(context, problems)``: the merged mapping (run-specific keys win) and
        one message per file that could not be parsed.
    """
    context: dict[str, Any] = {}
    problems: list[str] = []
    for path in context_files(checkpoints, run_tag, paths):
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"{path.name}: {type(exc).__name__}: {exc}")
            continue
        if isinstance(data, dict):
            context.update({str(k): v for k, v in data.items()})
    return context, problems


# ******************************************************************************
# ** QUERY RENDERING
# ******************************************************************************
def render_query(
    template: str,
    context: dict[str, Any],
    *,
    run_tag: str,
    weakness: dict,
    severity: str,
) -> str:
    """Fill a manifest query template.

    Available placeholders: every context key, plus ``run_tag``,
    ``weakness_id``, ``weakness_title`` and ``severity``.

    Example:
        >>> render_query("calibration {model_family}", {"model_family": "LightGBM"},
        ...              run_tag="wdbc", weakness={"id": "w"}, severity="low")
        'calibration LightGBM'
    """
    values = _BlankMissing({
        **context,
        "run_tag": run_tag,
        "weakness_id": weakness.get("id", ""),
        "weakness_title": weakness.get("title", ""),
        "severity": severity,
    })
    try:
        return " ".join(str(template).format_map(values).split())
    except (ValueError, IndexError, AttributeError):
        return str(template)


__all__ = ["context_files", "load_context", "render_query"]
