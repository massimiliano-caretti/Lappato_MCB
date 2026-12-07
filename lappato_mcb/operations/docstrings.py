# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/operations/docstrings.py
# ║ FUNCTION  Parse Google-style docstrings into summary, description,
# ║           per-argument descriptions and return description, so tool and
# ║           form specifications are derived from the code's own documentation.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import inspect
import re
from dataclasses import dataclass, field

# ******************************************************************************
# ** GOOGLE-STYLE SECTIONS
# ******************************************************************************
_SECTION = re.compile(r"^(Args|Arguments|Returns|Raises|Yields|Example|Examples|Note|Notes):\s*$")
_ARG = re.compile(r"^(\*{0,2}\w+)(?:\s*\([^)]*\))?:\s*(.*)$")


@dataclass(frozen=True)
class ParsedDocstring:
    """Structured content of a Google-style docstring.

    Attributes:
        summary: First line.
        description: Text before the first section, summary included.
        args: Argument name -> description.
        returns: Text of the Returns section.
        raises: Text of the Raises section.
    """

    summary: str
    description: str
    args: dict[str, str] = field(default_factory=dict)
    returns: str = ""
    raises: str = ""


def parse_docstring(doc: str | None) -> ParsedDocstring:
    """Split a Google-style docstring into its parts.

    Args:
        doc: The raw docstring (may be None).

    Returns:
        The parsed docstring; missing parts are empty.
    """
    text = inspect.cleandoc(doc or "")
    sections: dict[str, list[str]] = {"": []}
    current = ""
    for line in text.splitlines():
        match = _SECTION.match(line.strip())
        if match and not line.startswith(" "):
            current = match.group(1)
            sections[current] = []
        else:
            sections.setdefault(current, []).append(line)
    description = "\n".join(sections[""]).strip()
    return ParsedDocstring(
        summary=description.splitlines()[0] if description else "",
        description=description,
        args=_parse_args(sections.get("Args", []) + sections.get("Arguments", [])),
        returns=_join(sections.get("Returns", [])),
        raises=_join(sections.get("Raises", [])),
    )


# ******************************************************************************
# ** HELPERS
# ******************************************************************************
def _parse_args(lines: list[str]) -> dict[str, str]:
    args: dict[str, str] = {}
    name = ""
    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        indent = len(raw) - len(raw.lstrip())
        match = _ARG.match(stripped)
        if match and indent <= 4:
            name = match.group(1).lstrip("*")
            args[name] = match.group(2).strip()
        elif name:
            args[name] = f"{args[name]} {stripped}".strip()
    return args


def _join(lines: list[str]) -> str:
    return " ".join(line.strip() for line in lines if line.strip())


__all__ = ["ParsedDocstring", "parse_docstring"]
