# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/cli/app.py
# ║ FUNCTION  Command-line adapter `lappato-mcb`: one sub-command per operation,
# ║           arguments generated from the operation's type hints, JSON output
# ║           on stdout, structured errors on stderr, CI-friendly exit codes.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import typing
from collections.abc import Sequence
from typing import Any, Literal

from ..foundation.errors import describe_error
from ..foundation.settings import get_settings
from ..foundation.structured_logging import configure_logging
from ..foundation.version import __version__
from ..operations import Operation, OperationContext, catalogue, invoke

EXIT_OK, EXIT_FAILED_CHECK, EXIT_ERROR = 0, 1, 2

# ******************************************************************************
# ** PARSER GENERATION
# ******************************************************************************


def build_parser() -> argparse.ArgumentParser:
    """One sub-command per operation; options mirror its parameters."""
    parser = argparse.ArgumentParser(
        prog="lappato-mcb",
        description="LAPPATO_MCB operations from the command line. Output is JSON.",
    )
    parser.add_argument("--version", action="version", version=f"lappato-mcb {__version__}")
    parser.add_argument("--compact", action="store_true", help="Single-line JSON output.")
    parser.add_argument("--log-level", default=None, help="Override [logging] level.")
    commands = parser.add_subparsers(dest="operation", metavar="OPERATION", required=True)
    for op in catalogue():
        sub = commands.add_parser(
            op.name.replace("_", "-"), help=op.summary, description=op.description,
            epilog=f"Returns: {op.returns}" if op.returns else None,
        )
        for param in op.parameters:
            _add_option(sub, param)
        sub.set_defaults(_operation=op)
    return parser


def _add_option(sub: argparse.ArgumentParser, param: Any) -> None:
    flag = f"--{param.name.replace('_', '-')}"
    base, nullable = _unwrap_optional(param.annotation)
    kwargs: dict[str, Any] = {"dest": param.name, "help": param.description or None}
    if param.required:
        kwargs["required"] = True
    else:
        kwargs["default"] = argparse.SUPPRESS  # omitted -> the operation's own default
    if base is bool:
        kwargs["action"] = argparse.BooleanOptionalAction
    elif typing.get_origin(base) is list:
        item = (typing.get_args(base) or (str,))[0]
        kwargs.update(nargs="+", type=json.loads if item is not str else str)
    elif typing.get_origin(base) is Literal:
        kwargs["choices"] = list(typing.get_args(base))
    elif base in (int, float):
        kwargs["type"] = base
    if param.choices is not None:
        kwargs["choices"] = param.choices()
    sub.add_argument(flag, **kwargs)


def _unwrap_optional(annotation: Any) -> tuple[Any, bool]:
    args = [a for a in typing.get_args(annotation) if a is not type(None)]
    if args and len(args) < len(typing.get_args(annotation)):
        return args[0], True
    return annotation, False


# ******************************************************************************
# ** EXECUTION
# ******************************************************************************


def main(argv: Sequence[str] | None = None) -> int:
    """Run one operation; return the process exit code.

    Exit codes: 0 success; 1 the operation ran but reported ``ok: false``
    (e.g. invalid evidence files, usable as a CI gate); 2 error.
    """
    args = build_parser().parse_args(argv)
    try:
        settings = get_settings()
        if args.log_level:
            settings = settings.with_overrides({"logging": {"level": args.log_level.upper()}})
        configure_logging(settings.logging)
        op: Operation = args._operation
        arguments = {p.name: getattr(args, p.name) for p in op.parameters if hasattr(args, p.name)}
        result = asyncio.run(invoke(op.name, OperationContext.local(settings), arguments))
    except Exception as exc:
        print(json.dumps({"error": describe_error(exc).to_dict()}, indent=2), file=sys.stderr)
        return EXIT_ERROR
    print(json.dumps(result, ensure_ascii=False, default=str, indent=None if args.compact else 2))
    failed = isinstance(result, dict) and result.get("ok") is False
    return EXIT_FAILED_CHECK if failed else EXIT_OK


__all__ = ["build_parser", "main"]
