# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/operations/registry.py
# ║ FUNCTION  Catalogue of atomic operations. Each operation is an async
# ║           function with type hints and a Google-style docstring; from these
# ║           the registry derives the specification every adapter needs (MCP
# ║           tool schema, CLI arguments, GUI forms) and a uniform invocation
# ║           path with argument checks, sandboxed paths and latency tracing.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import inspect
import types
import typing
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from ..foundation.errors import InvalidArgumentError, UnknownOperationError
from ..foundation.tracing import span
from .context import OperationContext
from .docstrings import parse_docstring

# ******************************************************************************
# ** PARAMETER MARKERS
# ** Used inside Annotated[...] to tell adapters how to treat an argument.
# ******************************************************************************


@dataclass(frozen=True)
class PathArg:
    """The argument is a project folder, resolved through the context sandbox."""


@dataclass(frozen=True)
class Choices:
    """The argument takes one of the values returned by ``values()``."""

    values: Callable[[], list[str]]


def _domains() -> list[str]:
    from ..manifests import DOMAINS

    return sorted(DOMAINS)


Domain = Annotated[str, Choices(_domains)]
ProjectPath = Annotated[str, PathArg()]

# ******************************************************************************
# ** SPECIFICATION
# ******************************************************************************


@dataclass(frozen=True)
class Parameter:
    """One argument of an operation.

    Attributes:
        name: Argument name.
        annotation: Python type without ``Annotated`` markers.
        default: Default value, or ``inspect.Parameter.empty`` when required.
        description: From the ``Args`` section of the docstring.
        is_path: Resolved through the sandbox before the call.
        choices: Accepted values, when the argument is an enumeration.
    """

    name: str
    annotation: Any
    default: Any
    description: str
    is_path: bool = False
    choices: Callable[[], list[str]] | None = None

    @property
    def required(self) -> bool:
        """True when the argument has no default."""
        return self.default is inspect.Parameter.empty

    def json_schema(self) -> dict[str, Any]:
        """JSON-Schema fragment describing the argument."""
        schema = type_schema(self.annotation)
        if self.choices is not None:
            schema["enum"] = self.choices()
        if self.description:
            schema["description"] = self.description
        if not self.required:
            schema["default"] = self.default
        return schema


@dataclass(frozen=True)
class Operation:
    """An atomic, documented, async capability of the library.

    Attributes:
        name: Stable identifier (also the MCP tool name and CLI command).
        func: ``async def func(ctx, **arguments)``.
        category: Functional area (manifests, detection, evidence, ...).
        title: Short human title.
        summary: First docstring line.
        description: Docstring text before its sections.
        returns: Docstring ``Returns`` section.
        parameters: Arguments, ``ctx`` excluded.
        read_only: Does not write files.
        open_world: May contact external services.
        idempotent: Repeating the call has no additional effect.
    """

    name: str
    func: Callable[..., Awaitable[Any]]
    category: str
    title: str
    summary: str
    description: str
    returns: str
    parameters: tuple[Parameter, ...]
    read_only: bool
    open_world: bool
    idempotent: bool
    examples: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def input_schema(self) -> dict[str, Any]:
        """JSON Schema of the arguments object."""
        return {
            "type": "object",
            "properties": {p.name: p.json_schema() for p in self.parameters},
            "required": [p.name for p in self.parameters if p.required],
            "additionalProperties": False,
        }

    def describe(self) -> dict[str, Any]:
        """JSON-serialisable specification (used by the GUI and the CLI)."""
        return {
            "name": self.name,
            "category": self.category,
            "title": self.title,
            "summary": self.summary,
            "description": self.description,
            "returns": self.returns,
            "read_only": self.read_only,
            "open_world": self.open_world,
            "idempotent": self.idempotent,
            "input_schema": self.input_schema(),
            "examples": list(self.examples),
        }


def type_schema(annotation: Any) -> dict[str, Any]:
    """Map a Python annotation to a JSON-Schema fragment."""
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin in (typing.Union, types.UnionType):
        non_null = [a for a in args if a is not type(None)]
        inner = type_schema(non_null[0]) if len(non_null) == 1 else {}
        return {**inner, "nullable": True} if type(None) in args else inner
    if origin is Literal:
        return {"type": "string", "enum": list(args)}
    if origin in (list, tuple) or annotation in (list, tuple):
        return {"type": "array", "items": type_schema(args[0]) if args else {}}
    if origin is dict or annotation is dict:
        return {"type": "object"}
    simple = {str: "string", int: "integer", float: "number", bool: "boolean"}
    return {"type": simple[annotation]} if annotation in simple else {}


# ******************************************************************************
# ** REGISTRATION
# ******************************************************************************

OPERATIONS: dict[str, Operation] = {}


def operation(
    *,
    category: str,
    title: str,
    read_only: bool,
    open_world: bool = False,
    idempotent: bool = True,
    examples: tuple[dict[str, Any], ...] = (),
) -> Callable[[Callable[..., Awaitable[Any]]], Callable[..., Awaitable[Any]]]:
    """Register an async function as an operation.

    The function's first parameter must be ``ctx: OperationContext``; its
    name, docstring and type hints become the operation's specification.

    Args:
        category: Functional area.
        title: Short human title.
        read_only: True when nothing is written.
        open_world: True when external services may be contacted.
        idempotent: True when repeating the call has no further effect.
        examples: Example argument objects, shown to people and models.

    Returns:
        A decorator returning the function unchanged.
    """

    def register(func: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
        if not inspect.iscoroutinefunction(func):
            raise TypeError(f"operation {func.__name__} must be async")
        doc = parse_docstring(func.__doc__)
        hints = typing.get_type_hints(func, include_extras=True)
        params = []
        for name, param in list(inspect.signature(func).parameters.items())[1:]:
            annotation, markers = _split_annotated(hints.get(name, Any))
            params.append(Parameter(
                name=name,
                annotation=annotation,
                default=param.default,
                description=doc.args.get(name, ""),
                is_path=any(isinstance(m, PathArg) for m in markers),
                choices=next((m.values for m in markers if isinstance(m, Choices)), None),
            ))
        OPERATIONS[func.__name__] = Operation(
            name=func.__name__, func=func, category=category, title=title,
            summary=doc.summary, description=doc.description, returns=doc.returns,
            parameters=tuple(params), read_only=read_only, open_world=open_world,
            idempotent=idempotent, examples=tuple(examples),
        )
        return func

    return register


def _split_annotated(annotation: Any) -> tuple[Any, tuple[Any, ...]]:
    if typing.get_origin(annotation) is Annotated:
        base, *markers = typing.get_args(annotation)
        return base, tuple(markers)
    return annotation, ()


# ******************************************************************************
# ** INVOCATION
# ******************************************************************************


def get_operation(name: str) -> Operation:
    """Look up an operation by name.

    Raises:
        UnknownOperationError: No operation has that name.
    """
    _load_catalogue()
    if name not in OPERATIONS:
        raise UnknownOperationError(
            f"unknown operation {name!r}",
            hint="list_operations returns every available name.",
            details={"known": sorted(OPERATIONS)},
        )
    return OPERATIONS[name]


def catalogue() -> list[Operation]:
    """Every registered operation, grouped by category then name."""
    _load_catalogue()
    return sorted(OPERATIONS.values(), key=lambda op: (op.category, op.name))


async def invoke(name: str, ctx: OperationContext, arguments: Mapping[str, Any] | None = None) -> Any:
    """Check arguments, resolve paths, run an operation and trace it.

    Args:
        name: Operation name.
        ctx: Execution context of the calling adapter.
        arguments: Argument values by name; omitted ones take their default.

    Returns:
        The operation's JSON-serialisable result.

    Raises:
        UnknownOperationError: ``name`` is not registered.
        InvalidArgumentError: Unknown, missing or ill-typed arguments.
        LappatoError: Any documented failure of the operation itself.
    """
    op = get_operation(name)
    kwargs = check_arguments(op, dict(arguments or {}))
    for param in op.parameters:
        if param.is_path and param.name in kwargs:
            kwargs[param.name] = ctx.resolve_path(kwargs[param.name])
    with span(f"operation.{name}", operation=name, category=op.category):
        return await op.func(ctx, **kwargs)


def check_arguments(op: Operation, arguments: dict[str, Any]) -> dict[str, Any]:
    """Validate names, presence, basic types and enumerations of arguments."""
    known = {p.name: p for p in op.parameters}
    unknown = sorted(set(arguments) - set(known))
    if unknown:
        raise InvalidArgumentError(
            f"{op.name}: unknown argument(s) {unknown}",
            hint=f"Accepted: {sorted(known)}",
        )
    missing = [p.name for p in op.parameters if p.required and p.name not in arguments]
    if missing:
        raise InvalidArgumentError(f"{op.name}: missing required argument(s) {missing}")
    for name, value in arguments.items():
        param = known[name]
        if not _matches(value, param.annotation):
            raise InvalidArgumentError(
                f"{op.name}: argument {name!r} has the wrong type ({type(value).__name__})",
                hint=f"Expected {type_schema(param.annotation)}",
            )
        if param.choices is not None and value is not None and value not in param.choices():
            raise InvalidArgumentError(
                f"{op.name}: {name}={value!r} is not one of the accepted values",
                details={"accepted": param.choices()},
            )
    return arguments


def _matches(value: Any, annotation: Any) -> bool:
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if annotation is Any:
        return True
    if origin in (typing.Union, types.UnionType):
        return any(_matches(value, a) for a in args)
    if annotation is type(None):
        return value is None
    if origin is Literal:
        return value in args
    if origin in (list, tuple) or annotation in (list, tuple):
        return isinstance(value, (list, tuple)) and (not args or all(_matches(v, args[0]) for v in value))
    if origin is dict or annotation is dict:
        return isinstance(value, dict)
    if annotation is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if annotation is int:
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, annotation) if isinstance(annotation, type) else True


def _load_catalogue() -> None:
    """Import the operation modules (they register themselves on import)."""
    from . import catalog  # noqa: F401


__all__ = [
    "OPERATIONS",
    "Choices",
    "Domain",
    "Operation",
    "Parameter",
    "PathArg",
    "ProjectPath",
    "catalogue",
    "check_arguments",
    "get_operation",
    "invoke",
    "operation",
    "type_schema",
]
