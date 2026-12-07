# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/foundation/errors.py
# ║ FUNCTION  Exception hierarchy of the library and its conversion into a
# ║           structured, self-explanatory error payload shared by the
# ║           Python API, the MCP server, the CLI and the web GUI.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# ******************************************************************************
# ** EXCEPTION HIERARCHY
# ** One base class; each subclass carries a stable machine-readable code and,
# ** where it helps the caller, a hint on how to fix the problem. Subclasses
# ** also inherit from the matching built-in (KeyError, ValueError, ...) so
# ** code written against the built-ins keeps working.
# ******************************************************************************


class LappatoError(Exception):
    """Base class of every error raised on purpose by LAPPATO_MCB.

    Attributes:
        code: Stable identifier of the error kind, safe to match on.
        hint: Optional sentence telling the caller how to fix the problem.
        details: Optional JSON-serialisable context (offending value, ...).
    """

    code = "lappato_error"

    def __init__(self, message: str, *, hint: str = "", details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.details = dict(details or {})

    def __str__(self) -> str:  # KeyError would otherwise repr() the message
        return self.message


class ConfigurationError(LappatoError, ValueError):
    """The configuration file or an environment override is invalid."""

    code = "configuration_error"


class InvalidArgumentError(LappatoError, ValueError):
    """A caller passed a value outside the accepted domain."""

    code = "invalid_argument"


class UnknownDomainError(LappatoError, KeyError):
    """No manifest is registered under the requested domain id."""

    code = "unknown_domain"


class UnknownOperationError(LappatoError, KeyError):
    """No operation is registered under the requested name."""

    code = "unknown_operation"


class SchemaNotFoundError(LappatoError, FileNotFoundError):
    """No evidence-CSV schema ships for the requested domain."""

    code = "schema_not_found"


class PathOutsideRootError(LappatoError, ValueError):
    """A client-supplied path resolves outside the allowed root."""

    code = "path_outside_root"


class ProjectNotFoundError(LappatoError, FileNotFoundError):
    """A project root does not exist or is not a directory."""

    code = "project_not_found"


class SourceError(LappatoError, RuntimeError):
    """A literature source failed after every retry."""

    code = "source_error"


class DependencyMissingError(LappatoError, ImportError):
    """An optional extra needed by the requested feature is not installed."""

    code = "dependency_missing"


class OperationCancelledError(LappatoError, RuntimeError):
    """A long operation was stopped before it completed."""

    code = "cancelled"


# ******************************************************************************
# ** STRUCTURED ERROR PAYLOAD
# ** Every adapter (MCP, CLI, GUI) reports failures with the same shape, so a
# ** person or a language model can read the cause and the remedy directly.
# ******************************************************************************


@dataclass(frozen=True)
class ErrorInfo:
    """Serializable description of a failure.

    Attributes:
        code: Stable error identifier (``LappatoError.code`` or ``internal_error``).
        message: Human-readable explanation of what went wrong.
        type: Name of the exception class.
        hint: How to fix it, when known.
        details: Extra JSON-serialisable context.
    """

    code: str
    message: str
    type: str
    hint: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the payload as a plain dict (JSON-serialisable)."""
        return asdict(self)


def describe_error(exc: BaseException) -> ErrorInfo:
    """Convert any exception into an :class:`ErrorInfo`.

    Library errors keep their code, hint and details. Unexpected exceptions
    are reported as ``internal_error`` with their class name and message, so
    the caller always receives an explanation instead of a crash.

    Args:
        exc: The exception to describe.

    Returns:
        The structured description.
    """
    if isinstance(exc, LappatoError):
        return ErrorInfo(exc.code, exc.message, type(exc).__name__, exc.hint, exc.details)
    message = str(exc) or type(exc).__name__
    return ErrorInfo("internal_error", message, type(exc).__name__)


__all__ = [
    "ConfigurationError",
    "DependencyMissingError",
    "ErrorInfo",
    "InvalidArgumentError",
    "LappatoError",
    "OperationCancelledError",
    "PathOutsideRootError",
    "ProjectNotFoundError",
    "SchemaNotFoundError",
    "SourceError",
    "UnknownDomainError",
    "UnknownOperationError",
    "describe_error",
]
