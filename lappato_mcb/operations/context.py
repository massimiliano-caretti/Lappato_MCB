# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/operations/context.py
# ║ FUNCTION  The per-adapter execution context of an operation: settings,
# ║           the folder client paths must stay inside (sandbox) and the
# ║           default for online/offline literature access.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..foundation.errors import PathOutsideRootError, ProjectNotFoundError
from ..foundation.settings import Settings, get_settings


# ******************************************************************************
# ** PATH CONFINEMENT
# ******************************************************************************
def resolve_within(root: Path, candidate: str | Path) -> Path:
    """Resolve ``candidate`` (relative to ``root``) and require it inside ``root``.

    Symbolic links and ``..`` are resolved first, so they cannot escape.

    Args:
        root: The allowed root directory.
        candidate: Absolute path, or path relative to ``root``.

    Returns:
        The absolute, resolved path.

    Raises:
        PathOutsideRootError: The resolved path is outside ``root``.
    """
    base = Path(root).resolve()
    path = Path(candidate).expanduser()
    path = (path if path.is_absolute() else base / path).resolve()
    if path != base and base not in path.parents:
        raise PathOutsideRootError(
            f"{str(candidate)!r} resolves outside the allowed root {base}",
            hint="Pass a path inside the root the server was started with.",
            details={"root": str(base)},
        )
    return path


# ******************************************************************************
# ** EXECUTION CONTEXT
# ** Settings, sandbox root and literature default of an adapter.
# ******************************************************************************
@dataclass(frozen=True)
class OperationContext:
    """How an adapter runs operations.

    Attributes:
        settings: Configuration used by every operation.
        allowed_root: When set, every path argument must resolve inside it
            (MCP server, web GUI). None means unrestricted (Python API, CLI).
        default_offline: Literature access mode when a caller leaves
            ``offline`` unset.
    """

    settings: Settings
    allowed_root: Path | None = None
    default_offline: bool = False

    @classmethod
    def local(cls, settings: Settings | None = None) -> OperationContext:
        """Unrestricted context for trusted callers (Python, CLI): online by default."""
        return cls(settings or get_settings())

    @classmethod
    def sandboxed(cls, root: str | Path, settings: Settings | None = None,
                  *, default_offline: bool = True) -> OperationContext:
        """Context confined to ``root`` (for clients driven by a model or a browser).

        Raises:
            ProjectNotFoundError: ``root`` is not an existing directory.
        """
        resolved = Path(root or ".").expanduser().resolve()
        if not resolved.is_dir():
            raise ProjectNotFoundError(f"allowed root is not a directory: {resolved}")
        return cls(settings or get_settings(), resolved, default_offline)

    def resolve_path(self, value: str | Path, *, must_exist: bool = True) -> Path:
        """Resolve a path argument according to the sandbox policy.

        Raises:
            PathOutsideRootError: Outside ``allowed_root``.
            ProjectNotFoundError: ``must_exist`` and the directory does not exist.
        """
        if self.allowed_root is not None:
            path = resolve_within(self.allowed_root, value)
        else:
            path = Path(value).expanduser().resolve()
        if must_exist and not path.is_dir():
            raise ProjectNotFoundError(
                f"project_root is not a directory: {path}",
                hint="Pass the folder that contains (or will contain) checkpoints/.",
            )
        return path

    def offline(self, value: bool | None) -> bool:
        """Apply the context default when a caller leaves ``offline`` unset."""
        return self.default_offline if value is None else bool(value)

    def checkpoints(self, project_root: Path) -> Path:
        """The checkpoints folder of a resolved project root."""
        return project_root / self.settings.paths.checkpoints_dirname


__all__ = ["OperationContext", "resolve_within"]
