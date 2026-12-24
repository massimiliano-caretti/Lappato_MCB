# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/foundation/thresholds.py
# ║ FUNCTION  Detector threshold tables with three layers: the manifest
# ║           defaults, process-wide overrides set in code, and overrides
# ║           scoped to one run (from its configuration) through a context
# ║           variable, so concurrent or successive audits do not share them.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Threshold tables read by the domain detectors.

Lookup order of ``table[name]``:

1. the overrides of the current run, installed with :func:`threshold_scope`
   (the detection layer does this from ``Settings.thresholds``); they live in
   a :class:`contextvars.ContextVar`, so they are visible only to the code
   running inside the scope, in its thread or task, and vanish when it ends;
2. process-wide overrides set in code with :meth:`ThresholdTable.override`
   (the ``override_thresholds()`` function of every manifest);
3. the manifest's ``DEFAULT_THRESHOLDS``.

Before 2.2.0 configured overrides were written into the module tables and
never removed, so a later audit without them still used them.

Every threshold also has a :class:`Provenance`: where its default value comes
from (``SOURCE_KINDS``). A threshold without a declared provenance is
``unsourced``. :func:`record_reads` records which thresholds the code inside
it reads, so that detection can report, for each detector, the values it
compared with and where they come from.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .errors import ConfigurationError

_EMPTY: Mapping[str, Mapping[str, Any]] = MappingProxyType({})
_SCOPED: ContextVar[Mapping[str, Mapping[str, Any]]] = ContextVar("lappato_mcb_thresholds", default=_EMPTY)

_READS: ContextVar[dict[tuple[str, str], Any] | None] = ContextVar("lappato_mcb_threshold_reads", default=None)

TABLES: dict[str, ThresholdTable] = {}
"""Domain id -> its table, filled as the manifest modules are imported."""


# ******************************************************************************
# ** PROVENANCE
# ******************************************************************************
SOURCE_KINDS: dict[str, str] = {
    "citation": "a published source named by the manifest author (not checked against the cited text "
                "by LAPPATO_MCB)",
    "convention": "a conventional value used across a field (for example alpha = 0.05)",
    "definition": "follows from the definition of the defect (threshold 0: any occurrence is reported)",
    "demo": "calibrated on the bundled demo data",
    "setting": "describes the user's pipeline, not a judgement (set it to your own value)",
    "unsourced": "no stated source: chosen by the manifest author",
}
"""Kinds of :class:`Provenance`, with their meaning."""


@dataclass(frozen=True)
class Provenance:
    """Where the default value of a threshold comes from.

    Attributes:
        kind: One key of :data:`SOURCE_KINDS`.
        source: The citation, convention or rationale, in a few words.
    """

    kind: str = "unsourced"
    source: str = ""

    def __post_init__(self) -> None:
        if self.kind not in SOURCE_KINDS:
            raise ValueError(f"unknown provenance kind {self.kind!r}; expected one of {sorted(SOURCE_KINDS)}")

    def describe(self) -> str:
        """``source`` when there is one, else the meaning of ``kind``."""
        return self.source or SOURCE_KINDS[self.kind]


# ******************************************************************************
# ** TABLE
# ******************************************************************************


class ThresholdTable(MutableMapping[str, Any]):
    """Threshold table of one domain: run scope, then process layer, then defaults.

    Args:
        domain: Domain id the table belongs to (the manifest module name).
        defaults: The manifest's ``DEFAULT_THRESHOLDS``; kept read-only.
        sources: ``{name: Provenance or (kind, source)}``; names left out are
            ``unsourced``.

    Item assignment and :meth:`override` write the process-wide layer;
    :meth:`reset` (also ``clear()``) empties it. Defaults cannot be deleted.
    """

    def __init__(self, domain: str, defaults: Mapping[str, Any],
                 sources: Mapping[str, Provenance | tuple[str, str]] | None = None):
        self.domain = domain
        self.defaults: Mapping[str, Any] = MappingProxyType(dict(defaults))
        self._process: dict[str, Any] = {}
        provenance = {k: v if isinstance(v, Provenance) else Provenance(*v) for k, v in (sources or {}).items()}
        unknown = sorted(set(provenance) - set(self.defaults))
        if unknown:
            raise ValueError(f"provenance given for unknown threshold(s) of {domain}: {unknown}")
        self.sources: Mapping[str, Provenance] = MappingProxyType(provenance)
        TABLES[domain] = self

    def provenance(self, name: str) -> Provenance:
        """Provenance of the default value of ``name`` (``unsourced`` when undeclared)."""
        return self.sources.get(name, Provenance())

    def describe(self, name: str) -> dict[str, Any]:
        """Value in effect, default, whether it is overridden, and the default's provenance."""
        value = self[name]
        default = self.defaults.get(name)
        prov = self.provenance(name)
        return {"value": value, "default": default, "overridden": value != default,
                "kind": prov.kind, "source": prov.describe()}

    def _scoped(self) -> Mapping[str, Any]:
        return _SCOPED.get().get(self.domain, _EMPTY)

    def __getitem__(self, name: str) -> Any:
        scoped = self._scoped()
        if name in scoped:
            value = scoped[name]
        elif name in self._process:
            value = self._process[name]
        else:
            value = self.defaults[name]
        reads = _READS.get()
        if reads is not None:
            reads[(self.domain, name)] = value
        return value

    def __iter__(self) -> Iterator[str]:
        seen = dict.fromkeys(self.defaults)
        seen.update(dict.fromkeys(self._process))
        seen.update(dict.fromkeys(self._scoped()))
        return iter(seen)

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __setitem__(self, name: str, value: Any) -> None:
        self._process[name] = value

    def __delitem__(self, name: str) -> None:
        del self._process[name]

    def override(self, overrides: Mapping[str, Any]) -> None:
        """Set process-wide overrides (every later lookup, in every thread)."""
        self._process.update(dict(overrides))

    def reset(self) -> None:
        """Drop every process-wide override; defaults and run scope remain."""
        self._process.clear()

    clear = reset

    def __repr__(self) -> str:
        return f"ThresholdTable({self.domain!r}, {dict(self)!r})"


# ******************************************************************************
# ** RUN SCOPE
# ******************************************************************************


def validate(tables: Mapping[str, Mapping[str, Any]]) -> None:
    """Reject names that are not thresholds of a registered domain.

    Domains without a registered table (custom manifests) are not checked.

    Raises:
        ConfigurationError: An unknown threshold name for a known domain.
    """
    for domain, table in tables.items():
        known = TABLES.get(domain)
        if known is None:
            continue
        unknown = sorted(set(table) - set(known.defaults))
        if unknown:
            raise ConfigurationError(
                f"[thresholds.{domain}] unknown threshold(s): {unknown}",
                hint=f"Valid names: {sorted(known.defaults)}",
            )


@contextmanager
def threshold_scope(tables: Mapping[str, Mapping[str, Any]]) -> Iterator[None]:
    """Apply ``{domain: {name: value}}`` overrides to the code inside the block.

    The overrides are visible to the current thread or asyncio task only and
    are removed on exit, also when the block raises. Nested scopes replace
    the outer one for the domains they name.

    Raises:
        ConfigurationError: An unknown threshold name for a known domain.
    """
    validate(tables)
    merged = {**_SCOPED.get(), **{d: MappingProxyType(dict(t)) for d, t in tables.items()}}
    token = _SCOPED.set(MappingProxyType(merged))
    try:
        yield
    finally:
        _SCOPED.reset(token)


@contextmanager
def record_reads() -> Iterator[dict[tuple[str, str], Any]]:
    """Record ``(domain, name) -> value`` of every threshold read inside the block."""
    reads: dict[tuple[str, str], Any] = {}
    token = _READS.set(reads)
    try:
        yield reads
    finally:
        _READS.reset(token)


def effective(domain: str, tables: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Thresholds a run with configured ``tables`` would use for ``domain``."""
    with threshold_scope(tables or {}):
        return dict(TABLES[domain])


__all__ = ["SOURCE_KINDS", "TABLES", "Provenance", "ThresholdTable", "effective", "record_reads",
           "threshold_scope", "validate"]
