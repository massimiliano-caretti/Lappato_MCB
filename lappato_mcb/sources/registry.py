# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/sources/registry.py
# ║ FUNCTION  Map the [sources.*] tables of the configuration onto adapter
# ║           instances, and validate source names chosen by callers.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import time
from collections.abc import Callable, Iterable

from ..foundation.errors import ConfigurationError, InvalidArgumentError
from ..foundation.settings import Settings, SourceSettings, get_settings
from .arxiv import ArxivAdapter
from .base import SourceAdapter
from .crossref import CrossrefAdapter
from .europepmc import EuropePmcAdapter
from .http import HttpClient, shared_client
from .openalex import OpenAlexAdapter, OpenAlexCitationsAdapter, OpenAlexSemanticAdapter
from .semanticscholar import SemanticScholarAdapter
from .web import BraveAdapter, SearxngAdapter

AdapterFactory = Callable[[SourceSettings, Settings, HttpClient, Callable[[float], None]], SourceAdapter]

# ******************************************************************************
# ** ADAPTER FACTORIES
# ** Adapter kind (sources.<name>.adapter) -> constructor.
# ******************************************************************************
ADAPTER_FACTORIES: dict[str, AdapterFactory] = {
    "arxiv": lambda src, s, http, sleep: ArxivAdapter(src, s.query, http, sleep),
    "openalex": lambda src, s, http, sleep: OpenAlexAdapter(src, http, openalex_key(s)),
    "openalex_semantic": lambda src, s, http, sleep: OpenAlexSemanticAdapter(src, http, openalex_key(s)),
    "openalex_citations": lambda src, s, http, sleep: OpenAlexCitationsAdapter(src, http, openalex_key(s)),
    "crossref": lambda src, s, http, sleep: CrossrefAdapter(src, http),
    "europepmc": lambda src, s, http, sleep: EuropePmcAdapter(src, http),
    "semanticscholar": lambda src, s, http, sleep: SemanticScholarAdapter(src, http),
    "searxng": lambda src, s, http, sleep: SearxngAdapter(src, http),
    "brave": lambda src, s, http, sleep: BraveAdapter(src, http),
}


def openalex_key(settings: Settings) -> str:
    """API key of the first OpenAlex source that has one: one key serves all of them."""
    return next((s.api_key for s in settings.sources.values()
                 if s.adapter.startswith("openalex") and s.api_key), "")


def build_adapters(
    settings: Settings,
    *,
    http: HttpClient | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, SourceAdapter]:
    """Instantiate one adapter per enabled source.

    Args:
        settings: Full settings (sources, query, http sections are read).
        http: Shared client; built from ``settings.http`` when omitted.
        sleep: Blocking sleep passed to adapters that wait internally.

    Returns:
        Source name -> adapter, in configuration order.

    Raises:
        ConfigurationError: A source names an unknown adapter kind.
    """
    client = http or shared_client(settings.http)
    adapters: dict[str, SourceAdapter] = {}
    for name in settings.enabled_sources():
        source = settings.sources[name]
        factory = ADAPTER_FACTORIES.get(source.adapter)
        if factory is None:
            raise ConfigurationError(
                f"sources.{name}.adapter = {source.adapter!r} is not a known adapter",
                hint=f"Use one of {sorted(ADAPTER_FACTORIES)}.",
            )
        adapters[name] = factory(source, settings, client, sleep)
    return adapters


# ******************************************************************************
# ** SOURCE NAMES
# ******************************************************************************
def source_names(settings: Settings | None = None) -> tuple[str, ...]:
    """Names of the enabled sources."""
    return (settings or get_settings()).enabled_sources()


def general_source_names(settings: Settings | None = None) -> tuple[str, ...]:
    """Enabled sources queried when a weakness does not choose its own."""
    return (settings or get_settings()).general_sources()


def validate_source_names(names: Iterable[str], settings: Settings | None = None) -> list[str]:
    """Deduplicate ``names`` and check each is an enabled source.

    Raises:
        InvalidArgumentError: Empty selection or unknown/disabled name.
    """
    known = source_names(settings)
    chosen = list(dict.fromkeys(names))
    unknown = [n for n in chosen if n not in known]
    if unknown or not chosen:
        raise InvalidArgumentError(
            f"sources must be a non-empty subset of {list(known)}, got {chosen!r}",
            hint="Source names are case-sensitive; disabled sources are not accepted.",
            details={"unknown": unknown, "known": list(known)},
        )
    return chosen


__all__ = [
    "ADAPTER_FACTORIES",
    "build_adapters",
    "openalex_key",
    "general_source_names",
    "source_names",
    "validate_source_names",
]
