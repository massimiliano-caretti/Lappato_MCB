# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/foundation/settings.py
# ║ FUNCTION  Centralised configuration: merge the packaged defaults.toml, an
# ║           optional user TOML file and LAPPATO_MCB__* environment variables
# ║           into one typed, immutable Settings object.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import copy
import os
import threading
import tomllib
import typing
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .errors import ConfigurationError

DEFAULTS_PATH = Path(__file__).with_name("defaults.toml")
USER_FILE_ENV = "LAPPATO_MCB_CONFIG"
USER_FILE_NAME = "lappato_mcb.toml"
ENV_PREFIX = "LAPPATO_MCB__"
# Variables of v1.x, still honoured: name -> settings path.
LEGACY_ENV = {
    "LAPPATO_MCB_MAILTO": ("http", "mailto"),
    "LAPPATO_MCB_MCP_ROOT": ("mcp", "root"),
    "LAPPATO_MCB_MCP_ONLINE": ("mcp", "online"),
}
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off", ""})

# ******************************************************************************
# ** TYPED SECTIONS
# ** One frozen dataclass per [section] of defaults.toml. Fields have no
# ** default values on purpose: every value comes from the TOML file.
# ******************************************************************************


@dataclass(frozen=True)
class PathSettings:
    checkpoints_dirname: str
    corpus_filename: str
    context_filename: str
    artefact_infix: str


@dataclass(frozen=True)
class EngineSettings:
    default_domain: str
    poll_interval_s: float
    stop_timeout_s: float
    concurrent_sources: bool
    log_top_papers: int
    card_top_papers: int
    log_abstract_chars: int
    reminder_search: str


@dataclass(frozen=True)
class StageSettings:
    search: bool
    rerank: bool
    write_log: bool
    write_cards: bool
    write_papers: bool
    record_corpus: bool
    write_meta_log: bool


@dataclass(frozen=True)
class SeveritySettings:
    levels: tuple[str, ...]
    fallback_evidence: str
    fallback_structural: str


@dataclass(frozen=True)
class HttpSettings:
    timeout_s: float
    max_retries: int
    backoff_base_s: float
    user_agent: str
    mailto: str
    keep_alive: bool
    compression: bool
    cache_ttl_s: float
    cache_max_entries: int
    max_redirects: int
    max_retry_after_s: float
    respect_rate_limit_headers: bool


@dataclass(frozen=True)
class QuerySettings:
    min_token_length: int
    stopwords: tuple[str, ...]


@dataclass(frozen=True)
class SourceSettings:
    name: str
    adapter: str
    kind: str
    enabled: bool
    general: bool
    endpoint: str
    lane: str
    delay_s: float
    max_results: int
    filter: str
    venue: str
    api_key: str
    initial_keywords: int
    min_keywords: int
    min_query_coverage: float
    replay: str

    def coverage_floor(self, default: float) -> float:
        """Lexical gate of this source: its own value, or ``default`` when it is -1."""
        return default if self.min_query_coverage < 0 else self.min_query_coverage


@dataclass(frozen=True)
class ExpansionSettings:
    enabled: bool
    semantic: bool
    citations: bool
    directions: tuple[str, ...]
    seeds_from_references: bool
    seeds_from_papers: int
    papers_as_seeds: str
    max_seeds: int
    weaknesses: str
    repeat: str


@dataclass(frozen=True)
class SemanticSettings:
    model: str
    models_dir: str
    min_similarity: float
    rerank: bool
    max_tokens: int


@dataclass(frozen=True)
class LiteratureSettings:
    max_results_per_source: int


@dataclass(frozen=True)
class ScoringSettings:
    title_overlap: float
    abstract_overlap: float
    recency_per_year: float
    recency_max_years: int
    recency_base_year: int
    citation_log_weight: float


@dataclass(frozen=True)
class DedupSettings:
    jaccard_tau: float


@dataclass(frozen=True)
class ScreeningSettings:
    retracted: str
    min_query_coverage: float
    gate: str


@dataclass(frozen=True)
class RerankerSettings:
    blend_mode: str
    weight: float
    floor: float
    rrf_k: int


@dataclass(frozen=True)
class CorpusSettings:
    search_k: int
    ranking: str
    bm25_k1: float
    bm25_b: float


@dataclass(frozen=True)
class LoggingSettings:
    level: str
    format: str
    destination: str
    file: str


@dataclass(frozen=True)
class McpSettings:
    root: str
    online: bool
    transport: str


# ******************************************************************************
# ** SETTINGS ROOT
# ** Aggregates the sections, keeps the merged raw mapping for display and for
# ** derived copies (with_overrides), and records where values came from.
# ******************************************************************************


@dataclass(frozen=True)
class Settings:
    """Complete, validated configuration of LAPPATO_MCB.

    Attributes:
        paths, engine, stages, severity, http, query, literature, scoring,
        dedup, screening, reranker, corpus, expansion, semantic, logging, mcp:
        One typed section each.
        sources: Source name -> settings, in the order of the TOML file.
        thresholds: Domain -> {threshold name: value} overrides.
        origin: Files and variables the values were read from.
    """

    paths: PathSettings
    engine: EngineSettings
    stages: StageSettings
    severity: SeveritySettings
    http: HttpSettings
    query: QuerySettings
    sources: Mapping[str, SourceSettings]
    literature: LiteratureSettings
    scoring: ScoringSettings
    dedup: DedupSettings
    screening: ScreeningSettings
    reranker: RerankerSettings
    corpus: CorpusSettings
    expansion: ExpansionSettings
    semantic: SemanticSettings
    logging: LoggingSettings
    mcp: McpSettings
    thresholds: Mapping[str, Mapping[str, float]]
    origin: tuple[str, ...] = ()
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def enabled_sources(self) -> tuple[str, ...]:
        """Names of the sources with ``enabled = true``, in file order."""
        return tuple(name for name, s in self.sources.items() if s.enabled)

    def general_sources(self) -> tuple[str, ...]:
        """Enabled sources queried when a weakness names none."""
        return tuple(name for name, s in self.sources.items() if s.enabled and s.general)

    def source_with_adapter(self, adapter: str) -> str | None:
        """First enabled source served by ``adapter``, or None."""
        return next((n for n, s in self.sources.items() if s.enabled and s.adapter == adapter), None)

    def with_overrides(self, overrides: Mapping[str, Any]) -> Settings:
        """Return a copy with ``overrides`` (nested like the TOML file) applied.

        Args:
            overrides: e.g. ``{"stages": {"search": False}}``.

        Returns:
            A new, validated Settings; ``self`` is left unchanged.

        Raises:
            ConfigurationError: An override names an unknown key or has a bad type.
        """
        merged = _deep_merge(_thaw(self.raw), overrides, where="overrides")
        return _build_settings(merged, self.origin + ("overrides",))

    def to_dict(self) -> dict[str, Any]:
        """Return the merged configuration as plain, JSON-serialisable data."""
        out = _thaw(self.raw)
        for source in out.get("sources", {}).values():
            if source.get("api_key"):
                source["api_key"] = "***"
        return out


# ******************************************************************************
# ** LOADING
# ** defaults.toml  <-  user file  <-  environment, then strict validation.
# ******************************************************************************


def load_settings(
    path: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Read and validate the configuration.

    Args:
        path: User TOML file. Defaults to ``$LAPPATO_MCB_CONFIG``, else
            ``./lappato_mcb.toml`` when it exists, else none.
        environ: Environment to read overrides from (default ``os.environ``).

    Returns:
        The validated settings.

    Raises:
        ConfigurationError: A file cannot be parsed, or a key or value is invalid.
    """
    env = os.environ if environ is None else environ
    raw = _complete_sources(_read_toml(DEFAULTS_PATH))
    origin = [str(DEFAULTS_PATH)]

    user_file = _user_file(path, env)
    if user_file is not None:
        raw = _complete_sources(_deep_merge(raw, _read_toml(user_file), where=str(user_file)))
        origin.append(str(user_file))

    env_overrides = _environment_overrides(raw, env)
    if env_overrides:
        raw = _deep_merge(raw, env_overrides, where="environment")
        origin.append("environment")
    return _build_settings(raw, tuple(origin))


_ACTIVE: Settings | None = None
_ACTIVE_LOCK = threading.Lock()


def get_settings() -> Settings:
    """Return the process-wide settings, loading them on first use."""
    global _ACTIVE
    if _ACTIVE is None:
        with _ACTIVE_LOCK:
            if _ACTIVE is None:
                _ACTIVE = load_settings()
    return _ACTIVE


def set_settings(settings: Settings | None) -> None:
    """Replace the process-wide settings; ``None`` reloads them on next use."""
    global _ACTIVE
    with _ACTIVE_LOCK:
        _ACTIVE = settings


def _user_file(path: str | Path | None, env: Mapping[str, str]) -> Path | None:
    if path is not None:
        candidate = Path(path).expanduser()
        if not candidate.is_file():
            raise ConfigurationError(f"configuration file not found: {candidate}")
        return candidate
    if env.get(USER_FILE_ENV):
        return _user_file(env[USER_FILE_ENV], {})
    local = Path.cwd() / USER_FILE_NAME
    return local if local.is_file() else None


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigurationError(
            f"cannot parse {path}: {exc}",
            hint="Check the TOML syntax at the reported line.",
        ) from exc


def _environment_overrides(raw: Mapping[str, Any], env: Mapping[str, str]) -> dict:
    """Translate LAPPATO_MCB__A__B=value (and legacy names) into a nested dict."""
    out: dict[str, Any] = {}
    for name, keys in LEGACY_ENV.items():
        if env.get(name, "").strip():
            _assign(out, list(keys), _parse_env_value(env[name], _lookup(raw, keys)))
    for name, value in env.items():
        if not name.startswith(ENV_PREFIX):
            continue
        parts = name[len(ENV_PREFIX):].split("__")
        keys = _match_keys(raw, [p.lower() for p in parts], name)
        _assign(out, keys, _parse_env_value(value, _lookup(raw, keys)))
    return out


def _lookup(raw: Mapping[str, Any], keys: Sequence[str]) -> Any:
    """Current value at ``keys`` in ``raw``, or None."""
    node: Any = raw
    for key in keys:
        if not isinstance(node, Mapping):
            return None
        node = node.get(key)
    return node


def _match_keys(raw: Mapping[str, Any], wanted: list[str], var: str) -> list[str]:
    """Map lower-case path segments onto the real (case-sensitive) TOML keys."""
    keys: list[str] = []
    node: Any = raw
    for part in wanted:
        if not isinstance(node, Mapping):
            raise ConfigurationError(f"{var}: too many segments")
        match = next((k for k in node if k.lower() == part), None)
        if match is None and keys[:1] == ["thresholds"]:
            match = part  # threshold tables are open: new domains and keys
        if match is None:
            raise ConfigurationError(
                f"{var}: unknown key {part!r}",
                hint="Variable names mirror defaults.toml: LAPPATO_MCB__SECTION__KEY.",
            )
        keys.append(match)
        node = node.get(match, {}) if isinstance(node, Mapping) else None
    return keys


def _parse_env_value(raw: str, current: Any = None) -> Any:
    """Parse a TOML literal (30, true, "x", [..]); fall back to the plain string.

    ``current`` is the value being overridden: for a boolean key, ``1``/``0``,
    ``yes``/``no`` and ``on``/``off`` are booleans too (as in 1.x).
    """
    text = raw.strip()
    if text.lower() in _TRUTHY | _FALSY and (isinstance(current, bool) or not text.isdigit()):
        return text.lower() in _TRUTHY
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text


def _assign(target: dict, keys: list[str], value: Any) -> None:
    for key in keys[:-1]:
        target = target.setdefault(key, {})
    target[keys[-1]] = value


def _complete_sources(raw: dict[str, Any]) -> dict[str, Any]:
    """Fill every [sources.*] table with the [source_defaults] keys it omits.

    Source tables then list only what differs from the template, while every
    key stays addressable by a user file or an environment variable.
    """
    template = raw.get("source_defaults") or {}
    for name, table in (raw.get("sources") or {}).items():
        if isinstance(table, Mapping):
            raw["sources"][name] = {**copy.deepcopy(dict(template)), **table}
    return raw


def _deep_merge(
    base: Mapping[str, Any],
    update: Mapping[str, Any],
    *,
    where: str,
    path: tuple[str, ...] = (),
) -> dict:
    """Merge ``update`` into a copy of ``base``, rejecting keys base does not have.

    New keys are allowed only where the schema is open: new source tables
    under ``[sources]`` and anything under ``[thresholds]``.
    """
    out = copy.deepcopy(dict(base))
    open_level = path == ("sources",) or path[:1] == ("thresholds",)
    for key, value in update.items():
        if key not in out and not open_level:
            dotted = ".".join((*path, key))
            raise ConfigurationError(
                f"{where}: unknown configuration key {dotted!r}",
                hint="Compare with lappato_mcb/foundation/defaults.toml.",
            )
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _deep_merge(out[key], value, where=where, path=(*path, key))
        else:
            out[key] = copy.deepcopy(value)
    return out


# ******************************************************************************
# ** VALIDATION
# ** Strict construction of the dataclasses: unknown keys, missing keys and
# ** wrong types all raise ConfigurationError naming the offending key.
# ******************************************************************************


def _build_settings(raw: Mapping[str, Any], origin: tuple[str, ...]) -> Settings:
    sections = {
        "paths": PathSettings, "engine": EngineSettings, "stages": StageSettings,
        "severity": SeveritySettings, "http": HttpSettings, "query": QuerySettings,
        "literature": LiteratureSettings, "scoring": ScoringSettings,
        "dedup": DedupSettings, "screening": ScreeningSettings, "reranker": RerankerSettings, "corpus": CorpusSettings,
        "expansion": ExpansionSettings, "semantic": SemanticSettings,
        "logging": LoggingSettings, "mcp": McpSettings,
    }
    known = set(sections) | {"sources", "source_defaults", "thresholds"}
    unknown = set(raw) - known
    if unknown:
        raise ConfigurationError(f"unknown configuration section(s): {sorted(unknown)}")
    built = {name: _build(cls, raw.get(name, {}), name) for name, cls in sections.items()}
    template = raw.get("source_defaults") or {}
    sources = {
        name: _build(SourceSettings, {**template, **table, "name": name}, f"sources.{name}")
        for name, table in (raw.get("sources") or {}).items()
    }
    thresholds = {
        domain: MappingProxyType({k: _as_float(v, f"thresholds.{domain}.{k}") for k, v in table.items()})
        for domain, table in (raw.get("thresholds") or {}).items()
    }
    settings = Settings(
        **built,
        sources=MappingProxyType(sources),
        thresholds=MappingProxyType(thresholds),
        origin=origin,
        raw=MappingProxyType(copy.deepcopy(dict(raw))),
    )
    _check_consistency(settings)
    return settings


def _build(cls: type, table: Mapping[str, Any], where: str) -> Any:
    if not isinstance(table, Mapping):
        raise ConfigurationError(f"[{where}] must be a table")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in fields(cls)}
    unknown = set(table) - names
    missing = names - set(table)
    if unknown:
        raise ConfigurationError(f"[{where}] unknown key(s): {sorted(unknown)}")
    if missing:
        raise ConfigurationError(f"[{where}] missing key(s): {sorted(missing)}")
    return cls(**{n: _coerce(table[n], hints[n], f"{where}.{n}") for n in names})


def _coerce(value: Any, hint: Any, where: str) -> Any:
    if hint is bool:
        if isinstance(value, bool):
            return value
        raise ConfigurationError(f"{where} must be true or false, got {value!r}")
    if hint is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        raise ConfigurationError(f"{where} must be an integer, got {value!r}")
    if hint is float:
        return _as_float(value, where)
    if hint is str:
        if isinstance(value, str):
            return value
        raise ConfigurationError(f"{where} must be a string, got {value!r}")
    if typing.get_origin(hint) is tuple:
        if isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
            return tuple(value)
        raise ConfigurationError(f"{where} must be a list of strings, got {value!r}")
    raise ConfigurationError(f"{where}: unsupported type {hint!r}")  # pragma: no cover


def _as_float(value: Any, where: str) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    raise ConfigurationError(f"{where} must be a number, got {value!r}")


def _check_consistency(s: Settings) -> None:
    """Cross-field rules that a single type check cannot express."""
    rules = [
        (s.reranker.blend_mode in ("additive", "rrf"),
         "reranker.blend_mode must be 'additive' or 'rrf'"),
        (0.0 < s.dedup.jaccard_tau <= 1.0, "dedup.jaccard_tau must be in (0, 1]"),
        (s.severity.fallback_evidence in s.severity.levels,
         "severity.fallback_evidence must be one of severity.levels"),
        (s.severity.fallback_structural in s.severity.levels,
         "severity.fallback_structural must be one of severity.levels"),
        (s.logging.format in ("json", "text"), "logging.format must be 'json' or 'text'"),
        (s.logging.destination in ("stderr", "file"),
         "logging.destination must be 'stderr' or 'file'"),
        (s.http.max_retries >= 0 and s.http.timeout_s > 0,
         "http.max_retries must be >= 0 and http.timeout_s > 0"),
        (s.engine.poll_interval_s > 0, "engine.poll_interval_s must be > 0"),
        (s.literature.max_results_per_source >= 1,
         "literature.max_results_per_source must be >= 1"),
        (s.corpus.ranking in ("bm25", "overlap", "hybrid"),
         "corpus.ranking must be 'bm25', 'overlap' or 'hybrid'"),
        (s.corpus.bm25_k1 >= 0 and 0.0 <= s.corpus.bm25_b <= 1.0,
         "corpus.bm25_k1 must be >= 0 and corpus.bm25_b in [0, 1]"),
        (s.screening.retracted in ("drop", "flag", "keep"),
         "screening.retracted must be 'drop', 'flag' or 'keep'"),
        (0.0 <= s.screening.min_query_coverage <= 1.0,
         "screening.min_query_coverage must be in [0, 1]"),
        (s.screening.gate in ("lexical", "semantic", "both"),
         "screening.gate must be 'lexical', 'semantic' or 'both'"),
        (0.0 <= s.semantic.min_similarity <= 1.0, "semantic.min_similarity must be in [0, 1]"),
        (s.semantic.max_tokens >= 1, "semantic.max_tokens must be >= 1"),
        (set(s.expansion.directions) <= {"forward", "backward", "related"},
         "expansion.directions must be a subset of ['forward', 'backward', 'related']"),
        (s.expansion.seeds_from_papers >= 0 and s.expansion.max_seeds >= 0,
         "expansion.seeds_from_papers and expansion.max_seeds must be >= 0"),
        (s.expansion.papers_as_seeds in ("without_references", "always"),
         "expansion.papers_as_seeds must be 'without_references' or 'always'"),
        (s.expansion.weaknesses in ("detected", "all"),
         "expansion.weaknesses must be 'detected' or 'all'"),
        (s.expansion.repeat in ("once", "always"), "expansion.repeat must be 'once' or 'always'"),
        (s.engine.reminder_search in ("once", "always", "never"),
         "engine.reminder_search must be 'once', 'always' or 'never'"),
        (s.http.cache_ttl_s >= 0 and s.http.cache_max_entries >= 0 and s.http.max_redirects >= 0,
         "http.cache_ttl_s, http.cache_max_entries and http.max_redirects must be >= 0"),
        # The server has no authentication: it is served over stdio only.
        (s.mcp.transport == "stdio", "mcp.transport must be 'stdio'"),
    ]
    for source in s.sources.values():
        rules.append((source.delay_s >= 0 and source.max_results >= 1,
                      f"sources.{source.name}: delay_s >= 0 and max_results >= 1"))
        rules.append((not source.enabled or bool(source.endpoint),
                      f"sources.{source.name} is enabled but has no endpoint"))
        rules.append((source.min_query_coverage == -1.0 or 0.0 <= source.min_query_coverage <= 1.0,
                      f"sources.{source.name}.min_query_coverage must be -1 or in [0, 1]"))
        rules.append((source.replay in ("search", "exact"),
                      f"sources.{source.name}.replay must be 'search' or 'exact'"))
        rules.append((source.kind in ("scholarly", "web"),
                      f"sources.{source.name}.kind must be 'scholarly' or 'web'"))
        rules.append((not (source.enabled and source.adapter == "brave" and not source.api_key),
                      f"sources.{source.name} uses the Brave Search API, which needs api_key"))
    for ok, message in rules:
        if not ok:
            raise ConfigurationError(message)


def _thaw(value: Any) -> Any:
    """Deep-copy mapping proxies back into plain dicts."""
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(v) for v in value]
    return value


__all__ = [
    "DEFAULTS_PATH",
    "ENV_PREFIX",
    "USER_FILE_ENV",
    "USER_FILE_NAME",
    "ExpansionSettings",
    "SemanticSettings",
    "Settings",
    "SourceSettings",
    "get_settings",
    "load_settings",
    "set_settings",
]
