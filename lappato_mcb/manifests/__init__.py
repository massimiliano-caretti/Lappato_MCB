# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/manifests/__init__.py
# ║ FUNCTION  Registry of the domain manifests: look up (manifest, run_tag)
# ║           by domain id; threshold overrides from the configuration are
# ║           validated on lookup and applied by detection to its run only.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Domain manifests: what each detector reads, when it fires, what it searches.

A manifest is a list of weakness dicts (``id``, ``title``, ``evidence``,
``evidence_check``, ``severity``, ``queries``, ``transplant`` ...). Each
domain module exports ``MANIFEST``, ``RUN_TAG``, ``DEFAULT_THRESHOLDS``,
``THRESHOLDS`` and ``override_thresholds()``. To add a domain, create the
module, append its name to ``DOMAINS`` and ship its evidence schema and
gold set (the test-suite requires both).
"""
from __future__ import annotations

import importlib
from types import ModuleType

from ..foundation import thresholds as threshold_tables
from ..foundation.errors import UnknownDomainError
from ..foundation.settings import Settings, get_settings
from . import method_references

DOMAINS: tuple[str, ...] = (
    "anomaly_detection", "astronomy", "biochemistry", "biology", "causal_ml",
    "chemistry", "clustering", "cybersecurity", "earth_climate", "econometrics",
    "epidemiology", "fairness", "geospatial", "graph_ml", "llm_eval",
    "materials_science", "mathematics", "medical_imaging", "neuroscience", "nlp",
    "pharmacology", "physics", "pipeline_health", "quantum_computing", "rag_eval",
    "recommender", "rl_eval", "robotics", "social_science", "speech_audio",
    "survival", "tabular_generic", "timeseries", "vision", "wdbc",
)

# ******************************************************************************
# ** REGISTRY
# ******************************************************************************

# ******************************************************************************
# ** MATURITY
# ** "reviewed": every detector reading a CSV has a positive and a negative
# ** control case in tests/unit/manifests/test_controls.py (enforced there),
# ** lappato_mcb.capture computes its evidence, and its entries carry curated
# ** method references. "experimental": schema and static checks only; the
# ** detectors have not been run against control cases.
# ******************************************************************************

REVIEWED: tuple[str, ...] = ("fairness", "pipeline_health", "tabular_generic")
MATURITY_LEVELS: dict[str, str] = {
    "reviewed": "every evidence detector checked against a positive and a negative control case",
    "experimental": "schema and static checks only; detectors not validated against control cases",
}


def maturity(domain: str) -> str:
    """``"reviewed"`` or ``"experimental"`` (see :data:`MATURITY_LEVELS`)."""
    return "reviewed" if domain in REVIEWED else "experimental"


MODULES: dict[str, ModuleType] = {d: importlib.import_module(f"{__name__}.{d}") for d in DOMAINS}
for _domain, _module in MODULES.items():
    method_references.attach(_domain, _module.MANIFEST)
    for _weakness in _module.MANIFEST:
        _weakness["maturity"] = maturity(_domain)

REGISTRY: dict[str, tuple[list[dict], str]] = {
    domain: (module.MANIFEST, module.RUN_TAG) for domain, module in MODULES.items()
}


def get(domain: str, settings: Settings | None = None) -> tuple[list[dict], str]:
    """Return ``(manifest, run_tag)`` for a registered domain.

    Threshold overrides found in ``[thresholds.<domain>]`` of the
    configuration are validated here; detection applies them to its own run
    only (see :func:`lappato_mcb.foundation.thresholds.threshold_scope`).

    Args:
        domain: Domain id, e.g. ``"pipeline_health"``.
        settings: Settings to read overrides from (default: process-wide).

    Returns:
        The manifest list and its run tag.

    Raises:
        UnknownDomainError: ``domain`` is not registered (a ``KeyError``).
        ConfigurationError: A configured threshold name does not exist.
    """
    if domain not in REGISTRY:
        raise UnknownDomainError(
            f"unknown manifest domain {domain!r}",
            hint="Call list_manifests (or sorted(manifests.REGISTRY)) for the valid ids.",
            details={"known": sorted(REGISTRY)},
        )
    validate_configured_thresholds(domain, settings or get_settings())
    return REGISTRY[domain]


def thresholds(domain: str, settings: Settings | None = None) -> dict[str, float]:
    """Thresholds a run with ``settings`` uses for ``domain``.

    Defaults, then process-wide ``override_thresholds()`` values, then the
    ``[thresholds.<domain>]`` table of ``settings`` (default: process-wide).
    """
    s = settings or get_settings()
    get(domain, s)
    return threshold_tables.effective(domain, s.thresholds)


# ******************************************************************************
# ** THRESHOLD OVERRIDES FROM CONFIGURATION
# ** Validated on lookup so a typo in the TOML file cannot be silently
# ** ignored; applied only inside detection, for the run that carries them
# ** (foundation.thresholds.threshold_scope), never written into the modules.
# ******************************************************************************


def validate_configured_thresholds(domain: str, settings: Settings) -> None:
    """Check that ``[thresholds.<domain>]`` names only existing thresholds.

    Raises:
        ConfigurationError: A configured threshold name does not exist.
    """
    table = settings.thresholds.get(domain)
    if table:
        threshold_tables.validate({domain: table})


def naive_baseline_manifest(run_tag: str) -> list[dict]:
    """Single untargeted query, the control arm of targeted-vs-naive comparisons."""
    return [{
        "id": "naive_baseline",
        "title": f"Naive baseline query for {run_tag}",
        "evidence": None,
        "evidence_check": None,
        "queries": [f"{run_tag} machine learning classification"],
        "transplant": "(baseline arm — no targeted recommendation)",
    }]


__all__ = [
    "DOMAINS", "MATURITY_LEVELS", "MODULES", "REGISTRY", "REVIEWED", "get", "maturity",
    "naive_baseline_manifest", "thresholds",
]
