# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/operations/catalog/manifests.py
# ║ FUNCTION  Operations that describe the domain knowledge: which manifests
# ║           exist, what each detector reads and searches, and its thresholds.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from typing import Any

from ... import manifests
from ...detection import is_composite
from ...foundation.errors import SchemaNotFoundError
from ...foundation.thresholds import Provenance
from ...validation import list_schema_domains, load_schema
from ..context import OperationContext
from ..registry import Domain, operation


# ******************************************************************************
# ** MANIFESTS
# ******************************************************************************
@operation(category="manifests", title="List manifests", read_only=True)
async def list_manifests(ctx: OperationContext) -> dict[str, Any]:
    """List every registered domain manifest.

    Start here to choose the domain matching a pipeline; ``pipeline_health``
    is domain-agnostic.

    Returns:
        ``{"manifests": [...]}`` with, per domain: ``domain``, ``run_tag``,
        ``n_weaknesses``, ``n_evidence_gated`` (fire only on measured
        evidence: an evidence CSV, or for a composite rule the detections of
        the other rules), ``n_composite`` (included in ``n_evidence_gated``),
        ``n_structural``, ``has_evidence_schema`` and ``maturity``
        (``reviewed``: every evidence detector checked against a positive and
        a negative control case; ``experimental``: not validated).
    """
    with_schema = set(list_schema_domains())
    rows = []
    for domain in manifests.DOMAINS:
        manifest, run_tag = manifests.get(domain, ctx.settings)
        structural = sum(1 for w in manifest if _structural(w))
        rows.append({
            "domain": domain, "run_tag": run_tag, "n_weaknesses": len(manifest),
            "n_evidence_gated": len(manifest) - structural,
            "n_composite": sum(1 for w in manifest if is_composite(w)),
            "n_structural": structural,
            "has_evidence_schema": domain in with_schema,
            "maturity": manifests.maturity(domain),
        })
    return {"manifests": rows}


@operation(category="manifests", title="Describe a manifest", read_only=True,
           examples=({"domain": "timeseries"},))
async def describe_manifest(ctx: OperationContext, domain: Domain) -> dict[str, Any]:
    """Describe the weaknesses a manifest detects and the evidence each one needs.

    Args:
        domain: Domain id (see list_manifests).

    Returns:
        ``{"domain", "run_tag", "maturity", "weaknesses", "evidence_schema"}``;
        each weakness has ``id``, ``title``, ``evidence_file`` (None when
        structural or composite), ``structural``, ``composite``, ``sources``,
        ``query_templates``, ``transplant``, ``why_it_matters``,
        ``next_checks``, ``success_criteria`` and ``method_references``
        (curated publications with a DOI or arXiv id; empty for most domains).
    """
    manifest, run_tag = manifests.get(domain, ctx.settings)
    try:
        schema = load_schema(domain)
    except SchemaNotFoundError:
        schema = None
    return {
        "domain": domain,
        "run_tag": run_tag,
        "maturity": manifests.maturity(domain),
        "weaknesses": [describe_weakness(w, ctx) for w in manifest],
        "evidence_schema": schema,
    }


def _structural(w: dict) -> bool:
    return not w.get("evidence") and not is_composite(w)


def describe_weakness(w: dict, ctx: OperationContext) -> dict[str, Any]:
    """Serializable description of one manifest entry (callables omitted)."""
    return {
        "id": w["id"],
        "title": w["title"],
        "evidence_file": w.get("evidence") or None,
        "structural": _structural(w),
        "composite": is_composite(w),
        "sources": list(w.get("sources") or ctx.settings.general_sources()),
        "query_templates": list(w.get("queries") or []),
        "transplant": w.get("transplant", ""),
        "why_it_matters": w.get("why_it_matters", ""),
        "next_checks": list(w.get("next_checks") or []),
        "success_criteria": list(w.get("success_criteria") or []),
        "method_references": [dict(r) for r in w.get("method_references") or []],
    }


# ******************************************************************************
# ** THRESHOLDS
# ******************************************************************************
@operation(category="manifests", title="Read thresholds", read_only=True,
           examples=({"domain": "wdbc"},))
async def get_thresholds(ctx: OperationContext, domain: Domain) -> dict[str, Any]:
    """Return the detector thresholds of a domain, with defaults and overrides.

    ``value`` is what an audit run with this configuration uses: the
    default, then ``override_thresholds()`` calls in the same process, then
    ``[thresholds.<domain>]`` of the configuration.

    Args:
        domain: Domain id.

    Each threshold also says where its default comes from: ``kind`` is
    ``citation``, ``convention``, ``definition``, ``demo``, ``setting`` or
    ``unsourced`` (no stated source), and ``source`` gives the citation or
    rationale. Citations are the manifest authors'; LAPPATO_MCB has not
    checked them against the cited texts.

    Args:
        domain: Domain id.

    Returns:
        ``{"domain", "thresholds", "sources"}``; each threshold has ``name``,
        ``value``, ``default``, ``overridden``, ``kind`` and ``source``;
        ``sources`` counts the thresholds per kind.
    """
    current = manifests.thresholds(domain, ctx.settings)
    module = manifests.MODULES[domain]
    defaults = dict(module.DEFAULT_THRESHOLDS)
    table = getattr(module, "THRESHOLDS", None)
    rows = []
    for name in sorted(set(defaults) | set(current)):
        prov = table.provenance(name) if hasattr(table, "provenance") else Provenance()
        rows.append({"name": name, "value": current.get(name), "default": defaults.get(name),
                     "overridden": current.get(name) != defaults.get(name),
                     "kind": prov.kind, "source": prov.describe()})
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["kind"]] = counts.get(row["kind"], 0) + 1
    return {"domain": domain, "thresholds": rows, "sources": counts}
