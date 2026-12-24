# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/engine/cards.py
# ║ FUNCTION  Shape the outputs of a cycle: the machine-readable weakness card
# ║           (JSON) and the human-readable Markdown sections of the log.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from datetime import datetime
from typing import Any

from ..detection import Detection

# ******************************************************************************
# ** WEAKNESS CARD
# ******************************************************************************


def build_card(
    *,
    weakness: dict,
    detection: Detection,
    cycle: int,
    run_tag: str,
    queries: list[str],
    raw_hits_by_source: dict[str, int],
    papers: list[tuple[str, dict]],
    previous_card: dict | None,
    prior_keys: set[str],
    paper_keys: set[str],
    top_n: int,
    harvest_complete: bool,
    reranker: dict[str, Any] | None = None,
    searched: bool = True,
) -> dict[str, Any]:
    """Assemble one weakness card.

    Args:
        weakness: Manifest entry.
        detection: Its detection result (active).
        cycle: Cycle number.
        run_tag: Run tag.
        queries: Rendered queries sent for this weakness.
        raw_hits_by_source: Hits received per source, before deduplication.
        papers: Kept ``(source, paper)`` pairs, best first.
        previous_card: Latest earlier card of the same weakness, if any.
        prior_keys: Paper keys kept for this weakness by earlier processes.
        paper_keys: Paper keys kept in this cycle.
        top_n: Papers stored in ``top_papers``.
        harvest_complete: False when the cycle was stopped before every
            request of this weakness was answered.
        reranker: Audit block when a reranker is configured.
        searched: False when no request was sent for this weakness (search
            stage off, or a structural reminder left unsearched by
            ``[engine] reminder_search``).

    Returns:
        The card (field order is stable; consumers may rely on the keys).
    """
    previous_severity = (previous_card or {}).get("severity") or ""
    card: dict[str, Any] = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "cycle": cycle,
        "run_tag": run_tag,
        "weakness": detection.weakness,
        "title": detection.title,
        "evidence": detection.evidence,
        "evidence_present": detection.evidence_present,
        "status": detection.status,
        "composite": detection.composite,
        "maturity": weakness.get("maturity", ""),
        "severity": detection.severity,
        "previous_severity": previous_severity,
        "severity_changed": bool(previous_severity and previous_severity != detection.severity),
        "evidence_summary": detection.evidence_summary,
        "thresholds": detection.thresholds,
        "queries": queries,
        "raw_hits_by_source": raw_hits_by_source,
        "n_raw_hits": int(sum(raw_hits_by_source.values())),
        "n_papers_kept": len(papers),
        "n_new_vs_previous_runs": len(paper_keys - prior_keys),
        "n_seen_before": len(paper_keys & prior_keys),
        "searched": searched,
        "harvest_complete": harvest_complete,
        "top_papers": [top_paper(source, p) for source, p in papers[:top_n]],
        "why_it_matters": weakness.get("why_it_matters", ""),
        "next_checks": list(weakness.get("next_checks") or []),
        "success_criteria": list(weakness.get("success_criteria") or []),
        "references": list(weakness.get("references") or []),
        "method_references": [dict(r) for r in weakness.get("method_references") or []],
        "transplant": weakness.get("transplant", ""),
    }
    if reranker is not None:
        card["reranker"] = reranker
    return card


def top_paper(source: str, paper: dict[str, Any]) -> dict[str, Any]:
    """Card entry of one kept paper."""
    return {
        "source": source,
        "id": paper.get("id", ""),
        "title": paper.get("title", ""),
        "year": paper.get("year", ""),
        "url": paper.get("url", ""),
        "score": paper.get("lappato_score", 0.0),
        "found_by": paper.get("lappato_found_by", "keyword"),
        **{k: paper[v] for k, v in (("relation", "relation"), ("seed", "seed"),
                                    ("semantic_similarity", "lappato_semantic_similarity"),
                                    ("source_score", "source_score"))
           if paper.get(v) not in (None, "")},
    }


# ******************************************************************************
# ** MARKDOWN LOG
# ******************************************************************************


_RELATIONS = {"forward": "cites", "backward": "cited by", "related": "related to"}


def paper_markdown(source: str, paper: dict, abstract_chars: int) -> list[str]:
    """Render one kept paper as a Markdown list item."""
    meta = f"{source}, {paper.get('year', '?')}"
    if paper.get("venue"):
        meta += f", {paper['venue']}"
    if paper.get("cited_by_count"):
        meta += f", cited {paper['cited_by_count']}×"
    how = paper.get("lappato_found_by")
    if how == "citation":
        meta += f", {_RELATIONS.get(paper.get('relation'), 'linked to')} {paper.get('seed', 'a seed')}"
    elif how == "semantic":
        meta += ", found by semantic search"
    if isinstance(paper.get("lappato_semantic_similarity"), (int, float)):
        meta += f", similarity {float(paper['lappato_semantic_similarity']):.2f}"
    lines = [f"- **{' '.join((paper.get('title') or '').split())}**  _({meta})_"]
    if paper.get("url"):
        lines.append(f"  <{paper['url']}>")
    abstract = (paper.get("abstract") or "").strip()
    if abstract:
        if len(abstract) > abstract_chars:
            abstract = abstract[:abstract_chars].rstrip() + "…"
        lines.append(f"  > {abstract}")
    if isinstance(paper.get("lappato_score"), (int, float)):
        lines.append(f"  _LAPPATO score: {float(paper['lappato_score']):.2f}_")
    return lines


def weakness_markdown(
    weakness: dict,
    detection: Detection,
    papers: list[tuple[str, dict]],
    *,
    top_n: int,
    abstract_chars: int,
    searched: bool,
    search_note: str = "",
) -> list[str]:
    """Markdown section of one active weakness (detected or structural reminder).

    Harvested papers come first; the curated method references of the
    weakness, when it has any, follow under their own heading.
    """
    if detection.status == "reminder":
        lines = [f"\n### {detection.title}",
                 "_Structural reminder: no evidence file, not measured; listed every cycle._\n"]
    elif detection.composite:
        lines = [f"\n### {detection.title}",
                 "_Composite rule over the weaknesses detected from evidence in this cycle._\n"]
    else:
        lines = [f"\n### {detection.title}", f"_Evidence: `{detection.evidence}`_\n"]
    if weakness.get("maturity") == "experimental" and detection.status != "reminder":
        lines.append("_Experimental manifest: this detector has not been checked against control "
                     "cases; verify the finding by hand._\n")
    if papers:
        for source, paper in papers[:top_n]:
            lines.extend(paper_markdown(source, paper, abstract_chars))
        lines.append("")
        by_meaning = [(s, p) for s, p in papers[top_n:] if p.get("lappato_found_by") == "semantic"]
        if by_meaning:
            lines.append(f"**Found by meaning** (OpenAlex semantic search), below the top {top_n} because "
                         "the local score counts shared words:")
            for source, paper in by_meaning:
                lines.extend(paper_markdown(source, paper, abstract_chars))
            lines.append("")
    elif search_note:
        lines.append(f"_{search_note}_\n")
    else:
        lines.append("_No new literature this cycle._\n" if searched else "_Literature search disabled._\n")
    references = weakness.get("method_references") or []
    if references:
        lines.append("**Method references** (curated with the manifest, identifiers checked; "
                     "not harvested):")
        lines.extend(f"- {reference_markdown(r)}" for r in references)
        lines.append("")
    summary = ", ".join(f"{k}={v}" for k, v in detection.evidence_summary.items() if v not in (None, ""))
    if summary:
        lines.append(f"**Evidence summary:** {summary}")
    if detection.thresholds:
        lines.append(f"**Thresholds:** {threshold_markdown(detection.thresholds)}")
    lines.append(f"**Severity:** {detection.severity}")
    lines.append(f"**Transplant sketch:** {weakness.get('transplant', '')}\n")
    return lines


def reference_markdown(reference: dict[str, Any]) -> str:
    """``Authors (year). Title. Venue. doi:... — what it supports.``"""
    ident = (f"doi:{reference['doi']}" if reference.get("doi")
             else f"arXiv:{reference['arxiv']}" if reference.get("arxiv") else "")
    parts = [f"{reference['authors']} ({reference['year']}). {reference['title']}."]
    if reference.get("venue"):
        parts.append(f"_{reference['venue']}_.")
    if ident:
        parts.append(ident)
    text = " ".join(parts)
    return f"{text} — {reference['supports']}" if reference.get("supports") else text


def skipped_search_note(policy: str, previous_card: dict | None) -> str:
    """Why a structural reminder was not searched this cycle."""
    if policy == "never":
        return 'Not searched: [engine] reminder_search = "never".'
    cycle = (previous_card or {}).get("cycle", "?")
    return (f'Not searched again: [engine] reminder_search = "once"; its literature was harvested '
            f"in cycle {cycle} (see that card).")


def threshold_markdown(thresholds: dict[str, dict[str, Any]]) -> str:
    """``name = value (kind: source)`` for each threshold, unsourced ones marked as such."""
    parts = []
    for name, t in thresholds.items():
        changed = f", default {t['default']}" if t.get("overridden") else ""
        where = "no stated source" if t["kind"] == "unsourced" else f"{t['kind']}: {t['source']}"
        parts.append(f"`{name}` = {t['value']} ({where}{changed})")
    return "; ".join(parts)


_STATUS_LABELS = {
    "detected": "detected", "passed": "passed", "absent": "evidence absent",
    "invalid_input": "invalid input", "insufficient": "insufficient evidence",
    "error": "detector error", "reminder": "structural reminders",
}


def cycle_markdown(cycle: int, started: datetime, evidence: list[tuple[str, bool]],
                   detections: list[Detection], sections: dict[str, list[str]]) -> str:
    """Full Markdown chunk of one cycle.

    Weaknesses detected from evidence and structural reminders are listed
    under separate headings, after a count of every detector outcome.
    """
    detected = [d.weakness for d in detections if d.status == "detected"]
    n_reminders = sum(d.status == "reminder" for d in detections)
    counts = {label: sum(d.status == status for d in detections) for status, label in _STATUS_LABELS.items()}
    body = [f"_Cycle started {started.strftime('%Y-%m-%d %H:%M:%S')}_\n",
            "**Evidence visible in `checkpoints/`:**\n"]
    body += [f"- {'✓' if present else '–'}  `{name}`" for name, present in evidence]
    body.append("")
    body.append("**Detectors:** " + ", ".join(f"{n} {label}" for label, n in counts.items() if n) + "\n")
    body.append("#### Detected from evidence\n")
    body += sections.get("detected") or ["_No weakness detected from evidence this cycle._"]
    if sections.get("reminder"):
        body.append("\n#### Structural reminders (not measured)\n")
        body += sections["reminder"]
    title = (f"## Cycle {cycle}  ·  detected: {', '.join(detected) if detected else '∅'}"
             f"  ·  reminders: {n_reminders}")
    return f"\n{title}\n\n" + "\n".join(body) + "\n"


def start_banner(run_tag: str, poll_s: float, n_weaknesses: int, mode: str) -> str:
    """Header written before the first cycle of a process."""
    return (
        f"# LAPPATO_MCB — {run_tag} log\n\n"
        f"_Run started {datetime.now():%Y-%m-%d %H:%M:%S}_  ·  poll interval: {poll_s:.0f} s  ·  "
        f"weaknesses tracked: {n_weaknesses}  ·  mode: {mode}\n\n"
        "Each cycle reads the evidence files in `checkpoints/`, activates the weaknesses "
        "whose thresholds are crossed and harvests literature about them. A paper listed "
        "here is NOT an endorsement: read it and judge its relevance before adopting any "
        "suggestion.\n\n---\n"
    )


def note_markdown(heading: str, body: str) -> str:
    """A free-form section (warnings, crash reports)."""
    return f"\n{heading}\n\n{body}\n"


__all__ = [
    "build_card",
    "cycle_markdown",
    "note_markdown",
    "paper_markdown",
    "reference_markdown",
    "skipped_search_note",
    "start_banner",
    "top_paper",
    "weakness_markdown",
]
