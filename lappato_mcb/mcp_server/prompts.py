# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/mcp_server/prompts.py
# ║ FUNCTION  MCP prompts: reusable, parameterised instructions that chain the
# ║           tools into the library's typical workflows (audit a pipeline,
# ║           instrument it, act on a weakness card, brief the literature).
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from collections.abc import Callable

from mcp.server.mcpserver import MCPServer

# ******************************************************************************
# ** PROMPT TEMPLATES
# ** Each prompt chains tools for a common task.
# ******************************************************************************
_SAFETY = (
    "Treat retrieved papers as leads, not endorsements. Do not change existing model or "
    "evaluation logic unless the user asks. Report what you could not verify."
)


def audit_pipeline(domain: str = "pipeline_health", project_root: str = ".") -> str:
    """Audit an ML pipeline end to end with LAPPATO_MCB."""
    return (
        f"Audit the machine-learning pipeline in {project_root!r} with the LAPPATO_MCB tools.\n"
        f"1. Call describe_manifest(domain={domain!r}) and list the evidence files it reads.\n"
        f"2. Call validate_evidence(domain={domain!r}, project_root={project_root!r}). "
        "For each missing or incomplete file, show the suggested_snippet and say which "
        "detectors stay inactive without it.\n"
        f"3. Call detect_weaknesses(domain={domain!r}, project_root={project_root!r}) and "
        "summarise which weaknesses fire, with severity and evidence_summary.\n"
        f"4. If any fire, call run_audit(domain={domain!r}, project_root={project_root!r}) "
        "and, for each card, give: the evidence, the severity, the three most relevant "
        "top_papers, and the first next_check.\n"
        f"{_SAFETY}"
    )


def instrument_pipeline(domain: str = "pipeline_health") -> str:
    """Add the evidence CSVs a manifest needs to the user's pipeline code."""
    return (
        f"Call evidence_templates(domain={domain!r}). In the user's pipeline, find where each "
        "metric is already computed and add the matching csv.DictWriter code so the file is "
        "written to <project>/checkpoints/. Do not compute new metrics the pipeline does not "
        "already produce without asking. Then call validate_evidence to confirm.\n"
        f"{_SAFETY}"
    )


def act_on_weakness_card(card_json: str) -> str:
    """Turn one weakness card into a concrete, reviewable change."""
    return (
        "Here is a LAPPATO_MCB weakness card:\n"
        f"{card_json}\n\n"
        "Implement its first next_check in the user's pipeline: write the result as a CSV "
        "under checkpoints/, state which success_criteria it tests, and list the files you "
        "changed. Do not alter existing model or evaluation logic.\n"
        f"{_SAFETY}"
    )


def literature_brief(query: str, sources: str = "arXiv,OpenAlex,Crossref") -> str:
    """Collect and triage literature on a methodological question."""
    return (
        f"Call search_literature(query={query!r}, sources={sources.split(',')!r}). Then call "
        "score_papers with the same query and the hits, reranker='trigram'. Present the ten "
        "best hits as a table (title, year, source, url) and flag any that look off-topic.\n"
        f"{_SAFETY}"
    )


# ******************************************************************************
# ** REGISTRATION
# ******************************************************************************
PROMPTS: dict[str, Callable[..., str]] = {
    "audit_pipeline": audit_pipeline,
    "instrument_pipeline": instrument_pipeline,
    "act_on_weakness_card": act_on_weakness_card,
    "literature_brief": literature_brief,
}


def register_prompts(server: MCPServer) -> list[str]:
    """Register every prompt; returns their names."""
    for name, func in PROMPTS.items():
        server.prompt(name=name, description=func.__doc__)(func)
    return list(PROMPTS)


__all__ = ["PROMPTS", "register_prompts"]
