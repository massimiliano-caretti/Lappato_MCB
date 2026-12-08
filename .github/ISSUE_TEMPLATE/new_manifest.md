---
name: New manifest / domain
about: Propose a new domain manifest (e.g. computer vision, RL, generative)
title: "[manifest] "
labels: enhancement, manifest
assignees: ''
---

## Domain

<!-- One-line domain id in snake_case (e.g. "medical_imaging", "rl_eval",
"llm_eval"; check `lappato-mcb list-manifests` for the existing ones) and
what kind of pipeline it targets. -->

## Diagnostic CSVs the host pipeline writes

<!-- List each `checkpoints/<name>.csv` the manifest will gate on,
with the columns it expects and how the host pipeline produces it. -->

| File | Columns | Producer |
| --- | --- | --- |
| `<domain>_per_class.csv` | class, precision, recall, f1 | the training or evaluation script |

## Weakness entries

For each entry, provide:

- `id`: short, snake_case identifier.
- `evidence` + `evidence_check`: the file and the boolean function
  that activates the entry (or `None` for a structural entry).
- `severity`: static string or callable returning `info|low|medium|high|critical`.
- `queries`: templated query strings (the shipped manifests use 2 or 3).
- `transplant`: actionable, evidence-grounded recommendation.
- `next_checks` (shipped: 2–3) and `success_criteria` (shipped: 1–2).
- `references`: short list of canonical works (shipped: 3).

## Threshold rationale

For each numeric threshold proposed in `DEFAULT_THRESHOLDS`, cite the
source (paper, reporting checklist, empirical study). Soft heuristics
without a citation should be flagged in the PR description.

## Validation

- [ ] Evidence schema added: `lappato_mcb/manifests/schemas/<domain>.schema.json`
  (required by the tests).
- [ ] Gold set added: `docs/gold_sets/<domain>_gold.json`, at least
  max(10, number of detectors) topics (required by the tests).
- [ ] Domain id added to `DOMAINS` in `lappato_mcb/manifests/__init__.py` and
  to `EXPECTED_DOMAINS` in `tests/unit/manifests/test_registry.py`.
- [ ] Unit tests added for evidence detectors.
- [ ] Optional: a demo under `examples/demos/` that writes the CSVs (only 3
  domains have one), and a report pack registered in `REGISTRY` of
  `lappato_mcb/reporting/packs/__init__.py`.
