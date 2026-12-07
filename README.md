<a id="top"></a>

# LAPPATO_MCB

**Literature-Aware Pipeline Partner for Adaptive Transplant Optimization**

A Python library and an MCP server. It reads the diagnostic files a
machine-learning pipeline already writes. When measured evidence crosses a
documented threshold, it flags a methodological weakness and retrieves
scientific literature about that weakness from arXiv, OpenAlex and Crossref,
and on request from JOSS, Europe PMC and Semantic Scholar. Retracted works are
screened out. Web search through a SearXNG instance or the Brave Search API
can be switched on. An optional web interface, shipped as a separate package,
exposes the same functions in a browser.

[![tests](https://github.com/massimiliano-caretti/Lappato_MCB/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/massimiliano-caretti/Lappato_MCB/actions/workflows/tests.yml)
[![python](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue.svg)](pyproject.toml)
[![dependencies](https://img.shields.io/badge/runtime%20dependencies-0-blue.svg)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![release](https://img.shields.io/github/v/release/massimiliano-caretti/Lappato_MCB?display_name=tag&sort=semver)](https://github.com/massimiliano-caretti/Lappato_MCB/releases)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/overview-dark.svg">
  <img alt="Three panels. 1, your pipeline writes evidence CSVs to checkpoints/. 2, LAPPATO_MCB compares them with documented thresholds (193 detectors in 35 manifests) and queries arXiv, OpenAlex, Crossref and three more sources. 3, it emits weakness cards, for example heteroscedastic_residuals with severity medium." src="docs/figures/overview-light.svg" width="100%">
</picture>

<sub>Figure 1. Every value in the figure comes from one complete cycle on the bundled
time-series demo (2026-10-22). The figures are generated from the code and from frozen run
data by <a href="docs/figures/build_figures.py"><code>docs/figures/build_figures.py</code></a>.</sub>

> [!IMPORTANT]
> **Research software.** LAPPATO_MCB applies fixed, documented heuristics and returns
> pointers to literature. It does not judge the quality of a model or of a paper.
> It is **not a medical device** and must not inform clinical, diagnostic or other
> high-stakes decisions, even though some bundled examples use clinical datasets.
> Read [Limitations](#11-limitations) and the full [Disclaimers](#13-disclaimers)
> before relying on any output.

## Contents

1. [What it does, and what it does not](#1-what-it-does-and-what-it-does-not)
2. [One catalogue, four entry points](#2-one-catalogue-four-entry-points)
3. [Quick start](#3-quick-start)
4. [What the output looks like (real runs)](#4-what-the-output-looks-like-real-runs)
5. [How it works: anatomy and physiology](#5-how-it-works-anatomy-and-physiology)
6. [Manual](#6-manual)
7. [Use by people and by AI assistants](#7-use-by-people-and-by-ai-assistants)
8. [Modularity and scalability](#8-modularity-and-scalability)
9. [What has been measured](#9-what-has-been-measured)
10. [Relation to existing tools](#10-relation-to-existing-tools)
11. [Limitations](#11-limitations)
12. [Not yet implemented](#12-not-yet-implemented)
13. [Disclaimers](#13-disclaimers)
14. [Third-party software, data and trademarks](#14-third-party-software-data-and-trademarks)
15. [License, citation, author](#15-license-citation-author)

---

## 1. What it does, and what it does not

| It does | It does not |
| --- | --- |
| Read CSV files your pipeline writes to `checkpoints/`: per-fold metrics, calibration, residuals, class counts and similar. | Instrument, wrap or modify your model or training loop. |
| Evaluate **evidence-gated detectors**. Each one fires only when its CSV exists and a statistic crosses a threshold written in the manifest. | Fire on missing or unreadable evidence. Detectors are fail-closed. |
| Grade each active weakness (`info`, `low`, `medium`, `high`, `critical`) with the manifest's own rules. | Use a learned model, an LLM or any paid service to decide anything. |
| Send the manifest's queries to arXiv, OpenAlex and Crossref (JOSS, Europe PMC and Semantic Scholar only when a detector or a search names them), drop retracted works, deduplicate across sources and score the hits. | Summarise papers, rank them by meaning, or vouch for them. |
| Search the web through a SearXNG instance you run or the Brave Search API, once you enable one; web hits are labelled `kind = "web"`. | Treat a web page as a scholarly source: web sources are off by default and audits do not query them. |
| Write a human-readable log, a machine-readable **weakness card** per active weakness, a list of papers and per-cycle metrics. | Apply the suggested changes for you. |
| Replay a past harvest offline from a local corpus, with no network access. | Guarantee the same online results on different days (the remote indices change). |

**Shipped coverage** (counted from the code, v2.1.0):

| | |
| --- | --- |
| Domain manifests | **35** |
| Detectors | **193**: 155 evidence-gated, 38 structural (always on) |
| Scholarly sources | arXiv, OpenAlex, Crossref (queried by default); JOSS (a Crossref ISSN filter), Europe PMC, Semantic Scholar (on request) |
| Web search sources | SearXNG (self-hosted), Brave Search API (key required); both disabled by default |
| Operations (shared by Python, CLI, MCP and GUI) | **18** |
| Runtime dependencies of the library | **none** (Python standard library, Python ≥ 3.11) |
| Optional extras | `[mcp]` MCP server · `[reports]` PDF and plots · `[insights]` SciPy statistics · `[examples]` demo dependencies |
| Optional separate package | `gui/`: local web interface (`lappato_mcb_gui`) |

<details>
<summary><b>Coverage by domain</b> (figure)</summary>
<br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/coverage-dark.svg">
  <img alt="35 manifests in three families. Each square is a detector: 155 filled blue squares are evidence-gated, 38 hollow orange squares are structural. pipeline_health has 23 evidence-gated detectors; every other manifest has 5." src="docs/figures/coverage-light.svg" width="100%">
</picture>
</details>

---

## 2. One catalogue, four entry points

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/interfaces-dark.svg">
  <img alt="Four entry points (Python library, lappato-mcb command line, optional MCP server, optional web GUI in a separate package) run the same catalogue of 18 async operations on top of the library's layers. The library never imports the MCP server or the GUI." src="docs/figures/interfaces-light.svg" width="100%">
</picture>

Every capability is an **operation**: a documented `async` function in
[`lappato_mcb/operations/catalog/`](lappato_mcb/operations/catalog/). The
command line, the MCP server and the GUI are generated from that one catalogue.
Their arguments, defaults and descriptions therefore always agree.

- **Library.** `import lappato_mcb` gives you the auditor (`LAPPATO_MCB`), the
  detectors, the literature search and every operation. It has no third-party
  dependencies.
- **Command line.** `lappato-mcb <operation> --arg value` prints JSON. It is
  installed with the library.
- **MCP server (optional).** `lappato-mcb-mcp` exposes the 18 operations as
  [Model Context Protocol](https://modelcontextprotocol.io) tools, with 7
  resources and 4 prompts, so an AI assistant can call them. Install it with
  the `[mcp]` extra.
- **Web GUI (optional, separate).** [`gui/`](gui/) is its own package
  (`lappato_mcb_gui`, command `lappato-mcb-gui`). The library does not depend on
  it and keeps working if the folder is deleted. Two tests check this: an
  architecture test and an import-blocking test in `gui/tests/`.

---

## 3. Quick start

```bash
pip install -e .                  # from a clone: the library and the lappato-mcb command
pip install -e ".[examples]"      # + NumPy, scikit-learn, LightGBM for the demos
```

**A. In Python, alongside training.** A background thread polls `checkpoints/`:

```python
from pathlib import Path
from lappato_mcb import LAPPATO_MCB, manifests

manifest, run_tag = manifests.get("pipeline_health")   # any of the 35 domains
auditor = LAPPATO_MCB(Path("."), manifest=manifest, run_tag=run_tag)

auditor.start()
# ... your training / evaluation writes CSVs into ./checkpoints/ ...
auditor.stop()
```

**B. In Python, after training.** Run one complete cycle (recommended for short runs):

```python
report = LAPPATO_MCB(Path("."), manifest=manifest, run_tag=run_tag).run_once()
report.active_weaknesses      # ids of the weaknesses that fired
report.cards                  # one card per active weakness
```

**C. From the shell:**

```bash
lappato-mcb list-manifests
lappato-mcb validate-evidence --domain wdbc --project-root .
lappato-mcb run-audit --domain wdbc --project-root . --offline
```

**D. From an AI assistant** (MCP, stdio transport):

```bash
pip install -e ".[mcp]"
claude mcp add lappato-mcb -- lappato-mcb-mcp --root /path/to/your/projects
```

**E. In a browser** (optional package):

```bash
pip install -e gui
lappato-mcb-gui --root /path/to/your/project      # opens http://127.0.0.1:8765/
```

**Try it end to end** with a bundled demo. The literature step needs network access.

```bash
python examples/demos/demo_timeseries.py          # synthetic series, about 1 minute
```

> The detectors only fire when the pipeline writes the CSV files a manifest expects.
> Wiring `start()` and `stop()` takes two lines. Writing the evidence files is the
> real integration work: see [How-to: emit the evidence files](#how-to-emit-the-evidence-files).

---

## 4. What the output looks like (real runs)

The cards, papers and report in this section come from the bundled demos run on
2026-10-22. The screenshots were taken on 2026-12-07 with the GUI of this
release, reading those files. The audit screenshot is an offline dry run that
writes nothing; the literature screenshot is a live search. Nothing is mocked.

### A weakness card

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/weakness-card-dark.svg">
  <img alt="An abridged real weakness card in JSON for heteroscedastic_residuals, annotated: evidence and evidence_summary explain why it fired; severity how serious; queries what was asked; raw_hits_by_source and n_papers_kept what came back; top_papers what to read; next_checks and success_criteria what to do next." src="docs/figures/weakness-card-light.svg" width="100%">
</picture>

### The optional web GUI

<img alt="GUI overview page: a four-step description of the audit cycle (detect, retrieve, screen and rank, record), counters (35 domain manifests, 193 weaknesses, 18 operations, 6 sources) and a table of the recorded runs nlp, timeseries and wdbc with their highest severity." src="docs/screenshots/overview.png" width="100%">

<details>
<summary>More screenshots: literature search, audit, run summary, manifests, evidence validation, operation console</summary>
<br>

<img alt="Literature page, Literature tab: the query isotonic calibration gradient boosting probabilities sent to arXiv, OpenAlex, Crossref, Europe PMC and Semantic Scholar; the line 17 hits, 1 merged across sources; a source error box showing that Semantic Scholar answered HTTP 429 while the other sources answered; the hits sorted by score, the first one marked + Crossref because OpenAlex and Crossref returned the same work." src="docs/screenshots/literature.png" width="100%">

<sub>Live search on 2026-12-07 without a Semantic Scholar key: that source answered HTTP 429
(see <a href="#11-limitations">Limitations</a>) and the other four still returned results.</sub>

<img alt="Run audit page after an offline dry run of the timeseries manifest: cycle 1, 3 active weaknesses of 5 detectors, 10 papers kept from the offline corpus, 45 ms; a detections table with severities and the cards of the three active weaknesses." src="docs/screenshots/audit.png" width="100%">

<sub>Offline dry run of the time-series manifest against the corpus harvested on 2026-10-22.</sub>

<img alt="Results page in dark theme, Summary tab of the timeseries run: tiles for cycles, papers, high or critical cards, time to first paper, cycle wall time and HTTP errors; bar charts of papers by source, year and weakness and of cards by severity." src="docs/screenshots/results_summary_dark.png" width="100%">

<img alt="Manifests page: list of the 35 domains on the left; the wdbc manifest on the right with its five weaknesses (three evidence-gated, two structural), one expanded, and the detector-threshold table." src="docs/screenshots/manifests.png" width="100%">

<img alt="Evidence page: validation of the three timeseries evidence CSVs, all valid, with the detector that reads each file." src="docs/screenshots/evidence.png" width="100%">

<img alt="Operation console in dark theme: the 18 operations grouped by category, a form generated from the describe_manifest schema, the JSON result, and the same call written for Python, the command line and MCP." src="docs/screenshots/console_dark.png" width="100%">
</details>

### The PDF report (`[reports]` extra)

<img alt="Four pages of the generated PDF report: cover with run statistics, residual-variance chart with the 1.5x threshold, weakness severity bar chart, and the ten most-cited harvested papers with a non-endorsement note." src="docs/screenshots/report-pages.png" width="100%">

<sub>Pages 1, 4, 5 and 13 of the 13-page report for the time-series demo, built by
<code>lappato-mcb build-report --domain timeseries</code> (module <code>lappato_mcb/reporting/pdf.py</code>).
That demo run stopped the daemon before the harvest finished, so its papers are all from arXiv
(see <a href="#11-limitations">Limitations</a>, short runs).</sub>

### Files written per run (`checkpoints/`)

| File | Content | Reader |
| --- | --- | --- |
| `<run_tag>_lappato_mcb_log.md` | One section per cycle and weakness: evidence, severity, papers, suggested change | people |
| `<run_tag>_lappato_mcb_weakness_cards.jsonl` | Append-only history of every card | tools, audits |
| `<run_tag>_lappato_mcb_weakness_cards.latest.json` | Latest card per weakness | tools, AI assistants |
| `<run_tag>_lappato_mcb_papers.jsonl` | Every kept paper, with the query that found it | tools |
| `<run_tag>_lappato_mcb_meta.csv` | One row of metrics per cycle (queries, hits, dedup, errors, timing) | self-evaluation |
| `corpus.jsonl` | Papers harvested online across runs, for offline replay | the library |
| `<run_tag>_report.pdf` | Optional PDF report (`build_report`) | people |

Each of the first six files can be switched off in the `[stages]` configuration
section, or for one call with `write_outputs=false` (a dry run).

---

## 5. How it works: anatomy and physiology

### Anatomy: what the parts are

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/anatomy-dark.svg">
  <img alt="Six rows. Entry points: cli/, mcp_server/ (optional), gui/ (separate package, optional). Operations: catalog with 18 operations, context with sandbox root and offline default. Engine: engine/ (LAPPATO_MCB, cycle, output files), reporting/. Knowledge: manifests/ (35 domains, 193 detectors), detection/, validation/ (35 JSON Schemas). Retrieval: sources/ (6 scholarly and 2 web sources, per-host lanes), retrieval/ (score, dedup tau 0.80, corpus), rerankers/. Foundation: settings, errors, logging and tracing, concurrency." src="docs/figures/anatomy-light.svg" width="100%">
</picture>

Every package has one responsibility. A module may import only from its own
row or from the rows below it. The core uses only the standard library.
[`tests/architecture/test_layout.py`](tests/architecture/test_layout.py) enforces
both rules, and also checks that every file starts with a header naming its path
and function.

A **manifest** is a plain Python list of weakness entries. The knowledge lives
there, not in the engine:

```python
{
    "id": "heteroscedastic_residuals",
    "title": "Residual variance grows across rolling-origin folds",
    "evidence": "timeseries_residual_var.csv",       # None => structural (always on)
    "evidence_check": _heteroscedastic_residuals,    # CSV path -> bool
    "evidence_summary": _residual_var_summary,       # CSV path -> dict shown in the card
    "severity": _residual_var_severity,              # CSV path -> "medium" | "high" | ...
    "queries": [
        "GARCH heteroscedasticity time series volatility clustering",
        "log transform variance stabilisation forecasting time series",
    ],
    "sources": ["arXiv", "OpenAlex", "Crossref", "JOSS"],
    "transplant": "Apply Box-Cox / log variance-stabilising transform; ...",
    "next_checks": ["Plot residual variance by rolling-origin fold.", ...],
    "success_criteria": ["Last/first residual variance ratio falls below 1.5.", ...],
}
```

<sub>Abridged from <a href="lappato_mcb/manifests/timeseries.py"><code>lappato_mcb/manifests/timeseries.py</code></a>.
Thresholds live in each manifest's <code>THRESHOLDS</code> table, with the literature source of each value in a comment.</sub>

### Physiology: what happens in one cycle

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/physiology-dark.svg">
  <img alt="Eight steps in code order: 1 read context, 2 detect (evidence gate, severity, summary, in a worker thread), 3 plan queries, 4 fetch through per-host lanes (delay widened to the rate a host advertises) or the local corpus, 5 admit hits after the retraction screen, DOI or arXiv-id dedup and title-trigram dedup, and score them, 6 optional rerank, 7 build the card, 8 persist papers, corpus, cards, log and meta-log. The daemon repeats the cycle every poll_interval_s = 90 s." src="docs/figures/physiology-light.svg" width="100%">
</picture>

### How a detector decides

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/gating-dark.svg">
  <img alt="Two number lines with threshold bands. Time-series residual variance ratio 1.848 is above 1.5, so the detector is active with severity medium (high from 3). WDBC mean Brier score 0.0272 is below 0.10, so the detector stays inactive and no query is sent." src="docs/figures/gating-light.svg" width="100%">
</picture>

The second panel is the common case: a well-calibrated model produces no card and
no network traffic for that weakness.

### Is all of this actually implemented?

Each statement in this section maps to code you can read and to a test that exercises it.

| Statement | Code | Test |
| --- | --- | --- |
| Detectors are fail-closed | [`detection/evaluate.py`](lappato_mcb/detection/evaluate.py) | [`tests/unit/detection/test_evaluate.py`](tests/unit/detection/test_evaluate.py) |
| Thresholds are documented and overridable (code, TOML, environment) | `THRESHOLDS`, `override_thresholds()` in every manifest; `[thresholds.<domain>]` | [`test_detector_thresholds.py`](tests/unit/manifests/test_detector_thresholds.py), [`test_registry.py`](tests/unit/manifests/test_registry.py) |
| Per-host lanes, concurrent across hosts, ordered results | [`sources/scheduler.py`](lappato_mcb/sources/scheduler.py) | [`test_gateway_and_scheduler.py`](tests/unit/sources/test_gateway_and_scheduler.py) |
| Retries only for 429, 5xx and network errors, waiting at least `Retry-After`; a failing source never stops the others | [`sources/gateway.py`](lappato_mcb/sources/gateway.py) | [`test_identity_and_new_adapters.py`](tests/unit/sources/test_identity_and_new_adapters.py), [`test_gateway_and_scheduler.py`](tests/unit/sources/test_gateway_and_scheduler.py), [`test_auditor.py`](tests/unit/engine/test_auditor.py) |
| HTTP transport: keep-alive connections, gzip, redirects, response cache, advertised rate limits | [`sources/http.py`](lappato_mcb/sources/http.py) | [`test_http.py`](tests/unit/sources/test_http.py) (against a local HTTP server) |
| One identity per work across sources (DOI, arXiv id, URL) | [`sources/identity.py`](lappato_mcb/sources/identity.py) | [`test_identity_and_new_adapters.py`](tests/unit/sources/test_identity_and_new_adapters.py), [`test_metrics_and_harvest.py`](tests/unit/engine/test_metrics_and_harvest.py) |
| Retracted works and retraction notices screened (Crossref, Retraction Watch, OpenAlex) | [`engine/harvest.py`](lappato_mcb/engine/harvest.py), [`sources/crossref.py`](lappato_mcb/sources/crossref.py), [`retrieval/search.py`](lappato_mcb/retrieval/search.py) | [`test_metrics_and_harvest.py`](tests/unit/engine/test_metrics_and_harvest.py), [`test_bm25_merge_web.py`](tests/unit/retrieval/test_bm25_merge_web.py) |
| Cross-source deduplication (τ = 0.80), indexed, identical to a linear scan | [`engine/harvest.py`](lappato_mcb/engine/harvest.py), [`retrieval/fingerprint.py`](lappato_mcb/retrieval/fingerprint.py) | [`test_fingerprint_corpus_scoring.py`](tests/unit/retrieval/test_fingerprint_corpus_scoring.py), [`test_bm25_merge_web.py`](tests/unit/retrieval/test_bm25_merge_web.py), [`test_auditor.py`](tests/unit/engine/test_auditor.py) |
| Search results merged across sources and sorted by score | [`retrieval/search.py`](lappato_mcb/retrieval/search.py) | [`test_bm25_merge_web.py`](tests/unit/retrieval/test_bm25_merge_web.py), [`test_search.py`](tests/unit/retrieval/test_search.py) |
| Web search (SearXNG, Brave) | [`sources/web.py`](lappato_mcb/sources/web.py) | [`test_identity_and_new_adapters.py`](tests/unit/sources/test_identity_and_new_adapters.py) (documented response fields, not a live instance), [`test_bm25_merge_web.py`](tests/unit/retrieval/test_bm25_merge_web.py) |
| Optional reranker, additive or RRF blend | [`retrieval/reranking.py`](lappato_mcb/retrieval/reranking.py) | [`test_reranker_integration.py`](tests/unit/engine/test_reranker_integration.py), [`test_trigram_reranker.py`](tests/unit/retrieval/test_trigram_reranker.py) |
| Offline replay from a local corpus ranked with Okapi BM25 | [`retrieval/corpus.py`](lappato_mcb/retrieval/corpus.py) | [`test_bm25_merge_web.py`](tests/unit/retrieval/test_bm25_merge_web.py) (against the reference formula), [`test_fingerprint_corpus_scoring.py`](tests/unit/retrieval/test_fingerprint_corpus_scoring.py), [`test_auditor.py`](tests/unit/engine/test_auditor.py) |
| Evidence-CSV contract per manifest | [`validation/`](lappato_mcb/validation/), [`manifests/schemas/`](lappato_mcb/manifests/schemas/) | [`test_validation_api.py`](tests/unit/validation/test_validation_api.py), [`test_knowledge_integrity.py`](tests/unit/manifests/test_knowledge_integrity.py) |
| One catalogue drives CLI, MCP and GUI; every documented example runs | [`operations/`](lappato_mcb/operations/) | [`test_catalogue.py`](tests/unit/operations/test_catalogue.py), [`test_cli.py`](tests/integration/cli/test_cli.py), [`test_server.py`](tests/integration/mcp_server/test_server.py) |
| Paths confined to a sandbox root (MCP, GUI) | [`operations/context.py`](lappato_mcb/operations/context.py) | [`test_catalogue.py`](tests/unit/operations/test_catalogue.py), [`gui/tests/test_api.py`](gui/tests/test_api.py) |
| Structured errors; a failing tool never crashes the server | [`foundation/errors.py`](lappato_mcb/foundation/errors.py), [`mcp_server/tools.py`](lappato_mcb/mcp_server/tools.py) | [`test_errors.py`](tests/unit/foundation/test_errors.py), [`test_server.py`](tests/integration/mcp_server/test_server.py) |
| Centralised configuration (defaults, TOML file, environment) | [`foundation/settings.py`](lappato_mcb/foundation/settings.py), [`defaults.toml`](lappato_mcb/foundation/defaults.toml) | [`test_settings.py`](tests/unit/foundation/test_settings.py) |
| Structured JSON logging with latency spans | [`foundation/structured_logging.py`](lappato_mcb/foundation/structured_logging.py), [`foundation/tracing.py`](lappato_mcb/foundation/tracing.py) | [`test_observability.py`](tests/unit/foundation/test_observability.py) |
| Library never imports the MCP server or the GUI | layer map | [`test_layout.py`](tests/architecture/test_layout.py), [`gui/tests/test_static_and_independence.py`](gui/tests/test_static_and_independence.py) |

The test suite has 1149 tests for the library and 35 for the GUI. CI runs it on
Python 3.11 to 3.14, once more without any optional extra, and lints with ruff.
To run it locally: `pip install -e ".[reports,mcp,dev]"`, then `python -m pytest`.

---

## 6. Manual

The manual follows the [Diátaxis](https://diataxis.fr/) split: a tutorial to learn,
how-to guides for specific goals, a reference to look things up, and explanations
of the design. Most sections are collapsed; click to expand.

### Tutorial: your first audit

1. **Install** the library and the demo dependencies: `pip install -e ".[examples]"`.
2. **Produce evidence.** `python examples/demos/demo_wdbc.py` trains LightGBM on the WDBC
   dataset and writes `wdbc_per_fold.csv`, `wdbc_calibration.csv` and
   `wdbc_feature_importance.csv` to `checkpoints/`.
3. **Check the contract.** `lappato-mcb validate-evidence --domain wdbc --project-root .`
   reports, for each file, whether its columns and types match the schema.
4. **See which detectors fire**, without any network access:
   `lappato-mcb detect-weaknesses --domain wdbc --project-root .`
5. **Run one complete cycle:**

   ```python
   from pathlib import Path
   from lappato_mcb import LAPPATO_MCB, manifests

   manifest, run_tag = manifests.get("wdbc")
   LAPPATO_MCB(Path("."), manifest=manifest, run_tag=run_tag).run_once()
   ```

6. **Read the result.** Open `checkpoints/wdbc_lappato_mcb_log.md`, or run
   `lappato-mcb get-weakness-cards --domain wdbc`. In the run of 2026-10-22 the model
   was well calibrated (mean Brier 0.0272 < 0.10). The calibration detector therefore
   stayed silent, and only the two structural cards appeared. That is the expected
   behaviour, not a failure.

### How-to guides

<a id="how-to-emit-the-evidence-files"></a>
<details>
<summary><b>Emit the evidence files a manifest expects</b></summary>

Each manifest documents its files in `lappato_mcb/manifests/schemas/<domain>.schema.json`.
The schema lists the canonical column names, the accepted aliases, and which detectors
read each file. To get code that writes each file:

```bash
lappato-mcb evidence-templates --domain wdbc
```

Write the files with the standard library, where your pipeline already computes the numbers:

```python
import csv
with open("checkpoints/wdbc_calibration.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["fold", "brier"])
    w.writeheader()
    w.writerow({"fold": 0, "brier": 0.0367})
```

Then check them:

```bash
lappato-mcb validate-evidence --domain wdbc --project-root .
```

Missing files are allowed; their detectors stay inactive. When a present file lacks a
required column, the result has `"ok": false` and the command exits with status 1, so it can
gate CI. The result includes a ready-to-paste `csv.DictWriter` snippet for that file.
</details>

<details>
<summary><b>Choose a manifest</b></summary>

```python
from lappato_mcb import manifests
manifests.DOMAINS                          # the 35 domain ids
manifest, run_tag = manifests.get("nlp")   # on a typo, UnknownDomainError.details["known"] lists the valid ids
```

`lappato-mcb describe-manifest --domain nlp` prints the weaknesses, evidence files, queries
and remediation of a domain. `pipeline_health` (23 detectors) is domain-agnostic. It covers
class imbalance, cross-seed variance, train/test overlap, label noise, subgroup disparity,
calibration gaps, threshold choice, drift across cycles and more. Start there when no
domain manifest fits.
</details>

<details>
<summary><b>Make queries specific to your run</b></summary>

Write `checkpoints/lappato_context.json` (or `<run_tag>_lappato_context.json`):

```json
{"domain": "clinical tabular", "task": "binary classification",
 "model_family": "LightGBM", "dataset": "Wisconsin Breast Cancer Diagnostic"}
```

Manifest queries may contain `{domain}`, `{task}` and `{model_family}`; missing keys are dropped.
**Everything in this file is sent to the literature services as query text.** Do not put
confidential information in it.
</details>

<details>
<summary><b>Run without network (offline replay)</b></summary>

Every online run appends what it harvests to `checkpoints/corpus.jsonl`. Later runs can search
that corpus instead of the network:

```python
LAPPATO_MCB(Path("."), manifest=manifest, run_tag=run_tag, offline=True).run_once()
```

```bash
lappato-mcb run-audit --domain wdbc --offline
lappato-mcb corpus-stats
```

With the same corpus and the same evidence, offline runs give the same output, because the
code path contains no randomness. The MCP server and the GUI are offline by default; pass
`--online` to change that.

The corpus is ranked with Okapi BM25 (`[corpus] ranking = "bm25"`, `bm25_k1 = 1.2`,
`bm25_b = 0.75`). `ranking = "overlap"` restores the 2.0 rule, the count of distinct query
tokens in title and abstract. Each source is searched separately, so a request for one source
gets that source's best rows.
</details>

<details>
<summary><b>Configure the library (file or environment)</b></summary>

Every tunable value is in [`lappato_mcb/foundation/defaults.toml`](lappato_mcb/foundation/defaults.toml),
with a comment. Override it in a TOML file (`$LAPPATO_MCB_CONFIG`, or `./lappato_mcb.toml`) or
with environment variables named `LAPPATO_MCB__<SECTION>__<KEY>`. The environment wins over
the file, and the file wins over the defaults.

```toml
# lappato_mcb.toml
[http]
mailto = "you@example.org"      # polite-pool contact for OpenAlex and Crossref

[engine]
poll_interval_s = 30

[sources.OpenAlex]
api_key = "..."                 # sent as the api_key query parameter

[sources.SemanticScholar]
api_key = "..."                 # sent as the x-api-key header

[stages]
record_corpus = false
```

Every `[sources.<name>]` table starts from `[source_defaults]`, so it lists only what differs.
The `[http]` section controls the transport: `keep_alive`, `compression`, `cache_ttl_s` (900 s;
0 turns the response cache off), `cache_max_entries`, `max_redirects`, `max_retries`,
`max_retry_after_s` and `respect_rate_limit_headers`.

```bash
export LAPPATO_MCB__ENGINE__POLL_INTERVAL_S=30
lappato-mcb get-configuration     # effective values (API keys masked) and the files they came from
```

Unknown sections or keys, and values of the wrong type, raise `ConfigurationError` at start-up.
`LAPPATO_MCB_MAILTO`, `LAPPATO_MCB_MCP_ROOT` and `LAPPATO_MCB_MCP_ONLINE` from 1.x are still read.
</details>

<details>
<summary><b>Tune or override thresholds</b></summary>

```python
from lappato_mcb.manifests import wdbc
wdbc.THRESHOLDS["brier_warning"]          # 0.10
wdbc.override_thresholds({"brier_warning": 0.12})
```

Or, without code:

```toml
[thresholds.wdbc]
brier_warning = 0.12
```

`lappato-mcb get-thresholds --domain wdbc` shows the values in effect next to their defaults.
The defaults carry a citation in the manifest source. Changing them changes what fires, so
record the values you used when you report results.
</details>

<details>
<summary><b>Add a reranker</b></summary>

```python
from lappato_mcb.rerankers.trigram import TrigramJaccardReranker
LAPPATO_MCB(Path("."), manifest=manifest, run_tag=run_tag,
            reranker=TrigramJaccardReranker(), blend_mode="rrf", reranker_weight=2.0)
```

Any object with a deterministic `score(query, hits) -> list[float]` satisfies the `Reranker`
Protocol. If a reranker raises, it is skipped and the lexical order is kept. When a reranker
is configured, every card records the blend mode, the weight, and the reranker's
`model_name`, `model_version` and `model_sha`.
The [reranker benchmark](docs/reranker_benchmark_phase05.md) explains why `"rrf"` is
recommended over `"additive"`. That comparison was measured on synthetic fixtures only.
</details>

<details>
<summary><b>Write your own manifest</b></summary>

1. Create `lappato_mcb/manifests/<domain>.py` exporting `MANIFEST`, `RUN_TAG`, `THRESHOLDS`,
   `DEFAULT_THRESHOLDS` and `override_thresholds`. Copy [`wdbc.py`](lappato_mcb/manifests/wdbc.py)
   as a template.
2. Register it in [`manifests/__init__.py`](lappato_mcb/manifests/__init__.py).
3. Add `manifests/schemas/<domain>.schema.json` and `docs/gold_sets/<domain>_gold.json`.
   The test suite requires both for every registered domain.
4. If you regenerate the README figures, assign the domain to a family in
   [`build_figures.py`](docs/figures/build_figures.py); the script refuses to run otherwise.

The new domain appears automatically in the CLI choices, the MCP tool schemas and the GUI.
The contract for proposals is in [`.github/ISSUE_TEMPLATE/new_manifest.md`](.github/ISSUE_TEMPLATE/new_manifest.md).
</details>

<details>
<summary><b>Search the literature without a manifest</b></summary>

```python
from lappato_mcb import search_literature          # asearch_literature in async code
out = search_literature("conformal prediction time series",
                        sources=["arXiv", "OpenAlex", "EuropePMC"], max_results=5)
out["hits"]     # each hit has "source", "lappato_score", "doi" and, if merged, "also_in"
out["errors"]   # {"OpenAlex": "TimeoutError: ..."} if a source failed; the others still answer
out["stats"]    # {"n_raw": 15, "n_merged": 2, "n_retracted_removed": 0, "n_hits": 13}
```

Without `sources`, the general sources are queried (arXiv, OpenAlex, Crossref). The same work
found by several sources (same DOI or arXiv id, or similar titles from different sources)
becomes one hit; `merge=False` turns this off. Hits are sorted by `lappato_score`;
`rank="source"` keeps each source's order instead.
</details>

<details>
<summary><b>Search the web</b></summary>

Web sources are disabled by default. Two adapters exist:

- **SearXNG**, a metasearch engine you run yourself. Its `settings.yml` must list `json` in
  `search.formats`; otherwise it answers HTTP 403.
- **Brave Search API**, which needs a subscription key.

```toml
[sources.SearXNG]
enabled = true
endpoint = "http://localhost:8888/search"
filter = "categories=science"   # optional extra parameters

[sources.Brave]
enabled = true
api_key = "..."                 # sent as the X-Subscription-Token header
```

or `LAPPATO_MCB__SOURCES__SEARXNG__ENABLED=true` and
`LAPPATO_MCB__SOURCES__SEARXNG__ENDPOINT=http://localhost:8888/search`. Then:

```bash
lappato-mcb search-web --query "probability calibration gradient boosting"
```

Each hit has `kind = "web"`, the page `url`, the snippet as `abstract`, the site as `venue`
and the `engine` that found it. Results keep each engine's order unless `--rank score` is
given. The web has no offline copy, so this operation always uses the network. With no web
source enabled it fails with `invalid_argument` and a configuration hint. Both adapters were
tested against the response fields in the services' documentation, not against a live
instance.
</details>

<details>
<summary><b>Choose what happens to retracted works</b></summary>

Crossref records carry retraction notices from publishers and from Retraction Watch
(`updated-by`), and a notice itself points to the work it retracts (`update-to`). OpenAlex
records carry `is_retracted`. Audits and searches apply one policy to both:

```toml
[screening]
retracted = "drop"      # default; "flag" keeps them with retracted = true; "keep" ignores the data
```

Dropped hits are counted in the meta-log column `n_retracted_blocked` and in
`stats.n_retracted_removed`. arXiv, Europe PMC and Semantic Scholar records carry no retraction
data in this version, so a retracted work reached only through them is not detected.
</details>

<details>
<summary><b>Call any operation from Python</b></summary>

```python
import asyncio
from lappato_mcb.operations import OperationContext, invoke

ctx = OperationContext.local()          # online by default; .sandboxed(root) confines paths
result = asyncio.run(invoke("detect_weaknesses", ctx, {"domain": "wdbc", "project_root": "."}))
```

Arguments are validated against the operation's schema. A failure raises a `LappatoError`
subclass with a stable `code`, a `hint` and `details`.
</details>

<details>
<summary><b>Use it from async code</b></summary>

Every operation is a coroutine. The auditor offers `await auditor.arun_once()`, and the library
exports `adetect` and `asearch_literature`. Blocking work (file reads, detector functions) runs
in worker threads, so the event loop is not blocked. The synchronous APIs (`run_once`, `detect`,
`search_literature`) wrap the async ones and also work when an event loop is already running
(for example in Jupyter).
</details>

<details>
<summary><b>Build the PDF report</b></summary>

```bash
pip install -e ".[reports]"
lappato-mcb build-report --domain timeseries --project-root .   # writes checkpoints/timeseries_report.pdf
```
</details>

<details>
<summary><b>Connect an AI assistant (MCP)</b></summary>

```bash
pip install -e ".[mcp]"
claude mcp add lappato-mcb -- lappato-mcb-mcp --root /path/to/projects
```

Any MCP client that launches stdio servers works the same way. For clients configured with
JSON, use `"command": "lappato-mcb-mcp", "args": ["--root", "/path/to/projects"]`.
The full reference is in [`docs/mcp_server.md`](docs/mcp_server.md).
</details>

<details>
<summary><b>Open the web GUI</b></summary>

```bash
pip install -e gui
lappato-mcb-gui --root /path/to/project [--online] [--port 8765] [--no-browser]
```

The GUI has no authentication and is meant for one user on their own machine. By default it
binds to `127.0.0.1`. Views, configuration and the security model are described in
[`gui/README.md`](gui/README.md).
</details>

<details>
<summary><b>Read the logs</b></summary>

The library logs through the standard `logging` module under the `lappato_mcb` logger. Records
are JSON lines by default and go to stderr; `[logging] destination = "file"` sends them to a file.
At level `INFO`, every operation, cycle, fetch and corpus search emits a span record with
`duration_ms` and `status`.

```bash
lappato-mcb --log-level INFO list-sources
```
</details>

### Reference

<details>
<summary><b>Operations</b>: the 18 operations, with one example each</summary>

The same names work as MCP tools and in the GUI console. On the command line, use dashes:
`list_manifests` becomes `lappato-mcb list-manifests`. "Writes" means the operation appends
files under `checkpoints/`. "Network" means it may query the online sources.

| Operation | What it returns | Writes | Network | Example |
| --- | --- | :-: | :-: | --- |
| `list_manifests` | domains, run tags, detector counts | | | `lappato-mcb list-manifests` |
| `describe_manifest` | weaknesses, evidence files, queries, remediation, schema | | | `lappato-mcb describe-manifest --domain timeseries` |
| `get_thresholds` | thresholds with defaults and overrides | | | `lappato-mcb get-thresholds --domain wdbc` |
| `evidence_templates` | per evidence file: columns and code that writes it | | | `lappato-mcb evidence-templates --domain pipeline_health` |
| `validate_evidence` | per-file report and fix snippets | | | `lappato-mcb validate-evidence --domain wdbc --project-root .` |
| `detect_weaknesses` | every detector's outcome, no retrieval | | | `lappato-mcb detect-weaknesses --domain timeseries --project-root .` |
| `run_audit` | one complete cycle: detections, cards, metrics | ✓ | ✓ | `lappato-mcb run-audit --domain wdbc --project-root . --offline` |
| `get_weakness_cards` | latest card of every weakness | | | `lappato-mcb get-weakness-cards --domain timeseries` |
| `summarise_run` | papers, cycles, severities across past cycles | | | `lappato-mcb summarise-run --domain timeseries` |
| `build_report` | path and size of the PDF report | ✓ | | `lappato-mcb build-report --domain timeseries` |
| `search_literature` | merged, score-sorted hits, per-source errors and counts for a free-text query | | ✓ | `lappato-mcb search-literature --query "conformal prediction time series" --sources arXiv OpenAlex` |
| `search_web` | web pages from the enabled web sources (always online) | | ✓ | `lappato-mcb search-web --query "probability calibration gradient boosting"` |
| `list_sources` | configured sources, kind, lanes, delays, filters, whether a key is set | | | `lappato-mcb list-sources` |
| `corpus_stats` | size of the local corpus per source | | | `lappato-mcb corpus-stats --project-root .` |
| `score_papers` | papers ranked by the deterministic score (optionally reranked) | | | `lappato-mcb score-papers --query "probability calibration" --papers '{"title": "On calibration of modern neural networks", "year": "2017"}'` |
| `deduplicate_titles` | duplicate flags by title-trigram similarity | | | `lappato-mcb deduplicate-titles --titles "Attention Is All You Need" "Attention is all you need."` |
| `get_configuration` | effective settings (keys masked) and their origin | | | `lappato-mcb get-configuration` |
| `list_operations` | this catalogue, with JSON schemas | | | `lappato-mcb list-operations` |

`lappato-mcb <operation> --help` prints the arguments, the defaults and the shape of the
result. These come from the function's docstring, as in the MCP tool descriptions.
</details>

<details>
<summary><b><code>LAPPATO_MCB(project_root, manifest=None, run_tag=None, poll_interval=None, *, ...)</code></b></summary>

Arguments left at `None` take their value from the configuration.

| Parameter | Default (configuration key) | Meaning |
| --- | --- | --- |
| `project_root` | required | Folder containing `checkpoints/` (created if needed) |
| `manifest`, `run_tag` | manifest of `[engine] default_domain` (`wdbc`) | List of weakness entries, usually from `manifests.get()`; the run tag prefixes every output file |
| `poll_interval` | `[engine] poll_interval_s` = 90 | Seconds between daemon cycles |
| `offline` | `False` | Search `corpus.jsonl` instead of the network |
| `corpus_path` | `checkpoints/corpus.jsonl` | Corpus file to read and append |
| `fp_tau` | `[dedup] jaccard_tau` = 0.80 | Jaccard threshold for title deduplication |
| `score_weights` | `[scoring]` | `ScoreWeights(title_overlap=4.0, abstract_overlap=1.5, recency_per_year=0.25, recency_max_years=4, recency_base_year=2022, citation_log_weight=0.15)` |
| `http_max_retries` | `[http] max_retries` = 2 | Retries per request after HTTP 429, 5xx or a network error (back-off from 1 s, doubling, at least the server's `Retry-After`) |
| `reranker` | `None` | Object implementing the `Reranker` Protocol |
| `reranker_weight`, `reranker_floor`, `blend_mode` | `[reranker]` 0.5, 0.30, `"additive"` | Blend parameters (`"rrf"`: reciprocal rank fusion, k = 60) |
| `stages` | `[stages]` | e.g. `{"search": False}` for detectors only |
| `settings` | process-wide settings | A complete `Settings` object |

| Member | Behaviour |
| --- | --- |
| `start()`, `stop(timeout=None)`, `is_running()` | Daemon thread lifecycle. `stop()` interrupts a cycle in progress. |
| `run_once()`, `await arun_once()` | One cycle on the current evidence; returns a `CycleReport` (`cycle`, `detections`, `cards`, `metrics`, `stopped`, `active_weaknesses`, `to_dict()`). |
| `artefacts` | `RunArtefacts` with the paths `log`, `papers_jsonl`, `meta_log`, `cards_jsonl`, `cards_latest`. |
</details>

<details>
<summary><b>Configuration sections</b> (<code>defaults.toml</code>)</summary>

| Section | Controls |
| --- | --- |
| `[paths]` | Names of `checkpoints/`, the corpus, the context file and the output-file infix |
| `[engine]` | Default domain, poll interval, stop timeout, concurrent sources, papers per card and log |
| `[stages]` | Turn search, rerank and each output file on or off |
| `[severity]` | Accepted grades, in order |
| `[http]` | Timeout, retries, back-off, `Retry-After` cap, User-Agent, contact e-mail, keep-alive, compression, redirects, response cache, advertised rate limits |
| `[query]` | Tokenisation: minimum token length, stop-words |
| `[source_defaults]` | Values every `[sources.<name>]` table starts from |
| `[sources.<name>]` | Adapter, kind (`scholarly` or `web`), enabled, general, endpoint, lane (host), delay, results, filter, API key |
| `[literature]` | Cap on results per source for ad-hoc search |
| `[screening]` | What to do with retracted works and retraction notices: `drop`, `flag` or `keep` |
| `[scoring]`, `[dedup]`, `[reranker]` | Score weights, dedup threshold, blend |
| `[corpus]` | Corpus hits per request, ranking (`bm25` or `overlap`), BM25 `k1` and `b` |
| `[logging]` | Level, format (`json` or `text`), destination (`stderr` or `file`) |
| `[mcp]` | Sandbox root and online default of the MCP server |
| `[thresholds.<domain>]` | Detector-threshold overrides |

A source whose adapter already exists (`arxiv`, `openalex`, `crossref`, `europepmc`,
`semanticscholar`, `searxng`, `brave`) can be added with configuration alone, as JOSS is: a
Crossref adapter with an ISSN filter.
</details>

<details>
<summary><b>Error codes</b></summary>

Every failure is described by `ErrorInfo(code, message, type, hint, details)`. The MCP server
returns it as a tool error whose text is `{"error": {...}}`. The CLI prints it on stderr and
exits with status 2 (status 1 means the operation ran but reported `"ok": false`, for example
invalid evidence files, so it can gate CI). The GUI shows it in the page.

| Code | Meaning |
| --- | --- |
| `invalid_argument` | An argument is missing, has the wrong type or is not an accepted value (`details.accepted`) |
| `unknown_domain`, `unknown_operation`, `schema_not_found` | A name that is not registered |
| `project_not_found`, `path_outside_root` | The project folder does not exist, or leaves the sandbox root |
| `source_error` | A literature source failed after its retries |
| `dependency_missing` | An optional extra is not installed (for example `[reports]` for `build_report`) |
| `configuration_error` | Invalid configuration file or variable |
| `cancelled` | The operation was cancelled |
| `internal_error` | An unexpected exception; the server keeps running and logs the traceback |
</details>

<details>
<summary><b>Weakness card fields</b></summary>

`ts`, `cycle`, `run_tag`, `weakness`, `title`, `evidence`, `evidence_present`, `severity`,
`previous_severity`, `severity_changed`, `evidence_summary`, `queries`, `raw_hits_by_source`,
`n_raw_hits`, `n_papers_kept`, `n_new_vs_previous_runs`, `n_seen_before`,
`top_papers[]` (`source`, `id`, `title`, `year`, `url`, `score`), `why_it_matters`,
`next_checks`, `success_criteria`, `references`, `transplant`, `harvest_complete`; plus a
`reranker` block when a reranker is configured.
</details>

<details>
<summary><b>Meta-log columns</b> (<code>&lt;run_tag&gt;_lappato_mcb_meta.csv</code>)</summary>

`cycle`, `ts_started_iso`, `wall_seconds`, `n_active_weaknesses`, `n_queries_executed`,
`n_<source>_hits_raw` and `n_<source>_errors` for every configured source,
`n_id_dedup_blocked`, `n_fp_dedup_blocked`, `n_retracted_blocked`, `n_papers_kept`,
`first_paper_seconds`.

Rows of `<run_tag>_lappato_mcb_papers.jsonl` carry `doi` and, when the source supplies them,
`retracted`, `retraction_source`, `retraction_notice_for`, `kind` and `engine`.
</details>

<details>
<summary><b>MCP resources and prompts</b></summary>

| Resource | Content |
| --- | --- |
| `lappato://configuration` | Effective configuration (API keys masked) |
| `lappato://sources` | Configured literature sources |
| `lappato://operations` | The operation catalogue |
| `lappato://manifests` | Registered manifests |
| `lappato://manifests/{domain}` | Description of one manifest |
| `lappato://thresholds/{domain}` | Thresholds of one domain |
| `lappato://templates/{domain}` | Evidence-file templates of one domain |

| Prompt | Use |
| --- | --- |
| `audit_pipeline` | Validate the evidence, run an audit, explain the cards |
| `instrument_pipeline` | Add the code that writes a domain's evidence files |
| `act_on_weakness_card` | Turn one card into a concrete change and a check |
| `literature_brief` | A short reading list for a topic |

See [`docs/mcp_server.md`](docs/mcp_server.md) for the arguments, the security model and the
list of tools with their read-only and network flags.
</details>

<details>
<summary><b>Commands and environment variables</b></summary>

| Command or variable | Purpose |
| --- | --- |
| `lappato-mcb [--compact] [--log-level L] <operation> ...` | Run one operation; JSON on stdout |
| `lappato-mcb-mcp [--root DIR] [--online] [--log-level L]` | MCP server over stdio (`[mcp]` extra) |
| `lappato-mcb-gui [--root DIR] [--online] [--host H] [--port P] [--no-browser] [--config FILE]` | Web GUI (separate package `gui/`) |
| `LAPPATO_MCB_CONFIG` | Path of the user configuration file |
| `LAPPATO_MCB__<SECTION>__<KEY>` | Override one configuration value |
| `LAPPATO_MCB_GUI_CONFIG`, `LAPPATO_MCB_GUI__<SECTION>__<KEY>` | Same, for the GUI's own settings |
| `python examples/benchmarks/...` | Measurements; see [`examples/README.md`](examples/README.md) |
</details>

### Explanation: design choices

- **Evidence first.** A detector reads a number your pipeline measured; it does not guess.
  The 38 structural detectors are the exception. They are labelled `info`, and they raise a
  design question on every run (for example, "is there a probabilistic forecast?").
- **Standard library only.** The core can be dropped into any environment without
  dependency conflicts. Optional features sit behind extras or in the separate GUI package.
- **One catalogue.** Each capability is written once, as a documented async function. The
  CLI, the MCP tools and the GUI forms are generated from its signature and docstring, so the
  interfaces cannot drift apart.
- **Auditable knowledge.** Detectors, thresholds and queries are versioned Python and JSON,
  reviewable in a diff. They are not learned weights or prompts.
- **Determinism where it is possible.** Query rendering, deduplication, scoring and offline
  search are deterministic. Online results depend on the state of the remote indices on the
  day of the run.
- **Measured before adopted.** Techniques taken from other tools were kept only after a
  measurement here: BM25 on BEIR SciFact, the indexed deduplication against the linear scan,
  the transport on live requests. A faster deduplication variant that probed only title
  prefixes was slower than the exact index and was dropped.

---

## 7. Use by people and by AI assistants

| | People | AI assistants |
| --- | --- | --- |
| Entry point | Python API, `lappato-mcb`, web GUI, PDF report | MCP tools, resources and prompts, or the JSON files |
| Reads | `..._log.md`, GUI views, PDF | `..._weakness_cards.latest.json`, `describe_manifest`, `evidence_templates` |
| Typical action | Read the cited papers, decide | Write a missing evidence CSV, implement a `next_check` in the user's code |
| Safeguards | | Paths confined to `--root`; offline by default; tools marked read-only or writing; structured errors with hints; the assistant's changes still need human review |

A card gives an assistant a specific brief instead of a generic request such as
"improve my model". The brief contains the weakness, the evidence, the severity, the
literature, the next checks and the success criteria. The MCP prompt
`act_on_weakness_card` packages this. In an editor chat without MCP:

```text
Use this LAPPATO_MCB weakness card as context. Implement its first next_check in my
pipeline, write the result as a CSV under checkpoints/, and do not change existing
model or evaluation logic.
[paste the card JSON]
```

---

## 8. Modularity and scalability

**Modularity: what you can extend, and how much code it touches** (verified in the current code):

| Extension | Where | What to add |
| --- | --- | --- |
| New domain | `lappato_mcb/manifests/` | 1 module + 1 registry line (+ schema and gold set, required by the tests); it then appears in the CLI, MCP and GUI |
| New source using an existing adapter | configuration | 1 `[sources.<name>]` table |
| New kind of source | `lappato_mcb/sources/` | 1 adapter class + 1 entry in `ADAPTER_FACTORIES`; lanes, retries, metrics and offline replay apply unchanged |
| New ranking method | any module | 1 class implementing `Reranker`; no change to the engine |
| New operation (CLI command, MCP tool and GUI form at once) | `lappato_mcb/operations/catalog/` | 1 async function with a Google docstring and the `@operation(...)` decorator |
| New report for a domain | `lappato_mcb/reporting/packs/` | 1 report pack |

Each layer can also be used alone. For example, `detect()` evaluates a manifest with no
network access and no writes. `search_literature()` needs no manifest. The `retrieval`
functions (`score_hit`, `TitleDeduper`, `CorpusCache`) work on plain dictionaries.

**Scalability: what the code does today, with numbers.**

- **Work per cycle** grows with the number of *active* weaknesses × queries (2–3 each) ×
  sources (the 3 general ones plus any a weakness names). Inactive weaknesses cost nothing.
- **Fetching.** Requests are grouped into one lane per host (`export.arxiv.org`,
  `api.openalex.org`, `api.crossref.org`, `www.ebi.ac.uk`, `api.semanticscholar.org`; JOSS
  shares the Crossref lane). Lanes run concurrently. Inside a lane, requests are sequential,
  with the configured delay: 3 s for arXiv, 1 s for Semantic Scholar and the web sources,
  0.25 s for the others, raised to the interval a host advertises (Crossref advertised 1 s to
  anonymous clients on 2026-12-07). Results are consumed in plan order, so the output does not
  depend on timing. `[engine] concurrent_sources = false` restores the single lane.
- **Transport.** One process shares one HTTP client. It keeps one persistent connection per
  host, asks for gzip, and caches identical responses for 15 minutes. In a measured cycle
  (below), 36 requests used 3 connections, and 299,551 bytes of JSON and XML arrived as
  156,360 bytes.
- **Measured online, lanes** (one run each, 2026-12-07, time-series demo evidence, 8 queries,
  153 raw hits, 122 papers kept): **49.2 s** with lanes, **60.6 s** with a single lane.
- **Measured online, transport** (same plan, later the same day, 2.0 and 2.1 transport
  alternated, 4 rounds each): 34.06–34.55 s with the 2.0 transport, 33.41–33.58 s with 2.1.
  The arXiv lane, with its mandatory 3 s spacing, sets the lower bound, so neither gain can
  grow beyond what the slowest host allows. Absolute times differ between the two
  measurements because network conditions changed; compare numbers within one measurement only.
- **Offline corpus** search ranks with BM25 over an inverted index (token → rows and term
  frequencies), built on the first search and updated on appends. On a synthetic corpus of
  20,000 rows, the first search, which builds the index, took 4.7 s; later searches took
  5.0 ms (median) and 11.1 ms (95th percentile). On BEIR SciFact (5,183 abstracts) the median
  was 5.2 ms. The real corpus in this repository has 132 rows.
- **Title deduplication** visits only titles that share trigrams with the new one, in
  decreasing order of overlap, and stops when no remaining title can reach τ. On the 5,183
  SciFact titles it took 9.2 s and 9.0 s, against 45.2 s and 47.0 s for the 2.0 linear scan
  (two paired runs), with identical decisions.
- **Logging cost.** A tracing span costs about 1.5 µs when INFO records are disabled (the
  default level is WARNING), and about 10 µs when the record is emitted. Records go through a
  queue, so the writing happens in a separate thread. The cost is small, but it is not zero.
- **Limits.** The design target is one pipeline per process. There is no distributed mode
  and no shared server state. The corpus and the JSONL files are append-only and are never
  rotated. The index is held in memory.

The machine-independent numbers come from
[`examples/benchmarks/performance/measure_overheads.py`](examples/benchmarks/performance/measure_overheads.py)
(Intel Core i7-12700H, Python 3.13, one run on 2026-12-07). That script also compares the two
schedules with simulated latency: 54 requests to the six scholarly sources took 15.3 s with a
single lane and 4.2 s with five lanes (3.6×). That ratio is an upper bound reached only when the
hosts answer at equal speed.

---

## 9. What has been measured

| Measurement | Result | Scope |
| --- | --- | --- |
| Local relevance score vs. a hand-rated set (`validate_score.py`) | Spearman **+0.891** | Small set rated by the maintainer; regression check, CI floor 0.70 |
| Topic recall of real harvests, 2026-10-22 (`measure_recall.py`) | **22 of 25** gold topics found (WDBC 6/7, time series 9/11, NLP 7/7) | Only weaknesses that fired; gold topics curated by the author; keyword match |
| Recall on a synthetic corpus (`measure_recall_synthetic.py`) | 1.000 on all 35 domains | Easy by construction: checks the plumbing, not the quality |
| Reranker micro-benchmark | Recall@5 0.490 → 0.830 with `rrf` (w = 2) | Synthetic hard fixtures; [details](docs/reranker_benchmark_phase05.md) |
| Offline corpus ranking on BEIR SciFact (`evaluate_corpus_ranking.py`) | BM25: nDCG@10 **0.663**, Recall@100 **0.876**; 2.0 token overlap: 0.486, 0.777 | External gold standard: 300 judged claims, 5,183 abstracts. The published BEIR BM25 baseline is 0.665. Biomedical claims, not LAPPATO_MCB queries; offline only |
| Title deduplication, indexed vs 2.0 linear scan | 9.0–9.2 s vs 45.2–47.0 s, identical decisions | 5,183 SciFact titles, two paired runs |
| Online cycle, lanes vs single lane | 49.2 s vs 60.6 s | One run each; see [Scalability](#8-modularity-and-scalability) |
| Online cycle, 2.1 vs 2.0 transport (`measure_online_cycle.py`) | 33.41–33.58 s vs 34.06–34.55 s; 36 vs 37–41 requests; 3 connections; 156,360 vs 299,551 bytes received | 4 alternated rounds, same 122 papers kept; the 2.0 extra requests are retries |
| Span cost, corpus search | 1.5 µs / 10 µs; 5.0 ms on 20,000 rows | `measure_overheads.py`, one machine |

**Not measured:** the quality of online searches against an external gold standard (the
SciFact numbers cover the offline ranking only), the web search adapters against live
services, and whether using LAPPATO_MCB improves real pipelines. See
[Not yet implemented](#12-not-yet-implemented).

---

## 10. Relation to existing tools

LAPPATO_MCB combines properties that other tools offer separately; no single component is
new. The comparison is a design-level audit of what each family of tools is built to do. It
is not a performance benchmark. ✓ by design · ~ partial or deployment-dependent · – absent.

| Property | Literature search¹ | Experiment trackers² | LLM research agents³ | LAPPATO_MCB |
| --- | :-: | :-: | :-: | :-: |
| Runs alongside training | – | ✓ | – | ✓ |
| Activation gated on measured evidence | – | – | – | ✓ |
| Deterministic for the same inputs and source state | ~ | ✓ | – | ✓ |
| Core without third-party packages | – | – | – | ✓ |
| Three or more scholarly sources in one run | ~ | – | ~ | ✓ |
| Deduplication across sources | – | – | – | ✓ |
| Works offline | – | ~ | – | ✓ |
| No paid service required | ~ | ~ | – | ✓ |
| Rules readable in version control | – | – | – | ✓ |

<sub>¹ Elicit, Connected Papers, Semantic Scholar, Research Rabbit. ² MLflow, Weights & Biases, TensorBoard.
³ Agent Laboratory, AI-Researcher. Assessment of design and documentation by the author, not a benchmark.</sub>

Use an experiment tracker to record runs, a literature tool to explore a field, and
LAPPATO_MCB to connect a measured weakness of one run to literature about that weakness.
It is **not** the right tool if you need paper summaries, semantic search or automated fixes.

**Techniques adopted from other tools in 2.1.** Each one was measured here before it was kept
(numbers in [What has been measured](#9-what-has-been-measured)).

| Technique | Where it comes from | In LAPPATO_MCB |
| --- | --- | --- |
| Okapi BM25 ranking | Robertson and Zaragoza (2009); the BM25 baseline of BEIR (Thakur et al., 2021) | Offline corpus ranking |
| Retraction data from Crossref and Retraction Watch | Crossref REST API `updated-by` / `update-to`; PaperQA2 also checks retractions | `[screening]`, all audits and searches |
| Honouring `Retry-After`, no retry on client errors | habanero (Crossref client) and HTTP semantics (RFC 9110) | `sources/gateway.py` |
| One identifier per work across indexes (DOI, arXiv id) | Reference managers and multi-source clients such as PaperQA2 | `sources/identity.py`, merged search results |
| Persistent connections and compressed transfer | HTTP/1.1 (RFC 9112, RFC 9110) | `sources/http.py`, standard library only |
| Metasearch through a self-hosted engine | SearXNG, the search back end of open-source assistants such as Perplexica | `search_web` |

<details>
<summary>References for this comparison</summary>

- Schmidgall, S. et al. *Agent Laboratory: Using LLM Agents as Research Assistants.* arXiv:2501.04227 (2025).
- HKUDS. *AI-Researcher.* <https://github.com/HKUDS/AI-Researcher>
- Priem, J., Piwowar, H., Orr, R. *OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts.* arXiv:2205.01833 (2022).
- *Monitoring Machine Learning Systems: A Multivocal Literature Review.* arXiv:2509.14294 (2025).
- *Towards Scientific Intelligence: A Survey of LLM-based Scientific Agents.* arXiv:2503.24047 (2025).
- Cormack, G. V., Clarke, C. L. A., Büttcher, S. *Reciprocal rank fusion outperforms Condorcet and individual rank learning methods.* SIGIR 2009.
- Robertson, S., Zaragoza, H. *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in Information Retrieval 3(4), 2009.
- Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., Gurevych, I. *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS 2021 Datasets and Benchmarks; arXiv:2104.08663.
- Wadden, D. et al. *Fact or Fiction: Verifying Scientific Claims.* EMNLP 2020; arXiv:2004.14974 (SciFact).
- Skarlinski, M. D. et al. *Language agents achieve superhuman synthesis of scientific knowledge.* arXiv:2409.13740 (2024) (PaperQA2) · <https://github.com/Future-House/paper-qa>
- habanero <https://github.com/sckott/habanero> · Crossref, Retraction Watch data <https://www.crossref.org/documentation/retrieve-metadata/retraction-watch/> · SearXNG <https://docs.searxng.org/> · Brave Search API <https://brave.com/search/api/>
- MLflow <https://mlflow.org/docs/> · Semantic Scholar API <https://www.semanticscholar.org/product/api> · Connected Papers <https://www.connectedpapers.com/> · Elicit <https://elicit.com/>
</details>

---

## 11. Limitations

- **Lexical, not semantic.** Queries and scores use words, not meaning. Papers that use
  different vocabulary are missed, and off-topic papers can rank high. In the 2026-10-22 NLP
  run, the top hit for *text-classifier calibration* was a paper on magnetic-tweezer force
  calibration.
- **Thresholds are generic.** The defaults come from the cited literature, not from your data. A
  detector that does not fire is not evidence that the weakness is absent.
- **Manifests are written by people.** Output quality depends on how well a manifest's
  checks and queries match your pipeline. The framework checks structure, not correctness.
- **Recency filters.** By default, OpenAlex queries keep works published after 2023, Crossref
  queries keep works from 2024, and the JOSS channel keeps works from 2020. arXiv has no date
  filter, so older foundational work is reached mainly through arXiv. The filters can be
  changed in `[sources.<name>] filter`.
- **Results change over time.** arXiv, OpenAlex and Crossref add and re-rank records daily.
  Only offline replay is reproducible.
- **Short runs.** `stop()` interrupts a cycle in progress. The bundled demos stop the daemon
  when training ends, which on 2026-10-22 left part of their harvest incomplete. Use
  `run_once()` after training for a complete cycle (the card field `harvest_complete` records
  this). A daemon may also read a CSV while the pipeline is still writing it, and act on the
  partial content.
- **Service rules.** The code follows the published etiquette of the sources (contact
  e-mail, polite delays, optional OpenAlex API key) and slows a lane down to the rate a host
  advertises. On 2026-12-07 Crossref advertised one request per second to anonymous clients.
  Heavy use can still be rate-limited, and the services may change their rules.
- **Semantic Scholar without a key.** Anonymous requests share one pool; on 2026-12-07 they
  were often answered with HTTP 429. The other sources still answer, and the error is
  reported. A key can be requested from Semantic Scholar and set in `api_key`.
- **Retraction screening is partial.** It sees only what Crossref (publisher notices,
  Retraction Watch) and OpenAlex record. arXiv, Europe PMC and Semantic Scholar records carry
  no retraction data in this version. A work not marked in those databases passes.
- **Web search.** Web pages are not peer-reviewed and their snippets are written by the
  engines. The SearXNG and Brave adapters were tested against the response fields of the
  services' documentation, not against a live instance or a live key. What a SearXNG instance
  returns depends on the engines it is configured with.
- **Response cache.** Identical requests within `cache_ttl_s` (900 s) are answered from memory
  in the same process, so a repeated search does not see changes made in that interval.
- **GUI.** The web interface has no authentication and no user accounts. It is safe only on
  the local machine (the default bind address is `127.0.0.1`).

---

## 12. Not yet implemented

Listed so that nobody mistakes them for features.

| Item | Status |
| --- | --- |
| Online retrieval benchmark against an external gold standard | Not started; the offline ranking is measured on BEIR SciFact, the online searches are not |
| Live test of the SearXNG and Brave adapters | Not done; tested against documented response fields only |
| Retraction data from Europe PMC and Semantic Scholar | Not read |
| Study of the effect on real pipelines (more than one deployment) | Not started |
| Semantic (embedding) reranker as an `[embed]` extra | Deferred until users report retrieval failures the trigram reranker cannot fix |
| Rotation or compaction of the corpus and the JSONL outputs | Not implemented; files only grow |
| Persistent corpus index | The index is rebuilt in memory by each process |
| MCP over HTTP, progress notifications for long audits | Only stdio; no progress events |
| GUI: authentication, cancelling a running operation, live progress of an audit | Not implemented |
| Docker image | Not provided |
| Archival DOI (Zenodo) | Not yet assigned; `CITATION.cff` has no DOI |
| English version of the reranker benchmark report | The report is in Italian |

---

## 13. Disclaimers

- **No warranty.** The software is provided "as is", without warranty of any kind, as stated
  in the [MIT License](LICENSE). The author is not liable for any claim, damage or other
  liability arising from its use.
- **Not medical, clinical or professional advice.** LAPPATO_MCB is not a medical device. It has
  not been validated for any clinical, diagnostic, regulatory, financial, legal or
  safety-critical use. Examples that use clinical datasets (such as WDBC) demonstrate software
  behaviour only.
- **Heuristics, not verdicts.** Detector outputs and severities are rule-based heuristics. A card
  is a prompt to investigate. The absence of a card is not proof that a pipeline is sound.
- **No endorsement of retrieved works.** Papers are selected automatically and may be irrelevant,
  outdated, low-quality or retracted. Retraction screening removes only the retractions that
  Crossref and OpenAlex record. Web pages found by web search are not reviewed by anyone. Listing
  a paper or a page is not an endorsement; read and assess the primary sources yourself.
  Retrieved titles, abstracts and snippets remain the property of their copyright holders.
- **Third-party services.** Online use sends queries to arXiv, OpenAlex and Crossref, and, when
  named or enabled, to Europe PMC, Semantic Scholar, the Brave Search API or a SearXNG instance
  (which forwards them to the engines it is configured with). The queries come from the
  manifests, from your searches and from your `lappato_context.json`. Your contact e-mail and
  API keys are also sent to the services they belong to if you configure them. You are responsible for complying with each service's
  terms and rate limits, and for not sending confidential information. The availability of these
  services is not guaranteed.
- **AI assistants.** When the tools are driven through MCP, an AI model chooses the actions. The
  server confines file access to `--root` and defaults to offline mode. You remain responsible
  for reviewing any change an assistant makes to your code or data.
- **Local web interface.** The optional GUI executes library operations, including ones that
  write files and contact online services, for anyone who can reach its address. Do not expose it
  on a network.
- **Independence.** This is an independent project. It is not affiliated with, sponsored by or
  endorsed by any organisation named in this document. Views and code are the author's own.

---

## 14. Third-party software, data and trademarks

**Software.** The library has no runtime dependencies and redistributes no third-party code.
Optional extras, the GUI package and development tools install packages under their own
licenses. All are permissive and compatible with distributing this project under MIT:

| Where | Packages | Licenses |
| --- | --- | --- |
| `[examples]` | NumPy, scikit-learn, LightGBM | BSD-3-Clause (NumPy also bundles other permissive terms), BSD-3-Clause, MIT |
| `[reports]` | matplotlib | Matplotlib License (PSF-based) |
| `[insights]` | SciPy | BSD-3-Clause |
| `[mcp]` | `mcp` (Model Context Protocol Python SDK) and its dependencies | MIT; dependencies MIT, BSD, Apache-2.0, PSF; `certifi` MPL-2.0 (used unmodified) |
| `gui/` package | Starlette, Uvicorn | BSD-3-Clause, BSD-3-Clause |
| `gui[dev]` | pytest, HTTPX | MIT, BSD-3-Clause |
| `[dev]` | pytest, build, ruff | MIT, MIT, MIT |

The GUI front end contains no third-party code, fonts or icons. Its logo and icons were
drawn for this project, and text is rendered with the operating system's fonts.

**Data sources** queried at runtime:

| Source | Terms |
| --- | --- |
| [arXiv API](https://info.arxiv.org/help/api/tou.html) | Metadata, including abstracts, under CC0 1.0; at most one request every 3 s (the arXiv lane waits 3 s). *Thank you to arXiv for use of its open access interoperability.* |
| [OpenAlex](https://openalex.org/about) | Data under CC0. Cite Priem, Piwowar & Orr (2022). Access rules changed in 2026; an API key can be configured. |
| [Crossref REST API](https://www.crossref.org/documentation/retrieve-metadata/rest-api/) | Metadata reusable for any purpose; some abstracts may be copyrighted by publishers or authors. |
| [JOSS](https://joss.theoj.org/about) | Reached through Crossref metadata; papers are CC BY 4.0. |
| Retraction Watch data | Reached through the Crossref REST API (`updated-by`, source `retraction-watch`); see [Crossref's documentation](https://www.crossref.org/documentation/retrieve-metadata/retraction-watch/). |
| [Europe PMC REST API](https://europepmc.org/RestfulWebService) | Free to use; all content is free to read, but only part of it is licensed for reuse. Abstracts remain under the copyright of their publishers or authors ([copyright](https://europepmc.org/Copyright)). |
| [Semantic Scholar API](https://www.semanticscholar.org/product/api) | Governed by the [API License Agreement](https://api.semanticscholar.org/license): a non-exclusive licence; public display of the data must credit and link Semantic Scholar. |
| [Brave Search API](https://brave.com/search/api/) | Disabled by default; requires your own subscription and is governed by Brave's API terms. |
| [SearXNG](https://github.com/searxng/searxng) | Disabled by default. SearXNG is AGPL-3.0 software that you run yourself; LAPPATO_MCB only sends HTTP requests to it and contains none of its code. Its results come from third-party engines under their own terms. |

**Example datasets** are loaded or downloaded at runtime and are not stored in this repository:

- *Breast Cancer Wisconsin (Diagnostic)*: Wolberg, W., Mangasarian, O., Street, N., Street, W. (1993),
  UCI Machine Learning Repository, <https://doi.org/10.24432/C5DW2B>, CC BY 4.0, as shipped with scikit-learn.
- *20 Newsgroups*: fetched by scikit-learn at runtime; its original distributor states no license.
- The time-series demo uses synthetic data.
- *SciFact* (Wadden et al., 2020), in the BEIR distribution, CC BY-NC 2.0: downloaded by
  `examples/benchmarks/retrieval/evaluate_corpus_ranking.py` into `~/.cache/lappato_mcb/beir`
  and used only for measurement.

**Versioned samples.** `docs/sample_outputs/` and `docs/figures/data/` keep the titles,
identifiers and URLs of retrieved records. Abstracts are kept only for arXiv records (CC0).
The screenshots in `docs/screenshots/` show titles of retrieved records as bibliographic
references.

**Trademarks.** arXiv is a registered trademark of Cornell University. OpenAlex, Crossref, the Journal
of Open Source Software, Europe PMC, Semantic Scholar, Retraction Watch, Brave, SearXNG, Python, GitHub, Model Context Protocol, Claude, Claude Code, Visual Studio Code,
Cursor, JetBrains, ChatGPT, Gemini, MLflow, Weights & Biases, TensorBoard, LightGBM, scikit-learn,
Starlette, Uvicorn, Intel and all other names are trademarks or registered trademarks of their respective
owners. They are used here only to identify products and services. Their use implies no affiliation
or endorsement.

---

## 15. License, citation, author

**License.** [MIT](LICENSE) © 2026 Massimiliano Caretti. The MIT license applies to the
library, the GUI package, the examples, the figures and the documentation in this repository.

**Citation.** Please cite the software using [`CITATION.cff`](CITATION.cff); GitHub shows a
"Cite this repository" button for it. Alternatively:

```bibtex
@software{caretti_lappato_mcb,
  author  = {Caretti, Massimiliano},
  title   = {{LAPPATO\_MCB}: Literature-Aware Pipeline Partner for Adaptive Transplant Optimization},
  version = {2.1.0},
  year    = {2026},
  url     = {https://github.com/massimiliano-caretti/Lappato_MCB},
  license = {MIT}
}
```

**Changes.** [`CHANGELOG.md`](CHANGELOG.md). Version 2.1.0 adds sources, web search, retraction
screening, BM25 ranking of the offline corpus and a new HTTP transport; its outputs add columns
and keys but remove none. Version 2.0.0 is a clean break, with a migration table for the 1.x names.

**Contributing.** See [`CONTRIBUTING.md`](CONTRIBUTING.md). Issues and proposals for new manifests
are welcome through the [issue templates](.github/ISSUE_TEMPLATE/).

**Author.** Massimiliano Caretti — massimiliano.caretti@gmail.com

<sub><a href="#top">Back to top</a></sub>
