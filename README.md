<a id="top"></a>

# LAPPATO_MCB

**Literature-Aware Pipeline Partner for Adaptive Transplant Optimization**

A Python library and an MCP server. It reads the diagnostic files a
machine-learning pipeline already writes. When measured evidence crosses a
documented threshold, it flags a methodological weakness and retrieves
scientific literature about that weakness from arXiv, OpenAlex and Crossref;
15 of the shipped detectors also query JOSS, and Europe PMC and Semantic Scholar
are available to direct searches and to your own manifests. After the keyword
search, each detected weakness is expanded through OpenAlex, with one semantic
query and with citation chasing from its curated method references (else from
its best keyword papers), to reach papers that share no words with the queries. Works that Crossref or OpenAlex
mark as retracted are screened out. Web search through a SearXNG instance or the
Brave Search API can be switched on. Small embedding models (2 to 32 million
parameters) can be downloaded on request to filter or rank by meaning on your
own machine. An optional web interface, shipped as a separate package, exposes
the same functions in a browser.

[![tests](https://github.com/massimiliano-caretti/Lappato_MCB/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/massimiliano-caretti/Lappato_MCB/actions/workflows/tests.yml)
[![python](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue.svg)](pyproject.toml)
[![dependencies](https://img.shields.io/badge/runtime%20dependencies-0-blue.svg)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![release](https://img.shields.io/github/v/release/massimiliano-caretti/Lappato_MCB?display_name=tag&sort=semver)](https://github.com/massimiliano-caretti/Lappato_MCB/releases)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/overview-dark.svg">
  <img alt="Three panels. 1, your pipeline writes evidence CSVs to checkpoints/. 2, LAPPATO_MCB compares them with documented thresholds (193 detectors in 35 manifests) and queries arXiv, OpenAlex, Crossref and JOSS. 3, it emits weakness cards, for example heteroscedastic_residuals with severity medium." src="docs/figures/overview-light.svg" width="100%">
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
| Evaluate **evidence-gated detectors**. Each one fires only when its CSV exists and a statistic crosses a threshold written in the manifest. | Fire on a missing, empty or unparsable CSV, or when a check raises (fail-closed). Read a file that fails its schema: before any detector runs, every row is checked for the required columns, numeric and finite values, and the column's range (proportions in [0, 1]); a rejected file is named in the cycle log. With a two-column numeric file in place of every evidence file, 0 of the 154 detectors that read a CSV fire (6 did before 2.2.0). The check covers what the schemas declare; a file with the right columns and plausible but wrong numbers still passes. |
| Report one outcome per detector: `detected`, `passed`, `absent` (no file), `invalid_input` (file failed its schema), `insufficient` (valid file without data), `error` (the check raised) or `reminder` (structural). Only `detected` rests on a measurement; reminders are listed in a separate section of the log, the cards and the GUI. | Count a structural reminder, an absent file or a rejected file as a finding. |
| State the uncertainty where the evidence allows it: when one file holds several tests (subgroups, covariates, features), their p-values are adjusted by Holm; a gap in accuracy or TPR between fairness groups must also pass a homogeneity test when the file gives the counts; summaries built from counts or repeated values give a 95% interval (Wilson, Newcombe, chi-square, t) and name the method. | Claim statistical power from counts alone, or give an interval for a metric supplied without its sample size. |
| Grade each active weakness (`info`, `low`, `medium`, `high`, `critical`) with the manifest's own rules. | Use a learned model, an LLM or any paid service to detect or grade a weakness (an optional embedding model can only filter or rank literature). |
| Send the manifest's queries to the sources each detector names (arXiv, OpenAlex and Crossref for every shipped detector, JOSS for 15 of them), drop retracted works and their copies, drop hits that contain less than a quarter of the query's words (`[screening] min_query_coverage`), deduplicate across sources and score the hits. Detected weaknesses are served first, so a paper returned for a detection and for a reminder goes to the detection; each paper row records its `origin` (`detected`, `composite`, `reminder`); structural reminders are searched once per run tag by default (`[engine] reminder_search`). | Summarise papers or vouch for them. Filter or rank by meaning on your machine unless you download an embedding model and ask for it. |
| Expand each detected weakness after the keyword search (`[expansion]`): one OpenAlex semantic query written from the weakness and its queries, and citation chasing (works that cite, are cited by or are related to its curated method references, else to its best keyword papers). Every paper row and card says how the paper was found (`found_by`: `keyword`, `semantic`, `citation`); papers found by meaning but ranked below the top ten by the word-based score are listed apart. | Present papers found by semantic search or citation chasing as checked. In one measured cycle on six weaknesses, judged by the author, 26 of 27 semantic hits and 13 of 48 sampled citation hits were on topic ([section 9](#9-what-has-been-measured)). |
| Count the OpenAlex credits each cycle and search uses (meta-log, `stats.credits_used`, `source_usage`) and warn in the cycle log when less than a tenth of a day's budget is left. | Spread requests over several addresses or keys to get around a service's limits. |
| Download small static embedding models on request (`download-model`), check every file against its SHA-256, and read them with the standard library to filter (`[screening] gate`), rerank or search the corpus by meaning. | Download anything unless asked, or use a model by default: the default gate stays lexical because these models confuse the senses of a word (camera calibration and classifier calibration). |
| List curated method references, apart from harvested papers, for the 30 weaknesses of the three reviewed manifests: 26 publications, each DOI or arXiv id resolved against Crossref or arXiv, with one line on what the work is about. | Claim that a reference justifies a threshold: thresholds have their own provenance. |
| Label each manifest `reviewed` (pipeline_health, tabular_generic, fairness: every detector that reads a CSV has a positive and a negative control case in the tests) or `experimental` (the other 32: schema and static checks only). The label is on the card, in the log, in `list_manifests` and in the GUI. | Present an experimental detector as validated: its findings carry "verify by hand". |
| Search the web through a SearXNG instance you run or the Brave Search API, once you enable one; web hits are labelled `kind = "web"`. | Treat a web page as a scholarly source: web sources are off by default and the shipped manifests do not query them. |
| Write a human-readable log, a machine-readable **weakness card** per active weakness, a list of papers and per-cycle metrics. | Apply the suggested changes for you. |
| Replay a past harvest offline from a local corpus, with no network access. | Guarantee the same online results on different days (the remote indices change; see [what is deterministic](#what-is-deterministic)). |

**Shipped coverage** (counted from the code, v2.4.0):

| | |
| --- | --- |
| Domain manifests | **35** |
| Detectors | **193**: 155 evidence-gated (154 read a CSV; 1, `syndrome_composition`, is a composite rule over the others' detections), 38 structural (always on) |
| Scholarly sources | arXiv, OpenAlex, Crossref (named by all 193 detectors); JOSS (a Crossref ISSN filter, named by 15); Europe PMC, Semantic Scholar (enabled, named by no shipped detector: used by `search_literature` and custom manifests); OpenAlex semantic search and the OpenAlex citation graph (`OpenAlexSemantic`, `OpenAlexCitations`: the expansion pass of every detected weakness, and `find_related_literature`) |
| Web search sources | SearXNG (self-hosted), Brave Search API (key required); both disabled by default |
| Operations (shared by Python, CLI, MCP and GUI) | **26** |
| Evidence capture | `capture_evidence`, `audit_model`, `capture-evidence-files`: the files of pipeline_health, tabular_generic and fairness computed from labels, probabilities, splits, features and model objects |
| Maturity | **3** manifests `reviewed` (28 detectors that read a CSV, 69 control cases), **32** `experimental` |
| Curated method references | **26** publications on **30** weaknesses (the three reviewed manifests) |
| Optional embedding models | **3**, downloaded only on request: potion-base-8M (7.6 M parameters, 31 MB), potion-retrieval-32M (32.3 M, 131 MB), potion-base-2M (1.9 M, 8 MB); MIT licence, pinned to a commit, files checked by SHA-256 |
| Runtime dependencies of the library | **none** (Python standard library, Python ≥ 3.11; the embedding models are read without any package) |
| Optional extras | `[mcp]` MCP server · `[reports]` PDF and plots · `[insights]` SciPy statistics · `[sklearn]` `audit_model` · `[examples]` demo dependencies |
| Optional separate package | `gui/`: local web interface (`lappato_mcb_gui`) |

<details>
<summary><b>Coverage by domain</b> (figure)</summary>
<br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/coverage-dark.svg">
  <img alt="35 manifests in three families. Each square is a detector: 155 filled blue squares are evidence-gated, 38 hollow orange squares are structural. 19 manifests have 3 evidence-gated and 2 structural detectors, 15 have 5 evidence-gated, and pipeline_health has 23 evidence-gated." src="docs/figures/coverage-light.svg" width="100%">
</picture>
</details>

---

## 2. One catalogue, four entry points

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/interfaces-dark.svg">
  <img alt="Four entry points (Python library, lappato-mcb command line, optional MCP server, optional web GUI in a separate package) run the same catalogue of 26 async operations on top of the library's layers. The library never imports the MCP server or the GUI." src="docs/figures/interfaces-light.svg" width="100%">
</picture>

Every capability is an **operation**: a documented `async` function in
[`lappato_mcb/operations/catalog/`](lappato_mcb/operations/catalog/). The
command line, the MCP server and the GUI are generated from that one catalogue.
Their arguments, defaults and descriptions therefore always agree.

- **Library.** `import lappato_mcb` gives you the auditor (`LAPPATO_MCB`), the
  manifests, the detectors and the literature search; the operations are in
  `lappato_mcb.operations`. It has no third-party dependencies.
- **Command line.** `lappato-mcb <operation> --arg value` prints JSON. It is
  installed with the library.
- **MCP server (optional).** `lappato-mcb-mcp` exposes the 26 operations as
  [Model Context Protocol](https://modelcontextprotocol.io) tools, with 8
  resources (4 fixed, 4 per domain) and 4 prompts, so an AI assistant can call them. Install it with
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

**A. From a scikit-learn model, in one call.** The evidence files are computed for you,
then the detectors of every domain that received a file run on them:

```python
from lappato_mcb import audit_model

audit = audit_model(model, X_train, y_train, X_test, y_test,
                    groups_test={"sex": sex_test},     # optional: subgroup and fairness files
                    checkpoints="checkpoints")
audit.detected                # {"pipeline_health": [...], "tabular_generic": [...], "fairness": [...]}
audit.capture.written         # evidence file -> rows written
audit.capture.skipped         # evidence file -> what was missing to compute it
```

Without scikit-learn, or for any other library, `capture_evidence` takes the arrays you
already have (lists, NumPy, pandas) and writes the same files; see
[How-to: emit the evidence files](#how-to-emit-the-evidence-files).

**B. In Python, alongside training.** A background thread polls `checkpoints/`:

```python
from pathlib import Path
from lappato_mcb import LAPPATO_MCB, manifests

manifest, run_tag = manifests.get("pipeline_health")   # any of the 35 domains
auditor = LAPPATO_MCB(Path("."), manifest=manifest, run_tag=run_tag)

auditor.start()
# ... your training / evaluation writes CSVs into ./checkpoints/ ...
auditor.stop()
```

**C. In Python, after training.** Run one complete cycle (recommended for short runs):

```python
report = LAPPATO_MCB(Path("."), manifest=manifest, run_tag=run_tag).run_once()
report.detected               # ids measured from evidence
report.reminders              # structural reminders (always listed, never measured)
report.status_counts          # detectors per outcome: detected, passed, absent, ...
report.cards                  # one card per detected weakness or reminder
```

**D. From the shell:**

```bash
lappato-mcb capture-evidence-files --predictions predictions.csv --features features.csv --project-root .
lappato-mcb list-manifests
lappato-mcb validate-evidence --domain wdbc --project-root .
lappato-mcb run-audit --domain wdbc --project-root . --offline
```

A fresh clone has no evidence files and no corpus: `validate-evidence` then
reports the absent files as absent (not as errors), and the offline audit detects
nothing: it lists only the structural reminders, with no papers. Run a demo first (below) to
have evidence and a corpus to work on.

**E. From an AI assistant** (MCP, stdio transport):

```bash
pip install -e ".[mcp]"
claude mcp add lappato-mcb -- lappato-mcb-mcp --root /path/to/your/projects
```

**F. In a browser** (optional package):

```bash
pip install -e gui
lappato-mcb-gui --root /path/to/your/project      # opens http://127.0.0.1:8765/
```

**Try it end to end** with a bundled demo. It writes the evidence files, then
runs an online audit, so it needs network access; the papers it keeps are added
to `checkpoints/corpus.jsonl` for later offline runs.

```bash
python examples/demos/demo_timeseries.py          # synthetic series, about 1 minute
```

> The detectors only fire when the pipeline writes the CSV files a manifest expects.
> For pipeline_health, tabular_generic and fairness (28 detectors that read a CSV),
> `audit_model`, `capture_evidence` and `capture-evidence-files` compute the files from
> labels, probabilities, splits and features. For the other 32 domains the files are
> still written by hand: see [How-to: emit the evidence files](#how-to-emit-the-evidence-files).

---

## 4. What the output looks like (real runs)

Two sets of real runs appear here, and their numbers differ. The weakness card
in the figure is one complete cycle of the time-series demo (2026-10-22),
frozen in [`docs/figures/data/demo_runs.json`](docs/figures/data/demo_runs.json).
The screenshots and the PDF read the files of another demo run, kept in the
author's local `checkpoints/` folder (not in the repository), whose daemon
stopped before the harvest finished. The screenshots were taken on 2026-12-24,
the overview, literature and console pages with the GUI of 2.4.0 and the others with
2.3.0 (those pages have not changed since). The audit screenshot is an offline dry run
that writes nothing; the literature screenshot replays, offline, the citation papers
recorded by the online expansion measurement of section 9. Nothing is mocked.

### A weakness card

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/weakness-card-dark.svg">
  <img alt="An abridged real weakness card in JSON for heteroscedastic_residuals, annotated: evidence and evidence_summary explain why it fired; severity how serious; queries what was asked; raw_hits_by_source and n_papers_kept what came back; top_papers what to read; next_checks and success_criteria what to do next." src="docs/figures/weakness-card-light.svg" width="100%">
</picture>

### The optional web GUI

<img alt="GUI overview page: a four-step description of the audit cycle (detect, retrieve, screen and rank, record), the retrieve step now including the expansion pass, counters (35 domain manifests, 193 weaknesses, 26 operations, 8 scholarly sources) and the start of the table of recorded runs." src="docs/screenshots/overview.png" width="100%">

<details>
<summary>More screenshots: related papers, audit, run summary, manifests, evidence validation, operation console</summary>
<br>

<img alt="Literature page, Related papers tab: seed arxiv:1706.04599 (On calibration of modern neural networks), directions forward, backward and related, offline; 11 hits from the local corpus, each labelled cites, cited by or related to W2626967530, the seed's OpenAlex id, with its citation count, for example When Does Label Smoothing Help? and Dropout as a Bayesian Approximation." src="docs/screenshots/literature.png" width="100%">

<sub>Offline replay in the project folder of the expansion measurement (2026-12-24): the works
the online cycle had recorded for this seed. Online, each direction costs one OpenAlex credit.</sub>

<img alt="Run audit page after an offline dry run of the timeseries manifest: cycle 2, 1 weakness detected from evidence and 2 structural reminders among 5 detectors, 26 papers kept from the offline corpus, dry run with nothing written; a detections table with outcome, severity and the thresholds each detector read with their provenance." src="docs/screenshots/audit.png" width="100%">

<sub>Offline dry run of the time-series manifest against the local corpus. It is numbered cycle 2
because cycle 1 is already recorded in that folder.</sub>

<img alt="Results page in dark theme, Summary tab of the timeseries run: tiles for cycles, papers, high or critical cards, time to first paper, cycle wall time and HTTP errors; bar charts of papers by source, year and weakness and of cards by severity." src="docs/screenshots/results_summary_dark.png" width="100%">

<img alt="Manifests page: the domains on the left with their evidence-gated + structural counts, reviewed ones ticked; the pipeline_health manifest on the right, labelled reviewed, with small_minority_class expanded: why it matters, evidence file, sources, query templates, suggested change, next checks, success criteria and its method reference (Riley et al. 2020, BMJ)." src="docs/screenshots/manifests.png" width="100%">

<img alt="Evidence page: validation of the three timeseries evidence CSVs, all valid, with the detector that reads each file." src="docs/screenshots/evidence.png" width="100%">

<img alt="Operation console in dark theme: the 26 operations grouped by category (find_related_literature and source_usage visible under Literature), a form generated from the describe_manifest schema, the JSON result, and the same call written for Python, the command line and MCP." src="docs/screenshots/console_dark.png" width="100%">
</details>

### The PDF report (`[reports]` extra)

<img alt="Four pages of the generated PDF report: cover with run statistics, residual-variance chart with the 1.5x threshold, weakness severity bar chart, and harvested papers sorted by citation count (all 0 in this run) with a non-endorsement note." src="docs/screenshots/report-pages.png" width="100%">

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
| `<run_tag>_lappato_mcb_papers.jsonl` | Every kept paper, with the query that found it and how (`found_by`) | tools |
| `<run_tag>_lappato_mcb_meta.csv` | One row of metrics per cycle (queries, hits, dedup, errors, expansion, credits, timing) | self-evaluation |
| `corpus.jsonl` | Papers harvested online across runs, for offline replay | the library |
| `<run_tag>_report.pdf` | Optional PDF report (`build_report`) | people |

Five switches of the `[stages]` configuration section control the first six
files: `write_log`, `write_cards` (both card files), `write_papers`,
`record_corpus` and `write_meta_log`. The operation `run_audit` (and the command
`run-audit --no-write-outputs`) also takes `write_outputs=false`, a dry run that
writes none of them.

---

## 5. How it works: anatomy and physiology

### Anatomy: what the parts are

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/anatomy-dark.svg">
  <img alt="Six rows. Entry points: cli/, mcp_server/ (optional), gui/ (separate package, optional). Operations: catalog with 26 operations, context with sandbox root and offline default. Engine: engine/ (LAPPATO_MCB, cycle, output files), reporting/. Knowledge: manifests/ (35 domains, 193 detectors), detection/, validation/ (35 JSON Schemas). Retrieval: sources/ (6 scholarly and 2 web sources, credits), retrieval/ (score, dedup tau 0.80, corpus), semantic/ (optional embedding models, downloaded on request), rerankers/. Foundation: settings, errors, logging and tracing, concurrency." src="docs/figures/anatomy-light.svg" width="100%">
</picture>

Every package has one responsibility. A module may import only from its own
row or from the rows below it. The core uses only the standard library.
[`tests/architecture/test_layout.py`](tests/architecture/test_layout.py) enforces
both rules, and also checks that every Python file starts with a header naming
its path and function.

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
Thresholds live in each manifest's <code>THRESHOLDS</code> table, and <code>THRESHOLD_SOURCES</code> says where each
default comes from: of the 173 thresholds, 13 cite a published source (12 as written by the manifest authors, not
checked against the cited texts; <code>min_minority_n</code> = 100 events, Collins et al. 2016, checked against the
paper's abstract), 10 are conventions (such as alpha = 0.05), 10 follow from the defect's definition
(threshold 0: any occurrence), 1 is calibrated on a demo, 1 is a setting of your pipeline, and 138 have no stated
source. Every detection lists the thresholds its detector compared with and their provenance (card field
<code>thresholds</code>, the cycle log, the GUI, <code>lappato-mcb get-thresholds</code>). <code>references</code> holds
topic keywords; the weaknesses of the reviewed manifests also carry curated publications in <code>method_references</code>
(<a href="lappato_mcb/manifests/method_references.py"><code>manifests/method_references.py</code></a>).
An entry with <code>"composite": fn</code> and no evidence file is a composite rule: detection calls
<code>fn(detected_ids)</code> after the other rules, with the ids detected from evidence in the same cycle
(structural reminders excluded), and expects <code>(fired, summary_dict)</code>.</sub>

### Physiology: what happens in one cycle

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/physiology-dark.svg">
  <img alt="Eight steps in code order: 1 read context, 2 detect (evidence gate, severity, summary, in a worker thread), 3 plan queries, 4 fetch the keyword queries through per-host lanes or the local corpus, 5 gate, admit and score each hit (relevance gate, retraction screen, DOI or arXiv-id dedup, title-trigram dedup, score), 6 expand each detected weakness with an OpenAlex semantic query and citation chasing from seed papers, whose hits go through step 5, 7 optional rerank and build the card, 8 persist papers, corpus, cards, log and meta-log. The daemon repeats the cycle every poll_interval_s = 90 s." src="docs/figures/physiology-light.svg" width="100%">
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
| Detectors are fail-closed: a missing CSV, a file that fails its schema, or a check that raises keeps them silent | [`detection/evaluate.py`](lappato_mcb/detection/evaluate.py), [`validation/evidence.py`](lappato_mcb/validation/evidence.py) | [`test_evaluate.py`](tests/unit/detection/test_evaluate.py), [`test_input_validation.py`](tests/unit/detection/test_input_validation.py), [`test_schema_reads.py`](tests/unit/manifests/test_schema_reads.py) |
| Evidence files computed from in-memory results, schema-valid, metrics equal to scikit-learn's | [`capture/`](lappato_mcb/capture/) | [`test_capture.py`](tests/unit/capture/test_capture.py), [`test_metrics.py`](tests/unit/capture/test_metrics.py), [`test_models.py`](tests/unit/capture/test_models.py) |
| Every detector of the reviewed manifests gives the expected outcome on a positive, a negative and (where it applies) an insufficient control case; the label `reviewed` requires it | [`manifests/__init__.py`](lappato_mcb/manifests/__init__.py) (`REVIEWED`) | [`test_controls.py`](tests/unit/manifests/test_controls.py) |
| Relevance gate on query coverage, detected weaknesses served before reminders, paper `origin`, reminder search policy, curated method references | [`engine/auditor.py`](lappato_mcb/engine/auditor.py), [`retrieval/scoring.py`](lappato_mcb/retrieval/scoring.py), [`manifests/method_references.py`](lappato_mcb/manifests/method_references.py) | [`test_literature_policy.py`](tests/unit/engine/test_literature_policy.py) |
| Thresholds are overridable (code, TOML, environment); each has a declared provenance and every detection reports the thresholds it read | `THRESHOLDS`, `THRESHOLD_SOURCES`, `override_thresholds()` in every manifest; `[thresholds.<domain>]`; [`foundation/thresholds.py`](lappato_mcb/foundation/thresholds.py) | [`test_detector_thresholds.py`](tests/unit/manifests/test_detector_thresholds.py), [`test_registry.py`](tests/unit/manifests/test_registry.py), [`test_settings.py`](tests/unit/foundation/test_settings.py), [`test_thresholds.py`](tests/unit/foundation/test_thresholds.py) |
| Per-host lanes, concurrent across hosts, ordered results | [`sources/scheduler.py`](lappato_mcb/sources/scheduler.py) | [`test_gateway_and_scheduler.py`](tests/unit/sources/test_gateway_and_scheduler.py) |
| Retries only for HTTP 408, 425, 429, 500, 502, 503, 504 and network errors, waiting at least `Retry-After` (a longer wait than `max_retry_after_s`, 60 s, ends the retries); a failing source never stops the others | [`sources/gateway.py`](lappato_mcb/sources/gateway.py) | [`test_identity_and_new_adapters.py`](tests/unit/sources/test_identity_and_new_adapters.py), [`test_gateway_and_scheduler.py`](tests/unit/sources/test_gateway_and_scheduler.py), [`test_auditor.py`](tests/unit/engine/test_auditor.py) |
| HTTP transport: keep-alive connections, gzip, redirects (credentials dropped on a change of host), response cache, advertised rate limits, per-host spacing across calls and retries | [`sources/http.py`](lappato_mcb/sources/http.py) | [`test_http.py`](tests/unit/sources/test_http.py) (against a local HTTP server) |
| One identity per work across sources (DOI, arXiv id, URL) | [`sources/identity.py`](lappato_mcb/sources/identity.py) | [`test_identity_and_new_adapters.py`](tests/unit/sources/test_identity_and_new_adapters.py), [`test_metrics_and_harvest.py`](tests/unit/engine/test_metrics_and_harvest.py) |
| Retracted works, retraction notices and copies of a retracted work from other sources screened (Crossref, Retraction Watch, OpenAlex) | [`retrieval/screening.py`](lappato_mcb/retrieval/screening.py), [`engine/harvest.py`](lappato_mcb/engine/harvest.py), [`engine/auditor.py`](lappato_mcb/engine/auditor.py), [`sources/crossref.py`](lappato_mcb/sources/crossref.py) | [`test_metrics_and_harvest.py`](tests/unit/engine/test_metrics_and_harvest.py), [`test_bm25_merge_web.py`](tests/unit/retrieval/test_bm25_merge_web.py), [`test_auditor.py`](tests/unit/engine/test_auditor.py) |
| Cross-source deduplication (τ = 0.80), indexed, identical to a linear scan | [`engine/harvest.py`](lappato_mcb/engine/harvest.py), [`retrieval/fingerprint.py`](lappato_mcb/retrieval/fingerprint.py) | [`test_fingerprint_corpus_scoring.py`](tests/unit/retrieval/test_fingerprint_corpus_scoring.py), [`test_bm25_merge_web.py`](tests/unit/retrieval/test_bm25_merge_web.py), [`test_auditor.py`](tests/unit/engine/test_auditor.py) |
| Search results merged across sources and sorted by score | [`retrieval/search.py`](lappato_mcb/retrieval/search.py) | [`test_bm25_merge_web.py`](tests/unit/retrieval/test_bm25_merge_web.py), [`test_search.py`](tests/unit/retrieval/test_search.py) |
| Web search (SearXNG, Brave) | [`sources/web.py`](lappato_mcb/sources/web.py) | [`test_identity_and_new_adapters.py`](tests/unit/sources/test_identity_and_new_adapters.py) (documented response fields, not a live instance), [`test_bm25_merge_web.py`](tests/unit/retrieval/test_bm25_merge_web.py) |
| Optional reranker, additive or RRF blend | [`retrieval/reranking.py`](lappato_mcb/retrieval/reranking.py) | [`test_reranker_integration.py`](tests/unit/engine/test_reranker_integration.py), [`test_trigram_reranker.py`](tests/unit/retrieval/test_trigram_reranker.py) |
| Expansion pass: one semantic query per detected weakness (OpenAlex `search.semantic`) and citation chasing from curated method references or the best keyword papers; a request answered once is not sent again under the run tag; seeds kept across cycles | [`engine/expansion.py`](lappato_mcb/engine/expansion.py), [`engine/auditor.py`](lappato_mcb/engine/auditor.py), [`sources/openalex.py`](lappato_mcb/sources/openalex.py) | [`test_expansion.py`](tests/unit/engine/test_expansion.py), [`test_openalex_expansion.py`](tests/unit/sources/test_openalex_expansion.py), [`test_expansion_operations.py`](tests/unit/operations/test_expansion_operations.py) |
| Credits reported by the services (`x-ratelimit-*`) counted per host, returned by `source_usage` and written to the meta-log; a warning when less than a tenth of the day's credits is left | [`sources/http.py`](lappato_mcb/sources/http.py), [`engine/metrics.py`](lappato_mcb/engine/metrics.py) | [`test_openalex_expansion.py`](tests/unit/sources/test_openalex_expansion.py) (against a local HTTP server) |
| Optional embedding models: downloaded only on request, at a pinned revision, every file checked against its SHA-256 and size before any is moved into place; read with the standard library, with the same token ids and embeddings as Model2Vec | [`semantic/`](lappato_mcb/semantic/) | [`test_models.py`](tests/unit/semantic/test_models.py), [`test_static_embeddings.py`](tests/unit/semantic/test_static_embeddings.py), [`compare_model2vec.py`](examples/benchmarks/semantic/compare_model2vec.py) (needs Model2Vec) |
| Semantic or combined relevance gate, embedding reranker, hybrid corpus ranking (BM25 and similarity, reciprocal rank fusion), exact offline replay of expansion requests | [`semantic/relevance.py`](lappato_mcb/semantic/relevance.py), [`retrieval/search.py`](lappato_mcb/retrieval/search.py), [`retrieval/corpus.py`](lappato_mcb/retrieval/corpus.py) | [`test_relevance.py`](tests/unit/semantic/test_relevance.py), [`test_search_semantic.py`](tests/unit/retrieval/test_search_semantic.py), [`test_corpus_replay_hybrid.py`](tests/unit/retrieval/test_corpus_replay_hybrid.py) |
| Offline replay from a local corpus ranked with Okapi BM25 | [`retrieval/corpus.py`](lappato_mcb/retrieval/corpus.py) | [`test_bm25_merge_web.py`](tests/unit/retrieval/test_bm25_merge_web.py) (against the reference formula), [`test_fingerprint_corpus_scoring.py`](tests/unit/retrieval/test_fingerprint_corpus_scoring.py), [`test_auditor.py`](tests/unit/engine/test_auditor.py) |
| Evidence-CSV contract per manifest | [`validation/`](lappato_mcb/validation/), [`manifests/schemas/`](lappato_mcb/manifests/schemas/) | [`test_validation_api.py`](tests/unit/validation/test_validation_api.py), [`test_knowledge_integrity.py`](tests/unit/manifests/test_knowledge_integrity.py) |
| One catalogue drives CLI, MCP and GUI; every documented example runs | [`operations/`](lappato_mcb/operations/) | [`test_catalogue.py`](tests/unit/operations/test_catalogue.py), [`test_cli.py`](tests/integration/cli/test_cli.py), [`test_server.py`](tests/integration/mcp_server/test_server.py) |
| Paths confined to a sandbox root (MCP, GUI) | [`operations/context.py`](lappato_mcb/operations/context.py) | [`test_catalogue.py`](tests/unit/operations/test_catalogue.py), [`gui/tests/test_api.py`](gui/tests/test_api.py) |
| Structured errors; a failing tool never crashes the server | [`foundation/errors.py`](lappato_mcb/foundation/errors.py), [`mcp_server/tools.py`](lappato_mcb/mcp_server/tools.py) | [`test_errors.py`](tests/unit/foundation/test_errors.py), [`test_server.py`](tests/integration/mcp_server/test_server.py) |
| Centralised configuration (defaults, TOML file, environment) | [`foundation/settings.py`](lappato_mcb/foundation/settings.py), [`defaults.toml`](lappato_mcb/foundation/defaults.toml) | [`test_settings.py`](tests/unit/foundation/test_settings.py) |
| Structured JSON logging with latency spans | [`foundation/structured_logging.py`](lappato_mcb/foundation/structured_logging.py), [`foundation/tracing.py`](lappato_mcb/foundation/tracing.py) | [`test_observability.py`](tests/unit/foundation/test_observability.py) |
| Library never imports the MCP server or the GUI | layer map | [`test_layout.py`](tests/architecture/test_layout.py), [`gui/tests/test_static_and_independence.py`](gui/tests/test_static_and_independence.py) |

The test suite has 1820 tests for the library and 35 for the GUI. CI runs the
library tests on Python 3.11 to 3.14, once more on 3.11 without any optional
extra, the capture tests with scikit-learn and SciPy on 3.13, the GUI tests on 3.13,
the relevance-score validation (Spearman ≥ 0.70) and `ruff check`.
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
   `wdbc_feature_importance.csv` to `checkpoints/`. While it trains, the demo also runs the
   auditor online in the background, so it needs network access and already writes the
   files of step 6 and the corpus.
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
   `lappato-mcb get-weakness-cards --domain wdbc`. In the run of 2026-10-22 the mean
   Brier score was 0.0272, below the 0.10 threshold. The Brier detector therefore
   stayed silent, and only the two structural cards appeared. That is the expected
   behaviour, not a failure. (A low Brier score does not by itself show good calibration:
   it also reflects discrimination and the base rate.)

### How-to guides

<a id="how-to-emit-the-evidence-files"></a>
<details>
<summary><b>Emit the evidence files a manifest expects</b></summary>

**Computed for you (pipeline_health, tabular_generic, fairness).** `capture_evidence`
writes every file it can compute from what you pass, validates each one against its schema,
and says for every other file what is missing. Nothing outside the standard library is
imported; NumPy arrays, pandas objects and scikit-learn estimators are read through their
public attributes (`tolist`, `columns`, `classes_`, `feature_importances_`, `coef_`,
`cv_results_`).

```python
from lappato_mcb import capture_evidence

report = capture_evidence(
    "checkpoints",
    y_true=y, y_score=proba,              # labels and predict_proba output, every split
    split=split,                          # "train", "validation", "test", "external" per item
    X=X, item_ids=ids,                    # feature variance, drift, train/test overlap
    groups={"sex": sex}, cluster_ids=patient,
    cv_results=cross_validate_output,     # or {metric: per-fold scores}
    estimator=model,                      # classes_ and feature importances
    loss_history=history,                 # Keras History or {"loss": [...], "val_auc": [...]}
)
report.written, report.skipped, report.notes, report.problems
```

| Given | Files computed |
| --- | --- |
| `y_true` (and `split`) | class counts per split, class shares |
| `y_score` | predictions with probabilities and the histogram of p(positive) (both binary only), reliability diagram, Brier score and top-label ECE (10 equal-width bins) on the evaluation split |
| `cv_results` with a `validation` or `test` split | per-fold (or per-seed) CV metrics; internal versus external metrics (train rows are left out: resubstitution scores measure overfitting, not transfer) |
| `groups`, `sensitive_attribute` | error rate per subgroup; per-group AUC, accuracy, F1, TPR and ECE with the counts behind them (`n`, `n_positive`; groups below `min_group_size` = 30 left out; ECE only for groups of at least 100) |
| `cluster_ids` | per-item predictions with their cluster (failure clustering) |
| `X` with a `train` split | variance of each numeric feature; PSI (reference deciles) and two-sample KS between train and evaluation rows, with both sample sizes; identical rows in train and evaluation when no `item_ids` are given |
| `item_ids` | train/test overlap |
| `search_results` and `search_held_out_score` | validation score per trial and, on the selected trial, its score on data the search did not see |
| `feature_importances` or `estimator`, `loss_history`, `metric_history`, `annotations`, `threshold_selected_on` | importances, loss curve, metric per cycle, annotator agreement, threshold audit |

`audit_model` (with the `[sklearn]` extra) adds what it can compute from the model:
probabilities on every split, `cv_repeats` = 3 repetitions of stratified 5-fold
cross-validation on the training split (one row per repetition), permutation importance
on the test split for models without `feature_importances_` or `coef_`, and, for a fitted
search, the selected setting's score on the test split with the search's own scorer. The same capture
from files: `lappato-mcb capture-evidence-files --predictions predictions.csv` (columns
`y_true`, `p_positive` or `p_<class>`, optional `split`, `item_id`, `cluster_id`, `y_pred`,
`group_<key>`), also available as an MCP tool and in the GUI. Classification only: there is
no capture for regression, ranking or forecasting outputs.

**Written by hand (every domain).** Each manifest documents its files in
`lappato_mcb/manifests/schemas/<domain>.schema.json`.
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
required column or holds an invalid value on any row (text in a number column, an infinite
value, a percentage where a proportion is expected), the result has `"ok": false` and the
command exits with status 1, so it can gate CI. Audits apply the same check: detectors do not
read a file that fails it. The result includes a ready-to-paste `csv.DictWriter` snippet for that file.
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

Both files are read when present, and the run-specific one wins on a shared key. A manifest
query may name any key of the file in braces, plus `{run_tag}`, `{weakness_id}`,
`{weakness_title}` and `{severity}`; a key the file does not define becomes an empty string.
The shipped manifests use `{domain}`, `{task}`, `{model_family}` and `{run_tag}`.
**The value of every key a query names is sent to the literature services as query text.**
Do not put confidential information in this file.
</details>

<details>
<summary><b>Run without network (offline replay)</b></summary>

Every online audit cycle appends the papers it keeps to `checkpoints/corpus.jsonl`, unless
`[stages] record_corpus = false` or the call is a dry run. Searches do not write it. Later
runs can search that corpus instead of the network:

```python
LAPPATO_MCB(Path("."), manifest=manifest, run_tag=run_tag, offline=True).run_once()
```

```bash
lappato-mcb run-audit --domain wdbc --offline
lappato-mcb corpus-stats
```

With the same corpus, the same evidence and the same `<run_tag>_lappato_mcb_papers.jsonl`,
offline runs give the same output, apart from timestamps and durations, because the code
path contains no randomness. The papers file matters because papers kept by earlier cycles
are not kept again ([what is deterministic](#what-is-deterministic)). The MCP server and the
GUI are offline by default; pass `--online` to change that. `search_web` is the exception: the
web has no offline copy, so it always uses the network.

The corpus is ranked with Okapi BM25 (`[corpus] ranking = "bm25"`, `bm25_k1 = 1.2`,
`bm25_b = 0.75`). `ranking = "overlap"` restores the 2.0 rule, the count of distinct query
tokens in title and abstract; `ranking = "hybrid"` fuses BM25 with embedding similarity
(needs an installed model, otherwise BM25 is used). Each source is searched separately, so a
request for one source gets that source's best rows. The two expansion sources are replayed
exactly instead (`replay = "exact"`): an offline cycle returns the rows that source returned
for the same request in an earlier online cycle, and nothing for a request never sent online.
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
api_key = "..."                 # sent as the api_key query parameter; serves the three OpenAlex sources

[sources.SemanticScholar]
api_key = "..."                 # sent as the x-api-key header

[stages]
record_corpus = false
```

Every `[sources.<name>]` table starts from `[source_defaults]`, so it lists only what differs.
The `[http]` section controls the transport: `timeout_s`, `max_retries`, `backoff_base_s`,
`max_retry_after_s`, `user_agent`, `mailto`, `keep_alive`, `compression`, `cache_ttl_s` (900 s;
0 turns the response cache off), `cache_max_entries`, `max_redirects` and
`respect_rate_limit_headers`.

```bash
export LAPPATO_MCB__ENGINE__POLL_INTERVAL_S=30
lappato-mcb get-configuration     # effective values (API keys masked) and the files they came from
```

Unknown sections or keys, and values of the wrong type, raise `ConfigurationError` at start-up.
A new `[sources.<name>]` table is allowed, and keys under `[thresholds.<domain>]` are checked
against the manifest when the domain is looked up and when detection runs. An environment value is converted to the type of the key it
replaces; booleans accept `1`/`0`, `true`/`false`, `yes`/`no` and `on`/`off`.
`LAPPATO_MCB_MAILTO`, `LAPPATO_MCB_MCP_ROOT` and `LAPPATO_MCB_MCP_ONLINE` from 1.x are still
read (in 2.0.0 and 2.1.0, `LAPPATO_MCB_MCP_ONLINE=1` was wrongly rejected; fixed in 2.1.1).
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

`override_thresholds()` changes the value for the whole process, in every thread, until
`wdbc.THRESHOLDS.reset()`. A `[thresholds.<domain>]` table applies only to the audits run with
that configuration and takes precedence over `override_thresholds()`. It is applied inside
detection and removed when detection returns, so two audits with different tables, one after
the other or at the same time, each use their own values. Before 2.2.0 a configured value was
written into the module and stayed in force for later audits that did not set it.
`lappato-mcb get-thresholds --domain wdbc` shows the values an audit with the current
configuration uses, next to their defaults.
In the wdbc, nlp, timeseries and pipeline_health manifests a comment explains each default;
the other manifests give the values without a source. Changing them changes what fires, so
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
is configured, every card records the blend mode, the weight, and those of the reranker's
`model_name`, `model_version` and `model_sha` attributes that it defines.
The [reranker benchmark](docs/reranker_benchmark_phase05.md) explains why `"rrf"` is
recommended over `"additive"`. That comparison was measured on synthetic fixtures only.

With an embedding model installed, `[semantic] rerank = true` reranks the kept papers of every
card by similarity with the weakness's queries (reciprocal rank fusion with the local score),
unless a reranker is passed to `LAPPATO_MCB`. It is off by default: its effect on ranking quality
has not been measured.
</details>

<a id="how-to-expansion"></a>
<details>
<summary><b>Find papers that share no words with the queries (expansion)</b></summary>

A keyword search finds only papers that use the query's words. After it, every online cycle
runs an expansion pass for each weakness detected from evidence (`[expansion] weaknesses =
"detected"`; `"all"` adds the structural reminders):

- **One semantic query** to `OpenAlexSemantic`: the weakness title, its `why_it_matters` and,
  after `Topics:`, its keyword queries. OpenAlex ranks works by meaning on its servers; its
  documentation names the model (Qwen3-Embedding-0.6B over title, abstract and venue). Without
  the topics, ambiguous words ("seed", "minority", "TPR") led it to unrelated fields
  ([section 9](#9-what-has-been-measured)).
- **Citation chasing** with `OpenAlexCitations`: for up to `max_seeds` = 3 seed papers, the
  works that cite it (`forward`), the works it cites (`backward`) and those OpenAlex lists as
  related. The seeds are the curated method references of the weakness (DOI or arXiv id, in the
  reviewed manifests); a weakness without one uses the `seeds_from_papers` = 2 best papers of
  its keyword search. The seeds are stored in the card and reused in later cycles.

```toml
[expansion]
enabled = true                    # false restores the 2.3.0 behaviour
semantic = true
citations = true
directions = ["forward", "backward", "related"]
papers_as_seeds = "without_references"   # or "always"
repeat = "once"                   # a request answered without error is not sent again under the run tag
```

Expansion papers pass the same retraction screening, deduplication and relevance gate as the
others and are scored with the same formula. Each kept paper records `found_by` (`keyword`,
`semantic` or `citation`); a citation also records `relation` and `seed`. Semantic hits often
score below keyword hits, because the local score counts shared words; the cards and the log
therefore list them in their own section ("Found by meaning"). Each card's `expansion` block
gives the requests, the seeds and the papers kept per `found_by`.

Both sources are OpenAlex: they need no extra key, but they spend credits from the same daily
budget ([next guide](#how-to-credits)). On six weaknesses the pass sent 30 requests and cost
84 of the cycle's 204 credits.
</details>

<details>
<summary><b>Chase the citations of one paper</b></summary>

```bash
lappato-mcb find-related-literature --seed arxiv:1706.04599 --directions forward backward
lappato-mcb find-related-literature --seed 10.1145/2601248.2601268 --query "snowballing literature review"
```

The seed is a DOI, an arXiv id (`arxiv:...`) or an OpenAlex id (`W...`). Each direction returns up
to `--max-results` works, most cited first, and costs one OpenAlex credit (resolving the seed is
free). With `--query`, the works are scored and gated like a search. Offline (the default of the
MCP server and the GUI), it returns the works that earlier audits recorded for the same seed and
direction. The same operation is an MCP tool and a tab of the GUI's literature page.
</details>

<a id="how-to-models"></a>
<details>
<summary><b>Use an optional embedding model</b></summary>

No model is installed with the package, and nothing is downloaded until you ask:

```bash
lappato-mcb list-models                              # registry, installed models, the one in use
lappato-mcb download-model --model potion-base-8M     # 30.9 MB from huggingface.co
lappato-mcb --compact semantic-similarity --query "probability calibration of classifiers" \
    --texts "Reliability diagrams for neural networks" "Camera calibration with a checkerboard"
lappato-mcb verify-model --model potion-base-8M       # recompute the SHA-256 of every file
lappato-mcb remove-model --model potion-base-8M
```

| Model | Parameters | Download | Dimensions |
| --- | --: | --: | --: |
| `potion-base-8M` | 7,559,168 | 30.9 MB | 256 |
| `potion-retrieval-32M` | 32,302,592 | 130.7 MB | 512 |
| `potion-base-2M` | 1,889,792 | 8.2 MB | 64 |

The models are static embedding tables by MinishLab (MIT licence), fetched at a pinned
revision into `[semantic] models_dir` (by default `~/.cache/lappato_mcb/models`). Every file is
checked against the SHA-256 and size in the registry before any file is moved into place; on a
mismatch nothing changes. They are read with the standard library: no NumPy, PyTorch or
Model2Vec is needed (about 7 ms per text with potion-base-8M on one CPU core).

Installing a model changes nothing by itself. It is used only where the configuration asks:
`[screening] gate = "semantic"` or `"both"`, `[semantic] rerank = true`, `[corpus] ranking =
"hybrid"`, `rank="semantic"` or `"hybrid"` in a search, and `score_papers` with
`reranker="semantic"`. A static model gives a word one vector whatever its context: in the
example above, the camera paper scores 0.571 and the reliability paper 0.301. That is why the
lexical gate stays the default ([limitations](#11-limitations)).
</details>

<a id="how-to-credits"></a>
<details>
<summary><b>Keep within the OpenAlex credit budget</b></summary>

OpenAlex bills each request in credits: a keyword or semantic search 10, a filtered list
(citations) 1, one work by id 0. A day is 1,000 credits without a key, shared by every client
behind the same IP address, and 10,000 with a free key. Without a key, other users of a shared
network can exhaust the budget before your first request; on 2026-12-24 the IPv4 address of
the author's connection had 0 credits left while its IPv6 address had 947.

```bash
lappato-mcb source-usage        # credits used by this process, remaining, limit, reset, per host
```

The meta-log records `n_credits_used` and `credits_remaining` for every cycle, and the auditor
logs a warning when less than a tenth of the day's credits is left. To spend fewer credits:
set an API key (`[sources.OpenAlex] api_key`), keep `[expansion] repeat = "once"`, narrow
`directions`, or turn the expansion off. Answers from the 15-minute response cache cost nothing.
Under load, OpenAlex also rations semantic search for free and anonymous clients with HTTP 429
("Nothing was charged"); the gateway waits and retries when the advertised wait is at most
`max_retry_after_s` (60 s), and otherwise reports the error for that request.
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
out["stats"]    # {"n_raw": 15, "n_merged": 2, "n_retracted_removed": 0, "n_off_query_removed": 3,
                #  "n_hits": 10, "credits_used": 10, "gate": "lexical"}
```

Without `sources`, the general sources are queried (arXiv, OpenAlex, Crossref). The same work
found by several sources (same arXiv id, DOI or URL, or similar titles from different sources)
becomes one hit; `merge=False` turns this off. Hits are sorted by `lappato_score`;
`rank="source"` keeps each source's order instead. With an installed embedding model,
`rank="semantic"` sorts by similarity to the query and `rank="hybrid"` fuses both orders, and
`gate="semantic"` or `"both"` changes the relevance gate. `sources=["OpenAlexSemantic"]` asks
OpenAlex to rank by meaning on its servers, without any local model. `credits_used` counts the
credits the services charged for this call (0 offline and for cached answers).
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

Each hit has `kind = "web"`, the page `url` and the snippet as `abstract`. `venue` is the site
name Brave reports, else the source's configured `venue` (empty by default). `engine` is
`"brave"`, or the comma-separated list of the engines that SearXNG reports for the result. Results keep each engine's order unless `--rank score` is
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

Copies of a retracted work returned by other sources, matched by identifier (DOI, arXiv id,
URL) or by title similarity (`[dedup] jaccard_tau`), get the same treatment; a flagged copy has
`retraction_source = "copy:<reason>"`. Dropped hits are counted in the meta-log column
`n_retracted_blocked` and in `stats.n_retracted_removed`. arXiv, Europe PMC, Semantic Scholar
and web records carry no retraction data in this version, so a retracted work reached only
through them is not detected.
</details>

<details>
<summary><b>Choose which literature is kept and searched</b></summary>

```toml
[screening]
min_query_coverage = 0.25   # share of the query's words a hit must contain in title or abstract; 0 keeps all
gate = "lexical"            # "semantic" or "both" need an installed embedding model

[sources.OpenAlexSemantic]
min_query_coverage = 0.0    # per-source floor; -1 (the default of every source) uses [screening]

[engine]
reminder_search = "once"    # structural reminders: "once" per run tag, "always" every cycle, "never"
```

A hit below `min_query_coverage` is counted in the meta-log column `n_off_query_blocked` (and
in `stats.n_off_query_removed` of `search_literature`, which also takes the value as an
argument); web searches are not gated. Hits of a keyword request are compared with the query
that found them; hits of the expansion pass with every query of the weakness, the best match
counting. `OpenAlexSemantic` has no lexical floor by default, because it does not rank by shared
words. `gate = "semantic"` keeps a paper whose cosine similarity with the weakness's queries is at
least `[semantic] min_similarity` (0.35), and `"both"` requires the two; see
[the limits of static embeddings](#11-limitations) before choosing it. Under `"once"` a reminder is searched until one
complete search for it returns at least one hit; later cycles list it with a pointer to that
cycle (card field `literature_from_cycle`). Weaknesses detected from evidence are searched
every cycle and before reminders. To read only the literature found for measured problems,
keep the rows of `<run_tag>_lappato_mcb_papers.jsonl` whose `origin` is `detected` or
`composite`.
</details>

<details>
<summary><b>Call any operation from Python</b></summary>

```python
import asyncio
from lappato_mcb.operations import OperationContext, invoke

ctx = OperationContext.local()          # online by default; .sandboxed(root) confines paths
                                        # (and is offline by default)
result = asyncio.run(invoke("detect_weaknesses", ctx, {"domain": "wdbc", "project_root": "."}))
```

Arguments are validated against the operation's schema. A failure raises a `LappatoError`
subclass with a stable `code`, a `hint` and `details`.
</details>

<details>
<summary><b>Use it from async code</b></summary>

Every operation is a coroutine. The auditor offers `await auditor.arun_once()`, and the library
exports `adetect` and `asearch_literature`. Blocking work (file reads, detector functions) runs
in worker threads, so the event loop is not blocked. `run_once` and `search_literature` wrap
the async versions and also work when an event loop is already running (for example in
Jupyter). `detect` is plain synchronous code; `adetect` runs it in a worker thread.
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
<summary><b>Operations</b>: the 26 operations, with one example each</summary>

The same names work as MCP tools and in the GUI console. On the command line, use dashes:
`list_manifests` becomes `lappato-mcb list-manifests`. "Writes" means the operation appends
files under `checkpoints/` (or, for the model operations, changes the model folder). "Network"
means it may query the online sources or, for `download_model`, huggingface.co.

| Operation | What it returns | Writes | Network | Example |
| --- | --- | :-: | :-: | --- |
| `list_manifests` | domains, run tags, detector counts | | | `lappato-mcb list-manifests` |
| `describe_manifest` | weaknesses, evidence files, queries, remediation, schema | | | `lappato-mcb describe-manifest --domain timeseries` |
| `get_thresholds` | thresholds with defaults, overrides and where each default comes from (citation, convention, definition, demo, setting, unsourced) | | | `lappato-mcb get-thresholds --domain wdbc` |
| `evidence_templates` | per evidence file: columns and code that writes it | | | `lappato-mcb evidence-templates --domain pipeline_health` |
| `validate_evidence` | per-file report and fix snippets | | | `lappato-mcb validate-evidence --domain wdbc --project-root .` |
| `capture_evidence_files` | evidence files of pipeline_health, tabular_generic and fairness computed from a predictions CSV (and a features CSV); what was written, what was missing | ✓ | | `lappato-mcb capture-evidence-files --predictions predictions.csv --project-root .` |
| `detect_weaknesses` | every detector's outcome, no retrieval | | | `lappato-mcb detect-weaknesses --domain timeseries --project-root .` |
| `run_audit` | one complete cycle: detections, cards, metrics | ✓ | ✓ | `lappato-mcb run-audit --domain wdbc --project-root . --offline` |
| `get_weakness_cards` | latest card of every weakness | | | `lappato-mcb get-weakness-cards --domain timeseries` |
| `summarise_run` | papers, cycles, severities across past cycles | | | `lappato-mcb summarise-run --domain timeseries` |
| `build_report` | path and size of the PDF report (writes `<run_tag>_report.pdf`) | ✓ | | `lappato-mcb build-report --domain timeseries` |
| `search_literature` | merged, score-sorted hits, per-source errors and counts for a free-text query | | ✓ | `lappato-mcb search-literature --query "conformal prediction time series" --sources arXiv OpenAlex` |
| `find_related_literature` | works citing a seed paper, cited by it or related to it (OpenAlex citation graph) | | ✓ | `lappato-mcb find-related-literature --seed arxiv:1706.04599 --directions forward` |
| `search_web` | web pages from the enabled web sources (always online) | | ✓ | `lappato-mcb search-web --query "probability calibration gradient boosting"` |
| `source_usage` | credits used, remaining and the daily limit per host, as the services report them; which sources have a key | | | `lappato-mcb source-usage` |
| `list_sources` | configured sources, kind, lanes, delays, filters, whether a key is set | | | `lappato-mcb list-sources` |
| `corpus_stats` | size of the local corpus per source | | | `lappato-mcb corpus-stats --project-root .` |
| `score_papers` | papers ranked by the deterministic score (optionally reranked) | | | `lappato-mcb score-papers --query "probability calibration" --papers '{"title": "On calibration of modern neural networks", "year": "2017"}'` |
| `deduplicate_titles` | duplicate flags by title-trigram similarity | | | `lappato-mcb deduplicate-titles --titles "Attention Is All You Need" "Attention is all you need."` |
| `list_models` | optional embedding models: registry, installed, in use | | | `lappato-mcb list-models` |
| `download_model` | downloads and verifies one model (writes to `[semantic] models_dir`, outside the project) | ✓ | ✓ | `lappato-mcb download-model --model potion-base-8M` |
| `verify_model` | SHA-256 check of every file of an installed model | | | `lappato-mcb verify-model --model potion-base-8M` |
| `remove_model` | deletes an installed model | ✓ | | `lappato-mcb remove-model --model potion-base-8M` |
| `semantic_similarity` | cosine similarity between a query and each text, with an installed model | | | `lappato-mcb semantic-similarity --query "probability calibration" --texts "reliability diagrams" "camera calibration"` |
| `get_configuration` | effective settings (keys masked) and their origin | | | `lappato-mcb get-configuration` |
| `list_operations` | this catalogue, with JSON schemas | | | `lappato-mcb list-operations` |

`lappato-mcb <operation> --help` prints the arguments, the accepted values and the shape of the
result, taken from the function's docstring as in the MCP tool descriptions. It does not print
the defaults; `lappato-mcb list-operations` gives them in each JSON schema.
</details>

<details>
<summary><b><code>LAPPATO_MCB(project_root, manifest=None, run_tag=None, poll_interval=None, *, ...)</code></b></summary>

Arguments left at `None` take their value from the configuration.

| Parameter | Default (configuration key) | Meaning |
| --- | --- | --- |
| `project_root` | required | Folder containing `checkpoints/` (created if needed) |
| `manifest`, `run_tag` | manifest of `[engine] default_domain` (`wdbc`) | List of weakness entries, usually from `manifests.get()`; the run tag prefixes every output file and is required with a custom manifest |
| `poll_interval` | `[engine] poll_interval_s` = 90 | Seconds between daemon cycles |
| `offline` | `False` | Search `corpus.jsonl` instead of the network |
| `corpus_path` | `checkpoints/corpus.jsonl` | Corpus file to read and append |
| `fp_tau` | `[dedup] jaccard_tau` = 0.80 | Jaccard threshold for title deduplication |
| `score_weights` | `[scoring]` | `ScoreWeights(title_overlap=4.0, abstract_overlap=1.5, recency_per_year=0.25, recency_max_years=4, recency_base_year=2022, citation_log_weight=0.15)` |
| `http_max_retries` | `[http] max_retries` = 2 | Retries per request after HTTP 408, 425, 429, 500, 502, 503, 504 or a network error (back-off from 1 s, doubling, at least the server's `Retry-After`) |
| `reranker` | `None` | Object implementing the `Reranker` Protocol |
| `reranker_weight`, `reranker_floor`, `blend_mode` | `[reranker]` 0.5, 0.30, `"additive"` | Blend parameters (`"rrf"`: reciprocal rank fusion, k = 60) |
| `stages` | `[stages]` | e.g. `{"search": False}` for detectors only |
| `settings` | process-wide settings | A complete `Settings` object |
| `gateway` | `None` (built from the settings) | A custom source backend, for tests or another transport |

| Member | Behaviour |
| --- | --- |
| `start()`, `stop(timeout=None)`, `is_running()` | Daemon thread lifecycle. `stop()` interrupts a cycle in progress. |
| `run_once()`, `await arun_once()` | One cycle on the current evidence; returns a `CycleReport` (`cycle`, `detections` with their `status`, `cards`, `metrics`, `stopped`, `active_weaknesses` = `detected` + `reminders`, `status_counts`, `to_dict()`). |
| `artefacts` | `RunArtefacts` with the paths `log`, `papers_jsonl`, `meta_log`, `cards_jsonl`, `cards_latest`. |
</details>

<details>
<summary><b>Configuration sections</b> (<code>defaults.toml</code>)</summary>

| Section | Controls |
| --- | --- |
| `[paths]` | Names of `checkpoints/`, the corpus, the context file and the output-file infix |
| `[engine]` | Default domain, poll interval, stop timeout, concurrent sources, papers per card and log, `reminder_search` (`once`, `always`, `never`) |
| `[stages]` | Turn search, rerank and each output file on or off |
| `[severity]` | Accepted grades, in order |
| `[http]` | Timeout, retries, back-off, `Retry-After` cap, User-Agent, contact e-mail, keep-alive, compression, redirects, response cache, advertised rate limits |
| `[query]` | Tokenisation: minimum token length, stop-words |
| `[source_defaults]` | Values every `[sources.<name>]` table starts from |
| `[sources.<name>]` | Adapter, kind (`scholarly` or `web`), enabled, general, endpoint, lane (host), delay, results, filter, API key, `min_query_coverage` (per-source floor; -1 uses `[screening]`), `replay` (`search` or `exact`, offline) |
| `[expansion]` | Expansion pass: on or off, semantic query, citation chasing, directions, seeds (curated references, keyword papers, `papers_as_seeds`, `max_seeds`), which weaknesses, `repeat` (`once` or `always`) |
| `[semantic]` | Optional embedding model (`model`: a name, `auto` or empty), `models_dir`, `min_similarity` (0.35), `rerank`, `max_tokens` |
| `[literature]` | Cap on results per source for ad-hoc search |
| `[screening]` | What to do with retracted works and retraction notices (`drop`, `flag` or `keep`); `min_query_coverage`, the share of the query's words a hit must contain (0.25; 0 disables); `gate` (`lexical`, `semantic` or `both`) |
| `[scoring]`, `[dedup]`, `[reranker]` | Score weights, dedup threshold, blend |
| `[corpus]` | Corpus hits per request, ranking (`bm25`, `overlap` or `hybrid`), BM25 `k1` and `b` |
| `[logging]` | Level, format (`json` or `text`), destination (`stderr` or `file`) |
| `[mcp]` | Sandbox root, online default and transport (`stdio`, the only accepted value) of the MCP server |
| `[thresholds.<domain>]` | Detector-threshold overrides |

A source whose adapter already exists (`arxiv`, `openalex`, `openalex_semantic`,
`openalex_citations`, `crossref`, `europepmc`, `semanticscholar`, `searxng`, `brave`) can be added with configuration alone, as JOSS is: a
Crossref adapter with an ISSN filter.
</details>

<details>
<summary><b>Error codes</b></summary>

Every failure is described by `ErrorInfo(code, message, type, hint, details)`. The MCP server
returns it as a tool error whose text is `{"error": {...}}`. The CLI prints `{"error": {...}}`
on stderr and exits with status 2 (status 1 means the operation ran but reported
`"ok": false`, for example invalid evidence files, so it can gate CI). Arguments the command
line itself rejects (a missing option, a domain that does not exist) print argparse's usage
message instead, also with status 2. The GUI shows the error in the page; its server adds
`forbidden` (403) and `payload_too_large` (413) for refused requests.

| Code | Meaning |
| --- | --- |
| `invalid_argument` | An argument is missing, has the wrong type or is not an accepted value (`details.accepted`) |
| `unknown_domain`, `unknown_operation`, `schema_not_found` | A name that is not registered |
| `project_not_found`, `path_outside_root` | The project folder does not exist, or leaves the sandbox root |
| `dependency_missing` | An optional extra is not installed (for example `[reports]` for `build_report`) |
| `configuration_error` | Invalid configuration file or variable |
| `lappato_error` | Base code of the library's errors, used by none of the shipped operations |
| `internal_error` | An unexpected exception; the server keeps running and logs the traceback |

`source_error` and `cancelled` are defined in `foundation/errors.py` but not raised in this
version: a failing source is reported in the result (`errors`, `n_<source>_errors`), not as an
error of the operation.
</details>

<details>
<summary><b>Weakness card fields</b></summary>

`ts`, `cycle`, `run_tag`, `weakness`, `title`, `evidence`, `evidence_present`, `status`,
`composite`, `maturity` (`reviewed`, `experimental`, or empty for a custom manifest), `severity`,
`previous_severity`, `severity_changed`, `evidence_summary`, `thresholds`, `queries`,
`raw_hits_by_source`, `n_raw_hits`, `n_papers_kept`, `n_new_vs_previous_runs`, `n_seen_before`,
`searched` (false when no request was sent), `harvest_complete`,
`top_papers[]` (`source`, `id`, `title`, `year`, `url`, `score`, `found_by`, and when present
`relation`, `seed`, `semantic_similarity`, `source_score`), `relevance_gate` (`mode`, the floors
it applied, `model` when a model is loaded), `why_it_matters`,
`next_checks`, `success_criteria`, `references` (topic keywords), `method_references[]`
(`authors`, `year`, `title`, `venue`, `doi` or `arxiv`, `supports`, `verified_on`), `transplant`;
`literature_from_cycle` on a reminder left unsearched by `reminder_search = "once"` (its
`top_papers` are those of that cycle); a `reranker` block when a reranker is configured; an
`expansion` block when the pass ran (`requests`, `answered`, `failed`, `skipped_as_done`, `seeds`,
`completed`, `papers_kept` per `found_by`, `semantic_papers` below the top papers).
</details>

<details>
<summary><b>Meta-log columns</b> (<code>&lt;run_tag&gt;_lappato_mcb_meta.csv</code>)</summary>

`cycle`, `ts_started_iso`, `wall_seconds`, `n_active_weaknesses`, `n_queries_executed`,
`n_<source>_hits_raw` and `n_<source>_errors` for every configured source,
`n_id_dedup_blocked`, `n_fp_dedup_blocked`, `n_retracted_blocked`, `n_off_query_blocked`,
`n_papers_kept`, `first_paper_seconds`, `n_expansion_requests`, `n_expansion_kept`,
`n_credits_used`, `credits_remaining` (empty until a service reports it). A meta-log written by
an earlier version is widened with the new columns on the next append.

Rows of `<run_tag>_lappato_mcb_papers.jsonl` carry `doi`, `origin` (`detected`, `composite` or
`reminder`), `found_by` (`keyword`, `semantic` or `citation`), `query_coverage`,
`semantic_similarity` when a model is loaded and, when the source supplies them, `retracted`,
`retraction_source`, `retraction_notice_for`, `kind`, `engine`, `relation`, `seed` and
`source_score`.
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
| `lappato://schemas/{domain}` | Evidence-CSV JSON Schema of one domain |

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
  The 38 structural detectors are the exception. They are labelled `info`, have the status
  `reminder`, and raise a design question on every run (for example, "is there a probabilistic
  forecast?"). Since 2.2.0 they are reported apart from the detections, because they are not
  measurements: in the three frozen demo runs they account for 288 of the 319 harvested records.
- **Standard library only.** The core can be dropped into any environment without
  dependency conflicts. Optional features sit behind extras or in the separate GUI package.
- **One catalogue.** Each capability is written once, as a documented async function. The
  CLI, the MCP tools and the GUI forms are generated from its signature and docstring, so the
  interfaces cannot drift apart.
- **Auditable knowledge.** Detectors, thresholds and queries are versioned Python and JSON,
  reviewable in a diff. They are not learned weights or prompts.
- **Determinism where it is possible.** Detection, scoring and offline replay are
  deterministic; online results are not. The table below gives the conditions.
- **Measured before adopted.** BM25 (on BEIR SciFact), the indexed deduplication (against the
  2.0 linear scan) and the 2.1 transport (on live requests) were adopted after the
  measurements in [section 9](#9-what-has-been-measured); the scripts that reproduce them are
  in `examples/benchmarks/`.

<a id="what-is-deterministic"></a>
#### What is deterministic, and what is not

No code path of the library uses random numbers, and recency is counted from a fixed year
(`[scoring] recency_base_year`, 2022), not from today's date. Whether two runs give the
same result therefore depends only on their inputs:

| Part | Same result twice? | Under which conditions |
| --- | --- | --- |
| Detection: evidence gate, severity, evidence summary | Yes | Same evidence CSVs and thresholds |
| Query rendering | Yes | Same manifest and context files |
| Scoring, deduplication, merging, retraction screening, order of the results | Yes | Same hits as input. Lanes run concurrently, but their results are consumed in plan order |
| Reranking | Yes with the shipped trigram and embedding rerankers | A custom reranker must be deterministic (the `Reranker` contract); the library cannot check it |
| Embedding similarity (gate, reranker, hybrid corpus ranking) | Yes | Same model files (their SHA-256 is recorded in the registry and in the card); pure Python, summed in a fixed order |
| Offline search (`search_literature --offline`) | Yes | Same corpus file and settings |
| Offline expansion and `find_related_literature --offline` | Yes | Same corpus: the rows recorded for the same request are returned in file order |
| Offline audit | Yes | Same corpus, evidence, context, settings and run history: the papers file (papers kept by earlier cycles are not kept again), the previous cards (`previous_severity`, `n_seen_before`, `n_new_vs_previous_runs`) and the cycle number |
| Online audit or search, expansion included | **No** | The remote indices add and re-rank records, and OpenAlex's semantic ranking and citation counts change with them; a source can time out or answer HTTP 429 (the error is reported and its hits are missing); arXiv widens a query after an empty answer, so the requests depend on the answers; within one process an identical request is answered from a 15-minute cache |
| Daemon (`start()` / `stop()`) | **No** | Which content a cycle reads depends on when the pipeline writes its CSVs; `stop()` can interrupt a harvest |
| Timestamps and durations | **No** | `ts`, `ts_started_iso`, `updated_at`, `wall_seconds`, `first_paper_seconds`, the date in the log and in the PDF report |
| Credits | **No** | `n_credits_used` depends on the response cache; `credits_remaining` on every other client of the same key or IP address |

Checked on 2026-12-08 with the time-series files: two offline audits on two copies of the same
folder gave identical results apart from timestamps and durations (47 papers kept each); a
second audit on one of the folders kept 0 papers, because all of them had been kept before;
two offline dry runs, and two offline searches, gave identical results.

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
| New operation (CLI command, MCP tool and GUI form at once) | `lappato_mcb/operations/catalog/` | 1 async function with a Google docstring and the `@operation(...)` decorator, in a module listed in `catalog/__init__.py` (the catalogue test also asserts the count, 26) |
| New embedding model | `lappato_mcb/semantic/models.py` | 1 `ModelSpec` in `MODELS` (repository, pinned revision, size and SHA-256 of every file); the model must be a static embedding table in the Model2Vec format with a WordPiece tokenizer, the only kind read without extra packages |
| New report for a domain | `lappato_mcb/reporting/packs/` | 1 report pack + 1 line in `REGISTRY` |

Each layer can also be used alone. For example, `detect()` evaluates a manifest with no
network access and no writes. `search_literature()` needs no manifest. In `retrieval`,
`score_hit` works on plain dictionaries, `TitleDeduper` on strings and `CorpusCache` on a
JSONL file path.

**Scalability: what the code does today, with numbers.**

- **Work per cycle** grows with the number of *active* weaknesses × queries (2–3 each) ×
  sources (the 3 general ones plus any a weakness names). Inactive weaknesses cost nothing.
- **Fetching.** Requests are grouped into one lane per host (`export.arxiv.org`,
  `api.openalex.org`, `api.crossref.org`, `www.ebi.ac.uk`, `api.semanticscholar.org`; JOSS
  shares the Crossref lane). Lanes run concurrently. Inside a lane, requests are sequential,
  with the configured delay: 3 s for arXiv, 1 s for Semantic Scholar and the web sources,
  0.25 s for the others, raised to the interval a host advertises (Crossref advertised 1 s to
  anonymous clients on 2026-12-07). Since 2.1.1 the HTTP client also keeps this spacing per
  host across operations and retries within one process. Results are consumed in plan order,
  so the output does not depend on timing. `[engine] concurrent_sources = false` restores the
  single lane.
- **Transport.** All gateways built from the same `[http]` settings share one HTTP client. It
  keeps a pool of persistent connections per host, asks for gzip, and caches identical
  responses for 15 minutes. Behind a proxy set in the environment, requests go through
  `urllib` without keep-alive. In a measured cycle (below), 36 HTTP requests (32 planned, and 4
  arXiv repeats with one keyword fewer after an empty answer) used 3 connections, and 299,551 bytes of JSON and XML
  arrived as 156,360 bytes.
- **Measured online, lanes** (one run each, 2026-12-07, evidence written by
  `demo_timeseries.py`, 8 queries,
  153 raw hits, 122 papers kept): **49.2 s** with lanes, **60.6 s** with a single lane.
- **Measured online, transport** (same plan, later the same day, 2.0 and 2.1 transport
  alternated, 4 rounds each): 34.06–34.55 s with the 2.0 transport (re-implemented in the
  benchmark script), 33.41–33.58 s with 2.1.
  The arXiv lane, with its mandatory 3 s spacing, sets the lower bound, so neither gain can
  grow beyond what the slowest host allows. Absolute times differ between the two
  measurements because network conditions changed; compare numbers within one measurement only.
- **Expansion cost.** The pass adds, per detected weakness, one semantic request and up to
  3 seeds × 3 directions citation requests; `repeat = "once"` sends each of them once per run
  tag. In the measured cycle (six weaknesses, 2026-12-24) it sent 30 requests, which cost 84 of
  the cycle's 204 OpenAlex credits, and the cycle took 110.4 s. Semantic requests are spaced 1 s
  apart, as OpenAlex asks; they share the `api.openalex.org` lane with the keyword and citation
  requests. Credits, not time, are the binding limit without a key: 1,000 a day per IP address.
- **Embedding model cost.** Pure Python: about 7 ms per text with potion-base-8M (Intel Core
  i7-12700H, one core), and 30.9 MB on disk. Embeddings are cached per process (gate,
  reranker), and per corpus row for the hybrid ranking; they are not saved between processes.
- **Offline corpus** search ranks with BM25 over an inverted index (token → rows and term
  frequencies), built on the first search. Since 2.1.1 one index per corpus file is shared by
  every search of a process, reads only the rows appended since the last search (also by
  another process), and is rebuilt when the file is replaced. On a synthetic corpus of 20,000
  rows, the first search, which builds the index, took 4.7 s; later searches took 5.0 ms
  (median) and 11.1 ms (95th percentile). On BEIR SciFact (5,183 abstracts) the median was
  5.2 ms in one run and 8.3 ms in another. The corpus is a local file (`checkpoints/` is not
  versioned); the author's had 132 rows when this was written.
- **Title deduplication** visits only titles that share trigrams with the new one, in
  decreasing order of overlap, and stops when no remaining title can reach the best
  similarity found so far. On the 5,183 SciFact titles it took 8.3–9.2 s, against
  45.2–47.0 s for the 2.0 linear scan (three paired runs), with identical decisions.
  `evaluate_corpus_ranking.py` repeats the comparison.
- **Logging cost.** A tracing span costs about 1.5 µs when INFO records are disabled (the
  default level is WARNING), and about 10 µs when the record is emitted (measured with a
  handler that discards it, so the cost of writing is not included). Records go through a
  queue, so the writing happens in a separate thread. The cost is small, but it is not zero.
- **Limits.** The design target is one pipeline per process. There is no distributed mode
  and no shared server state. The corpus and the JSONL files are append-only and are never
  rotated. The index is held in memory and is not saved between processes.

The network-independent numbers come from
[`examples/benchmarks/performance/measure_overheads.py`](examples/benchmarks/performance/measure_overheads.py)
(Intel Core i7-12700H, Python 3.13, one run on 2026-12-07). That script also compares the two
schedules with a simulated gateway: 54 requests to the six scholarly sources of 2.1, 0.2 s of latency
each, and each source's `delay_s` multiplied by 0.1 took 15.3 s with a single lane and 4.2 s
with five lanes (3.6×). With the real delays (`--scale 1.0`) the ratio was 2.12×, because the
3 s arXiv lane dominates. Both ratios assume hosts that answer at equal speed.

---

## 9. What has been measured

| Measurement | Result | Scope |
| --- | --- | --- |
| Local relevance score vs. a hand-rated set (`validate_score.py`) | Spearman **+0.891** | Small set rated by the maintainer; regression check, CI floor 0.70 |
| Topic recall of real harvests, 2026-10-22 (`measure_recall.py`) | **22 of 25** gold topics found (WDBC 6/7, time series 9/11, NLP 7/7) | The complete cycles frozen in `docs/figures/data/demo_runs.json`; only weaknesses that fired; gold topics curated by the author; keyword match. The demo runs whose daemon stopped early, in the local `checkpoints/`, give 19 of 24 |
| Recall on a synthetic corpus (`measure_recall_synthetic.py`) | 1.000 on all 35 domains | Easy by construction: checks the plumbing, not the quality |
| Reranker micro-benchmark | Recall@5 0.490 → 0.830 with `rrf` (w = 2) | Synthetic hard fixtures; [details](docs/reranker_benchmark_phase05.md) |
| Offline corpus ranking on BEIR SciFact (`evaluate_corpus_ranking.py`) | BM25: nDCG@10 **0.663**, Recall@100 **0.876**; 2.0 token overlap: 0.486, 0.777 | External gold standard: 300 judged claims, 5,183 abstracts. The published BEIR BM25 baseline is 0.665. Biomedical claims, not LAPPATO_MCB queries; offline only |
| Title deduplication, indexed vs 2.0 linear scan (`evaluate_corpus_ranking.py`) | 8.3–9.2 s vs 45.2–47.0 s, identical decisions | 5,183 SciFact titles, three paired runs |
| Online cycle, lanes vs single lane | 49.2 s vs 60.6 s | One run each; see [Scalability](#8-modularity-and-scalability) |
| Online cycle, 2.1 vs 2.0 transport (`measure_online_cycle.py`) | 33.41–33.58 s vs 34.06–34.55 s; 36 vs 37–41 requests; 3 connections; 156,360 vs 299,551 bytes received | 4 alternated rounds, same 122 papers kept; the 2.0 transport is re-implemented in the script; its extra requests are retries |
| Relevance gate `min_query_coverage` = 0.25 on the three stored demo harvests, 2026-10-22 | 20 of 132 kept papers below the cut-off; no gold topic of `measure_recall.py` lost | Most of the 20 are off-topic on inspection (a maze-navigation benchmark for a TabPFN query); 3 are arguably relevant (a validation toolkit for tabular models, a calibration test, a synthetic-data generator). Judgement of the author on 132 papers |
| Offline replay of the same three runs, old vs new literature policy | Papers kept for detected weaknesses: 20 → 10, reminders 178 → 142; 130 hits below the cut-off | The 10 papers removed from detections are all off-topic (for example a German text-embedding benchmark for a GARCH query); 1 off-topic paper stays above the cut-off (magnetic-tweezer software, coverage 0.33). A 132-paper corpus, so BM25 returns weak matches more often than an online index would |
| Span cost, corpus search | 1.5 µs / 10 µs; 5.0 ms on 20,000 rows | `measure_overheads.py`, one machine |
| Expansion pass, online, 6 detected weaknesses of pipeline_health, tabular_generic and fairness, 2026-12-24 (`measure_expansion.py`) | Papers kept: keyword 154, semantic 27, citation 150. On topic: semantic **26 of 27** (Wilson 95 % 0.82–0.99); citation **13 of 48** sampled (0.17–0.41), 35 of 48 counting adjacent work; keyword 29 of 48 (0.46–0.73). Estimated on-topic papers: keyword 71–112, semantic 22–27, citation 25–61 | One judge, the author, not blind to the method; random samples (seed fixed in the script); every judgement in [`docs/evaluation/expansion_2026-12-24.json`](docs/evaluation/expansion_2026-12-24.json). The weaknesses were forced active, not detected in a real pipeline. Whether the new papers are *useful* to a researcher was not measured |
| Semantic query text, same 6 weaknesses and 4 held-out ones | Title + why it matters: **26 of 48** top-5 hits on topic (0.40–0.67); adding the keyword queries as topics: **48 of 50** (0.87–0.99). Held-out only: 14 of 20 vs 19 of 20 | The change was designed after seeing the failures on the first six (ambiguous words: "seed", "minority", "TPR"); the held-out four were judged after the change was fixed |
| Citation seeds, curated reference vs keyword paper | On topic: 8 of 22 (0.20–0.57) vs 6 of 26 (0.11–0.42) | Weak evidence: the intervals overlap. The default (`papers_as_seeds = "without_references"`) also halves the requests |
| Local semantic gate, potion-base-8M, `min_similarity` 0.35, on the 132 papers of the three stored demo harvests | Removed 7, six of them off-topic on inspection; no gold topic of `measure_recall.py` lost | Static embeddings ignore context: *Camera calibration with a checkerboard* scores 0.571 against *probability calibration of classifiers*, *Reliability diagrams for neural networks* 0.301. A judgement on 132 papers; the gate stays off by default |
| Standard-library reader vs Model2Vec 0.13.0 (`compare_model2vec.py`) | Token ids identical on 145 texts; largest embedding difference 6.1e-7 (potion-base-8M); also checked on potion-base-2M (7e-7) and potion-retrieval-32M (3.8e-7); 7.5 ms per text | 132 corpus abstracts and 13 edge cases (accents, CJK, control characters, overlong text) |

**Not measured:** the quality of online searches against an external gold standard (the
SciFact numbers cover the offline ranking only), relevance judged by anyone but the author,
the effect of the embedding reranker and of the hybrid corpus ranking on ranking quality, the
web search adapters against live services, Europe PMC and Semantic Scholar in an audit, the
per-host spacing added in 2.1.1 on live hosts, and whether using LAPPATO_MCB improves real
pipelines. See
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
| Deterministic for the same inputs and source state ([details](#what-is-deterministic)) | ~ | ✓ | – | ✓ |
| Core without third-party packages | – | – | – | ✓ |
| Three or more scholarly sources in one run | ~ | – | ~ | ✓ |
| Deduplication across sources | – | – | – | ✓ |
| Search by meaning or by citation links | ✓ | – | ~ | ✓ (OpenAlex's semantic search and citation graph; optional local model) |
| Works offline | – | ~ | – | ✓ |
| No paid service required | ~ | ~ | – | ✓ |
| Rules readable in version control | – | – | – | ✓ |

<sub>¹ Elicit, Connected Papers, Semantic Scholar, Research Rabbit. ² MLflow, Weights & Biases, TensorBoard.
³ Agent Laboratory, AI-Researcher. Assessment of design and documentation by the author, not a benchmark.</sub>

Use an experiment tracker to record runs, a literature tool to explore a field, and
LAPPATO_MCB to connect a measured weakness of one run to literature about that weakness.
It is **not** the right tool if you need paper summaries, answers drawn from full texts or
automated fixes. Its search by meaning relies on OpenAlex's servers or on a small static model,
and the author's judgements are its only measure of quality.

**Techniques adopted from other tools in 2.1.** BM25, the indexed deduplication and the
transport were measured here before they were kept (numbers in
[What has been measured](#9-what-has-been-measured)); the other rows are covered by tests,
not by measurements.

| Technique | Where it comes from | In LAPPATO_MCB |
| --- | --- | --- |
| Okapi BM25 ranking | Robertson and Zaragoza (2009); the BM25 baseline of BEIR (Thakur et al., 2021) | Offline corpus ranking |
| Retraction data from Crossref and Retraction Watch | Crossref REST API `updated-by` / `update-to`; PaperQA2 also checks retractions | `[screening]`, all audits and searches |
| Honouring `Retry-After`, no retry on client errors other than 408, 425 and 429 | habanero (Crossref client) and HTTP semantics (RFC 9110) | `sources/gateway.py` |
| One identifier per work across indexes (DOI, arXiv id) | Reference managers and multi-source clients such as PaperQA2 | `sources/identity.py`, merged search results |
| Persistent connections and compressed transfer | HTTP/1.1 (RFC 9112, RFC 9110) | `sources/http.py`, standard library only |
| Metasearch through a self-hosted engine | SearXNG, the search back end of open-source assistants such as Perplexica | `search_web` |

**Techniques adopted in 2.4.** The expansion pass was measured before its defaults were set
(the query text and the seed policy, [section 9](#9-what-has-been-measured)); the local model
only on the gate check and the comparison with Model2Vec.

| Technique | Where it comes from | In LAPPATO_MCB |
| --- | --- | --- |
| Citation chasing (forward and backward snowballing) | Systematic-review practice (Wohlin, 2014); citation-graph tools such as Connected Papers and Research Rabbit | Expansion pass, `find_related_literature` |
| Semantic search on a hosted index | OpenAlex `search.semantic` | `OpenAlexSemantic` source |
| Static embeddings distilled from a sentence transformer | Model2Vec and the potion models (MinishLab, 2024) | `lappato_mcb/semantic/`, read with the standard library |
| Reciprocal rank fusion of lexical and embedding rankings | Cormack, Clarke and Büttcher (2009); hybrid search in retrieval systems | `[corpus] ranking = "hybrid"`, embedding reranker |
| Credit accounting from rate-limit headers | OpenAlex `x-ratelimit-*` headers | `source_usage`, meta-log |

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
- Wohlin, C. *Guidelines for snowballing in systematic literature studies and a replication in software engineering.* EASE 2014; doi:10.1145/2601248.2601268.
- OpenAlex semantic search <https://help.openalex.org/api/semantic-search/> · credits and limits <https://help.openalex.org/api/authentication/>
- Tulkens, S., van Dongen, T. *Model2Vec: fast state-of-the-art static embeddings.* MinishLab, 2024; <https://github.com/MinishLab/model2vec>
- habanero <https://github.com/sckott/habanero> · Crossref, Retraction Watch data <https://www.crossref.org/documentation/retrieve-metadata/retraction-watch/> · SearXNG <https://docs.searxng.org/> · Brave Search API <https://brave.com/search/api/>
- MLflow <https://mlflow.org/docs/> · Semantic Scholar API <https://www.semanticscholar.org/product/api> · Connected Papers <https://www.connectedpapers.com/> · Elicit <https://elicit.com/>
</details>

---

## 11. Limitations

- **Lexical by default.** The keyword search, the local score and the default relevance gate
  use words, not meaning. The expansion pass reaches papers with different vocabulary, but only
  through OpenAlex, and its papers are then scored by shared words, so they often rank below
  keyword hits (they are listed apart as "Found by meaning"). Off-topic papers can rank high. In the 2026-10-22 NLP
  run, the top hit for *text-classifier calibration* was a paper on magnetic-tweezer force
  calibration. The coverage gate removes hits that share less than a quarter of the query's
  words; it does not stem (*classifiers* does not match *classifier*) and it keeps an off-topic
  paper that happens to share enough words. Its 0.25 default is a judgement on 132 papers.
- **Expansion quality.** Of the sampled citation papers, about a quarter were on topic (13 of
  48) and most of the rest adjacent; citation chasing widens the net more than it sharpens it.
  Semantic search was on topic for 26 of 27 papers, but only after the query text was changed
  on the same weaknesses (it failed on ambiguous words before). All of these are one judge's
  labels on six weaknesses.
- **Embedding models are small and static.** A word has one vector whatever its context, so
  "calibration" of a camera and of a classifier look alike (0.571 vs 0.301 in
  [the example](#how-to-models)). Only WordPiece models in the Model2Vec format can be read; no
  contextual model or cross-encoder is supported. The gate cut-off (0.35) is a judgement on
  132 papers.
- **Credit budget.** Without an API key, OpenAlex shares 1,000 credits a day among every
  client behind one IP address; behind a provider's NAT others can use them up (0 left on the
  author's IPv4 address on 2026-12-24). A keyword or semantic search costs 10 credits. A free
  key gives 10,000 a day. Under load OpenAlex also refuses semantic searches from free and
  anonymous clients with HTTP 429 for a few seconds; the request is retried, then reported.
- **Thresholds are generic.** The defaults are set by the manifest authors, not from your data.
  138 of the 173 have no stated source; 12 of the 13 citations are the authors' and have not
  been checked against the cited texts. Each detection names the
  thresholds it used and their provenance, so an unsourced value is visible where it decides. A detector that
  does not fire is not evidence that the weakness is absent.
- **Statistics stay within one detector.** Holm adjusts the tests inside one file; the
  detectors of a cycle are not adjusted against each other, so with many evidence files some
  detection by chance is expected. Thresholds are compared with point estimates (some rules
  also require a p-value); the intervals are reported beside them, not used to decide.
- **Manifests are written by people.** Output quality depends on how well a manifest's
  checks and queries match your pipeline. The framework checks structure, not correctness.
- **Most manifests are experimental.** 32 of 35 manifests (126 of the 154 detectors that read
  a CSV) have no control cases: writing control cases changed the rule of 7 of the 28 reviewed
  detectors and the threshold of 2 more in 2.3.0 (and of others in 2.2.0), so the unreviewed ones should be expected to have
  some too. The control cases of the reviewed manifests were written by the author; they test
  that a rule does what it states, not that the rule is the right one for your data.
- **Method references cover three manifests.** They were chosen by the author; their
  identifiers, titles, years and authors are checked against Crossref and arXiv, their content
  is summarised in one line, not checked against the full text.
- **Recency filters.** By default, OpenAlex queries keep works published after 2023, Crossref
  queries keep works from 2024, and the JOSS channel keeps works from 2020. arXiv, Europe PMC
  and Semantic Scholar have no date filter, so in an audit with the shipped manifests older
  foundational work is reached mainly through arXiv. The filters can be
  changed in `[sources.<name>] filter`.
- **Results change over time.** arXiv, OpenAlex and Crossref add and re-rank records daily,
  and OpenAlex's semantic ranking and citation counts change with its index. Only offline
  replay is reproducible.
- **Short runs.** `stop()` interrupts a cycle in progress. The bundled demos stop the daemon
  when training ends, which on 2026-10-22 left part of their harvest incomplete. Use
  `run_once()` after training for a complete cycle (the card field `harvest_complete` records
  this). A daemon may also read a CSV while the pipeline is still writing it, and act on the
  partial content.
- **Service rules.** The code follows the published etiquette of the sources (polite delays,
  optional OpenAlex API key, a contact e-mail if you set `[http] mailto`, empty by default)
  and slows a lane down to the rate a host advertises. The spacing holds within one process;
  separate processes do not coordinate. On 2026-12-07 Crossref advertised one request per second to anonymous clients.
  Heavy use can still be rate-limited, and the services may change their rules.
- **Semantic Scholar without a key.** Anonymous requests share one pool; on 2026-12-07 they
  were often answered with HTTP 429. The other sources still answer, and the error is
  reported. A key can be requested from Semantic Scholar and set in `api_key`.
- **Retraction screening is partial.** It sees only what Crossref (publisher notices,
  Retraction Watch) and OpenAlex record. Copies of a flagged work returned by other sources
  are caught when they share an identifier or a similar title, but only if the flagged record
  is seen in the same search or cycle; in an audit, a copy already kept for an earlier
  weakness of the same cycle is not removed afterwards. arXiv, Europe PMC, Semantic Scholar
  and web records carry no retraction data in this version. A work not marked in those
  databases passes.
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
| Online retrieval benchmark against an external gold standard | Not started; the offline ranking is measured on BEIR SciFact; the online expansion is judged by the author only |
| Relevance judgements by independent judges | Not done; every online judgement is the author's |
| Semantic Scholar recommendations, pseudo-relevance feedback as further expansion | Not implemented |
| Contextual embedding models or cross-encoders | Not supported; only static WordPiece models are read |
| Live test of the SearXNG and Brave adapters | Not done; tested against documented response fields only |
| Retraction data from Europe PMC and Semantic Scholar | Not read |
| Study of the effect on real pipelines (more than one deployment) | Not started |
| Control cases for the 32 experimental manifests | Not written; only pipeline_health, tabular_generic and fairness have them |
| Curated method references outside the three reviewed manifests | Not written |
| Rotation or compaction of the corpus and the JSONL outputs | Not implemented; files only grow |
| Persistent corpus index | The index is built in memory by each process and reused within it; it is not saved |
| MCP over HTTP, progress notifications for long audits | Only stdio (`[mcp] transport` refuses any other value); no progress events |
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
  manifests, from your searches and from your `lappato_context.json`; the semantic query of the
expansion pass also contains the weakness's title and explanation from the manifest. Model
files are downloaded from huggingface.co only when you call `download_model`; nothing about
your project is sent with that request. If you configure them,
  your contact e-mail is sent only to OpenAlex and Crossref (JOSS included, which is reached
  through Crossref), as the `mailto` parameter, and
  each API key only to the service it belongs to; on a redirect to another host, the client
  drops credential headers. You are responsible for complying with each service's
  terms and rate limits, and for not sending confidential information. The availability of these
  services is not guaranteed.
- **AI assistants.** When the tools are driven through MCP, an AI model chooses the actions. The
  server confines file access to `--root`, except the model folder (`[semantic] models_dir`)
  that `download_model` and `remove_model` change, and defaults to offline mode for literature;
  `search_web` and `download_model` always use the network. You remain responsible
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

**Embedding models downloaded on request.** Not part of the package and not redistributed: the
files are fetched from Hugging Face by `download_model`, at the revision pinned in
`semantic/models.py`, into your cache folder.

| Model | Publisher | License |
| --- | --- | --- |
| potion-base-8M, potion-retrieval-32M, potion-base-2M | MinishLab (distilled with Model2Vec) | MIT |

The comparison script `compare_model2vec.py` uses Model2Vec (MIT) and NumPy; the library does not.

The GUI front end contains no third-party code, fonts or icons. Its logo and icons were
drawn for this project, and text is rendered with the operating system's fonts.

**Data sources** queried at runtime:

| Source | Terms |
| --- | --- |
| [arXiv API](https://info.arxiv.org/help/api/tou.html) | Metadata, including abstracts, under CC0 1.0; at most one request every 3 s (the client spaces arXiv requests 3 s apart, retries included). *Thank you to arXiv for use of its open access interoperability.* |
| [OpenAlex](https://openalex.org/about) | Data under CC0. Cite Priem, Piwowar & Orr (2022). Requests are billed in credits ([pricing](https://help.openalex.org/access/pricing/)); a free API key raises the daily budget. Keyword search, semantic search and the citation graph all go through this API. |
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
Starlette, Uvicorn, Hugging Face, MinishLab, Model2Vec, Qwen, Connected Papers, Research Rabbit, Intel and all other names are trademarks or registered trademarks of their respective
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
  version = {2.4.0},
  year    = {2026},
  url     = {https://github.com/massimiliano-caretti/Lappato_MCB},
  license = {MIT}
}
```

**Changes.** [`CHANGELOG.md`](CHANGELOG.md). Version 2.4.0 adds the expansion pass (semantic
search and citation chasing on OpenAlex), credit accounting and optional embedding models;
its outputs add columns and keys, and `[expansion] enabled = false` restores the requests of
2.3.0. Version 2.1.1 fixes defects found by checking this
documentation against the code, and corrects the documentation where it was wrong. Version 2.1.0
adds sources, web search, retraction screening, BM25 ranking of the offline corpus and a new
HTTP transport; its outputs add columns and keys but remove none. Version 2.0.0 is a clean break, with a migration table for the 1.x names.

**Contributing.** See [`CONTRIBUTING.md`](CONTRIBUTING.md). Issues and proposals for new manifests
are welcome through the [issue templates](.github/ISSUE_TEMPLATE/).

**Author.** Massimiliano Caretti — massimiliano.caretti@gmail.com

<sub><a href="#top">Back to top</a></sub>
