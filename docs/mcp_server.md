# LAPPATO_MCB as an MCP server

LAPPATO_MCB includes an optional [Model Context Protocol](https://modelcontextprotocol.io)
server. An MCP client (Claude Code, Claude Desktop, an IDE assistant, any
other MCP host) can discover the manifests, check a project's evidence
files, detect weaknesses, run an audit cycle and search the literature.

The server is an adapter over the same operation catalogue that the Python
API and the `lappato-mcb` command line use (`lappato_mcb/operations/`). It
adds no detection or retrieval logic of its own. Without the `mcp` extra the
library works unchanged; the core never imports the SDK (checked by
`tests/integration/mcp_server/test_stdio.py`).

## Install

```bash
python -m pip install -e ".[mcp]"      # from a clone; Python >= 3.11
```

This installs `lappato-mcb-mcp`; `python -m lappato_mcb.mcp_server` is
equivalent.

## Connect a client

The server speaks MCP over stdio: the client starts it as a subprocess.
`--root` is the directory the server may read and write; every
`project_root` argument must resolve inside it.

**Claude Code**

```bash
claude mcp add lappato-mcb -- lappato-mcb-mcp --root /path/to/your/projects
```

**Claude Desktop** (`claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "lappato-mcb": {
      "command": "lappato-mcb-mcp",
      "args": ["--root", "/path/to/your/projects"]
    }
  }
}
```

If the command is not on the client's `PATH` (for example inside a
virtualenv), give its absolute path, or use
`"command": "/path/to/venv/bin/python", "args": ["-m", "lappato_mcb.mcp_server", ...]`.

## Configuration

| Setting | Flag | Configuration key / variable | Default |
|---|---|---|---|
| Directory all paths are confined to | `--root DIR` | `[mcp] root` / `LAPPATO_MCB__MCP__ROOT` (legacy `LAPPATO_MCB_MCP_ROOT`) | current directory |
| Query the network by default | `--online` | `[mcp] online` / `LAPPATO_MCB__MCP__ONLINE` (legacy `LAPPATO_MCB_MCP_ONLINE`) | offline |
| Log level (JSON lines on stderr) | `--log-level` | `[logging] level` / `LAPPATO_MCB__LOGGING__LEVEL` | `WARNING` |
| Transport | none | `[mcp] transport` | `stdio`, the only accepted value (the server has no authentication) |

Flags override the configuration. Every other parameter (sources, rate
limits, retries, score weights, thresholds) comes from the same
configuration as the library: `lappato_mcb/foundation/defaults.toml`,
overridden by `./lappato_mcb.toml` or `$LAPPATO_MCB_CONFIG`, then by
`LAPPATO_MCB__SECTION__KEY` variables. stdout carries only protocol
messages; logs go to stderr.

**Why offline by default.** An online audit sends rate-limited requests
(arXiv asks for one request every 3 s) for each active weakness and can take
longer than a client's request timeout. Offline mode searches the corpus
that earlier online audit cycles saved to `checkpoints/corpus.jsonl`. A single
call can still pass `offline=false`. `search_web` has no offline mode: it
always queries the enabled web sources, and fails while none is enabled.

## Tools

The 26 tools are generated from the operation catalogue: name, title,
description (the operation's docstring with its `Returns:` section and an
example call), one typed argument per parameter with the `Args:` text as its
description, domain ids as an `enum`, and the annotations below. Results are
JSON objects (`structuredContent`).

| Tool | Read-only | Contacts the network | Purpose |
|---|:-:|:-:|---|
| `list_manifests` | yes | no | Registered domains, run tags, weakness counts |
| `describe_manifest` | yes | no | Weaknesses of a domain: evidence file, sources, query templates, transplant, next checks, success criteria, evidence schema |
| `get_thresholds` | yes | no | Detector thresholds of a domain (defaults and effective values) |
| `evidence_templates` | yes | no | Python code that writes each evidence CSV of a domain |
| `capture_evidence_files` | no | no | Computes the evidence files of pipeline_health, tabular_generic and fairness from a predictions CSV (and a features CSV) and writes them under `checkpoints/` |
| `validate_evidence` | yes | no | Checks `checkpoints/*.csv` against the schema; `ok` is false only when a present file lacks required columns; missing files come with a `csv.DictWriter` snippet |
| `detect_weaknesses` | yes | no | Which weaknesses fire, with severity and evidence summary; no retrieval, no writes |
| `run_audit` | no | yes, when online | One full cycle; `search=false` skips retrieval, `write_outputs=false` writes nothing |
| `get_weakness_cards` | yes | no | Latest card per weakness, including cards written by a daemon in a training process |
| `summarise_run` | yes | no | Paper counts, cycle metrics, severity counts and most-cited papers of past cycles |
| `build_report` | no | no | Writes `checkpoints/<run_tag>_report.pdf` (needs the `reports` extra) |
| `search_literature` | yes | yes, when online | Free-text search without a manifest; retracted works screened, the same work from several sources merged (`also_in`), hits ranked by score; a failing source is reported in `errors` |
| `find_related_literature` | yes | yes, when online | Citation chasing from one seed (DOI, arXiv id, OpenAlex id): works citing it, cited by it, related to it; offline, the works earlier audits recorded for that seed |
| `search_web` | yes | yes, always | Web search through the configured web sources (SearXNG, Brave); refused with a hint while none is enabled |
| `list_sources` | yes | no | Configured sources (`kind` scholarly or web), lanes (hosts) and rate limits |
| `corpus_stats` | yes | no | Rows of the offline corpus, by source |
| `source_usage` | yes | no | Credits used by this process, remaining and the daily limit per host, as the services report them |
| `list_models` | yes | no | Optional embedding models: registry, installed, in use |
| `download_model` | no | yes (huggingface.co) | Downloads one model at its pinned revision and checks every file's SHA-256; writes to `[semantic] models_dir`, outside the sandbox root |
| `verify_model` | yes | no | Recomputes the SHA-256 of an installed model's files |
| `remove_model` | no | no | Deletes an installed model |
| `semantic_similarity` | yes | no | Cosine similarity between a query and texts, with an installed model |
| `score_papers` | yes | no | Local relevance score of given papers for a query, optional trigram or embedding reranker |
| `deduplicate_titles` | yes | no | Near-duplicate titles (trigram Jaccard) |
| `get_configuration` | yes | no | Effective configuration, sandbox root, offline default (API keys masked) |
| `list_operations` | yes | no | The catalogue with arguments and side effects |

A typical sequence: `list_manifests` → `describe_manifest` →
`validate_evidence` (add missing CSVs to the pipeline) →
`detect_weaknesses` → `run_audit` → `get_weakness_cards` on later turns.

### Errors

No exception leaves a tool. A failure returns a result with `isError: true`
whose text and `structuredContent` are:

```json
{"error": {"code": "path_outside_root",
           "message": "...",
           "type": "PathOutsideRootError",
           "hint": "...",
           "details": {}}}
```

`code` is one of `invalid_argument`, `unknown_domain`, `unknown_operation`,
`schema_not_found`, `path_outside_root`, `project_not_found`,
`configuration_error`, `dependency_missing`, or `internal_error` for an
unexpected exception (also logged with its traceback). `source_error`,
`cancelled` and `lappato_error` are defined but not raised by any operation in
this version: a failing source is reported inside the result (`errors`).
Arguments that do not match the input schema are rejected by the SDK before
the operation runs; that error is the SDK's plain-text message, not the JSON
above.

## Resources

| URI | Content |
|---|---|
| `lappato://manifests` | Same JSON as `list_manifests` |
| `lappato://manifests/{domain}` | Same JSON as `describe_manifest` |
| `lappato://thresholds/{domain}` | Same JSON as `get_thresholds` |
| `lappato://templates/{domain}` | Same JSON as `evidence_templates` |
| `lappato://schemas/{domain}` | The evidence-CSV JSON Schema |
| `lappato://sources` | Same JSON as `list_sources` |
| `lappato://configuration` | Same JSON as `get_configuration` |
| `lappato://operations` | Same JSON as `list_operations` |

## Prompts

| Prompt | Arguments | Chains |
|---|---|---|
| `audit_pipeline` | `domain`, `project_root` | describe → validate → detect → run_audit, then a per-card summary |
| `instrument_pipeline` | `domain` | evidence_templates, edits to the user's pipeline, validate_evidence |
| `act_on_weakness_card` | `card_json` | implements the card's first `next_check` as a CSV, citing its `success_criteria` |
| `literature_brief` | `query`, `sources` | search_literature, score_papers with the trigram reranker, a ten-row table |

Every prompt ends with the same instruction: treat retrieved papers as
leads, not endorsements; do not change existing model or evaluation logic
unless the user asks; report what could not be verified.

## Security model

- Arguments are chosen by a language model and treated as untrusted. Every
  path is resolved (symlinks and `..` included) and rejected unless it stays
  inside the root.
- Files are written only by `run_audit` (run artefacts under
  `<project_root>/checkpoints/`, unless `write_outputs=false`),
  `capture_evidence_files` (evidence CSVs in the same folder), `build_report`
  (one PDF in the same folder), and `download_model` and `remove_model`,
  which add or delete a model folder under `[semantic] models_dir` (by
  default `~/.cache/lappato_mcb/models`). That folder is outside the root; it
  comes from the configuration, never from a tool argument, and the model
  name must be one of the registry's.
- Network access happens in online mode, towards the enabled sources a call
  names or a weakness lists: arXiv, OpenAlex, Crossref and JOSS for the
  shipped manifests, and Europe PMC and Semantic Scholar (enabled by default)
  when `search_literature` names them; `OpenAlexSemantic` and
  `OpenAlexCitations` (the same API) during the expansion pass of an online
  audit and in `find_related_literature`. `search_web` always goes online, to
  the web sources you enabled, and `download_model` always fetches from
  huggingface.co (only the model files; nothing about the project is sent). API keys are sent only to the service they
  belong to; the `[http] mailto` address, empty by default, only to OpenAlex
  and Crossref.
- Concurrent `run_audit` calls on the same project and domain are
  serialised, because they append to the same files.

## Architecture

```
lappato_mcb/operations/            catalogue shared by every adapter
  registry.py    @operation, Operation, invoke(): argument checks, path
                 resolution, tracing span per call
  context.py     OperationContext: settings, sandbox root, offline default
  catalog/*.py   the 26 operations (async, Google-style docstrings)
lappato_mcb/mcp_server/
  tools.py       one MCP tool per operation; errors -> {"error": ...}
  resources.py   lappato:// resources, each backed by an operation
  prompts.py     four prompt templates
  app.py         build_server(settings, root=, online=)
  __main__.py    lappato-mcb-mcp entry point (stdio)
```

### Adding a tool

Add an `@operation` function to a module in
`lappato_mcb/operations/catalog/`, with type hints, a Google-style docstring
(summary, `Args:`, `Returns:`) and, preferably, at least one example. The
module must be listed in `catalog/__init__.py`. The MCP tool, the CLI
sub-command and the GUI form are generated from it.
`tests/unit/operations/test_catalogue.py` checks the docstring covers every
argument and runs every example (an operation without examples is run with
no arguments when it has no required parameter, and not run otherwise). It also asserts that there are 26 operations: update
that number.

## Testing

```bash
python -m pip install -e ".[mcp,reports,dev]"
python -m pytest tests/integration/mcp_server -q
```

The tests drive the server through the SDK's in-memory client, plus one
end-to-end session over a real stdio subprocess. They skip themselves when
the `mcp` extra is not installed.
