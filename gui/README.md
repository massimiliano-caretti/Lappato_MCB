# lappato_mcb_gui: optional web interface

A local web interface for the [LAPPATO_MCB](../README.md) library. It is a
separate package: the library does not import it, does not depend on it, and
keeps working if this folder is deleted (`gui/tests/test_static_and_independence.py`
checks this).

Every operation of the library's catalogue is reachable from the interface.
The views call the same operations that the command line (`lappato-mcb`) and
the MCP server (`lappato-mcb-mcp`) expose, through a small JSON API.

## Install and start

```bash
pip install -e .            # the library (from the repository root)
pip install -e gui          # this package: adds starlette and uvicorn
lappato-mcb-gui --root /path/to/your/project
```

The server listens on `http://127.0.0.1:8765/` and opens a browser window.

| Flag | Meaning |
|---|---|
| `--root PATH` | Sandbox root: every project folder typed in the interface must be inside it (default: current directory). |
| `--online` | Make literature operations query the network when a form leaves "offline" unset (default: offline, replaying `checkpoints/corpus.jsonl`). |
| `--host`, `--port` | Listening address (default `127.0.0.1:8765`). |
| `--no-browser` | Do not open a browser window. |
| `--config FILE` | GUI settings file (TOML). |

## Views

| View | Operations used |
|---|---|
| Overview | `list_manifests`, `list_sources`, `get_weakness_cards` (one per domain) |
| Run audit | `run_audit` (offline, search and write switches; dry run supported) |
| Results | `get_weakness_cards`, `summarise_run`, `build_report` |
| Manifests | `describe_manifest`, `get_thresholds` |
| Evidence | `validate_evidence`, `detect_weaknesses`, `evidence_templates` |
| Literature | `search_literature`, `find_related_literature` (tab "Related papers"), `search_web` (tab shown with a hint until a web source is enabled), `list_sources`, `corpus_stats`, `source_usage` (credits), `list_models`, `download_model`, `remove_model` (embedding models) |
| Ranking tools | `score_papers`, `deduplicate_titles` |
| Configuration | `get_configuration` |
| Operation console | any operation: form generated from its JSON schema, raw result, and the same call for Python, the CLI and MCP |
| Activity | the library's structured log records (spans with latency), polled from the server |

## Configuration

Precedence: environment > user file > `lappato_mcb_gui/defaults.toml`.

- User file: `--config FILE`, else `$LAPPATO_MCB_GUI_CONFIG`, else
  `./lappato_mcb_gui.toml` when present.
- Environment: `LAPPATO_MCB_GUI__<SECTION>__<KEY>`, for example
  `LAPPATO_MCB_GUI__SERVER__PORT=9000`.
- Unknown keys and values of the wrong type stop the start-up with exit
  status 2 and a message.

The library's own settings (`lappato_mcb.toml`, `LAPPATO_MCB__...`) apply
unchanged.

## Security model

The interface is meant for one user on their own machine.

- It binds to `127.0.0.1` by default and has **no authentication**. Do not
  expose it on a shared network.
- `Host` headers outside `[server] allowed_hosts` are rejected with HTTP 400
  and Starlette's plain-text message, not the JSON error below (protection
  against DNS rebinding).
- Operation calls require the header `X-Lappato-Client: gui`. A cross-site
  page cannot send a custom header without a CORS preflight, and the server
  sends no CORS headers, so the browser blocks such a call.
- Project folders are resolved inside the sandbox root; paths that escape it
  fail with `path_outside_root` (HTTP 403).
- Request bodies above `[server] max_body_bytes` are refused (HTTP 413) as
  soon as the limit is passed while reading, without reading the rest.
- The front end builds the page with DOM calls and text nodes only, never
  with HTML strings, and loads no remote script, font or stylesheet.

## API

| Method and path | Answer |
|---|---|
| `GET /api/health` | library and GUI versions, Python version, sandbox root, the user's home folder (to shorten paths on screen), literature default, enabled sources |
| `GET /api/operations` | the catalogue (`name`, `input_schema`, `examples`, side-effect flags, …) |
| `POST /api/operations/{name}` with `{"arguments": {...}}` | `{"ok": true, "operation", "duration_ms", "result"}` |
| `GET /api/activity?after=N&limit=M` | log records with `seq > N`: the newest `M` of them (default 200, at most 1000), oldest first |

Failures return `{"ok": false, "error": {"code", "message", "type", "hint", "details"}}`
with an HTTP status derived from the code (`invalid_argument` 400,
`unknown_operation` 404, `path_outside_root` 403, `forbidden` 403 for a call
without the client header, `payload_too_large` 413, `dependency_missing` 501,
`internal_error` 500, …).

## Tests

```bash
pip install -e . -e "gui[dev]"
cd gui && python -m pytest -q
```

## Third-party components

Runtime dependencies: [Starlette](https://www.starlette.io/) and
[Uvicorn](https://www.uvicorn.org/), both BSD-3-Clause. The front end uses no
third-party code, fonts or icons: the logo and icons were drawn for this
project, and text uses the operating system's fonts.

## License

MIT, as the library.
