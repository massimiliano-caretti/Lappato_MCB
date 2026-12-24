# Contributing to LAPPATO_MCB

Contributions are welcome. This guide lists the constraints the project
relies on and how to check a change locally.

## Design constraints

PRs that break one of these will be asked to rework.

1. **Standard-library core.** Every package under `lappato_mcb/` except
   `mcp_server/` (MCP SDK) and `reporting/` (matplotlib, imported lazily)
   uses only the Python standard library. The one other exception is
   `foundation/stats.py`, which uses SciPy when it is installed (`[insights]`)
   and falls back to its own code otherwise. `tests/architecture/` enforces
   this and the dependency direction between packages.
2. **Layering.** `foundation` ← `sources` ← `retrieval` ← `engine` ←
   `operations` ← adapters (`cli`, `mcp_server`, the separate `gui/`).
   Lower layers never import higher ones; the library never imports the
   GUI. A new feature is added as an operation in
   `lappato_mcb/operations/catalog/`; the CLI, the MCP server and the
   GUI pick it up from the catalogue without adapter code.
3. **No hard-coded parameters.** Values that a user may want to change
   belong in `lappato_mcb/foundation/defaults.toml` (overridable by a
   user file or `LAPPATO_MCB__SECTION__KEY` variables), not in code.
4. **Determinism.** Same inputs and same source responses give the same
   outputs, apart from timestamps and durations (README, "What is
   deterministic, and what is not"). Concurrent retrieval yields results
   in the canonical request order; avoid randomised tie-breaks and
   hash-order iteration.
5. **No paid services** in the core path: no API key required, no LLM,
   no paid embedding service. Embedding models are optional downloads read
   with the standard library, and never decide whether a weakness fires.
6. **Auditable activation.** Every weakness states in code when it fires
   (`evidence_check`) and what it suggests (`transplant`). Thresholds
   live in the manifest's `DEFAULT_THRESHOLDS`; a new or changed value gets
   an entry in `THRESHOLD_SOURCES` (citation, convention, definition, demo,
   setting) or is reported as unsourced. 138 of the 173 shipped thresholds
   are unsourced today.
7. **File layout.** Every script starts with the header box (`SCRIPT`,
   `FUNCTION`) and separates logical blocks with `# *****` frames;
   public functions have Google-style docstrings (operations: the
   `Args:` section becomes the MCP/CLI parameter description).

## What we accept

- **Bug fixes** with a regression test in the matching `tests/unit/<package>/`.
- **New manifests**: `lappato_mcb/manifests/<domain>.py`,
  `lappato_mcb/manifests/schemas/<domain>.schema.json`,
  `docs/gold_sets/<domain>_gold.json` with at least max(10, number of
  detectors) topics, the domain id in `DOMAINS` of
  `lappato_mcb/manifests/__init__.py` and in `EXPECTED_DOMAINS` of
  `tests/unit/manifests/test_registry.py`. A report pack in
  `lappato_mcb/reporting/packs/` is optional. A new manifest starts as
  `experimental`.
- **Reviewing a manifest**: a positive and a negative control case for every
  detector that reads a CSV in `tests/unit/manifests/test_controls.py`
  (the test refuses the label otherwise), then the domain in `REVIEWED` of
  `lappato_mcb/manifests/__init__.py`. Method references go in
  `lappato_mcb/manifests/method_references.py`, with an identifier resolved
  against Crossref or arXiv.
- **New literature sources**: an adapter in `lappato_mcb/sources/`, its
  factory in `sources/registry.py`, a `[sources.<Name>]` table in
  `defaults.toml`, tests with a scripted HTTP client (no network).
- **New operations**: an `@operation` function in
  `lappato_mcb/operations/catalog/` with a complete docstring and at least
  one example (not enforced, but untested otherwise);
  `tests/unit/operations/test_catalogue.py` runs every example and asserts
  the number of operations (26), which must be updated.
- **Threshold and score-weight reviews** with a citation or measurement
  (`examples/benchmarks/scoring/validate_score.py` for weights).
- **Gold-set extensions** with a short `rationale` per topic.
- Documentation, packaging and CI improvements.

## Out of scope

- LLM summarisers, autonomous agents or embedding rerankers in the core.
- Cloud or hosted backends.
- Removing the offline replay path.

## How to develop

```bash
git clone <your fork>
cd Lappato_MCB
python -m pip install -e ".[reports,mcp,dev]"

python -m pytest -q                       # unit, integration, architecture (no network)
ruff check .
python examples/benchmarks/scoring/validate_score.py --min-spearman 0.70
```

CI runs the library tests on Python 3.11 to 3.14, once more on 3.11 without
any optional extra, the GUI tests (`gui/tests`, Python 3.13), the score
validation and `ruff check .`.

### Test layout

| Folder | Contents |
|---|---|
| `tests/unit/<package>/` | one folder per library package |
| `tests/integration/` | CLI, MCP server (in-memory and stdio), example scripts |
| `tests/architecture/` | headers, separators, dependency direction, stdlib-only core |
| `tests/support.py` | `FakeGateway` (scripted sources), `load_example`, paths |

### Optional: pre-commit hooks

`.pre-commit-config.yaml` runs the `ruff` version pinned in CI and a few
file-hygiene hooks; it does not run the test suite.

```bash
python -m pip install pre-commit
pre-commit install
pre-commit run --all-files
```

## Pull-request checklist

- [ ] New behaviour has a test.
- [ ] Public API changes are reflected in the README and CHANGELOG.
- [ ] Threshold or score-weight changes include a citation or measurement.
- [ ] No third-party import outside `mcp_server/` and `reporting/`.
- [ ] `python -m pytest -q` and `ruff check .` pass.

## Reporting issues

Use the issue templates. Include the version
(`lappato-mcb --version`), the Python version and a minimal reproducer.
