# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/validation/evidence.py
# ║ FUNCTION  Check a pipeline's evidence CSVs against a manifest's JSON
# ║           Schema (columns, aliases, value types and ranges on every row),
# ║           tell detection which files to reject, and generate the
# ║           csv.DictWriter code that would emit a missing or incomplete file.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Validate host-pipeline evidence CSVs against a manifest's JSON Schema.

The schemas live under ``lappato_mcb/manifests/schemas/<run_tag>.schema.json``
(one per registered domain) and document, for every evidence file the
manifest's detectors read:
  - the canonical column names + accepted aliases
  - the column type (``string`` or ``number``, best-effort)
  - which detectors will fire on the file

This validator is the contract between a host pipeline and a manifest:
if it passes, the manifest's detectors will see the data they need; if
it fails, the report tells you exactly what to add or rename.

Behaviour
---------
- Missing evidence files are reported but **do not** fail the run — the
  corresponding detectors stay inactive (the daemon's design contract is
  fail-closed on missing files).
- Required columns missing on a present file **do** fail the run, and so
  does a ``required_any`` group (for example ``["brier", "ece"]``) none of
  whose columns is present.
- Every row is checked: a non-numeric value in a ``number`` column, a value
  that is not 0/1/true/false/yes/no in a ``boolean`` column, an infinite
  value, or a value outside a column's ``minimum``/``maximum`` fails the
  file. Empty cells and ``nan``/``NA``/``null``/``none`` count as missing.
- Detection runs the same checks (:func:`input_problems`) before any
  detector reads the file: a file that fails is not evaluated, and the
  weakness reports the problems instead of firing.
- Aliases are accepted: a CSV emitting ``acc`` is treated the same as
  ``accuracy`` if the schema lists the alias.

Stdlib-only (``csv`` + ``json``). The ``lappato-mcb validate`` command, the MCP ``validate_evidence``
tool and the web GUI all call this module.
"""
from __future__ import annotations

import csv
import json
import math
from functools import lru_cache
from pathlib import Path

from ..foundation.errors import SchemaNotFoundError

# ******************************************************************************
# ** SCHEMAS
# ******************************************************************************
SCHEMA_DIR = Path(__file__).resolve().parents[1] / "manifests" / "schemas"


def load_schema(domain: str) -> dict:
    """Return the parsed evidence schema for ``domain``.

    Raises:
        SchemaNotFoundError: No schema ships for it (a ``FileNotFoundError``).
    """
    p = SCHEMA_DIR / f"{domain}.schema.json"
    if not p.exists():
        raise SchemaNotFoundError(
            f"no evidence schema for domain {domain!r}",
            hint="Every registered domain ships lappato_mcb/manifests/schemas/<domain>.schema.json.",
        )
    return json.loads(p.read_text(encoding="utf-8"))


def list_schema_domains() -> list[str]:
    """Return the sorted domain ids that ship an evidence schema."""
    return sorted(p.stem.replace(".schema", "") for p in SCHEMA_DIR.glob("*.schema.json"))


@lru_cache(maxsize=1)
def _spec_index() -> dict[str, dict]:
    index: dict[str, dict] = {}
    for domain in list_schema_domains():
        for fname, spec in load_schema(domain).get("evidence_files", {}).items():
            index[fname] = spec
    return index


def spec_for_evidence(filename: str) -> dict | None:
    """File spec of a shipped evidence file name, or None if no schema lists it.

    Evidence file names are unique across the shipped schemas (the test-suite
    checks this), so the name alone identifies the contract.
    """
    return _spec_index().get(filename)


# ******************************************************************************
# ** FILE VALIDATION
# ******************************************************************************
_MISSING = frozenset({"", "nan", "na", "n/a", "null", "none"})
_BOOLEAN = frozenset({"0", "1", "true", "false", "yes", "no"})
_MAX_REPORTED = 3  # offending lines reported per column


def _column_present(spec: dict, header: list[str]) -> tuple[bool, str | None]:
    """Return (found, accepted_name)."""
    canonical = spec["name"]
    aliases = spec.get("aliases") or []
    candidates = [canonical, *aliases]
    lower_header = [h.strip() for h in header]
    for c in candidates:
        if c in lower_header:
            return True, c
    return False, None


def _value_problem(raw: str, col_spec: dict) -> str | None:
    """Why ``raw`` is not acceptable for the column, or None (also when missing)."""
    text = raw.strip()
    if text.lower() in _MISSING:
        return None
    kind = col_spec.get("type")
    if kind == "boolean":
        return None if text.lower() in _BOOLEAN else f"{text!r} is not 0/1/true/false/yes/no"
    if kind != "number":
        return None
    try:
        value = float(text)
    except ValueError:
        return f"{text!r} is not a number"
    if not math.isfinite(value):
        return f"{text!r} is not finite"
    lo, hi = col_spec.get("minimum"), col_spec.get("maximum")
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        low = "-inf" if lo is None else f"{lo:g}"
        high = "inf" if hi is None else f"{hi:g}"
        return f"{text} is outside [{low}, {high}]"
    return None


def _scan(path: Path, checks: list[tuple[str, dict]]) -> tuple[int, int, list[str]]:
    """Read the whole file: data rows, non-missing cells in the checked columns, value problems."""
    problems: dict[str, list[str]] = {}
    counts: dict[str, int] = {}
    n_rows = n_values = 0
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for line, row in enumerate(reader, start=2):
            n_rows += 1
            for column, col_spec in checks:
                raw = row.get(column)
                if raw is None:
                    continue
                if raw.strip().lower() not in _MISSING:
                    n_values += 1
                why = _value_problem(raw, col_spec)
                if why is None:
                    continue
                counts[column] = counts.get(column, 0) + 1
                if counts[column] <= _MAX_REPORTED:
                    problems.setdefault(column, []).append(f"line {line}: {why}")
    out = []
    for column, items in problems.items():
        extra = counts[column] - len(items)
        tail = f" (and {extra} more)" if extra > 0 else ""
        out.append(f"column {column!r}: " + "; ".join(items) + tail)
    return n_rows, n_values, out


def _header(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh).fieldnames or [])


def validate_file(path: Path, file_spec: dict) -> dict:
    """Validate a single CSV against its file spec entry.

    Returns:
        ``file``, ``present``, ``rows`` (data rows), ``values`` (non-empty
        cells in the schema's columns), ``missing_required``
        (canonical names; ``"a or b"`` for an unmet ``required_any`` group),
        ``accepted_columns``, ``extra_columns``, ``invalid_values`` (one entry
        per column, up to three offending lines each), ``type_warnings`` (same
        list as ``invalid_values``, kept for 2.1 callers) and ``ok`` (present,
        nothing missing, nothing invalid).
    """
    result: dict = {
        "file": str(path),
        "present": path.exists(),
        "rows": 0,
        "values": 0,
        "missing_required": [],
        "accepted_columns": [],
        "extra_columns": [],
        "invalid_values": [],
        "type_warnings": [],
        "ok": False,
    }
    if not path.exists():
        return result

    try:
        header = _header(path)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        result["invalid_values"] = result["type_warnings"] = [f"file cannot be read as UTF-8 CSV: {exc}"]
        return result

    missing_required: list[str] = []
    accepted: list[dict] = []
    checks: list[tuple[str, dict]] = []
    matched_columns: set[str] = set()
    present_canonical: set[str] = set()

    for col_spec in file_spec.get("columns", []):
        ok, name = _column_present(col_spec, header)
        if ok and name is not None:
            matched_columns.add(name)
            present_canonical.add(col_spec["name"])
            accepted.append({
                "canonical": col_spec["name"],
                "accepted_as": name,
                "via_alias": name != col_spec["name"],
            })
            checks.append((name, col_spec))
        elif col_spec.get("required"):
            missing_required.append(col_spec["name"])
    for group in file_spec.get("required_any") or []:
        if not present_canonical & set(group):
            missing_required.append(" or ".join(group))

    try:
        n_rows, n_values, invalid = _scan(path, checks)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        n_rows, n_values, invalid = 0, 0, [f"file cannot be read as UTF-8 CSV: {exc}"]

    result.update(
        rows=n_rows,
        values=n_values,
        missing_required=missing_required,
        accepted_columns=accepted,
        extra_columns=[h for h in header if h not in matched_columns],
        invalid_values=invalid,
        type_warnings=list(invalid),
        ok=not missing_required and not invalid,
    )
    return result


def check_evidence(path: Path, file_spec: dict | None) -> dict:
    """What detection needs to know about one evidence file.

    Returns:
        ``{"present", "problems", "insufficient"}``: ``problems`` lists the
        reasons to keep the file away from the detectors (missing required
        columns, invalid values); ``insufficient`` is True for a valid file
        with no data row, or with no value in any of the schema's columns.
        Without a spec only readability and the row count are checked.
    """
    path = Path(path)
    if not path.exists():
        return {"present": False, "problems": [], "insufficient": False}
    spec = file_spec or {"columns": []}
    report = validate_file(path, spec)
    problems = []
    if report["missing_required"]:
        problems.append("missing required column(s): " + ", ".join(report["missing_required"]))
    problems.extend(report["invalid_values"])
    empty = report["rows"] == 0 or (bool(spec.get("columns")) and report["values"] == 0)
    return {"present": True, "problems": problems, "insufficient": not problems and empty}


def input_problems(path: Path, file_spec: dict | None) -> list[str]:
    """Reasons to keep ``path`` away from the detectors; empty when it may be read.

    A missing file yields no problem here (its detectors stay inactive on
    their own); without a spec only readability is checked.
    """
    return check_evidence(path, file_spec)["problems"]


# ******************************************************************************
# ** FOLDER VALIDATION AND REPORT
# ******************************************************************************
def validate_checkpoints(domain: str, checkpoints: Path) -> dict:
    """Validate every evidence file a domain's schema lists.

    Args:
        domain: Domain id.
        checkpoints: Folder holding the CSVs.

    Returns:
        ``{"domain", "schema_version", "checkpoints", "file_results"}``; each
        file result has ``present``, ``missing_required``, ``accepted_columns``,
        ``extra_columns``, ``type_warnings``, ``used_by_detectors``, ``filename``.

    Raises:
        SchemaNotFoundError: No schema ships for ``domain``.
    """
    checkpoints = Path(checkpoints)
    schema = load_schema(domain)
    file_results: list[dict] = []
    for fname, spec in schema.get("evidence_files", {}).items():
        path = checkpoints / fname
        result = validate_file(path, spec)
        result["used_by_detectors"] = spec.get("used_by_detectors", [])
        result["file_spec"] = spec  # retained so render_report can suggest fixes
        result["filename"] = fname
        file_results.append(result)
    return {
        "domain": domain,
        "schema_version": schema.get("schema_version"),
        "checkpoints": str(checkpoints),
        "file_results": file_results,
    }


def suggest_dict_writer_snippet(
    filename: str,
    file_spec: dict,
    checkpoints_var: str = "checkpoints_dir",
) -> str:
    """Return a copy-pasteable Python snippet that an AI assistant or
    a human can drop into the host pipeline to emit the missing
    evidence file.

    The snippet uses canonical column names from the schema; aliases
    are listed as a comment so the human can rename to match an
    existing log convention if desired. Required columns become
    DictWriter fields; optional columns are emitted as comments to
    flag that they would unlock additional detectors.
    """
    columns = file_spec.get("columns", [])
    if not columns:
        return ""

    required_names = [c["name"] for c in columns if c.get("required")]
    optional_names = [c["name"] for c in columns if not c.get("required")]

    alias_lines: list[str] = []
    for c in columns:
        aliases = c.get("aliases") or []
        if aliases:
            alias_lines.append(
                f"#   '{c['name']}' also accepts aliases: {', '.join(aliases)}"
            )

    field_list = required_names + optional_names
    field_list_repr = ", ".join(repr(n) for n in field_list)

    # Use ``None`` as a placeholder so the snippet parses unchanged
    # (the user / AI assistant replaces None with the live values).
    example_row = "{ " + ", ".join(
        f"{n!r}: None" for n in required_names or field_list[:1]
    ) + " }"

    snippet_lines = [
        "",
        f"# --- suggested csv.DictWriter for {filename} -----------------",
        "# Drop this into your training/eval code at the point where the",
        "# matching numbers are already computed. No new dependencies.",
        "# Replace `None` placeholders with the live values from your",
        "# pipeline. The snippet parses out of the box so you can paste",
        "# it first and wire the values in second.",
    ]
    if alias_lines:
        snippet_lines.append("# Schema-accepted aliases for the columns below:")
        snippet_lines.extend(alias_lines)
    snippet_lines.extend([
        "import csv",
        f"path = {checkpoints_var} / {filename!r}",
        "with path.open('w', newline='', encoding='utf-8') as fh:",
        f"    writer = csv.DictWriter(fh, fieldnames=[{field_list_repr}])",
        "    writer.writeheader()",
        f"    writer.writerow({example_row})",
        "# -------------------------------------------------------------",
    ])
    return "\n".join(snippet_lines)


def render_report(report: dict, suggest: bool = True) -> tuple[str, bool]:
    """Pretty-print the validation report. Returns (text, ok).

    When ``suggest`` is True (default) and a present file is missing
    required columns, append a copy-pasteable ``csv.DictWriter``
    snippet that emits the file with the canonical column names. The
    snippet is the same one the README's three-line AI prompt expects
    the assistant to produce, so a user can either paste it directly
    into the pipeline or paste the validator output into a chat
    panel and let the assistant apply it.
    """
    lines = [
        f"=== {report['domain']} (schema_version={report['schema_version']}) ===",
        f"checkpoints: {report['checkpoints']}",
        "",
    ]
    ok = True
    for r in report["file_results"]:
        if not r["present"]:
            lines.append(f"[--] {Path(r['file']).name}: not present")
            if r["used_by_detectors"]:
                lines.append(
                    "       detectors that stay inactive: "
                    + ", ".join(r["used_by_detectors"])
                )
            if suggest and r.get("file_spec"):
                snippet = suggest_dict_writer_snippet(
                    r.get("filename") or Path(r["file"]).name,
                    r["file_spec"],
                )
                if snippet:
                    for ln in snippet.splitlines():
                        lines.append(f"       {ln}")
            continue
        if r["missing_required"]:
            ok = False
            lines.append(
                f"[FAIL] {Path(r['file']).name}: missing required columns: "
                + ", ".join(r["missing_required"])
            )
        elif r.get("invalid_values"):
            ok = False
            lines.append(f"[FAIL] {Path(r['file']).name}: invalid values (detectors will not read it)")
        else:
            lines.append(f"[ OK ] {Path(r['file']).name}")
        for col in r["accepted_columns"]:
            if col["via_alias"]:
                lines.append(
                    f"        accepted '{col['accepted_as']}' as alias for '{col['canonical']}'"
                )
        for w in r.get("invalid_values", r["type_warnings"]):
            lines.append(f"        invalid: {w}")
        if r["extra_columns"]:
            lines.append(
                "        extra columns ignored: " + ", ".join(r["extra_columns"])
            )
        # When the file is present but missing required columns, the
        # snippet helps the human (or AI assistant) close the gap
        # without re-reading the schema. Skipped when only optional
        # columns are missing, since those don't break the contract.
        if suggest and r["missing_required"] and r.get("file_spec"):
            snippet = suggest_dict_writer_snippet(
                r.get("filename") or Path(r["file"]).name,
                r["file_spec"],
            )
            if snippet:
                for ln in snippet.splitlines():
                    lines.append(f"       {ln}")
    return "\n".join(lines), ok
