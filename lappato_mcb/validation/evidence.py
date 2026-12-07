# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/validation/evidence.py
# ║ FUNCTION  Check a pipeline's evidence CSVs against a manifest's JSON
# ║           Schema (columns, aliases, numeric types) and generate the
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
- Required columns missing on a present file **do** fail the run.
- Aliases are accepted: a CSV emitting ``acc`` is treated the same as
  ``accuracy`` if the schema lists the alias.

Stdlib-only (``csv`` + ``json``). The ``lappato-mcb validate`` command, the MCP ``validate_evidence``
tool and the web GUI all call this module.
"""
from __future__ import annotations

import csv
import json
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


# ******************************************************************************
# ** FILE VALIDATION
# ******************************************************************************
def _read_csv_header_and_sample(path: Path, sample_rows: int = 5) -> tuple[list[str], list[dict]]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        header = list(reader.fieldnames or [])
        rows: list[dict] = []
        for i, row in enumerate(reader):
            if i >= sample_rows:
                break
            rows.append(row)
    return header, rows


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


def _looks_numeric(rows: list[dict], col: str) -> bool:
    if not rows:
        return True
    seen = 0
    for r in rows:
        v = r.get(col)
        if v in (None, ""):
            continue
        seen += 1
        try:
            float(v)
        except (TypeError, ValueError):
            return False
    return seen == 0 or True


def validate_file(path: Path, file_spec: dict) -> dict:
    """Validate a single CSV against its file spec entry."""
    if not path.exists():
        return {
            "file": str(path),
            "present": False,
            "missing_required": [],
            "accepted_columns": [],
            "extra_columns": [],
            "type_warnings": [],
        }

    header, sample = _read_csv_header_and_sample(path)

    missing_required: list[str] = []
    accepted: list[dict] = []
    type_warnings: list[str] = []
    matched_columns: set[str] = set()

    for col_spec in file_spec.get("columns", []):
        ok, name = _column_present(col_spec, header)
        if ok and name is not None:
            matched_columns.add(name)
            accepted.append({
                "canonical": col_spec["name"],
                "accepted_as": name,
                "via_alias": name != col_spec["name"],
            })
            if col_spec.get("type") == "number" and not _looks_numeric(sample, name):
                type_warnings.append(
                    f"column {name!r} expected numeric values"
                )
        elif col_spec.get("required"):
            missing_required.append(col_spec["name"])

    extra_columns = [h for h in header if h not in matched_columns]

    return {
        "file": str(path),
        "present": True,
        "missing_required": missing_required,
        "accepted_columns": accepted,
        "extra_columns": extra_columns,
        "type_warnings": type_warnings,
    }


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
        else:
            lines.append(f"[ OK ] {Path(r['file']).name}")
        for col in r["accepted_columns"]:
            if col["via_alias"]:
                lines.append(
                    f"        accepted '{col['accepted_as']}' as alias for '{col['canonical']}'"
                )
        for w in r["type_warnings"]:
            lines.append(f"        warn: {w}")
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
