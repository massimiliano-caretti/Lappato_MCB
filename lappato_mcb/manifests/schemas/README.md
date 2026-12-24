# Evidence-CSV JSON Schemas

One file per manifest in `lappato_mcb.manifests.REGISTRY`. Each
schema lists the **evidence CSV files** the manifest expects under
`<project_root>/checkpoints/`, the **canonical column names** for
each file, the **aliases** the detectors will accept, the column
**type**, and which **detectors** read the file.

These schemas are the source of truth for the host-pipeline contract
that activates a manifest's detectors. They are intentionally
versioned (`schema_version`) so that future column changes can ship
a deprecation notice rather than silently break consumers.

## Validation

Validate the contents of a project's `checkpoints/` folder against a
manifest's schema with:

```bash
lappato-mcb validate-evidence --domain pipeline_health --project-root .
```

The validator reports:
- which evidence files are present;
- which expected files are missing (and which detectors that disables);
- which required columns are missing on each present file;
- which alias / non-canonical column names were accepted.

It exits with status 1 when a file that is present lacks a required column
or holds an invalid value (i.e., the file is there but unusable). Missing files are
reported but do not fail the run — the corresponding detector simply
stays inactive (fail-closed by design).

## Schema format

```json
{
  "schema_version": 1,
  "domain": "pipeline_health",
  "description": "Domain-agnostic methodological diagnostics.",
  "evidence_files": {
    "pipeline_class_counts.csv": {
      "description": "Per-class sample counts.",
      "columns": [
        {"name": "class", "aliases": ["label", "name"],
         "type": "string", "required": true},
        {"name": "count", "aliases": ["support", "n", "size"],
         "type": "number", "required": true}
      ],
      "used_by_detectors": [
        "small_minority_class",
        "severe_class_imbalance"
      ]
    }
  }
}
```

The `aliases` list documents the alternative column names the
detector helpers (`f`, `values`) recognise — the host pipeline can
emit any of them. A static test (`tests/unit/manifests/test_schema_reads.py`)
checks that every column a detector reads is declared for its file.

Each column has a `type`: `"string"` (not checked), `"number"` or
`"boolean"` (`0/1/true/false/yes/no`). A number column may set `minimum`
and `maximum` (proportions such as accuracy, AUC, ECE or a share use 0 and
1, so a percentage is rejected instead of being compared with a threshold
meant for proportions). A file may list `required_any` groups of canonical
column names: at least one column of each group must be present, for files
whose detectors accept one metric or another (for example `brier` or `ece`).
Every file names at least one required column or one group.

The validator reads every row. Empty cells and `nan`, `NA`, `N/A`,
`null`, `none` count as missing; text in a number column, an infinite
value or a value outside the range makes the file invalid. Detection runs
the same check before any detector reads the file: a file that fails is
not evaluated, its weaknesses stay inactive and report the problems, and
the cycle log names the file. Evidence file names are unique across the
schemas, so detection finds the contract from the file name.
