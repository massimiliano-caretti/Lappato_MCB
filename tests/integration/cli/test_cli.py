# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/integration/cli/test_cli.py
# ║ FUNCTION  The `lappato-mcb` command line: one sub-command per operation,
# ║           JSON on stdout, structured errors on stderr, exit codes.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from lappato_mcb.cli.app import EXIT_ERROR, EXIT_FAILED_CHECK, EXIT_OK, build_parser, main
from lappato_mcb.foundation.structured_logging import shutdown_logging
from lappato_mcb.operations import catalogue
from tests.support import REPO_ROOT


@pytest.fixture(autouse=True)
def _detach_logging():
    yield
    shutdown_logging()


def cli(capsys, *argv):
    code = main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


# ******************************************************************************
# ** COMMANDS AND OUTPUT
# ******************************************************************************
def test_every_operation_has_a_subcommand():
    parser = build_parser()
    commands = parser._subparsers._group_actions[0].choices
    assert set(commands) == {op.name.replace("_", "-") for op in catalogue()}


def test_read_only_command_prints_json(capsys):
    code, out, _ = cli(capsys, "list-manifests")
    assert code == EXIT_OK
    assert "wdbc" in {m["domain"] for m in json.loads(out)["manifests"]}


def test_list_and_boolean_options(capsys, tmp_path):
    code, out, _ = cli(capsys, "--compact", "deduplicate-titles", "--titles", "A B C D", "a b c d!")
    assert code == EXIT_OK and len(out.strip().splitlines()) == 1
    assert json.loads(out)["stats"]["duplicates_blocked"] == 1
    (tmp_path / "checkpoints").mkdir()
    code, out, _ = cli(capsys, "run-audit", "--domain", "wdbc", "--project-root", str(tmp_path),
                       "--no-search", "--no-write-outputs")
    assert code == EXIT_OK and json.loads(out)["wrote_outputs"] is False


# ******************************************************************************
# ** EXIT CODES AND ERRORS
# ******************************************************************************
def test_failed_check_exit_code(capsys, tmp_path):
    cp = tmp_path / "checkpoints"
    cp.mkdir()
    (cp / "wdbc_per_fold.csv").write_text("wrong_a,wrong_b\n1,2\n")
    code, out, _ = cli(capsys, "validate-evidence", "--domain", "wdbc", "--project-root", str(tmp_path))
    assert code == EXIT_FAILED_CHECK and json.loads(out)["ok"] is False


def test_errors_are_structured_on_stderr(capsys, tmp_path):
    code, out, err = cli(capsys, "detect-weaknesses", "--domain", "wdbc",
                         "--project-root", str(tmp_path / "missing"))
    assert code == EXIT_ERROR and out == ""
    error = json.loads(err)["error"]
    assert error["code"] and error["message"] and "hint" in error


def test_invalid_choice_is_rejected_by_argparse(capsys):
    with pytest.raises(SystemExit) as info:
        main(["describe-manifest", "--domain", "nope"])
    assert info.value.code == 2


def test_module_entry_point_runs():
    done = subprocess.run([sys.executable, "-m", "lappato_mcb.cli", "--version"],
                          capture_output=True, text=True, cwd=REPO_ROOT, timeout=60)
    assert done.returncode == 0 and done.stdout.startswith("lappato-mcb ")
