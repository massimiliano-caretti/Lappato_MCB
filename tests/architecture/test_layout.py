# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/architecture/test_layout.py
# ║ FUNCTION  Structural rules of the repository, checked on the source text:
# ║           header box and section separators in every script, dependency
# ║           direction between packages, stdlib-only core, no path hacks,
# ║           no loose modules, and a library independent of the web GUI.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest

from tests.support import REPO_ROOT

PACKAGE = REPO_ROOT / "lappato_mcb"
SCRIPT_ROOTS = ("lappato_mcb", "tests", "examples", "docs/figures", "gui")
SEPARATOR = re.compile(r"^\s*# \*{10,}$", re.M)
MIN_LINES_FOR_SECTIONS = 60


def _python_files() -> list[Path]:
    files: list[Path] = []
    for root in SCRIPT_ROOTS:
        base = REPO_ROOT / root
        if base.exists():
            files += [p for p in base.rglob("*.py") if "__pycache__" not in p.parts
                      and "node_modules" not in p.parts and ".venv" not in p.parts]
    return sorted(files)


FILES = _python_files()
IDS = [str(p.relative_to(REPO_ROOT)) for p in FILES]

# ******************************************************************************
# ** SCRIPT LAYOUT
# ** Header box naming the script and its function; asterisk frames between
# ** logical blocks of any file long enough to have several.
# ******************************************************************************


@pytest.mark.parametrize("path", FILES, ids=IDS)
def test_header_box_names_script_and_function(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    rel = path.relative_to(REPO_ROOT).as_posix()
    assert lines[0].startswith("# ╔"), f"{rel}: missing header box"
    assert lines[1] == f"# ║ SCRIPT    {rel}", f"{rel}: SCRIPT line must name the file"
    assert lines[2].startswith("# ║ FUNCTION  ") and len(lines[2]) > 20, f"{rel}: FUNCTION line"
    closing = next(i for i, line in enumerate(lines) if line.startswith("# ╚"))
    assert all(line.startswith("# ║") for line in lines[1:closing])


@pytest.mark.parametrize("path", FILES, ids=IDS)
def test_long_scripts_have_section_separators(path):
    text = path.read_text(encoding="utf-8")
    if text.count("\n") > MIN_LINES_FOR_SECTIONS:
        assert SEPARATOR.search(text), f"{path.name}: no ***** section separator"


# ******************************************************************************
# ** DEPENDENCY DIRECTION
# ** Lower layers never import higher ones; adapters (cli, mcp_server) sit on
# ** top of the operation catalogue.
# ******************************************************************************

ALLOWED = {
    "foundation": set(),
    "sources": {"foundation"},
    "semantic": {"foundation"},
    "retrieval": {"foundation", "sources", "semantic"},
    "detection": {"foundation", "validation"},
    "validation": {"foundation"},
    "manifests": {"foundation"},
    "rerankers": {"foundation", "retrieval"},
    "engine": {"foundation", "sources", "retrieval", "semantic", "detection", "manifests"},
    "reporting": {"foundation", "engine"},
    "capture": {"foundation", "validation", "detection", "manifests"},
    "operations": {"foundation", "sources", "retrieval", "semantic", "detection", "validation",
                   "manifests", "rerankers", "engine", "reporting", "capture"},
    "cli": {"foundation", "operations"},
    "mcp_server": {"foundation", "operations", "validation"},
}
LAYERS = sorted(p.name for p in PACKAGE.iterdir() if (p / "__init__.py").exists())


def _imports(path: Path) -> set[str]:
    """Absolute module names imported by ``path`` (relative imports resolved)."""
    package = path.relative_to(REPO_ROOT).with_suffix("").parts[:-1]
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = list(package[: len(package) - node.level + 1])
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module or ""
            found.add(module)
            found.update(f"{module}.{alias.name}" for alias in node.names)
    return found


def _layer_imports(layer: str) -> set[str]:
    used: set[str] = set()
    for path in (PACKAGE / layer).rglob("*.py"):
        for module in _imports(path):
            parts = module.split(".")
            if parts[0] == "lappato_mcb" and len(parts) > 1 and parts[1] in LAYERS:
                used.add(parts[1])
    return used - {layer}


def test_every_package_has_a_declared_layer():
    assert set(LAYERS) == set(ALLOWED)


@pytest.mark.parametrize("layer", sorted(ALLOWED))
def test_layer_imports_only_lower_layers(layer):
    illegal = _layer_imports(layer) - ALLOWED[layer]
    assert not illegal, f"{layer} must not import {sorted(illegal)}"


# ******************************************************************************
# ** DEPENDENCIES OUTSIDE THE STANDARD LIBRARY
# ******************************************************************************

OPTIONAL_THIRD_PARTY = {
    # package -> where it may be imported (always optional at run time)
    "mcp": ("mcp_server",),
    "mcp_types": ("mcp_server",),
    "pydantic": ("mcp_server",),
    "matplotlib": ("reporting",),
    "numpy": ("reporting",),  # matplotlib dependency
    "scipy": ("foundation/stats.py",),
    "sklearn": ("capture/models.py",),  # audit_model only; capture_evidence is stdlib
}


def test_core_uses_only_the_standard_library():
    stdlib = set(sys.stdlib_module_names) | {"lappato_mcb", "__future__"}
    for path in PACKAGE.rglob("*.py"):
        rel = path.relative_to(PACKAGE).as_posix()
        for module in _imports(path):
            top = module.split(".")[0]
            if not top or top in stdlib:
                continue
            allowed = OPTIONAL_THIRD_PARTY.get(top, ())
            assert any(rel.startswith(a) for a in allowed), f"{rel} imports {top}"


def test_library_does_not_depend_on_the_gui():
    for path in PACKAGE.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "lappato_mcb_gui" not in text and "from gui" not in text and "import gui" not in text, path


# ******************************************************************************
# ** ORGANISATION
# ******************************************************************************


def test_no_loose_modules_in_package_root():
    loose = sorted(p.name for p in PACKAGE.glob("*.py") if p.name != "__init__.py")
    assert loose == []


def test_every_package_folder_is_a_package():
    for folder in PACKAGE.rglob("*"):
        if folder.is_dir() and "__pycache__" not in folder.parts and any(folder.glob("*.py")):
            assert (folder / "__init__.py").exists(), folder


@pytest.mark.parametrize("path", FILES, ids=IDS)
def test_no_sys_path_manipulation(path):
    if path.name == "support.py":
        return  # load_example() reproduces what Python does for a script
    assert not re.search(r"^\s*sys\.path\.(insert|append)\(", path.read_text(encoding="utf-8"), re.M)


def test_examples_are_not_a_package():
    assert not (REPO_ROOT / "examples" / "__init__.py").exists()
