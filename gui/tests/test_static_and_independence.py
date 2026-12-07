# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    gui/tests/test_static_and_independence.py
# ║ FUNCTION  Front-end hygiene (headers, resolvable imports, no HTML string
# ║           injection, no remote assets, packaged files) and the rule that
# ║           the library works without the GUI installed.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from fnmatch import fnmatch
from pathlib import Path

GUI = Path(__file__).resolve().parents[1]
STATIC = GUI / "lappato_mcb_gui" / "static"
FRONT_END = sorted(p for p in STATIC.rglob("*") if p.suffix in {".js", ".css", ".html"})
JS = [p for p in FRONT_END if p.suffix == ".js"]

# ******************************************************************************
# ** FRONT-END FILES
# ******************************************************************************


def test_every_front_end_file_has_its_header_box():
    for path in FRONT_END:
        head = path.read_text(encoding="utf-8")[:600]
        assert "╔" in head and "FUNCTION" in head, path
        assert f"SCRIPT    {path.relative_to(GUI.parent).as_posix()}" in head, path


def test_long_front_end_files_have_section_separators():
    for path in FRONT_END:
        text = path.read_text(encoding="utf-8")
        if text.count("\n") > 60:
            assert "*******" in text, path


def test_relative_imports_resolve():
    for path in JS:
        for target in re.findall(r'from\s+"(\.{1,2}/[^"]+)"', path.read_text(encoding="utf-8")):
            assert (path.parent / target).resolve().is_file(), f"{path.name}: {target}"


def test_no_html_string_injection():
    pattern = re.compile(r"\.(innerHTML|outerHTML)\s*=|insertAdjacentHTML|document\.write")
    for path in JS:
        assert not pattern.search(path.read_text(encoding="utf-8")), path


def test_no_remote_assets():
    pattern = re.compile(r'(src|href)\s*=\s*"https?://|@import\s+url\(\s*["\']?https?://')
    for path in FRONT_END:
        assert not pattern.search(path.read_text(encoding="utf-8")), path


def test_every_static_file_is_packaged():
    config = tomllib.loads((GUI / "pyproject.toml").read_text(encoding="utf-8"))
    globs = config["tool"]["setuptools"]["package-data"]["lappato_mcb_gui"]
    package = STATIC.parent
    for path in STATIC.rglob("*"):
        if path.is_file():
            relative = path.relative_to(package).as_posix()
            assert any(fnmatch(relative, g) and relative.count("/") == g.count("/") for g in globs), relative


# ******************************************************************************
# ** INDEPENDENCE OF THE LIBRARY
# ******************************************************************************

BLOCK_GUI = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "lappato_mcb_gui" or name.startswith("lappato_mcb_gui."):
            raise ImportError("GUI removed")
sys.meta_path.insert(0, Block())
import asyncio, lappato_mcb
from lappato_mcb.operations import OperationContext, invoke
out = asyncio.run(invoke("list_manifests", OperationContext.local()))
assert len(out["manifests"]) == 35
assert not any(m.startswith("lappato_mcb_gui") for m in sys.modules)
print("ok")
"""


def test_library_runs_with_the_gui_unavailable():
    done = subprocess.run([sys.executable, "-c", BLOCK_GUI], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"
