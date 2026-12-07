# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/support.py
# ║ FUNCTION  Helpers shared by the test suite: repository paths, loading of
# ║           example scripts as modules, and offline auditor fixtures.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

# ******************************************************************************
# ** PATHS
# ******************************************************************************
REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "examples"
GOLD_DIR = REPO_ROOT / "docs" / "gold_sets"


# ******************************************************************************
# ** EXAMPLE SCRIPTS
# ** The examples are not a package; tests import them by file path. The
# ** script's own folder goes on sys.path, as when Python runs it directly.
# ******************************************************************************
def load_example(relative: str) -> ModuleType:
    """Import ``examples/<relative>`` as a module.

    Args:
        relative: Path below ``examples/``, e.g. ``"benchmarks/recall/measure_recall.py"``.

    Returns:
        The executed module.
    """
    path = EXAMPLES / relative
    folder = str(path.parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    name = "_example_" + path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ******************************************************************************
# ** FAKE SOURCE BACKEND
# ** A Gateway that answers from a dict instead of the network, so engine and
# ** scheduler tests are deterministic and offline.
# ******************************************************************************
class FakeGateway:
    """In-memory :class:`lappato_mcb.sources.gateway.Gateway`.

    Args:
        answers: ``(source, query) -> hits``; missing keys answer with no hits.
        errors: ``(source, query)`` pairs that fail.
        lanes: Source -> lane name (default: one lane per source).
        delays: Source -> seconds between two requests of a lane.
    """

    offline = False

    def __init__(self, answers=None, *, errors=(), lanes=None, delays=None):
        self.answers = dict(answers or {})
        self.errors = set(errors)
        self.lanes = dict(lanes or {})
        self.delays = dict(delays or {})
        self.calls: list[tuple[str, str]] = []

    def lane(self, source: str) -> str:
        return self.lanes.get(source, source)

    def delay(self, source: str) -> float:
        return self.delays.get(source, 0.0)

    async def fetch(self, source: str, query: str, max_results: int):
        from lappato_mcb.sources.gateway import FetchOutcome

        self.calls.append((source, query))
        if (source, query) in self.errors:
            return FetchOutcome(source, query, [], "RuntimeError: scripted failure", 1, 0.0)
        hits = [dict(h) for h in self.answers.get((source, query), [])][:max_results]
        return FetchOutcome(source, query, hits, "", 1, 0.0)


def simple_manifest(queries=("calibration probabilistic classifier",), evidence="calibration.csv"):
    """One-weakness manifest that fires when ``evidence`` exists."""
    return [{
        "id": "low_calibration",
        "title": "Poor calibration",
        "evidence": evidence,
        "evidence_check": lambda p: p.exists(),
        "evidence_summary": lambda p: {"mean_brier": 0.18},
        "severity": lambda p: "high",
        "queries": list(queries),
        "transplant": "Add isotonic calibration.",
    }]
