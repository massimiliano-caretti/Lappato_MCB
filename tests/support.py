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


# ******************************************************************************
# ** TINY EMBEDDING MODEL
# ** A WordPiece vocabulary of a few words and 3-dimensional vectors: axis 0 is
# ** "classifier calibration", axis 1 "soil science", axis 2 filler. Written to
# ** disk in the Model2Vec layout and registered under a test-only name, so
# ** semantic features run without any download.
# ******************************************************************************
TINY_VECTORS = {
    "[PAD]": (0.0, 0.0, 0.0), "[UNK]": (0.0, 0.0, 1.0), "[CLS]": (0.0, 0.0, 1.0), "[SEP]": (0.0, 0.0, 1.0),
    ".": (0.0, 0.0, 0.1), ",": (0.0, 0.0, 0.1), "-": (0.0, 0.0, 0.1),
    "calibration": (1.0, 0.0, 0.05), "probability": (0.9, 0.1, 0.0), "classifier": (0.8, 0.1, 0.1),
    "##s": (0.0, 0.0, 0.05), "reliability": (0.9, 0.0, 0.1), "diagram": (0.7, 0.0, 0.3),
    "neural": (0.6, 0.1, 0.3), "soil": (0.0, 1.0, 0.0), "erosion": (0.0, 0.9, 0.1),
    "alpine": (0.1, 0.8, 0.1), "meadow": (0.0, 0.9, 0.0), "caf": (0.0, 0.0, 0.5), "##e": (0.0, 0.0, 0.5),
    "the": (0.0, 0.0, 0.2), "of": (0.0, 0.0, 0.2),
}


def write_tiny_model(folder: Path, *, dtype: str = "F32") -> dict[str, bytes]:
    """Write ``config.json``, ``tokenizer.json`` and ``model.safetensors`` into ``folder``."""
    import json
    import struct

    vocab = {token: i for i, token in enumerate(TINY_VECTORS)}
    tokenizer = {
        "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
                  "max_input_chars_per_word": 100, "vocab": vocab},
        "normalizer": {"type": "BertNormalizer", "clean_text": True, "handle_chinese_chars": True,
                       "strip_accents": None, "lowercase": True},
        "pre_tokenizer": {"type": "BertPreTokenizer"},
    }
    values = [v for token in TINY_VECTORS for v in TINY_VECTORS[token]]
    code, size = ("f", 4) if dtype == "F32" else ("e", 2)
    raw = struct.pack(f"<{len(values)}{code}", *values)
    header = json.dumps({"embeddings": {"dtype": dtype, "shape": [len(vocab), 3],
                                        "data_offsets": [0, len(raw)]}}).encode()
    files = {
        "config.json": json.dumps({"model_type": "model2vec", "normalize": True}).encode(),
        "tokenizer.json": json.dumps(tokenizer).encode(),
        "model.safetensors": struct.pack("<Q", len(header)) + header + raw,
    }
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (folder / name).write_bytes(data)
    return files


def tiny_spec(files: dict[str, bytes], name: str = "tiny-test"):
    """Registry entry whose checksums match ``files``."""
    import hashlib

    from lappato_mcb.semantic.models import ModelFile, ModelSpec

    return ModelSpec(name, "tests/tiny", "0" * 40, 3, len(TINY_VECTORS) * 3, "MIT", "test model",
                     tuple(ModelFile(n, hashlib.sha256(d).hexdigest(), len(d)) for n, d in files.items()))


def install_tiny_model(tmp_path: Path, monkeypatch, **overrides):
    """Install the tiny model under ``tmp_path`` and return settings that use it.

    Args:
        tmp_path: Folder for ``[semantic] models_dir``.
        monkeypatch: pytest fixture (the registry entry is removed after the test).
        **overrides: Extra settings sections, e.g. ``screening={"gate": "semantic"}``.
    """
    import json

    from lappato_mcb.foundation.settings import get_settings
    from lappato_mcb.semantic import models as registry

    models_dir = tmp_path / "models"
    files = write_tiny_model(models_dir / "tiny-test")
    spec = tiny_spec(files)
    monkeypatch.setitem(registry.MODELS, spec.name, spec)
    (models_dir / "tiny-test" / registry.MANIFEST_NAME).write_text(json.dumps({"name": spec.name}))
    sections = {"semantic": {"models_dir": str(models_dir), "model": "tiny-test"}}
    for key, value in overrides.items():
        sections.setdefault(key, {}).update(value)
    return get_settings().with_overrides(sections)
