# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/semantic/test_models.py
# ║ FUNCTION  The registry of downloadable models: pinned files, download with
# ║           size and SHA-256 checks, failure without side effects, model
# ║           resolution from settings, verification and removal.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import io
import json
import re

import pytest

from lappato_mcb.foundation.errors import ConfigurationError, InvalidArgumentError, SourceError
from lappato_mcb.foundation.settings import get_settings
from lappato_mcb.semantic import models as registry
from tests.support import tiny_spec, write_tiny_model


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    """Registry entry ``tiny-test`` served by a fake opener; nothing installed yet."""
    files = write_tiny_model(tmp_path / "source")
    spec = tiny_spec(files)
    monkeypatch.setitem(registry.MODELS, spec.name, spec)
    settings = get_settings().with_overrides(
        {"semantic": {"models_dir": str(tmp_path / "models"), "model": "auto"}})
    requests: list[str] = []

    def opener(request, timeout):
        requests.append(request.full_url)
        return io.BytesIO(files[request.full_url.rsplit("/", 1)[1]])

    return spec, settings, files, opener, requests


# ******************************************************************************
# ** REGISTRY
# ******************************************************************************


def test_registry_entries_are_pinned_to_a_commit_and_a_checksum():
    assert list(registry.MODELS)[:3] == ["potion-base-8M", "potion-retrieval-32M", "potion-base-2M"]
    for spec in list(registry.MODELS.values())[:3]:
        assert re.fullmatch(r"[0-9a-f]{40}", spec.revision)
        assert spec.license == "MIT"
        assert {f.name for f in spec.files} == {"config.json", "tokenizer.json", "model.safetensors"}
        for file in spec.files:
            assert re.fullmatch(r"[0-9a-f]{64}", file.sha256) and file.size > 0
            assert spec.revision in spec.url(file) and spec.url(file).startswith("https://huggingface.co/")


def test_unknown_model_name_is_an_argument_error():
    with pytest.raises(InvalidArgumentError, match="unknown model"):
        registry.get_spec("bert-large")


# ******************************************************************************
# ** DOWNLOAD
# ******************************************************************************


def test_download_installs_every_file_and_writes_the_manifest_last(tiny):
    spec, settings, files, opener, requests = tiny
    seen: list[tuple[str, int, int]] = []
    result = registry.download_model(spec.name, settings, opener=opener,
                                     progress=lambda *a: seen.append(a))
    assert result["downloaded"] and result["bytes"] == sum(len(d) for d in files.values())
    folder = registry.model_path(spec.name, settings)
    assert sorted(p.name for p in folder.iterdir()) == sorted([*files, registry.MANIFEST_NAME])
    manifest = json.loads((folder / registry.MANIFEST_NAME).read_text())
    assert manifest["revision"] == spec.revision and set(manifest["files"]) == set(files)
    assert registry.is_installed(spec.name, settings)
    assert {name for name, _, _ in seen} == set(files)
    assert len(requests) == 3


def test_second_download_is_skipped_unless_forced(tiny):
    spec, settings, _, opener, requests = tiny
    registry.download_model(spec.name, settings, opener=opener)
    assert registry.download_model(spec.name, settings, opener=opener)["downloaded"] is False
    assert len(requests) == 3
    assert registry.download_model(spec.name, settings, opener=opener, force=True)["downloaded"]
    assert len(requests) == 6


def test_corrupted_file_installs_nothing(tiny):
    spec, settings, files, _, _ = tiny

    def corrupt(request, timeout):
        data = files[request.full_url.rsplit("/", 1)[1]]
        return io.BytesIO(data[:-1] + b"X" if request.full_url.endswith(".safetensors") else data)

    with pytest.raises(SourceError, match="failed verification"):
        registry.download_model(spec.name, settings, opener=corrupt)
    assert not registry.model_path(spec.name, settings).exists()
    assert not registry.is_installed(spec.name, settings)


def test_oversized_and_unreachable_files_raise_source_error(tiny):
    spec, settings, files, _, _ = tiny
    with pytest.raises(SourceError, match="failed verification"):
        registry.download_model(spec.name, settings,
                                opener=lambda r, t: io.BytesIO(files[r.full_url.rsplit("/", 1)[1]] + b"tail"))

    def offline(request, timeout):
        raise OSError("network unreachable")

    with pytest.raises(SourceError, match="network unreachable"):
        registry.download_model(spec.name, settings, opener=offline)


def test_failed_forced_download_keeps_the_installed_model(tiny):
    spec, settings, files, opener, _ = tiny
    registry.download_model(spec.name, settings, opener=opener)

    def broken(request, timeout):
        if request.full_url.endswith(".safetensors"):
            raise OSError("connection reset")
        return io.BytesIO(files[request.full_url.rsplit("/", 1)[1]])

    with pytest.raises(SourceError):
        registry.download_model(spec.name, settings, opener=broken, force=True)
    folder = registry.model_path(spec.name, settings)
    assert registry.is_installed(spec.name, settings)
    assert registry.verify_model(spec.name, settings)["ok"]
    assert not list(folder.glob(".*.partial"))


# ******************************************************************************
# ** RESOLUTION, VERIFICATION, REMOVAL
# ******************************************************************************


def test_resolution_follows_the_configuration(tiny, monkeypatch):
    spec, settings, _, opener, _ = tiny
    monkeypatch.setattr(registry, "MODELS", {spec.name: spec})
    assert registry.resolve_model(settings) is None  # auto, nothing installed
    with pytest.raises(ConfigurationError, match="not installed"):
        registry.resolve_model(settings.with_overrides({"semantic": {"model": spec.name}}))
    with pytest.raises(ConfigurationError, match="not a known model"):
        registry.resolve_model(settings.with_overrides({"semantic": {"model": "nope"}}))
    registry.download_model(spec.name, settings, opener=opener)
    assert registry.resolve_model(settings) == spec.name
    assert registry.resolve_model(settings.with_overrides({"semantic": {"model": ""}})) is None
    status = registry.model_status(settings)
    assert status["active"] == spec.name and status["models"][0]["installed"]


def test_verify_reports_missing_and_changed_files(tiny):
    spec, settings, _, opener, _ = tiny
    registry.download_model(spec.name, settings, opener=opener)
    folder = registry.model_path(spec.name, settings)
    (folder / "config.json").write_text("{}")
    (folder / "tokenizer.json").unlink()
    report = registry.verify_model(spec.name, settings)
    assert report["ok"] is False
    assert report["files"] == {"config.json": "mismatch", "tokenizer.json": "missing", "model.safetensors": "ok"}


def test_remove_deletes_the_folder_and_the_loaded_embedder(tiny):
    spec, settings, _, opener, _ = tiny
    registry.download_model(spec.name, settings, opener=opener)
    first = registry.load_embedder(spec.name, settings)
    assert registry.load_embedder(spec.name, settings) is first
    assert registry.remove_model(spec.name, settings)["removed"] is True
    assert registry.remove_model(spec.name, settings)["removed"] is False
    with pytest.raises(ConfigurationError, match="not installed"):
        registry.load_embedder(spec.name, settings)
