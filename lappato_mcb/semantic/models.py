# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/semantic/models.py
# ║ FUNCTION  Registry of the optional embedding models (pinned revision,
# ║           SHA-256 and size of every file), their download on request
# ║           (streamed, verified, installed atomically), status, removal and
# ║           loading. Nothing is downloaded implicitly.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..foundation.errors import ConfigurationError, InvalidArgumentError, SourceError
from ..foundation.settings import Settings, get_settings
from ..foundation.version import __version__
from .static import StaticEmbedder

MANIFEST_NAME = "lappato_model.json"
_CHUNK = 1 << 20


# ******************************************************************************
# ** REGISTRY
# ** Model2Vec static models of the Minish Lab (MIT licence), distilled from
# ** BAAI/bge-base-en-v1.5. Revisions are pinned; the hashes were computed on
# ** 2026-12-24 and match the SHA-256 Hugging Face reports (X-Linked-Etag) for
# ** the weights. The standard-library reader reproduces the reference
# ** implementation (model2vec 0.13.0) on 145 texts: identical token ids,
# ** largest difference between embeddings below 1e-6.
# ******************************************************************************
@dataclass(frozen=True)
class ModelFile:
    """One file of a model: name, SHA-256 and size in bytes."""

    name: str
    sha256: str
    size: int


@dataclass(frozen=True)
class ModelSpec:
    """A downloadable embedding model.

    Attributes:
        name: Name used in the configuration (``[semantic] model``).
        repo: Hugging Face repository.
        revision: Pinned commit.
        dim: Embedding dimension.
        parameters: Number of parameters (vocabulary x dimension).
        license: Licence of the weights.
        description: What the model is for.
        files: Files to download, with their checksums.
    """

    name: str
    repo: str
    revision: str
    dim: int
    parameters: int
    license: str
    description: str
    files: tuple[ModelFile, ...]

    @property
    def size(self) -> int:
        """Bytes to download."""
        return sum(f.size for f in self.files)

    @property
    def weights_sha256(self) -> str:
        """SHA-256 of the embedding table, recorded in every card."""
        return next(f.sha256 for f in self.files if f.name == "model.safetensors")

    def url(self, file: ModelFile) -> str:
        """Download URL of ``file`` at the pinned revision."""
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{file.name}"

    def describe(self) -> dict[str, Any]:
        """JSON-serialisable description."""
        return {
            "name": self.name, "repo": self.repo, "revision": self.revision, "dim": self.dim,
            "parameters": self.parameters, "license": self.license, "description": self.description,
            "download_bytes": self.size, "weights_sha256": self.weights_sha256,
            "source": f"https://huggingface.co/{self.repo}/tree/{self.revision}",
        }


_BGE_TOKENIZER = ModelFile("tokenizer.json", "e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50", 683666)

MODELS: dict[str, ModelSpec] = {
    "potion-base-8M": ModelSpec(
        "potion-base-8M", "minishlab/potion-base-8M", "bf8b056651a2c21b8d2565580b8569da283cab23",
        256, 29528 * 256, "MIT",
        "General-purpose English static embeddings, 256 dimensions; the recommended model.",
        (ModelFile("config.json", "2a6ac0e9aaa356a68a5688070db78fc3a464fefe85d2f06a1905ce3718687553", 202),
         _BGE_TOKENIZER,
         ModelFile("model.safetensors", "f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2",
                   30236760))),
    "potion-retrieval-32M": ModelSpec(
        "potion-retrieval-32M", "minishlab/potion-retrieval-32M", "6fc8051fab2a1e0ee76689cf08c853792ac285e7",
        512, 63091 * 512, "MIT",
        "English static embeddings tuned for retrieval, 512 dimensions; larger and about twice as slow.",
        (ModelFile("config.json", "63c00d90824c832c04ec1d02b6a983fb90489bf049f29fbff15ba481b8a432ee", 202),
         ModelFile("tokenizer.json", "7d75cbc54318138807c401b0f0c9721117c628b39de8e8e0edb6cb17e0ee7d18", 1493150),
         ModelFile("model.safetensors", "07609e5bd33aad37900b3fd62f4ec96f6daec88ca4d46b9d8b928bfababf6ea0",
                   129210456))),
    "potion-base-2M": ModelSpec(
        "potion-base-2M", "minishlab/potion-base-2M", "389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da",
        64, 29528 * 64, "MIT",
        "Smallest general-purpose English static embeddings, 64 dimensions.",
        (ModelFile("config.json", "b2a89173391ca774c2d7323090a993a9a1553faa5b40eb37bb7cec6685fbea47", 200),
         _BGE_TOKENIZER,
         ModelFile("model.safetensors", "f95ffde02ad06f63ae38eb9d400038cd5ccaf8411ec3cb650c6025113f96cbb8",
                   7559256))),
}
"""Known models, in the order ``[semantic] model = "auto"`` tries them."""


def get_spec(name: str) -> ModelSpec:
    """Registry entry of ``name``.

    Raises:
        InvalidArgumentError: Unknown model.
    """
    spec = MODELS.get(name)
    if spec is None:
        raise InvalidArgumentError(f"unknown model {name!r}", hint=f"Known models: {list(MODELS)}.",
                                   details={"known": list(MODELS)})
    return spec


# ******************************************************************************
# ** LOCATIONS AND STATUS
# ******************************************************************************
def models_dir(settings: Settings | None = None) -> Path:
    """Folder that holds the installed models.

    ``[semantic] models_dir`` when set, else ``$XDG_CACHE_HOME/lappato_mcb/models``,
    else ``~/.cache/lappato_mcb/models``.
    """
    s = settings or get_settings()
    if s.semantic.models_dir:
        return Path(s.semantic.models_dir).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "lappato_mcb" / "models"


def model_path(name: str, settings: Settings | None = None) -> Path:
    """Folder of one installed model."""
    return models_dir(settings) / get_spec(name).name


def is_installed(name: str, settings: Settings | None = None) -> bool:
    """True when every file of ``name`` is present with its expected size."""
    spec = get_spec(name)
    folder = model_path(name, settings)
    if not (folder / MANIFEST_NAME).is_file():
        return False
    return all((folder / f.name).is_file() and (folder / f.name).stat().st_size == f.size for f in spec.files)


def installed_models(settings: Settings | None = None) -> list[str]:
    """Installed models, in registry order."""
    return [name for name in MODELS if is_installed(name, settings)]


def resolve_model(settings: Settings | None = None) -> str | None:
    """Model the configuration asks for, if it is installed.

    ``[semantic] model``: ``""`` -> None; ``"auto"`` -> the first installed
    model in registry order, else None; a name -> that model.

    Raises:
        ConfigurationError: A named model is unknown or not installed.
    """
    s = settings or get_settings()
    wanted = s.semantic.model.strip()
    if not wanted:
        return None
    if wanted == "auto":
        found = installed_models(s)
        return found[0] if found else None
    if wanted not in MODELS:
        raise ConfigurationError(f"semantic.model = {wanted!r} is not a known model",
                                 hint=f"Use one of {list(MODELS)}, 'auto' or ''.")
    if not is_installed(wanted, s):
        raise ConfigurationError(
            f"semantic.model = {wanted!r} is not installed in {models_dir(s)}",
            hint=f"Run `lappato-mcb download-model --model {wanted}`, or set semantic.model = 'auto'.")
    return wanted


def model_status(settings: Settings | None = None) -> dict[str, Any]:
    """Registry, installation state and the model in use."""
    s = settings or get_settings()
    try:
        active, problem = resolve_model(s), ""
    except ConfigurationError as exc:
        active, problem = None, str(exc)
    return {
        "models_dir": str(models_dir(s)),
        "configured": s.semantic.model,
        "active": active,
        "problem": problem,
        "models": [{**spec.describe(), "installed": is_installed(name, s),
                    "path": str(model_path(name, s))} for name, spec in MODELS.items()],
    }


# ******************************************************************************
# ** DOWNLOAD
# ** Each file is streamed to a temporary name in the target folder while its
# ** SHA-256 is computed; a wrong size or hash deletes it. Only when every file
# ** is verified are they moved into place, and the manifest is written last, so
# ** a folder without it is never taken for an installed model.
# ******************************************************************************
Opener = Callable[[urllib.request.Request, float], Any]


def _open(request: urllib.request.Request, timeout: float) -> Any:
    return urllib.request.urlopen(request, timeout=timeout)  # noqa: S310 (https URLs of the registry)


def download_model(
    name: str,
    settings: Settings | None = None,
    *,
    force: bool = False,
    opener: Opener = _open,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict[str, Any]:
    """Download, verify and install one model of the registry.

    Args:
        name: Registry name.
        settings: Settings (``[semantic] models_dir``, ``[http]`` identity and timeout).
        force: Download again when already installed.
        opener: ``(request, timeout) -> response`` (tests).
        progress: Called with ``(file name, bytes so far, file size)``.

    Returns:
        ``{"name", "path", "downloaded", "bytes", "files"}``.

    Raises:
        SourceError: A file could not be downloaded or failed verification.
            Nothing is changed then: every file is verified before any is
            moved into place, so an installed model survives a failed
            ``force`` download.
    """
    s = settings or get_settings()
    spec = get_spec(name)
    folder = model_path(name, s)
    if is_installed(name, s) and not force:
        return {"name": name, "path": str(folder), "downloaded": False, "bytes": 0,
                "files": [f.name for f in spec.files]}
    created = not folder.exists()
    folder.mkdir(parents=True, exist_ok=True)
    agent = s.http.user_agent.format(version=__version__)
    fetched: list[tuple[Path, ModelFile]] = []
    try:
        for file in spec.files:
            fetched.append((_fetch_file(spec, file, folder, agent, s.http.timeout_s, opener, progress), file))
    except BaseException:
        for tmp, _ in fetched:
            tmp.unlink(missing_ok=True)
        if created and not any(folder.iterdir()):
            folder.rmdir()
        raise
    (folder / MANIFEST_NAME).unlink(missing_ok=True)
    for tmp, file in fetched:
        tmp.replace(folder / file.name)
    total = sum(file.size for _, file in fetched)
    manifest = {"name": name, "repo": spec.repo, "revision": spec.revision,
                "files": {f.name: f.sha256 for f in spec.files},
                "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "lappato_mcb": __version__}
    (folder / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _forget(folder)
    return {"name": name, "path": str(folder), "downloaded": True, "bytes": total,
            "files": [f.name for f in spec.files]}


def _fetch_file(spec: ModelSpec, file: ModelFile, folder: Path, agent: str, timeout: float,
                opener: Opener, progress: Callable[[str, int, int], None] | None) -> Path:
    """Stream one file to a temporary name in ``folder`` and verify it.

    Returns:
        The verified temporary file.

    Raises:
        SourceError: Download failed, or size or SHA-256 differ (the file is deleted).
    """
    tmp = folder / f".{file.name}.{uuid.uuid4().hex}.partial"
    digest = hashlib.sha256()
    size = 0
    request = urllib.request.Request(spec.url(file), headers={"User-Agent": agent})
    try:
        with opener(request, timeout) as response, tmp.open("xb") as out:
            while chunk := response.read(_CHUNK):
                out.write(chunk)
                digest.update(chunk)
                size += len(chunk)
                if size > file.size:
                    break
                if progress is not None:
                    progress(file.name, size, file.size)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise SourceError(f"cannot download {spec.url(file)}: {exc}",
                          hint="Check the network connection, then run the download again.") from exc
    if size != file.size or digest.hexdigest() != file.sha256:
        tmp.unlink(missing_ok=True)
        raise SourceError(
            f"{file.name} of {spec.name} failed verification (got {size} bytes, sha256 "
            f"{digest.hexdigest()[:16]}...; expected {file.size} bytes, {file.sha256[:16]}...)",
            hint="Nothing was changed; run the download again.")
    return tmp


def verify_model(name: str, settings: Settings | None = None) -> dict[str, Any]:
    """Recompute the SHA-256 of every installed file of ``name``.

    Returns:
        ``{"name", "path", "ok", "files": {file: "ok" | "missing" | "mismatch"}}``.
    """
    spec = get_spec(name)
    folder = model_path(name, settings)
    files: dict[str, str] = {}
    for file in spec.files:
        target = folder / file.name
        if not target.is_file():
            files[file.name] = "missing"
            continue
        digest = hashlib.sha256()
        with target.open("rb") as fh:
            while chunk := fh.read(_CHUNK):
                digest.update(chunk)
        files[file.name] = "ok" if digest.hexdigest() == file.sha256 else "mismatch"
    return {"name": name, "path": str(folder), "ok": all(v == "ok" for v in files.values()), "files": files}


def remove_model(name: str, settings: Settings | None = None) -> dict[str, Any]:
    """Delete the folder of one installed model.

    Returns:
        ``{"name", "path", "removed"}``.
    """
    folder = model_path(name, settings)
    existed = folder.is_dir()
    if existed:
        shutil.rmtree(folder)
    _forget(folder)
    return {"name": name, "path": str(folder), "removed": existed}


# ******************************************************************************
# ** LOADING
# ** One embedder per installed folder and process (reading the table takes
# ** about 0.3 s for potion-base-8M).
# ******************************************************************************
_LOADED: dict[tuple[str, int], StaticEmbedder] = {}
_LOADED_LOCK = threading.Lock()


def load_embedder(name: str, settings: Settings | None = None) -> StaticEmbedder:
    """Embedder of an installed model.

    Raises:
        ConfigurationError: The model is not installed.
    """
    s = settings or get_settings()
    spec = get_spec(name)
    if not is_installed(name, s):
        raise ConfigurationError(f"model {name!r} is not installed in {models_dir(s)}",
                                 hint=f"Run `lappato-mcb download-model --model {name}`.")
    folder = model_path(name, s)
    key = (str(folder), s.semantic.max_tokens)
    with _LOADED_LOCK:
        embedder = _LOADED.get(key)
        if embedder is None:
            embedder = _LOADED[key] = StaticEmbedder.from_directory(
                folder, max_tokens=s.semantic.max_tokens, model_name=spec.name,
                model_version=spec.revision, model_sha=spec.weights_sha256)
        return embedder


def _forget(folder: Path) -> None:
    with _LOADED_LOCK:
        for key in [k for k in _LOADED if k[0] == str(folder)]:
            del _LOADED[key]


__all__ = [
    "MANIFEST_NAME",
    "MODELS",
    "ModelFile",
    "ModelSpec",
    "download_model",
    "get_spec",
    "installed_models",
    "is_installed",
    "load_embedder",
    "model_path",
    "model_status",
    "models_dir",
    "remove_model",
    "resolve_model",
    "verify_model",
]
