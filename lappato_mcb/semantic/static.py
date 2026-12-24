# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/semantic/static.py
# ║ FUNCTION  Static sentence embeddings (the Model2Vec format) computed with
# ║           the standard library: WordPiece token ids -> rows of an embedding
# ║           table read from a safetensors file -> mean -> unit length.
# ║           Cosine similarity of two embeddings is their dot product.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json
import math
import statistics
import struct
import sys
from array import array
from collections.abc import Sequence
from pathlib import Path

from ..foundation.errors import ConfigurationError
from .tokenizer import WordPieceTokenizer

Vector = tuple[float, ...]


# ******************************************************************************
# ** SAFETENSORS
# ** 8-byte little-endian header length, a JSON header, then raw tensors.
# ******************************************************************************
def read_safetensors_matrix(path: str | Path, name: str | None = None) -> tuple[array, int, int]:
    """Read one 2-D float tensor of a safetensors file.

    Args:
        path: The ``.safetensors`` file.
        name: Tensor name; the only tensor of the file when omitted.

    Returns:
        ``(values, rows, columns)``; ``values`` is a flat ``array('f')``.

    Raises:
        ConfigurationError: Missing tensor, unsupported dtype or a malformed file.
    """
    data = Path(path).read_bytes()
    if len(data) < 8:
        raise ConfigurationError(f"{path}: not a safetensors file")
    (size,) = struct.unpack("<Q", data[:8])
    try:
        header = json.loads(data[8:8 + size])
    except (ValueError, UnicodeDecodeError) as exc:
        raise ConfigurationError(f"{path}: malformed safetensors header") from exc
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    if name is None:
        if len(tensors) != 1:
            raise ConfigurationError(f"{path}: expected one tensor, found {sorted(tensors)}")
        name = next(iter(tensors))
    spec = tensors.get(name)
    if spec is None or len(spec.get("shape", ())) != 2:
        raise ConfigurationError(f"{path}: no 2-D tensor named {name!r}")
    rows, cols = (int(x) for x in spec["shape"])
    start, end = (8 + size + int(x) for x in spec["data_offsets"])
    raw = data[start:end]
    dtype = spec.get("dtype")
    values = array("f")
    if dtype == "F32":
        values.frombytes(raw)
        if sys.byteorder == "big":
            values.byteswap()
    elif dtype == "F16":
        values.extend(struct.unpack(f"<{len(raw) // 2}e", raw))
    else:
        raise ConfigurationError(f"{path}: tensor dtype {dtype!r} is not supported (F32, F16)")
    if len(values) != rows * cols:
        raise ConfigurationError(f"{path}: tensor {name!r} has {len(values)} values, expected {rows * cols}")
    return values, rows, cols


# ******************************************************************************
# ** EMBEDDER
# ******************************************************************************
class StaticEmbedder:
    """Mean of token embeddings, scaled to unit length.

    As in the reference Model2Vec implementation, a text is first cut to
    ``max_tokens`` times the median token length (characters), then to
    ``max_tokens`` tokens, and unknown tokens are skipped. A text
    without known tokens gets the zero vector (similarity 0 with everything).

    Args:
        tokenizer: WordPiece tokenizer of the model.
        table: Flat embedding table, ``rows * dim`` values.
        dim: Embedding dimension.
        normalize: Scale each embedding to unit length.
        max_tokens: Tokens kept per text.
        model_name, model_version, model_sha: Identification copied into cards.
    """

    def __init__(self, tokenizer: WordPieceTokenizer, table: array, dim: int, *,
                 normalize: bool = True, max_tokens: int = 512,
                 model_name: str = "", model_version: str = "", model_sha: str = ""):
        self._tokenizer = tokenizer
        self._table = table
        self.dim = dim
        self._normalize = normalize
        self._max_tokens = max_tokens
        self._max_chars = max_tokens * int(statistics.median(len(t) for t in tokenizer.vocab))
        self.model_name = model_name
        self.model_version = model_version
        self.model_sha = model_sha

    @classmethod
    def from_directory(cls, directory: str | Path, *, max_tokens: int = 512, model_name: str = "",
                       model_version: str = "", model_sha: str = "") -> StaticEmbedder:
        """Load ``config.json``, ``tokenizer.json`` and ``model.safetensors`` of a folder."""
        folder = Path(directory)
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        tokenizer = WordPieceTokenizer.from_file(folder / "tokenizer.json")
        table, rows, dim = read_safetensors_matrix(folder / "model.safetensors")
        if rows != len(tokenizer.vocab):
            raise ConfigurationError(
                f"{folder}: {rows} embedding rows for {len(tokenizer.vocab)} vocabulary entries")
        return cls(tokenizer, table, dim, normalize=bool(config.get("normalize", True)),
                   max_tokens=max_tokens, model_name=model_name or folder.name,
                   model_version=model_version, model_sha=model_sha)

    def token_ids(self, text: str) -> list[int]:
        """Ids used for ``text``: truncated to ``max_tokens``, then unknown tokens removed."""
        unk = self._tokenizer.unk_id
        ids = self._tokenizer.encode((text or "")[: self._max_chars])[: self._max_tokens]
        return [i for i in ids if i != unk]

    def embed_one(self, text: str) -> Vector:
        """Embedding of one text."""
        ids = self.token_ids(text)
        dim, table = self.dim, self._table
        if not ids:
            return (0.0,) * dim
        total = [0.0] * dim
        for i in ids:
            row = table[i * dim:(i + 1) * dim]
            total = [a + b for a, b in zip(total, row)]
        n = len(ids)
        mean = [v / n for v in total]
        if self._normalize:
            norm = math.sqrt(sum(v * v for v in mean)) + 1e-32
            mean = [v / norm for v in mean]
        return tuple(mean)

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        """Embeddings of several texts, in order."""
        return [self.embed_one(t) for t in texts]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity; 0 when either vector is zero."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


__all__ = ["StaticEmbedder", "Vector", "cosine", "read_safetensors_matrix"]
