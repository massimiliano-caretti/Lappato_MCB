# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/semantic/relevance.py
# ║ FUNCTION  Semantic relevance of papers for a query with the active model:
# ║           cached embeddings, similarity to one or several query texts, a
# ║           Reranker for the audit cycle, and the model the configuration
# ║           selects (or none).
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

from ..foundation.errors import ConfigurationError
from ..foundation.settings import Settings, get_settings
from .models import load_embedder, resolve_model
from .static import StaticEmbedder, Vector


def paper_text(paper: Mapping[str, Any]) -> str:
    """Text of a paper that is embedded: title and abstract."""
    title = str(paper.get("title") or "").strip()
    abstract = str(paper.get("abstract") or "").strip()
    return f"{title}. {abstract}" if abstract else title


# ******************************************************************************
# ** SCORER
# ******************************************************************************
class SemanticScorer:
    """Cosine similarity between texts and papers, embeddings cached (LRU).

    Args:
        embedder: The model.
        cache_size: Embeddings kept in memory.
    """

    def __init__(self, embedder: StaticEmbedder, cache_size: int = 8192):
        self.embedder = embedder
        self._cache: OrderedDict[str, Vector] = OrderedDict()
        self._size = cache_size
        self._lock = threading.Lock()

    @property
    def model(self) -> dict[str, str]:
        """``model_name``, ``model_version`` and ``model_sha`` of the embedder."""
        e = self.embedder
        return {"model_name": e.model_name, "model_version": e.model_version, "model_sha": e.model_sha}

    def vector(self, text: str) -> Vector:
        """Embedding of ``text`` (cached)."""
        with self._lock:
            found = self._cache.get(text)
            if found is not None:
                self._cache.move_to_end(text)
                return found
        vector = self.embedder.embed_one(text)
        with self._lock:
            self._cache[text] = vector
            while len(self._cache) > self._size:
                self._cache.popitem(last=False)
        return vector

    def similarity(self, texts: Sequence[str], paper: Mapping[str, Any]) -> float:
        """Largest cosine between any of ``texts`` and the paper (unit vectors: dot product)."""
        target = self.vector(paper_text(paper))
        best = 0.0
        for text in texts:
            if text and text.strip():
                best = max(best, sum(a * b for a, b in zip(self.vector(text), target)))
        return round(best, 6)


class EmbeddingReranker:
    """:class:`~lappato_mcb.retrieval.Reranker` scoring papers by similarity to the query."""

    def __init__(self, scorer: SemanticScorer):
        self._scorer = scorer
        self.model_name = scorer.embedder.model_name
        self.model_version = scorer.embedder.model_version
        self.model_sha = scorer.embedder.model_sha

    def score(self, query: str, hits: list[dict]) -> list[float]:
        """One similarity per hit, in order."""
        return [self._scorer.similarity([query], h) for h in hits]


# ******************************************************************************
# ** ACTIVE MODEL
# ** One scorer per model and process, so cached embeddings survive across
# ** cycles, searches and operation calls.
# ******************************************************************************
_SCORERS: dict[tuple[str, str, int], SemanticScorer] = {}
_SCORERS_LOCK = threading.Lock()


def active_scorer(settings: Settings | None = None) -> SemanticScorer | None:
    """Scorer of the model ``[semantic] model`` selects, or None when there is none.

    Raises:
        ConfigurationError: A named model is unknown or not installed.
    """
    s = settings or get_settings()
    name = resolve_model(s)
    if name is None:
        return None
    embedder = load_embedder(name, s)
    key = (name, embedder.model_sha, s.semantic.max_tokens)
    with _SCORERS_LOCK:
        scorer = _SCORERS.get(key)
        if scorer is None or scorer.embedder is not embedder:
            scorer = _SCORERS[key] = SemanticScorer(embedder)
        return scorer


def gate_mode(settings: Settings, scorer: SemanticScorer | None) -> str:
    """Relevance gate in use: ``"lexical"``, ``"semantic"`` or ``"both"``.

    Raises:
        ConfigurationError: A semantic gate without a model.
    """
    mode = settings.screening.gate
    if mode != "lexical" and scorer is None:
        raise ConfigurationError(
            f"screening.gate = {mode!r} needs an installed embedding model",
            hint="Run `lappato-mcb download-model --model potion-base-8M`, or set screening.gate = 'lexical'.")
    return mode


def passes_gate(mode: str, coverage: float, floor: float, similarity: float | None,
                min_similarity: float) -> bool:
    """Whether a paper passes the relevance gate ``mode``."""
    lexical = coverage >= floor
    if mode == "lexical":
        return lexical
    semantic = similarity is not None and similarity >= min_similarity
    return semantic if mode == "semantic" else lexical and semantic


def needs_model(settings: Settings, *, rank: str = "", offline: bool = False) -> bool:
    """Whether the configuration (and a search's ``rank``) uses the embedding model."""
    return (settings.screening.gate != "lexical" or rank in ("semantic", "hybrid")
            or (offline and settings.corpus.ranking == "hybrid"))


__all__ = [
    "EmbeddingReranker",
    "SemanticScorer",
    "active_scorer",
    "gate_mode",
    "needs_model",
    "paper_text",
    "passes_gate",
]
