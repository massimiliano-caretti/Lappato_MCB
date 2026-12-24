# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/semantic/__init__.py
# ║ FUNCTION  Optional semantic similarity: static embedding models read with
# ║           the standard library, downloaded only on request, used (when
# ║           enabled) for a semantic relevance gate, reranking and hybrid
# ║           corpus search.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Optional semantic similarity with small static embedding models.

Nothing here downloads anything by itself: :func:`download_model` (CLI
``lappato-mcb download-model``, MCP/GUI operation ``download_model``)
installs a model of :data:`MODELS` into :func:`models_dir`. An installed
model is used only by the features that ask for it: ``[screening] gate =
"semantic"`` or ``"both"``, ``[semantic] rerank``, ``[corpus] ranking =
"hybrid"``, the ``semantic``/``hybrid`` ranks of a search and the
``semantic_similarity`` operation.
"""
from __future__ import annotations

# ******************************************************************************
# ** PUBLIC SURFACE
# ******************************************************************************
from .models import (
    MODELS,
    ModelFile,
    ModelSpec,
    download_model,
    get_spec,
    installed_models,
    is_installed,
    load_embedder,
    model_path,
    model_status,
    models_dir,
    remove_model,
    resolve_model,
    verify_model,
)
from .relevance import (
    EmbeddingReranker,
    SemanticScorer,
    active_scorer,
    gate_mode,
    needs_model,
    paper_text,
    passes_gate,
)
from .static import StaticEmbedder, cosine, read_safetensors_matrix
from .tokenizer import WordPieceTokenizer

__all__ = [
    "MODELS",
    "EmbeddingReranker",
    "ModelFile",
    "ModelSpec",
    "SemanticScorer",
    "StaticEmbedder",
    "WordPieceTokenizer",
    "active_scorer",
    "cosine",
    "download_model",
    "gate_mode",
    "get_spec",
    "installed_models",
    "is_installed",
    "load_embedder",
    "model_path",
    "model_status",
    "models_dir",
    "needs_model",
    "paper_text",
    "passes_gate",
    "read_safetensors_matrix",
    "remove_model",
    "resolve_model",
    "verify_model",
]
