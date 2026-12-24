# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/operations/catalog/models.py
# ║ FUNCTION  Optional embedding models: list them, download one on request
# ║           (verified against pinned SHA-256), check or remove an installed
# ║           one, and compare texts with the model in use.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from typing import Annotated, Any

from ... import semantic
from ...foundation.concurrency import offload
from ...foundation.errors import InvalidArgumentError
from ..context import OperationContext
from ..registry import Choices, operation

# ******************************************************************************
# ** MODEL MANAGEMENT
# ******************************************************************************
ModelName = Annotated[str, Choices(lambda: list(semantic.MODELS))]


@operation(category="models", title="List embedding models", read_only=True)
async def list_models(ctx: OperationContext) -> dict[str, Any]:
    """List the optional embedding models, which are installed, and which one is in use.

    The models are small static embedding tables (2 to 32 million
    parameters, MIT licence) read with the standard library. With one
    installed, audits and searches can gate papers by meaning instead of
    shared words, rerank them, and search the local corpus by similarity.
    Nothing is downloaded until ``download_model`` is called.

    Returns:
        ``{"models_dir", "configured", "active", "problem", "models"}``; each
        model has ``name``, ``repo``, ``revision``, ``dim``, ``parameters``,
        ``license``, ``description``, ``download_bytes``, ``weights_sha256``,
        ``installed`` and ``path``.
    """
    return await offload(semantic.model_status, ctx.settings)


@operation(category="models", title="Download an embedding model", read_only=False, open_world=True,
           idempotent=True, examples=({"model": "potion-base-8M"},))
async def download_model(ctx: OperationContext, model: ModelName = "potion-base-8M",
                         force: bool = False) -> dict[str, Any]:
    """Download one embedding model from Hugging Face at its pinned revision and verify it.

    Every file is checked against the SHA-256 and size recorded in the
    registry before any is moved into place; when one does not match,
    nothing is changed (an installed copy stays as it was). The model goes to ``[semantic] models_dir`` (outside any
    project). With ``[semantic] model = "auto"`` (default) the first
    installed model is used from the next audit or search on.

    Args:
        model: Model name (see list_models).
        force: Download again even when already installed.

    Returns:
        ``{"name", "path", "downloaded", "bytes", "files"}``; ``downloaded``
        is false when the model was already installed.
    """
    return await offload(semantic.download_model, model, ctx.settings, force=force)


@operation(category="models", title="Verify an embedding model", read_only=True,
           examples=({"model": "potion-base-8M"},))
async def verify_model(ctx: OperationContext, model: ModelName = "potion-base-8M") -> dict[str, Any]:
    """Recompute the SHA-256 of every file of an installed model.

    Args:
        model: Model name.

    Returns:
        ``{"name", "path", "ok", "files"}``; each file is ``ok``,
        ``missing`` or ``mismatch``.
    """
    semantic.get_spec(model)
    return await offload(semantic.verify_model, model, ctx.settings)


@operation(category="models", title="Remove an embedding model", read_only=False, idempotent=True,
           examples=({"model": "potion-base-2M"},))
async def remove_model(ctx: OperationContext, model: ModelName) -> dict[str, Any]:
    """Delete an installed embedding model from ``[semantic] models_dir``.

    Args:
        model: Model name.

    Returns:
        ``{"name", "path", "removed"}``.
    """
    semantic.get_spec(model)
    return await offload(semantic.remove_model, model, ctx.settings)


# ******************************************************************************
# ** SIMILARITY
# ******************************************************************************
@operation(category="models", title="Compare texts by meaning", read_only=True,
           examples=({"query": "probability calibration of classifiers",
                      "texts": ["Reliability diagrams for neural network confidence",
                                "Soil erosion in alpine meadows"]},))
async def semantic_similarity(ctx: OperationContext, query: str, texts: list[str],
                              model: str = "active") -> dict[str, Any]:
    """Cosine similarity between a query and each text with an installed embedding model.

    Args:
        query: Reference text.
        texts: Texts to compare with it (at most 1,000).
        model: ``active`` (the model the configuration selects) or the name
            of an installed model.

    Returns:
        ``{"model", "similarities"}``; one value in [-1, 1] per text, in order.
    """
    if not query.strip():
        raise InvalidArgumentError("query must be a non-empty string")
    if len(texts) > 1000:
        raise InvalidArgumentError(f"at most 1000 texts, got {len(texts)}")

    def compute() -> dict[str, Any]:
        if model == "active":
            scorer = semantic.active_scorer(ctx.settings)
            if scorer is None:
                raise InvalidArgumentError(
                    "no embedding model is installed",
                    hint="Run download_model (e.g. potion-base-8M) first.")
        else:
            semantic.get_spec(model)
            scorer = semantic.SemanticScorer(semantic.load_embedder(model, ctx.settings))
        return {"model": scorer.model,
                "similarities": [scorer.similarity([query], {"title": t}) for t in texts]}

    return await offload(compute)
