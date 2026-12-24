# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    examples/benchmarks/semantic/compare_model2vec.py
# ║ FUNCTION  Check the standard-library reader of static embedding models
# ║           against the reference implementation (Model2Vec): same token
# ║           ids and embeddings within float tolerance, on corpus abstracts
# ║           and on edge cases (accents, CJK, punctuation, control
# ║           characters, overlong text); time per text.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Compare lappato_mcb.semantic with Model2Vec on the same model files.

Usage:
    lappato-mcb download-model --model potion-base-8M
    pip install model2vec numpy
    python examples/benchmarks/semantic/compare_model2vec.py --model potion-base-8M \\
        [--corpus checkpoints/corpus.jsonl]

Model2Vec is used only here, never by the library. Both read the folder that
``download-model`` installed, so the comparison isolates the tokenizer and
the pooling. Token ids are compared after Model2Vec's own truncation; the
largest absolute difference between the two embeddings of each text is
reported. On 2026-12-24 (Model2Vec 0.13.0, 132 abstracts and 13 edge cases)
token ids were identical and the largest difference was 6e-7 for
potion-base-8M.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from lappato_mcb.semantic import load_embedder, model_path

EDGE_CASES = ["", "   ", "Café naïve résumé — Ångström façade", "深度学习 calibration 模型", "x" * 150,
              "Brier-score/ECE (≤0.05) vs. AUC=0.93; p<0.001!", "\u200bzero\u00a0width\tand\ncontrol\x07chars",
              "SHAP values & LIME: model-agnostic explanations", " ".join(["calibration reliability diagram"] * 400),
              "Ελληνικά and русский текст", "emoji 🙂 test", "ﬁ ligature and ½ fractions", "UPPER lower MiXeD"]


# ******************************************************************************
# ** COMPARISON
# ******************************************************************************
def texts_from(corpus: Path | None) -> list[str]:
    rows = []
    if corpus is not None and corpus.is_file():
        rows = [json.loads(line) for line in corpus.open(encoding="utf-8") if line.strip()]
    return [f"{r.get('title', '')}. {r.get('abstract', '')}" for r in rows] + EDGE_CASES


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="potion-base-8M")
    parser.add_argument("--corpus", type=Path, default=Path("checkpoints/corpus.jsonl"))
    args = parser.parse_args(argv)
    try:
        from model2vec import StaticModel
    except ImportError:
        print("pip install model2vec numpy (used only by this script)", file=sys.stderr)
        return 2
    texts = texts_from(args.corpus)
    ours = load_embedder(args.model)
    reference = StaticModel.from_pretrained(str(model_path(args.model)), force_download=False)
    started = time.perf_counter()
    mine = [ours.embed_one(t) for t in texts]
    per_text_ms = (time.perf_counter() - started) / len(texts) * 1000
    theirs = reference.encode(texts)
    reference_ids = reference.tokenize(texts)
    id_mismatches = sum(ours.token_ids(t) != list(r) for t, r in zip(texts, reference_ids))
    worst = max(max((abs(a - float(b)) for a, b in zip(m, t)), default=0.0) for m, t in zip(mine, theirs))
    print(json.dumps({"model": args.model, "texts": len(texts), "token_id_mismatches": id_mismatches,
                      "max_abs_difference": worst, "ms_per_text": round(per_text_ms, 2)}, indent=1))
    return 0 if id_mismatches == 0 and worst < 1e-5 else 1


if __name__ == "__main__":
    sys.exit(main())
