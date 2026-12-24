# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/semantic/test_static_embeddings.py
# ║ FUNCTION  The standard-library reader of static embedding models: BERT
# ║           normalisation, pre-tokenisation and WordPiece, truncation in the
# ║           reference order, safetensors parsing, mean pooling and cosine.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json
import math
import struct

import pytest

from lappato_mcb.foundation.errors import ConfigurationError
from lappato_mcb.semantic import StaticEmbedder, WordPieceTokenizer, cosine, read_safetensors_matrix
from tests.support import TINY_VECTORS, write_tiny_model

IDS = {token: i for i, token in enumerate(TINY_VECTORS)}


@pytest.fixture
def model_dir(tmp_path):
    write_tiny_model(tmp_path / "tiny")
    return tmp_path / "tiny"


@pytest.fixture
def tokenizer(model_dir):
    return WordPieceTokenizer.from_file(model_dir / "tokenizer.json")


# ******************************************************************************
# ** TOKENIZER
# ******************************************************************************


def test_normaliser_cleans_lowercases_and_strips_accents(tokenizer):
    assert tokenizer.normalise("Café\x07\tNAÏVE") == "cafe naive"


def test_normaliser_surrounds_cjk_ideographs_with_spaces(tokenizer):
    assert tokenizer.normalise("模型x") == " 模  型 x"


def test_pre_tokeniser_isolates_every_punctuation_character(tokenizer):
    assert tokenizer.pre_tokenise("brier-score/ECE (0.05)!") == [
        "brier", "-", "score", "/", "ECE", "(", "0", ".", "05", ")", "!"]


def test_wordpiece_takes_the_longest_known_prefix_then_continuations(tokenizer):
    assert tokenizer.word_ids("classifiers") == [IDS["classifier"], IDS["##s"]]
    assert tokenizer.word_ids("cafe") == [IDS["caf"], IDS["##e"]]


def test_unknown_and_overlong_words_become_unk(tokenizer):
    assert tokenizer.word_ids("zebra") == [IDS["[UNK]"]]
    assert tokenizer.word_ids("calibration" * 10) == [IDS["[UNK]"]]


def test_non_wordpiece_tokenizer_is_refused(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps({"model": {"type": "BPE", "vocab": {}}}))
    with pytest.raises(ConfigurationError, match="BPE"):
        WordPieceTokenizer.from_file(path)


# ******************************************************************************
# ** EMBEDDER
# ******************************************************************************


def test_truncation_happens_before_unknown_tokens_are_removed(model_dir):
    embedder = StaticEmbedder.from_directory(model_dir, max_tokens=3)
    # raw ids: soil, [UNK], of, the -> first 3 kept -> [UNK] dropped; "the" never enters
    assert embedder.token_ids("soil x of the") == [IDS["soil"], IDS["of"]]


def test_text_is_first_cut_to_max_tokens_times_median_token_length(model_dir):
    import statistics

    embedder = StaticEmbedder.from_directory(model_dir, max_tokens=2)
    limit = 2 * int(statistics.median(len(t) for t in TINY_VECTORS))
    text = "soil" + " " * (limit - 4) + "meadow"  # "meadow" starts beyond the cut
    assert embedder.token_ids(text) == [IDS["soil"]]


def test_embedding_is_the_unit_length_mean_of_token_vectors(model_dir):
    vector = StaticEmbedder.from_directory(model_dir).embed_one("soil meadow")
    mean = [(a + b) / 2 for a, b in zip(TINY_VECTORS["soil"], TINY_VECTORS["meadow"])]
    norm = math.sqrt(sum(v * v for v in mean))
    assert vector == pytest.approx([v / norm for v in mean], abs=1e-7)


def test_text_without_known_tokens_gets_the_zero_vector(model_dir):
    embedder = StaticEmbedder.from_directory(model_dir)
    assert embedder.embed_one("") == (0.0, 0.0, 0.0)
    assert embedder.embed_one("zebra") == (0.0, 0.0, 0.0)
    assert cosine(embedder.embed_one(""), embedder.embed_one("soil")) == 0.0


def test_similar_meaning_without_shared_words_scores_higher(model_dir):
    embedder = StaticEmbedder.from_directory(model_dir)
    query = embedder.embed_one("probability calibration of classifiers")
    assert cosine(query, embedder.embed_one("reliability diagram")) > 0.9
    assert cosine(query, embedder.embed_one("soil erosion")) < 0.2


# ******************************************************************************
# ** SAFETENSORS
# ******************************************************************************


def test_f16_tables_are_read_like_f32(tmp_path):
    write_tiny_model(tmp_path / "a")
    write_tiny_model(tmp_path / "b", dtype="F16")
    a, rows, cols = read_safetensors_matrix(tmp_path / "a" / "model.safetensors")
    b, _, _ = read_safetensors_matrix(tmp_path / "b" / "model.safetensors")
    assert (rows, cols) == (len(TINY_VECTORS), 3)
    assert list(b) == pytest.approx(list(a), abs=1e-3)


def _safetensors(path, header, raw=b""):
    data = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(data)) + data + raw)


def test_unsupported_dtype_and_ambiguous_files_are_refused(tmp_path):
    path = tmp_path / "m.safetensors"
    _safetensors(path, {"e": {"dtype": "I8", "shape": [1, 1], "data_offsets": [0, 1]}}, b"\x00")
    with pytest.raises(ConfigurationError, match="dtype"):
        read_safetensors_matrix(path)
    _safetensors(path, {"a": {"dtype": "F32", "shape": [1, 1], "data_offsets": [0, 4]},
                        "b": {"dtype": "F32", "shape": [1, 1], "data_offsets": [4, 8]}}, b"\x00" * 8)
    with pytest.raises(ConfigurationError, match="one tensor"):
        read_safetensors_matrix(path)


def test_table_and_vocabulary_must_agree(model_dir):
    vocab = json.loads((model_dir / "tokenizer.json").read_text())
    vocab["model"]["vocab"]["extra"] = len(vocab["model"]["vocab"])
    (model_dir / "tokenizer.json").write_text(json.dumps(vocab))
    with pytest.raises(ConfigurationError, match="embedding rows"):
        StaticEmbedder.from_directory(model_dir)
