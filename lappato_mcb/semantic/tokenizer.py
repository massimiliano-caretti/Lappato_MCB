# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/semantic/tokenizer.py
# ║ FUNCTION  BERT WordPiece tokenizer read from a Hugging Face tokenizer.json
# ║           (standard library only): BertNormalizer, BertPreTokenizer and
# ║           greedy longest-match WordPiece, as used by the static embedding
# ║           models this package loads.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json
import string
import unicodedata
from pathlib import Path

from ..foundation.errors import ConfigurationError

_ASCII_PUNCTUATION = frozenset(string.punctuation)


# ******************************************************************************
# ** CHARACTER CLASSES
# ** Same definitions as the Hugging Face `tokenizers` BERT components.
# ******************************************************************************
def _is_whitespace(ch: str) -> bool:
    return ch in " \t\n\r" or unicodedata.category(ch) == "Zs"


def _is_control(ch: str) -> bool:
    if ch in "\t\n\r":
        return False
    return unicodedata.category(ch).startswith("C")


def _is_punctuation(ch: str) -> bool:
    return ch in _ASCII_PUNCTUATION or unicodedata.category(ch).startswith("P")


def _is_cjk(cp: int) -> bool:
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x2A6DF
            or 0x2A700 <= cp <= 0x2B73F or 0x2B740 <= cp <= 0x2B81F or 0x2B820 <= cp <= 0x2CEAF
            or 0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F)


# ******************************************************************************
# ** TOKENIZER
# ******************************************************************************
class WordPieceTokenizer:
    """Tokenizer of a ``tokenizer.json`` whose model is WordPiece.

    Args:
        vocab: Token -> id.
        unk_token: Token of unknown words.
        prefix: Prefix of word continuations (``##``).
        max_chars: Longer words become ``unk_token``.
        lowercase: Lower-case the text (BertNormalizer).
        strip_accents: Remove combining marks after NFD (defaults to ``lowercase``).
        clean_text: Drop control characters and map whitespace to spaces.
        chinese_chars: Surround CJK ideographs with spaces.
    """

    def __init__(self, vocab: dict[str, int], *, unk_token: str = "[UNK]", prefix: str = "##",
                 max_chars: int = 100, lowercase: bool = True, strip_accents: bool | None = None,
                 clean_text: bool = True, chinese_chars: bool = True):
        self.vocab = vocab
        self.unk_token = unk_token
        self.unk_id = vocab.get(unk_token)
        self._prefix = prefix
        self._max_chars = max_chars
        self._lowercase = lowercase
        self._strip = lowercase if strip_accents is None else strip_accents
        self._clean = clean_text
        self._cjk = chinese_chars

    @classmethod
    def from_file(cls, path: str | Path) -> WordPieceTokenizer:
        """Read a Hugging Face ``tokenizer.json`` with a WordPiece model.

        Raises:
            ConfigurationError: The file is not a WordPiece/BERT tokenizer.
        """
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model = data.get("model") or {}
        if model.get("type") != "WordPiece":
            raise ConfigurationError(
                f"{path}: tokenizer model {model.get('type')!r} is not supported",
                hint="Only WordPiece tokenizers (BERT family) are read without extra libraries.")
        normalizer = data.get("normalizer") or {}
        if normalizer and normalizer.get("type") != "BertNormalizer":
            raise ConfigurationError(f"{path}: normalizer {normalizer.get('type')!r} is not supported")
        pre = (data.get("pre_tokenizer") or {}).get("type")
        if pre not in (None, "BertPreTokenizer"):
            raise ConfigurationError(f"{path}: pre-tokenizer {pre!r} is not supported")
        return cls(
            dict(model["vocab"]),
            unk_token=model.get("unk_token", "[UNK]"),
            prefix=model.get("continuing_subword_prefix", "##"),
            max_chars=int(model.get("max_input_chars_per_word", 100)),
            lowercase=bool(normalizer.get("lowercase", True)),
            strip_accents=normalizer.get("strip_accents"),
            clean_text=bool(normalizer.get("clean_text", True)),
            chinese_chars=bool(normalizer.get("handle_chinese_chars", True)),
        )

    def normalise(self, text: str) -> str:
        """BertNormalizer: clean, pad CJK, strip accents, lower-case (in that order)."""
        if self._clean:
            text = "".join(
                " " if _is_whitespace(ch) else ch
                for ch in text if not (ch == "\x00" or ch == "\ufffd" or _is_control(ch))
            )
        if self._cjk:
            text = "".join(f" {ch} " if _is_cjk(ord(ch)) else ch for ch in text)
        if self._strip:
            text = "".join(ch for ch in unicodedata.normalize("NFD", text)
                           if unicodedata.category(ch) != "Mn")
        if self._lowercase:
            text = text.lower()
        return text

    @staticmethod
    def pre_tokenise(text: str) -> list[str]:
        """BertPreTokenizer: split on whitespace, isolate every punctuation character."""
        words: list[str] = []
        current: list[str] = []
        for ch in text:
            if _is_whitespace(ch):
                if current:
                    words.append("".join(current))
                    current = []
            elif _is_punctuation(ch):
                if current:
                    words.append("".join(current))
                    current = []
                words.append(ch)
            else:
                current.append(ch)
        if current:
            words.append("".join(current))
        return words

    def word_ids(self, word: str) -> list[int]:
        """Greedy longest-match-first WordPiece ids of one word."""
        if len(word) > self._max_chars:
            return [self.unk_id] if self.unk_id is not None else []
        ids: list[int] = []
        start = 0
        while start < len(word):
            end = len(word)
            found = None
            while start < end:
                piece = word[start:end] if start == 0 else self._prefix + word[start:end]
                found = self.vocab.get(piece)
                if found is not None:
                    break
                end -= 1
            if found is None:
                return [self.unk_id] if self.unk_id is not None else []
            ids.append(found)
            start = end
        return ids

    def encode(self, text: str) -> list[int]:
        """Token ids of ``text`` without special tokens."""
        out: list[int] = []
        for word in self.pre_tokenise(self.normalise(text or "")):
            out.extend(self.word_ids(word))
        return out


__all__ = ["WordPieceTokenizer"]
