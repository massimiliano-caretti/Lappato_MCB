# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/retrieval/fingerprint.py
# ║ FUNCTION  Cross-source near-duplicate detection of paper titles with
# ║           character trigrams and Jaccard similarity (standard library),
# ║           indexed by trigram so a lookup touches only similar titles.
# ╚═════════════════════════════════════════════════════════════════════════════
"""Title fingerprint + Jaccard near-duplicate detection — stdlib only.

Used by LAPPATO_MCB to deduplicate harvested papers ACROSS sources.
The original dedup key was the source-native id (arXiv URL, OpenAlex id),
so a paper indexed by both arXiv and OpenAlex with different ids passed
through twice. Here we lift the dedup to the level of the title: two
titles whose normalised character-trigram sets have Jaccard >= TAU are
treated as the same paper.

The choice of trigram + Jaccard (vs. token-bag + cosine, or a learned
embedding) is dictated by LAPPATO_MCB's stdlib-only constraint and by a
practical observation: paper titles in arXiv vs OpenAlex differ mostly
by punctuation, capitalisation, sub-title separators ("X: Y" vs "X-Y"),
and trailing dataset-version annotations. Character trigrams are robust
to all of those without a vocabulary or a tokeniser.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from itertools import chain

from ..foundation.settings import get_settings

# The "same paper" threshold lives in [dedup] jaccard_tau (default 0.80, tuned
# on arXiv/OpenAlex cross-listings whose titles differ in punctuation and case).

# ******************************************************************************
# ** TITLE FINGERPRINTS
# ** Normalisation, character trigrams, Jaccard similarity.
# ******************************************************************************
_NON_ALNUM_RE = re.compile(r"[^a-z0-9 ]+")
_WHITESPACE_RE = re.compile(r"\s+")


def normalise_title(raw: str) -> str:
    """Lowercase + strip punctuation + collapse whitespace + strip accents.

    Cheap, deterministic, locale-independent. Empty input maps to "".
    """
    if not raw:
        return ""
    nfkd = unicodedata.normalize("NFKD", raw)
    ascii_only = "".join(c for c in nfkd if not unicodedata.combining(c))
    lowered = ascii_only.lower()
    cleaned = _NON_ALNUM_RE.sub(" ", lowered)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def trigrams(text: str) -> set[str]:
    """Set of character trigrams of the normalised text.

    Strings shorter than 3 characters are returned as a singleton set
    containing the (left-padded) string itself, so they remain
    comparable with longer titles via Jaccard.
    """
    norm = normalise_title(text)
    if len(norm) < 3:
        return {norm.ljust(3)} if norm else set()
    return {norm[i : i + 3] for i in range(len(norm) - 2)}


def jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity of two sets. Empty/empty -> 0.0."""
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    union = len(a) + len(b) - inter
    return inter / union


# ******************************************************************************
# ** NEAR-DUPLICATE DETECTION
# ******************************************************************************
class TitleDeduper:
    """Streaming near-duplicate detector for harvested paper titles.

    Holds an incrementally-built corpus of trigram fingerprints and,
    for each candidate title, returns True if a near-duplicate is
    already present (Jaccard >= tau). Add the candidate's fingerprint
    to the corpus when calling `seen_or_register`.

    An inverted index (trigram -> titles containing it) restricts the
    comparison to titles sharing at least one trigram; every other
    title has Jaccard 0. Overlaps are counted from the posting lists
    and candidates are visited by decreasing overlap until the bound
    ``Jaccard <= overlap / |query|`` rules the rest out, so the result
    (best similarity, first best match) is identical to a linear scan
    of the corpus.
    """

    def __init__(self, tau: float | None = None):
        self._tau = float(get_settings().dedup.jaccard_tau if tau is None else tau)
        self._titles: list[str] = []
        self._fingerprints: list[frozenset[str]] = []
        self._postings: dict[str, list[int]] = {}
        self._duplicates_blocked = 0
        self._unique_kept = 0

    def _best_exact(self, fp: set[str]) -> tuple[float, int]:
        """Best Jaccard against the corpus and the first title reaching it."""
        postings = self._postings
        overlap = Counter(chain.from_iterable(postings[g] for g in fp if g in postings))
        size, fps = len(fp), self._fingerprints
        best_sim, best_index = 0.0, -1
        # Jaccard <= overlap / |fp| because the union is at least |fp|: once
        # candidates (visited by decreasing overlap) fall below that bound
        # they cannot reach, nor tie, the best similarity found so far.
        for index, inter in overlap.most_common():
            if inter < best_sim * size:
                break
            sim = inter / (size + len(fps[index]) - inter)
            if sim > best_sim or (sim == best_sim and index < best_index):
                best_sim, best_index = sim, index
        return best_sim, best_index

    def _best(self, fp: set[str]) -> tuple[float, int]:
        return self._best_exact(fp) if self._fingerprints else (0.0, -1)

    def is_near_duplicate(self, title: str) -> tuple[bool, float, str]:
        """Return (is_dup, best_similarity, matched_title).

        Pure query — does not mutate the corpus. Use
        ``seen_or_register`` to combine query and registration.
        """
        fp = trigrams(title)
        if not fp:
            return (False, 0.0, "")
        sim, index = self._best(fp)
        return (sim >= self._tau, sim, self._titles[index] if index >= 0 else "")

    def seen_or_register(self, title: str) -> tuple[bool, float, str]:
        """Query + register in one shot.

        If the title is a near-duplicate of something already in the
        corpus, returns (True, sim, matched_title) WITHOUT registering.
        Otherwise registers the title and returns (False, sim, "").
        """
        fp = trigrams(title)
        if not fp:
            return (False, 0.0, "")
        sim, index = self._best(fp)
        if sim >= self._tau:
            self._duplicates_blocked += 1
            return (True, sim, self._titles[index])
        position = len(self._titles)
        self._titles.append(title)
        self._fingerprints.append(frozenset(fp))
        for gram in fp:
            self._postings.setdefault(gram, []).append(position)
        self._unique_kept += 1
        return (False, sim, "")

    @property
    def stats(self) -> dict[str, int | float]:
        seen_total = self._unique_kept + self._duplicates_blocked
        rate = (self._duplicates_blocked / seen_total) if seen_total else 0.0
        return {
            "unique_kept": self._unique_kept,
            "duplicates_blocked": self._duplicates_blocked,
            "dedup_rate": rate,
            "tau": self._tau,
        }


__all__ = [
    "normalise_title",
    "trigrams",
    "jaccard",
    "TitleDeduper",
]
