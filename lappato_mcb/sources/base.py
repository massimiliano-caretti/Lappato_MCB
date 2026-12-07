# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/sources/base.py
# ║ FUNCTION  The contract every literature-source adapter satisfies, the
# ║           shape of the records (hits) adapters return, and helpers on
# ║           records: retraction markers and HTML-free text.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import html
import re
from typing import Any, Protocol, runtime_checkable

# ******************************************************************************
# ** RECORD SHAPE AND ADAPTER CONTRACT
# ******************************************************************************
Hit = dict[str, Any]
"""One bibliographic record.

Keys always present: ``id``, ``title``, ``abstract``, ``year``, ``url``.
Optional: ``doi`` (normalised, "" when unknown), ``venue``,
``cited_by_count``, ``retracted`` and ``retraction_source`` (set only when
the source flags a retraction), ``retraction_notice_for`` (DOI retracted by
a record that is itself a retraction notice), ``kind`` (``"web"`` for
web-search pages) and ``engine`` (web search engine that found the page).
"""


@runtime_checkable
class SourceAdapter(Protocol):
    """A scholarly index or web search engine that answers free-text queries.

    Implementations are blocking (they run in a worker thread) and must
    not sleep for politeness between calls: the lane scheduler does that.
    """

    name: str

    def search(self, query: str, max_results: int) -> list[Hit]:
        """Return at most ``max_results`` hits for ``query``, best first.

        Raises:
            Exception: Any transport or parsing failure; the gateway retries
                transient ones (HTTP 429 and 5xx, network errors) and reports
                the others at once.
        """
        ...


# ******************************************************************************
# ** RECORD HELPERS
# ** Retraction markers and text cleaning shared by every adapter.
# ******************************************************************************
# Block-level tags separate words; inline tags (<i>, <b>, <sup>...) do not.
_BLOCK_TAG_RE = re.compile(
    r"</?(?:[a-z]+:)?(?:p|br|div|h[1-6]|li|ul|ol|sec|title|tr|td|th|table)\b[^>]*>", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]*>")

# Keys adapters set on retracted works and on retraction notices.
RETRACTION_MARKERS = ("retracted", "retraction_source", "retraction_notice_for")


def is_retraction_related(hit: Any) -> bool:
    """True for a retracted work and for a retraction notice."""
    return bool(hit.get("retracted") or hit.get("retraction_notice_for"))


def clean(text: Any) -> str:
    """Collapse whitespace of a possibly missing text field."""
    return " ".join(str(text or "").split())


def plain_text(value: Any) -> str:
    """Text without HTML/XML tags and entities, whitespace collapsed.

    Example:
        >>> plain_text("<p>About <strong>x</strong> &amp; y.</p><p>Next</p>")
        'About x & y. Next'
    """
    text = _BLOCK_TAG_RE.sub(" ", str(value or ""))
    return clean(html.unescape(_TAG_RE.sub("", text)))


__all__ = ["RETRACTION_MARKERS", "Hit", "SourceAdapter", "clean", "is_retraction_related", "plain_text"]
