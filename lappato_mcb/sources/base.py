# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/sources/base.py
# ║ FUNCTION  The contract every literature-source adapter satisfies, and the
# ║           shape of the records (hits) adapters return.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

Hit = dict[str, Any]
"""One bibliographic record.

Keys always present: ``id``, ``title``, ``abstract``, ``year``, ``url``.
Optional: ``venue``, ``cited_by_count``.
"""


@runtime_checkable
class SourceAdapter(Protocol):
    """A scholarly index that answers free-text queries.

    Implementations are blocking (they run in a worker thread) and must
    not sleep for politeness between calls: the lane scheduler does that.
    """

    name: str

    def search(self, query: str, max_results: int) -> list[Hit]:
        """Return at most ``max_results`` hits for ``query``, best first.

        Raises:
            Exception: Any transport or parsing failure; the gateway retries it.
        """
        ...


def clean(text: Any) -> str:
    """Collapse whitespace of a possibly missing text field."""
    return " ".join(str(text or "").split())


__all__ = ["Hit", "SourceAdapter", "clean"]
