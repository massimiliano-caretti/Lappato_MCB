# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/engine/artefacts.py
# ║ FUNCTION  Names and writers of the files an audit produces under
# ║           checkpoints/: Markdown log, papers JSONL, weakness-card history
# ║           and latest snapshot. Also reloads them to resume after a restart.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import csv
import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ..foundation.files import append_text
from ..foundation.settings import PathSettings, Settings, get_settings

# ******************************************************************************
# ** NAMING CONVENTION
# ******************************************************************************


@dataclass(frozen=True)
class RunArtefacts:
    """Where one run tag's output files live.

    Attributes:
        checkpoints: The ``checkpoints/`` folder.
        run_tag: Prefix of every file name.
        infix: Middle part of the names (``[paths] artefact_infix``).
    """

    checkpoints: Path
    run_tag: str
    infix: str = "lappato_mcb"

    @classmethod
    def for_project(
        cls, project_root: Path, run_tag: str, settings: Settings | None = None
    ) -> RunArtefacts:
        """Artefact paths of ``run_tag`` under ``<project_root>/checkpoints``."""
        paths: PathSettings = (settings or get_settings()).paths
        return cls(Path(project_root) / paths.checkpoints_dirname, run_tag, paths.artefact_infix)

    def _named(self, suffix: str) -> Path:
        return self.checkpoints / f"{self.run_tag}_{self.infix}_{suffix}"

    @property
    def log(self) -> Path:
        """Human-readable Markdown log."""
        return self._named("log.md")

    @property
    def papers_jsonl(self) -> Path:
        """Every kept paper, one JSON object per line."""
        return self._named("papers.jsonl")

    @property
    def meta_log(self) -> Path:
        """One CSV row of metrics per cycle."""
        return self._named("meta.csv")

    @property
    def cards_jsonl(self) -> Path:
        """Append-only history of weakness cards."""
        return self._named("weakness_cards.jsonl")

    @property
    def cards_latest(self) -> Path:
        """Latest card per weakness (JSON)."""
        return self._named("weakness_cards.latest.json")

    def as_dict(self) -> dict[str, str]:
        """All paths as strings."""
        return {
            "checkpoints": str(self.checkpoints),
            "log": str(self.log),
            "papers_jsonl": str(self.papers_jsonl),
            "meta_log": str(self.meta_log),
            "cards_jsonl": str(self.cards_jsonl),
            "cards_latest": str(self.cards_latest),
        }


# ******************************************************************************
# ** READERS
# ******************************************************************************


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield the JSON objects of a JSONL file, skipping malformed lines."""
    if not path.exists():
        return
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


def last_recorded_cycle(artefacts: RunArtefacts) -> int:
    """Highest cycle number in the meta-log and the cards history (0 when none).

    Both files are read because either can be switched off in ``[stages]``.
    """
    best = 0
    if artefacts.meta_log.exists():
        with artefacts.meta_log.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                best = max(best, _as_cycle(row.get("cycle")))
    for card in iter_jsonl(artefacts.cards_jsonl):
        best = max(best, _as_cycle(card.get("cycle")))
    return best


def _as_cycle(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def read_latest_cards(artefacts: RunArtefacts) -> dict[str, Any]:
    """Return the latest-cards snapshot, or an empty one.

    Returns:
        ``{"run_tag", "updated_at", "cards"}``.
    """
    path = artefacts.cards_latest
    if not path.exists():
        return {"run_tag": artefacts.run_tag, "updated_at": None, "cards": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "run_tag": artefacts.run_tag,
        "updated_at": data.get("updated_at"),
        "cards": list(data.get("cards") or []),
    }


# ******************************************************************************
# ** WRITERS
# ** All appends of one run tag go through one lock, so the daemon thread and
# ** a concurrent run_once() never interleave partial lines.
# ******************************************************************************


class ArtefactWriter:
    """Thread-safe appender for the files of one run tag.

    Args:
        artefacts: Target paths.
    """

    def __init__(self, artefacts: RunArtefacts):
        self.artefacts = artefacts
        self._lock = threading.Lock()
        self._latest: dict[str, dict] = {
            row["weakness"]: row for row in iter_jsonl(artefacts.cards_jsonl) if row.get("weakness")
        }

    @property
    def last_cards(self) -> dict[str, dict]:
        """Weakness id -> most recent card (loaded from disk at start)."""
        return self._latest

    def append_log(self, text: str) -> None:
        """Append raw Markdown to the log."""
        self._append_text(self.artefacts.log, text)

    def append_papers(self, rows: list[dict[str, Any]]) -> None:
        """Append paper rows to the papers JSONL in one write."""
        if rows:
            text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            self._append_text(self.artefacts.papers_jsonl, text)

    def record_card(self, card: dict[str, Any], *, persist: bool = True) -> None:
        """Remember ``card`` as the latest of its weakness; write it when ``persist``."""
        with self._lock:
            self._latest[card["weakness"]] = card
            if not persist:
                return
            self._write(self.artefacts.cards_jsonl, json.dumps(card, ensure_ascii=False) + "\n")
            snapshot = {
                "run_tag": self.artefacts.run_tag,
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "cards": list(self._latest.values()),
            }
            tmp = self.artefacts.cards_latest.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.artefacts.cards_latest)  # atomic: readers never see half a file

    def _append_text(self, path: Path, text: str) -> None:
        with self._lock:
            self._write(path, text)

    @staticmethod
    def _write(path: Path, text: str) -> None:
        append_text(path, text)


__all__ = ["ArtefactWriter", "RunArtefacts", "iter_jsonl", "last_recorded_cycle", "read_latest_cards"]
