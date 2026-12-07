# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/foundation/test_files.py
# ║ FUNCTION  Line-safe appends: an unterminated last line (interrupted
# ║           writer, manual edit) is terminated before new rows are added.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json

from lappato_mcb.foundation.files import append_text, ends_with_newline
from lappato_mcb.retrieval.corpus import CorpusCache


def test_append_terminates_an_unterminated_last_line(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}', encoding="utf-8")
    assert not ends_with_newline(path)
    append_text(path, '{"b": 2}\n')
    assert [json.loads(line) for line in path.read_text().splitlines()] == [{"a": 1}, {"b": 2}]


def test_append_creates_missing_files_and_folders(tmp_path):
    path = tmp_path / "deep" / "rows.jsonl"
    assert ends_with_newline(path)
    append_text(path, "x\n")
    append_text(path, "y\n")
    assert path.read_text() == "x\ny\n"


def test_corpus_rows_survive_a_truncated_file(tmp_path):
    path = tmp_path / "corpus.jsonl"
    path.write_text('{"id": "ok", "title": "Kept row"}\n{"id": "half", "tit', encoding="utf-8")
    CorpusCache(path).record({"id": "new", "title": "Fresh row"})
    assert [r["id"] for r in CorpusCache(path).search("row", k=5)] == ["ok", "new"]
