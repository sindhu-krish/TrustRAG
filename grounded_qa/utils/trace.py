"""JSONL traces: one line per question, with every intermediate result."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import TracebackType
from typing import Any, TextIO

from grounded_qa.utils.hashing import to_json


class TraceWriter:
    """Append records to a JSONL file. Use as a context manager.

    Each record is flushed at once, so a killed Kaggle session loses at most
    the question it was working on.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._file: TextIO | None = None

    def __enter__(self) -> TraceWriter:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a", encoding="utf-8", newline="\n")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def write(self, record: Any) -> None:
        """Append one record (a pydantic model or a mapping) as a JSON line."""
        if self._file is None:
            raise RuntimeError("TraceWriter must be used inside a `with` block")
        self._file.write(to_json(record) + "\n")
        self._file.flush()


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield the records of a JSONL file in order."""
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)
