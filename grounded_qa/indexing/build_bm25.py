"""The lexical index."""

from __future__ import annotations

import logging
import pickle
import re
from collections.abc import Sequence
from pathlib import Path

from rank_bm25 import BM25Okapi

from grounded_qa.types import Passage
from grounded_qa.utils.files import atomic_path

logger = logging.getLogger(__name__)

WORD = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Split text into lowercase words. Passages and queries must both use this."""
    return WORD.findall(text.lower())


def build_bm25(passages: Sequence[Passage], path: Path) -> None:
    """Index the passages and pickle the result, unless `path` already exists."""
    if path.exists():
        logger.info("BM25 index already built: %s", path)
        return
    index = BM25Okapi([tokenize(passage.search_text) for passage in passages])
    with atomic_path(path) as temporary, temporary.open("wb") as file:
        pickle.dump(index, file, protocol=pickle.HIGHEST_PROTOCOL)


def load_bm25(path: Path) -> BM25Okapi:
    """Load a pickled index. Unpickling runs code, so only open your own files."""
    with path.open("rb") as file:
        return pickle.load(file)
