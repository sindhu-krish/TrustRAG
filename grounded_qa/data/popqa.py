"""PopQA: questions about entities of varying popularity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from datasets import Dataset

from grounded_qa.data.base import DatasetLoader, Row, unique
from grounded_qa.types import Document, QAExample

SPLITS = ("calibration", "eval")

# Subject title -> Wikipedia page id, written by scripts/resolve_popqa_pages.py.
PAGES_PATH = Path(__file__).with_name("popqa_pages.json")


class PopQALoader(DatasetLoader):
    """Loads PopQA, which has a single `test` split and no passages.

    The split is divided into two fixed halves, `calibration` and `eval`. They do
    not depend on the seed, so no choice of seed can leak questions between them.
    """

    name = "popqa"

    def read_split(self, split: str) -> Dataset:
        if split not in SPLITS:
            raise ValueError(f"PopQA splits are {SPLITS}, got {split!r}")
        rows = super().read_split("test")
        return rows.select(
            [i for i, question in enumerate(rows["question"]) if assign_split(question) == split]
        )

    def to_example(self, row: Row) -> QAExample:
        return QAExample(
            id=str(row["id"]),
            question=row["question"],
            gold_answers=unique(json.loads(row["possible_answers"])),
            answerable=True,
            dataset=self.name,
        )

    def to_documents(self, row: Row) -> list[Document]:
        return []

    def load_subject_pages(self, split: str, max_examples: int, seed: int) -> list[int]:
        """Return the page ids of the subjects of the questions `load` returns.

        Subjects without a Wikipedia page are left out.
        """
        pages = json.loads(PAGES_PATH.read_text(encoding="utf-8"))
        titles = self._sample(split, max_examples, seed)["s_wiki_title"]
        return [pages[title] for title in dict.fromkeys(titles) if title in pages]

    def all_subject_titles(self) -> list[str]:
        """Return the distinct subject titles of the whole dataset."""
        return sorted(set(super().read_split("test")["s_wiki_title"]))


def assign_split(question: str) -> str:
    """Assign a question to a half by its text.

    The text and not the id, because about 1200 PopQA questions repeat the wording
    of another one (people who share a name) and must stay on the same side.
    """
    return SPLITS[hashlib.sha256(question.encode()).digest()[0] % 2]
