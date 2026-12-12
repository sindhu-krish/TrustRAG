"""What all dataset loaders share: downloading and deterministic sampling."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar

from datasets import Dataset, load_dataset

from grounded_qa.config import DatasetSource
from grounded_qa.types import Document, QAExample

Row = Mapping[str, Any]


class DatasetLoader(ABC):
    """Loads one dataset. Subclasses only describe how to convert a row."""

    name: ClassVar[str]

    def __init__(self, source: DatasetSource) -> None:
        self.source = source

    @abstractmethod
    def to_example(self, row: Row) -> QAExample:
        """Convert a raw row to the common format."""

    @abstractmethod
    def to_documents(self, row: Row) -> list[Document]:
        """Return the row's context passages, both gold and distractor."""

    def load(self, split: str, max_examples: int, seed: int) -> list[QAExample]:
        """Return up to `max_examples` questions, the same ones for the same seed."""
        return [self.to_example(row) for row in self._sample(split, max_examples, seed)]

    def load_documents(self, split: str, max_examples: int, seed: int) -> list[Document]:
        """Return the context passages of exactly the questions `load` returns."""
        rows = self._sample(split, max_examples, seed)
        return [document for row in rows for document in self.to_documents(row)]

    def read_split(self, split: str) -> Dataset:
        """Download a split, or read it from the Hugging Face cache."""
        return load_dataset(
            self.source.path,
            self.source.config_name,
            split=split,
            revision=self.source.revision,
        )

    def _sample(self, split: str, max_examples: int, seed: int) -> Dataset:
        rows = self.read_split(split)
        return rows.select(sample_indices(len(rows), max_examples, seed))


def sample_indices(size: int, max_examples: int, seed: int) -> list[int]:
    """Choose row numbers at random.

    With the same seed a larger sample contains every smaller one, so raising
    `max_examples` keeps the questions that were already evaluated.
    """
    indices = list(range(size))
    random.Random(seed).shuffle(indices)
    return indices[:max_examples]


def unique(values: list[str]) -> list[str]:
    """Drop blanks and duplicates, keeping the order."""
    return list(dict.fromkeys(value.strip() for value in values if value.strip()))
