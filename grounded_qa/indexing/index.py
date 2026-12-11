"""The passage index: FAISS for dense search and BM25 for lexical search."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

from grounded_qa.config import IndexConfig
from grounded_qa.types import Passage, ScoredPassage


class PassageIndex(ABC):
    """A read-only index that can be searched in two ways."""

    @property
    @abstractmethod
    def fingerprint(self) -> str:
        """Hash of the passages and IndexConfig. Part of every retrieval cache key."""

    @abstractmethod
    def search_dense(self, query: str, k: int) -> list[ScoredPassage]:
        """Return the `k` nearest passages by embedding similarity, best first."""

    @abstractmethod
    def search_bm25(self, query: str, k: int) -> list[ScoredPassage]:
        """Return the `k` best passages by BM25 score, best first."""


class FaissBM25Index(PassageIndex):
    """Exact FAISS inner-product search plus rank_bm25, stored in one directory."""

    @classmethod
    def build(cls, passages: Sequence[Passage], config: IndexConfig, device: str) -> FaissBM25Index:
        """Embed the passages and build both indexes."""
        # TODO: normalize embeddings so inner product equals cosine similarity,
        # and apply `passage_prefix` here and `query_prefix` at search time.
        raise NotImplementedError

    @classmethod
    def load(cls, directory: Path, config: IndexConfig, device: str) -> FaissBM25Index:
        """Load a saved index, failing if it was built with a different config."""
        # TODO: compare `config` with the manifest written by `save`.
        raise NotImplementedError

    def save(self, directory: Path) -> None:
        """Write the vectors, passages and a manifest with the fingerprint."""
        raise NotImplementedError  # TODO

    @property
    def fingerprint(self) -> str:
        raise NotImplementedError  # TODO

    def search_dense(self, query: str, k: int) -> list[ScoredPassage]:
        raise NotImplementedError  # TODO

    def search_bm25(self, query: str, k: int) -> list[ScoredPassage]:
        raise NotImplementedError  # TODO
