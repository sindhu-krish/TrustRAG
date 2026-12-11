"""Evidence retrieval."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from grounded_qa.config import RetrieverConfig
from grounded_qa.indexing.index import PassageIndex
from grounded_qa.types import ScoredPassage


class Retriever(ABC):
    """Finds evidence for a question or, during repair, for a single claim."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int) -> list[ScoredPassage]:
        """Return at most `top_k` distinct passages, best first."""


class HybridRetriever(Retriever):
    """Dense and BM25 search combined by reciprocal rank fusion."""

    def __init__(self, index: PassageIndex, config: RetrieverConfig) -> None:
        self.index = index
        self.config = config

    def retrieve(self, query: str, top_k: int) -> list[ScoredPassage]:
        # TODO: take `candidates_k` from each search that `mode` enables, then fuse.
        raise NotImplementedError


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[ScoredPassage]], rrf_k: int
) -> list[ScoredPassage]:
    """Merge rankings by summing 1 / (rrf_k + rank), with ranks starting at 1."""
    # TODO: break ties by passage_id so the order is deterministic.
    raise NotImplementedError
