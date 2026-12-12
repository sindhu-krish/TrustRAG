"""Evidence retrieval: BM25 and dense search, fused, then reranked."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

from grounded_qa.config import RetrieverConfig
from grounded_qa.indexing.index import PassageIndex
from grounded_qa.types import ScoredPassage
from grounded_qa.utils.cache import DiskCache
from grounded_qa.utils.device import gpu_memory_report

# Scores (query, passage text) pairs: higher means more relevant.
Reranker = Callable[[str, Sequence[str]], list[float]]


class Retriever(ABC):
    """Finds evidence for a question or, during repair, for a single claim."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int) -> list[ScoredPassage]:
        """Return at most `top_k` distinct passages, best first."""


class HybridRetriever(Retriever):
    """Reciprocal rank fusion of BM25 and dense search, then a cross-encoder."""

    def __init__(
        self,
        index: PassageIndex,
        config: RetrieverConfig,
        cache: DiskCache,
        reranker: Reranker | None,
    ) -> None:
        if (reranker is None) != (config.reranker_model is None):
            raise ValueError("pass a reranker exactly when retriever.reranker_model is set")
        self.index = index
        self.config = config
        self.cache = cache
        self.reranker = reranker

    def retrieve(self, query: str, top_k: int) -> list[ScoredPassage]:
        """Return the best passages. Scores are reranker scores, or fused RRF scores."""
        inputs = {"query": query, "top_k": top_k, "index": self.index.fingerprint}
        found = self.cache.get_or_compute(
            "retrieve", inputs, self.config, lambda: self._retrieve(query, top_k)
        )
        return [ScoredPassage.model_validate(item) for item in found]

    def _retrieve(self, query: str, top_k: int) -> list[ScoredPassage]:
        rankings = []
        if self.config.mode in ("hybrid", "bm25"):
            rankings.append(self.index.search_bm25(query, self.config.bm25_k))
        if self.config.mode in ("hybrid", "dense"):
            rankings.append(self.index.search_dense(query, self.config.dense_k))
        fused = reciprocal_rank_fusion(rankings, self.config.rrf_k)
        if self.reranker is not None:
            fused = rerank(query, fused, self.reranker)
        return fused[:top_k]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[ScoredPassage]], rrf_k: int
) -> list[ScoredPassage]:
    """Merge rankings by summing 1 / (rrf_k + rank), with ranks starting at 1.

    Ties are broken by passage id, so the order never depends on dict order.
    """
    scores: dict[str, float] = {}
    passages = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            key = hit.passage.passage_id
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
            passages[key] = hit.passage
    order = sorted(scores, key=lambda key: (-scores[key], key))
    return [ScoredPassage(passage=passages[key], score=scores[key]) for key in order]


def rerank(
    query: str, candidates: Sequence[ScoredPassage], reranker: Reranker
) -> list[ScoredPassage]:
    """Reorder candidates by reranker score. Ties keep the fused order."""
    if not candidates:
        return []
    scores = reranker(query, [hit.passage.search_text for hit in candidates])
    order = sorted(range(len(candidates)), key=lambda i: -scores[i])
    return [ScoredPassage(passage=candidates[i].passage, score=float(scores[i])) for i in order]


def load_reranker(model_name: str, device: str, batch_size: int, max_tokens: int) -> Reranker:
    """Load a sentence-transformers cross-encoder as a `Reranker`."""
    from sentence_transformers import CrossEncoder  # Slow to import.

    model = CrossEncoder(model_name, device=device, max_length=max_tokens)
    gpu_memory_report(f"reranker {model_name}")

    def score(query: str, texts: Sequence[str]) -> list[float]:
        pairs = [(query, text) for text in texts]
        return model.predict(pairs, batch_size=batch_size, show_progress_bar=False).tolist()

    return score
