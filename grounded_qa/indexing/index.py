"""Searching the passage index: FAISS for dense and BM25 for lexical search."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from grounded_qa.config import Config
from grounded_qa.indexing.build_bm25 import load_bm25, tokenize
from grounded_qa.indexing.build_faiss import Encoder, load_encoder, load_faiss
from grounded_qa.indexing.corpus import read_passages
from grounded_qa.indexing.layout import index_layout
from grounded_qa.types import Passage, ScoredPassage
from grounded_qa.utils.device import resolve_device


class PassageIndex(ABC):
    """A read-only index that can be searched in two ways."""

    @property
    @abstractmethod
    def fingerprint(self) -> str:
        """Hash of every setting behind the results. Part of retrieval cache keys."""

    @abstractmethod
    def search_dense(self, query: str, k: int) -> list[ScoredPassage]:
        """Return the `k` nearest passages by embedding similarity, best first."""

    @abstractmethod
    def search_bm25(self, query: str, k: int) -> list[ScoredPassage]:
        """Return up to `k` passages that share words with the query, best first."""


class FaissBM25Index(PassageIndex):
    """The index written by `scripts/build_index.py`."""

    def __init__(
        self,
        passages: Sequence[Passage],
        dense: faiss.Index,
        bm25: BM25Okapi,
        encode: Encoder,
        query_prefix: str,
        fingerprint: str,
    ) -> None:
        if not len(passages) == dense.ntotal == bm25.corpus_size:
            raise ValueError("passages, FAISS and BM25 have different sizes: rebuild the index")
        self.passages = passages
        self.dense = dense
        self.bm25 = bm25
        self.encode = encode
        self.query_prefix = query_prefix
        self._fingerprint = fingerprint

    @classmethod
    def load(cls, config: Config) -> FaissBM25Index:
        """Load the index that was built with exactly this config."""
        layout = index_layout(config)
        for path in (layout.stats, layout.bm25, layout.faiss):
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} is missing: run scripts/build_index.py with the same config"
                )
        return cls(
            passages=read_passages(layout.passages),
            dense=load_faiss(layout.faiss),
            bm25=load_bm25(layout.bm25),
            encode=load_encoder(
                config.index.embedder_name,
                resolve_device(config.runtime.device),
                config.runtime.embed_batch_size,
            ),
            query_prefix=config.index.query_prefix,
            fingerprint=layout.fingerprint,
        )

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    def search_dense(self, query: str, k: int) -> list[ScoredPassage]:
        scores, rows = self.dense.search(self.encode([self.query_prefix + query]), k)
        # FAISS pads with row -1 when it finds fewer than k passages.
        return [
            ScoredPassage(passage=self.passages[row], score=float(score))
            for score, row in zip(scores[0], rows[0], strict=True)
            if row >= 0
        ]

    def search_bm25(self, query: str, k: int) -> list[ScoredPassage]:
        scores = self.bm25.get_scores(tokenize(query))
        best = np.argsort(-scores, kind="stable")[:k]  # Stable: ties keep corpus order.
        return [
            ScoredPassage(passage=self.passages[row], score=float(scores[row]))
            for row in best
            if scores[row] > 0
        ]
