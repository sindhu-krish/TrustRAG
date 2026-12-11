"""Corpus loading and chunking."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from grounded_qa.config import DataConfig, IndexConfig
from grounded_qa.types import Document, Passage


def load_documents(config: DataConfig) -> Iterator[Document]:
    """Yield the deduplicated context documents of the configured dataset.

    Contexts are pooled over all selected questions, from both splits, so that
    retrieval has to find the right document among many.
    """
    # TODO: load with `datasets`, map each dataset's schema to Document, and
    # deduplicate by content so doc_ids are stable between runs.
    raise NotImplementedError


def chunk_documents(documents: Iterable[Document], config: IndexConfig) -> Iterator[Passage]:
    """Split documents into overlapping word windows with stable passage ids."""
    # TODO: windows of `chunk_words` words that overlap by `chunk_overlap`.
    raise NotImplementedError
