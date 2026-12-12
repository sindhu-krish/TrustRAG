"""Building the passage corpus and storing it as parquet."""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from itertools import islice
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from grounded_qa.config import Config, DataConfig, IndexConfig
from grounded_qa.data.popqa import PopQALoader
from grounded_qa.data.registry import Purpose, get_loader, split_and_limit
from grounded_qa.indexing.layout import IndexLayout
from grounded_qa.indexing.wikipedia import WikipediaDump
from grounded_qa.types import Document, Passage
from grounded_qa.utils.cache import DiskCache
from grounded_qa.utils.files import atomic_path

logger = logging.getLogger(__name__)

PURPOSES: tuple[Purpose, ...] = ("calibration", "eval")
SCHEMA = pa.schema([(name, pa.string()) for name in ("passage_id", "title", "text", "source")])


def build_corpus(config: Config, layout: IndexLayout) -> list[Passage]:
    """Create the passage table and its statistics, or load them if finished."""
    if layout.stats.exists():
        logger.info("Corpus already built: %s", layout.passages)
        return read_passages(layout.passages)

    settings, seed = config.data.corpus, config.runtime.seed
    documents = load_dataset_pool(config.data, seed)
    random_passages: list[Passage] = []
    if settings.mode == "wiki_subset":
        dump = WikipediaDump(settings.wiki)
        if settings.adds_subject_articles:
            cache = DiskCache(config.runtime.cache_dir, config.runtime.cache_enabled)
            subjects = dump.fetch_pages(popqa_subject_pages(config.data, seed), cache)
            documents = [*documents, *subjects]
        random_passages = extra_passages(
            dump.iter_random(settings.wiki_articles_per_block, seed),
            {document.doc_id for document in documents},
            settings.wiki_passages,
            config.index,
        )
    passages = [*chunk_documents(distinct(documents), config.index), *random_passages]
    if not passages:
        raise ValueError(
            "the corpus is empty: PopQA has no passages of its own, so use "
            "data.corpus.mode=wiki_subset or add another dataset"
        )

    write_passages(passages, layout.passages)
    with atomic_path(layout.stats) as temporary:
        temporary.write_text(json.dumps(corpus_stats(passages), indent=2), encoding="utf-8")
    return passages


def load_dataset_pool(config: DataConfig, seed: int) -> list[Document]:
    """Return the distinct context documents of all selected questions.

    Calibration and eval questions share one corpus.
    """
    documents: list[Document] = []
    for name in config.datasets:
        loader = get_loader(config, name)
        found = [
            document
            for purpose in PURPOSES
            for document in loader.load_documents(
                *split_and_limit(config, loader.source, purpose), seed
            )
        ]
        if not found and not config.corpus.adds_subject_articles:
            logger.warning(
                "%s has no passages of its own. Without popqa_subject_articles in "
                "wiki_subset mode, most of its questions cannot be answered.",
                name,
            )
        documents += found
    return distinct(documents)


def popqa_subject_pages(config: DataConfig, seed: int) -> list[int]:
    """Return the Wikipedia page ids of the subjects of all selected PopQA questions."""
    if "popqa" not in config.datasets:
        return []
    loader = PopQALoader(config.sources["popqa"])
    return [
        page_id
        for purpose in PURPOSES
        for page_id in loader.load_subject_pages(
            *split_and_limit(config, loader.source, purpose), seed
        )
    ]


def distinct(documents: Iterable[Document]) -> list[Document]:
    """Drop repeated documents. The first one decides the source."""
    unique: dict[str, Document] = {}
    for document in documents:
        unique.setdefault(document.doc_id, document)
    return list(unique.values())


def extra_passages(
    documents: Iterable[Document], known_ids: set[str], count: int, config: IndexConfig
) -> list[Passage]:
    """Return exactly `count` passages from documents that are not in `known_ids`."""
    new_documents = (document for document in documents if document.doc_id not in known_ids)
    passages = list(islice(chunk_documents(new_documents, config), count))
    if len(passages) < count:
        raise ValueError(f"asked for {count} Wikipedia passages, but found only {len(passages)}")
    return passages


def chunk_documents(documents: Iterable[Document], config: IndexConfig) -> Iterator[Passage]:
    """Split documents into overlapping word windows."""
    for document in documents:
        windows = word_windows(document.text, config.chunk_words, config.chunk_overlap)
        for number, text in enumerate(windows):
            yield Passage(
                passage_id=f"{document.doc_id}:{number}",
                title=document.title,
                text=text,
                source=document.source,
            )


def word_windows(text: str, size: int, overlap: int) -> list[str]:
    """Return windows of `size` words, each repeating the last `overlap` words.

    The final window may be shorter, and always adds at least one new word.
    """
    words = text.split()
    last_start = max(len(words) - overlap, 1)
    return [
        " ".join(words[start : start + size])
        for start in range(0, last_start, size - overlap)
        if words
    ]


def write_passages(passages: Sequence[Passage], path: Path) -> None:
    """Store passages as parquet, in order."""
    table = pa.Table.from_pylist([passage.model_dump() for passage in passages], schema=SCHEMA)
    with atomic_path(path) as temporary:
        pq.write_table(table, temporary)


def read_passages(path: Path) -> list[Passage]:
    """Load passages from parquet, in order."""
    return [Passage(**row) for row in pq.read_table(path).to_pylist()]


def corpus_stats(passages: Sequence[Passage]) -> dict[str, Any]:
    """Count passages, documents and words, in total and by source."""
    lengths = [len(passage.text.split()) for passage in passages]
    return {
        "passages": len(passages),
        "documents": len({passage.doc_id for passage in passages}),
        "words_per_passage": round(sum(lengths) / len(lengths), 1),
        "passages_by_source": dict(Counter(passage.source for passage in passages)),
    }
