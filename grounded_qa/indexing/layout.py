"""Where index files live, and which settings they depend on.

    <index_dir>/corpus-<corpus key>/
        passages.parquet, stats.json, bm25.pkl
        dense-<dense key>/
            shards/*.npy    only during the build
            index.faiss

The directory names are hashes of every setting that affects their content. A
changed setting therefore gets a new directory, and a build can never resume from,
or search, files that were made with other settings.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from grounded_qa.config import Config, DataConfig
from grounded_qa.data.popqa import PAGES_PATH
from grounded_qa.utils.hashing import stable_hash

# Bump this when code changes make existing index files wrong.
BUILD_VERSION = 1

CHUNK_FIELDS = {"chunk_words", "chunk_overlap"}


@dataclass(frozen=True)
class IndexLayout:
    """The paths of one index."""

    corpus_dir: Path
    dense_dir: Path
    fingerprint: str

    @property
    def passages(self) -> Path:
        """The passage table. Its row order is the row order of both indexes."""
        return self.corpus_dir / "passages.parquet"

    @property
    def stats(self) -> Path:
        """Corpus statistics. Written last, so its existence means the corpus is done."""
        return self.corpus_dir / "stats.json"

    @property
    def bm25(self) -> Path:
        """The pickled BM25 index."""
        return self.corpus_dir / "bm25.pkl"

    @property
    def shards(self) -> Path:
        """Finished embedding batches of an unfinished build."""
        return self.dense_dir / "shards"

    @property
    def faiss(self) -> Path:
        """The FAISS index."""
        return self.dense_dir / "index.faiss"


def popqa_pages_hash(config: DataConfig) -> str | None:
    """Hash the stored PopQA page table if this corpus reads it, else return None.

    The table is a file, not a setting, so regenerating it must change the key too.
    """
    if "popqa" not in config.datasets or not config.corpus.adds_subject_articles:
        return None
    return hashlib.sha256(PAGES_PATH.read_bytes()).hexdigest()


def index_layout(config: Config) -> IndexLayout:
    """Derive the index paths from the config."""
    corpus_key = stable_hash(
        {
            "version": BUILD_VERSION,
            "data": config.data,
            "chunking": config.index.model_dump(include=CHUNK_FIELDS),
            "seed": config.runtime.seed,
            "popqa_pages": popqa_pages_hash(config.data),
        }
    )
    dense_key = stable_hash(
        {
            "corpus": corpus_key,
            "index": config.index.model_dump(exclude={"query_prefix"}),
        }
    )
    corpus_dir = config.runtime.index_dir / f"corpus-{corpus_key[:12]}"
    return IndexLayout(
        corpus_dir=corpus_dir,
        dense_dir=corpus_dir / f"dense-{dense_key[:12]}",
        fingerprint=stable_hash([dense_key, config.index.query_prefix]),
    )
