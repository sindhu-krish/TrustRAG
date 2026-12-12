"""Reading parts of Wikipedia without downloading the whole dump.

The English dump is 11.6 GB of parquet, stored in blocks (row groups) of 1000
articles of about 2 MB each. Blocks are read one at a time over HTTP, either at
random or because they contain an article we need.
"""

from __future__ import annotations

import logging
import random
from collections import defaultdict
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from tqdm import tqdm

from grounded_qa.config import WikiDumpConfig
from grounded_qa.types import Document
from grounded_qa.utils.cache import DiskCache

logger = logging.getLogger(__name__)

RANDOM_SOURCE = "wikipedia"
SUBJECT_SOURCE = "wikipedia_subject"
WORKERS = 8


@dataclass(frozen=True)
class Block:
    """One row group of the dump, and its lowest and highest page id if known."""

    file: str
    number: int
    id_range: tuple[int, int] | None


class WikipediaDump:
    """The blocks of one pinned dump. Creating it only reads the file footers."""

    def __init__(self, config: WikiDumpConfig) -> None:
        self.config = config
        self.filesystem = HfFileSystem()
        folder = f"datasets/{config.path}@{config.revision}/{config.config_name}"
        files = sorted(self.filesystem.glob(f"{folder}/*.parquet"))
        if not files:
            raise FileNotFoundError(f"no parquet files in {folder}")
        with ThreadPoolExecutor(WORKERS) as executor:
            footers = list(executor.map(self._read_footer, files))
        self.footers = dict(zip(files, footers, strict=True))
        self.blocks = [block for file in files for block in list_blocks(file, self.footers[file])]

    def iter_random(self, articles_per_block: int, seed: int) -> Iterator[Document]:
        """Yield random articles. The order depends only on the arguments and the dump."""
        blocks = list(self.blocks)
        random.Random(seed).shuffle(blocks)
        sample = partial(self._sample_block, limit=articles_per_block, seed=seed)
        with ThreadPoolExecutor(WORKERS) as executor:
            # Small batches, so that reading stops soon after the caller has enough.
            for start in range(0, len(blocks), WORKERS):
                for documents in executor.map(sample, blocks[start : start + WORKERS]):
                    yield from documents

    def fetch_pages(self, page_ids: Sequence[int], cache: DiskCache) -> list[Document]:
        """Return the articles with these page ids, in a fixed order.

        Pages that are not in the dump are skipped. Each block's result is cached,
        because a whole block has to be downloaded for a single article: an
        interrupted build continues where it stopped.
        """
        wanted = group_by_block(page_ids, self.blocks)

        def fetch(block: Block) -> list[Document]:
            ids = wanted[block]
            rows = cache.get_or_compute(
                "wikipedia_pages",
                {"file": block.file, "block": block.number, "page_ids": ids},
                self.config,
                lambda: [row for row in self._read_rows(block) if int(row["id"]) in ids],
            )
            return [Document.create(row["title"], row["text"], SUBJECT_SOURCE) for row in rows]

        with ThreadPoolExecutor(WORKERS) as executor:
            results = executor.map(fetch, wanted)
            progress = tqdm(results, desc="Subject articles", total=len(wanted), unit="block")
            documents = [document for found in progress for document in found]
        logger.info("Found %d of %d subject articles", len(documents), len(set(page_ids)))
        return documents

    def _read_footer(self, file: str) -> pq.FileMetaData:
        with self.filesystem.open(file) as handle:
            return pq.ParquetFile(handle).metadata

    def _read_rows(self, block: Block) -> list[dict[str, str]]:
        # Without read-ahead, which would download several megabytes more than the block.
        # `pre_buffer` merges the neighbouring columns into as few requests as possible.
        with self.filesystem.open(block.file, cache_type="none") as handle:
            file = pq.ParquetFile(handle, metadata=self.footers[block.file], pre_buffer=True)
            return file.read_row_group(block.number, columns=["id", "title", "text"]).to_pylist()

    def _sample_block(self, block: Block, limit: int, seed: int) -> list[Document]:
        rows = self._read_rows(block)
        chosen = random.Random(f"{seed}:{block.number}").sample(rows, min(limit, len(rows)))
        return [Document.create(row["title"], row["text"], RANDOM_SOURCE) for row in chosen]


def list_blocks(file: str, footer: pq.FileMetaData) -> list[Block]:
    """Read the page id range of every block from a file footer."""
    blocks = []
    for number in range(footer.num_row_groups):
        ids = footer.row_group(number).column(0).statistics
        blocks.append(Block(file, number, parse_id_range(ids.min, ids.max)))
    return blocks


def parse_id_range(low: str, high: str) -> tuple[int, int] | None:
    """Turn the minimum and maximum of a text id column into a numeric range.

    Alphabetical and numeric order agree for ids of equal length. A block that mixes
    lengths ("1000" to "994") has an unknown range. The English dump has 10 of these.
    """
    return (int(low), int(high)) if len(low) == len(high) else None


def group_by_block(page_ids: Sequence[int], blocks: Sequence[Block]) -> dict[Block, list[int]]:
    """Assign every page id to the blocks that may contain it.

    An id outside every known range can only be in a block with an unknown range.
    """
    unknown = [block for block in blocks if block.id_range is None]
    wanted: defaultdict[Block, list[int]] = defaultdict(list)
    for page_id in sorted(set(page_ids)):
        matches = [
            block for block in blocks if block.id_range and in_range(page_id, block.id_range)
        ]
        for block in matches or unknown:
            wanted[block].append(page_id)
    return dict(wanted)


def in_range(value: int, bounds: tuple[int, int]) -> bool:
    """Check whether a value lies in an inclusive range."""
    return bounds[0] <= value <= bounds[1]
