"""The dense index: resumable embedding, then FAISS."""

from __future__ import annotations

import logging
import math
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path

import faiss
import numpy as np
from tqdm import tqdm

from grounded_qa.config import IndexConfig
from grounded_qa.indexing.layout import IndexLayout
from grounded_qa.types import Passage
from grounded_qa.utils.device import gpu_memory_report
from grounded_qa.utils.files import atomic_path

logger = logging.getLogger(__name__)

# Maps texts to a float32 array with one L2-normalized row per text.
Encoder = Callable[[Sequence[str]], np.ndarray]

# FAISS wants at least this many training vectors per IVF cluster.
MIN_VECTORS_PER_CLUSTER = 39


def load_encoder(model_name: str, device: str, batch_size: int) -> Encoder:
    """Load a sentence-transformers model as an `Encoder`."""
    from sentence_transformers import SentenceTransformer  # Slow to import.

    model = SentenceTransformer(model_name, device=device)
    gpu_memory_report(f"embedder {model_name}")

    def encode(texts: Sequence[str]) -> np.ndarray:
        return model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

    return encode


def build_faiss(
    passages: Sequence[Passage],
    config: IndexConfig,
    layout: IndexLayout,
    make_encoder: Callable[[], Encoder],
    shard_size: int,
) -> None:
    """Embed the passages and write the FAISS index, unless it already exists.

    Embeddings are saved every `shard_size` passages, and finished shards are
    reused when the build is started again after an interruption.
    """
    if layout.faiss.exists():
        logger.info("FAISS index already built: %s", layout.faiss)
        return
    texts = [config.passage_prefix + passage.search_text for passage in passages]
    embeddings = embed_in_shards(texts, layout.shards, make_encoder, shard_size)
    index = create_index(embeddings, config)
    with atomic_path(layout.faiss) as temporary:
        # Not faiss.write_index, which fails on non-ASCII Windows paths.
        temporary.write_bytes(faiss.serialize_index(index).tobytes())
    shutil.rmtree(layout.shards, ignore_errors=True)  # Only frees disk space.


def embed_in_shards(
    texts: Sequence[str], directory: Path, make_encoder: Callable[[], Encoder], shard_size: int
) -> np.ndarray:
    """Return the embeddings of `texts`, computing only the shards not on disk."""
    shards = [
        (start, min(start + shard_size, len(texts))) for start in range(0, len(texts), shard_size)
    ]
    paths = [directory / f"{start:09d}-{end:09d}.npy" for start, end in shards]
    missing = [
        (*shard, path) for shard, path in zip(shards, paths, strict=True) if not path.exists()
    ]
    if len(missing) < len(shards):
        logger.info("Resuming: %d of %d shards done", len(shards) - len(missing), len(shards))
    if missing:
        encode = make_encoder()
        for start, end, path in tqdm(missing, desc="Embedding", unit="shard"):
            embeddings = encode(texts[start:end])
            with atomic_path(path) as temporary, temporary.open("wb") as file:
                np.save(file, embeddings)
    return np.concatenate([np.load(path) for path in paths])


def create_index(embeddings: np.ndarray, config: IndexConfig) -> faiss.Index:
    """Create an inner-product index, which is cosine similarity on unit vectors."""
    count, dimension = embeddings.shape
    index: faiss.Index
    if count < config.ivf_min_passages:
        index = faiss.IndexFlatIP(dimension)
    else:
        clusters = choose_nlist(count, config.ivf_nlist)
        quantizer = faiss.IndexFlatIP(dimension)
        ivf = faiss.IndexIVFFlat(quantizer, dimension, clusters, faiss.METRIC_INNER_PRODUCT)
        ivf.nprobe = min(config.ivf_nprobe, clusters)
        ivf.train(embeddings)
        index = ivf
    index.add(embeddings)
    return index


def choose_nlist(count: int, configured: int | None) -> int:
    """Return the number of IVF clusters, limited by the available training data."""
    wanted = configured or round(4 * math.sqrt(count))
    return max(1, min(wanted, count // MIN_VECTORS_PER_CLUSTER))


def load_faiss(path: Path) -> faiss.Index:
    """Load an index written by `build_faiss`."""
    return faiss.deserialize_index(np.fromfile(path, dtype=np.uint8))
