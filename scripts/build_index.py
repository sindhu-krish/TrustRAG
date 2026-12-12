"""Build the corpus, the BM25 index and the FAISS index, and print corpus stats.

Finished steps are skipped, so run the same command again after an interruption.
"""

from __future__ import annotations

import logging
from functools import partial

from grounded_qa.indexing.build_bm25 import build_bm25
from grounded_qa.indexing.build_faiss import build_faiss, load_encoder
from grounded_qa.indexing.corpus import build_corpus
from grounded_qa.indexing.layout import index_layout
from grounded_qa.utils.cli import parse_config
from grounded_qa.utils.device import resolve_device
from grounded_qa.utils.seed import seed_everything
from grounded_qa.utils.timing import StageTimer


def main() -> None:
    """Run the script."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    logging.getLogger("grounded_qa").setLevel(logging.INFO)
    config = parse_config(__doc__)
    runtime = config.runtime
    device = resolve_device(runtime.device)  # Fail before the downloads, not after.
    seed_everything(runtime.seed, runtime.deterministic)

    layout = index_layout(config)
    timer = StageTimer()
    with timer.stage("corpus"):
        passages = build_corpus(config, layout)
    with timer.stage("bm25"):
        build_bm25(passages, layout.bm25)
    with timer.stage("faiss"):
        make_encoder = partial(
            load_encoder, config.index.embedder_name, device, runtime.embed_batch_size
        )
        build_faiss(passages, config.index, layout, make_encoder, runtime.embed_shard_size)

    print("\nCorpus stats")
    print(layout.stats.read_text(encoding="utf-8"))
    for stage, seconds in timer.totals().items():
        print(f"{stage:<8}{seconds:8.1f} s")
    print(f"Index: {layout.dense_dir}")


if __name__ == "__main__":
    main()
