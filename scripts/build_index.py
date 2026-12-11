"""Build the passage index offline and save it to runtime.index_dir."""

from __future__ import annotations

from grounded_qa.indexing.corpus import chunk_documents, load_documents
from grounded_qa.indexing.index import FaissBM25Index
from grounded_qa.utils.cli import parse_config
from grounded_qa.utils.seed import seed_everything


def main() -> None:
    """Run the script."""
    config = parse_config(__doc__)
    seed_everything(config.runtime.seed, config.runtime.deterministic)
    passages = list(chunk_documents(load_documents(config.data), config.index))
    index = FaissBM25Index.build(passages, config.index, config.runtime.device)
    index.save(config.runtime.index_dir)
    print(f"Saved {len(passages)} passages to {config.runtime.index_dir}")


if __name__ == "__main__":
    main()
