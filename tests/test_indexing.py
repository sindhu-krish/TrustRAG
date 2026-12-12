"""Tests for chunking, both indexes and resuming. The encoder and network are fakes."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from grounded_qa.config import Config, load_config
from grounded_qa.indexing import corpus, wikipedia
from grounded_qa.indexing import layout as layout_module
from grounded_qa.indexing.build_bm25 import build_bm25, load_bm25
from grounded_qa.indexing.build_faiss import build_faiss, choose_nlist, create_index, load_faiss
from grounded_qa.indexing.corpus import build_corpus, read_passages, word_windows
from grounded_qa.indexing.index import FaissBM25Index
from grounded_qa.indexing.layout import index_layout
from grounded_qa.types import Document
from grounded_qa.utils.cache import DiskCache

TINY = Path(__file__).parent.parent / "configs" / "tiny.yaml"
TEXTS = ["Paris is in France", "Rome is in Italy", "Cats chase mice", "Lima is in Peru", "Ice"]
DOCUMENTS = [Document.create(f"Title {i}", text, "squad2") for i, text in enumerate(TEXTS)]


class FakeEncoder:
    """Deterministic unit vectors. Can be told to crash after some calls."""

    def __init__(self, crash_after: int | None = None) -> None:
        self.texts: list[str] = []
        self.calls = 0
        self.crash_after = crash_after

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        if self.calls == self.crash_after:
            raise KeyboardInterrupt
        self.calls += 1
        self.texts += texts
        seeds = [int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) for text in texts]
        return unit_vectors(np.stack([np.random.default_rng(s).normal(size=8) for s in seeds]))


def unit_vectors(vectors: np.ndarray) -> np.ndarray:
    """Normalize rows to length one."""
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    """A tiny config whose pool is `DOCUMENTS` and whose files go to `tmp_path`."""
    monkeypatch.setattr(corpus, "load_dataset_pool", lambda data, seed: DOCUMENTS)
    overrides = [f"runtime.index_dir={tmp_path.as_posix()}", "data.corpus.mode=dataset_pool"]
    return load_config(TINY, overrides)


def test_windows_cover_every_word_with_overlap() -> None:
    words = [str(i) for i in range(250)]
    windows = [window.split() for window in word_windows(" ".join(words), size=100, overlap=20)]
    assert [len(window) for window in windows] == [100, 100, 90]
    assert windows[0][-20:] == windows[1][:20]
    assert {word for window in windows for word in window} == set(words)


@pytest.mark.parametrize(("length", "count"), [(0, 0), (1, 1), (100, 1), (101, 2), (180, 2)])
def test_windows_at_the_edges(length: int, count: int) -> None:
    assert len(word_windows("w " * length, size=100, overlap=20)) == count


def test_corpus_round_trip(config: Config) -> None:
    layout = index_layout(config)
    passages = build_corpus(config, layout)
    assert read_passages(layout.passages) == passages == build_corpus(config, layout)
    assert [passage.doc_id for passage in passages] == [doc.doc_id for doc in DOCUMENTS]
    assert corpus.SCHEMA.names == ["passage_id", "title", "text", "source"]


def test_extra_passages_are_new_and_exactly_as_many_as_asked(config: Config) -> None:
    articles = [DOCUMENTS[0]] + [Document.create(str(i), "x " * 150, "wikipedia") for i in range(9)]
    known = {document.doc_id for document in DOCUMENTS}
    passages = corpus.extra_passages(articles, known, 7, config.index)
    assert len({passage.passage_id for passage in passages}) == 7
    assert not known & {passage.doc_id for passage in passages}
    with pytest.raises(ValueError, match="found only 18"):
        corpus.extra_passages(articles, known, 100, config.index)


def test_empty_corpus_is_an_error(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(corpus, "load_dataset_pool", lambda data, seed: [])
    with pytest.raises(ValueError, match="wiki_subset"):
        build_corpus(config, index_layout(config))


def test_interrupted_embedding_resumes(config: Config) -> None:
    layout = index_layout(config)
    passages = build_corpus(config, layout)
    broken = FakeEncoder(crash_after=1)
    with pytest.raises(KeyboardInterrupt):
        build_faiss(passages, config.index, layout, lambda: broken, shard_size=2)
    assert not layout.faiss.exists()

    resumed = FakeEncoder()
    build_faiss(passages, config.index, layout, lambda: resumed, shard_size=2)
    assert len(resumed.texts) == 3  # The first shard of 2 was not computed again.
    expected = FakeEncoder()([passage.search_text for passage in passages])
    index = load_faiss(layout.faiss)
    np.testing.assert_allclose(index.reconstruct_n(0, index.ntotal), expected)
    assert not layout.shards.exists()

    def fail() -> FakeEncoder:
        raise AssertionError("a finished index must not be built again")

    build_faiss(passages, config.index, layout, fail, shard_size=2)


def test_search_returns_the_right_passages(config: Config) -> None:
    layout = index_layout(config)
    passages = build_corpus(config, layout)
    build_bm25(passages, layout.bm25)
    build_faiss(passages, config.index, layout, FakeEncoder, shard_size=10)
    index = FaissBM25Index(
        passages, load_faiss(layout.faiss), load_bm25(layout.bm25), FakeEncoder(), "", "print"
    )
    best = index.search_dense(passages[3].search_text, k=99)
    assert best[0].passage == passages[3]
    assert best[0].score == pytest.approx(1.0)
    assert len(best) == len(passages)
    assert [hit.passage for hit in index.search_bm25("MICE, cats!", k=5)] == [passages[2]]
    assert index.search_bm25("zebra", k=5) == []


def test_loading_a_missing_index_names_the_script(config: Config) -> None:
    with pytest.raises(FileNotFoundError, match="build_index"):
        FaissBM25Index.load(config)


def test_large_corpora_use_ivf_and_still_find_neighbours(config: Config) -> None:
    vectors = unit_vectors(np.random.default_rng(0).normal(size=(2000, 16)))
    settings = config.index.model_copy(update={"ivf_min_passages": 2000})
    index = create_index(vectors, settings)
    assert type(index).__name__ == "IndexIVFFlat"
    assert type(create_index(vectors[:1999], settings)).__name__ == "IndexFlatIP"
    _, rows = index.search(vectors, 1)
    assert (rows[:, 0] == np.arange(2000)).mean() > 0.99


def test_nlist_is_limited_by_training_data() -> None:
    assert choose_nlist(1_000_000, None) == 4000
    assert choose_nlist(100, None) == 2
    assert choose_nlist(1_000_000, 512) == 512


def test_layout_depends_on_exactly_the_settings_that_matter(config: Config) -> None:
    def layout_with(override: str) -> tuple[str, str, str]:
        changed = load_config(TINY, [f"runtime.index_dir={config.runtime.index_dir}", override])
        layout = index_layout(changed)
        return layout.corpus_dir.name, layout.dense_dir.name, layout.fingerprint

    reference = layout_with("policy.kind=none")
    assert layout_with("runtime.embed_batch_size=1") == reference
    assert layout_with("index.chunk_words=50")[0] != reference[0]
    assert layout_with("data.max_eval_examples=5")[0] != reference[0]
    embedder = layout_with("index.embedder_name=other")
    assert embedder[0] == reference[0] and embedder[1] != reference[1]
    prefix = layout_with("index.query_prefix=q")
    assert prefix[:2] == reference[:2] and prefix[2] != reference[2]


def test_corpus_key_follows_the_popqa_page_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pages = tmp_path / "pages.json"
    monkeypatch.setattr(layout_module, "PAGES_PATH", pages)
    with_popqa = load_config(TINY, ["data.corpus.mode=wiki_subset", "data.datasets=[popqa]"])

    def corpus_name(config: Config, table: str) -> str:
        pages.write_text(table, encoding="utf-8")
        return index_layout(config).corpus_dir.name

    assert corpus_name(with_popqa, '{"A": 1}') != corpus_name(with_popqa, '{"A": 2}')
    without = with_popqa.model_copy(
        update={"data": with_popqa.data.model_copy(update={"datasets": ("squad2",)})}
    )
    assert corpus_name(without, '{"A": 1}') == corpus_name(without, '{"A": 2}')


class FakeDump(wikipedia.WikipediaDump):
    """A dump of 4 blocks of 10 articles, whose page ids are 0 to 39."""

    def __init__(self) -> None:
        self.config = load_config(TINY).data.corpus.wiki
        self.blocks = [wikipedia.Block("f", n, (n * 10, n * 10 + 9)) for n in range(4)]
        self.reads: list[int] = []

    def _read_rows(self, block: wikipedia.Block) -> list[dict[str, str]]:
        self.reads.append(block.number)
        ids = range(block.number * 10, block.number * 10 + 10)
        return [{"id": str(i), "title": f"Article {i}", "text": f"Text {i}"} for i in ids]


def test_random_articles_are_deterministic() -> None:
    first = list(FakeDump().iter_random(articles_per_block=3, seed=1))
    assert first == list(FakeDump().iter_random(articles_per_block=3, seed=1))
    assert first != list(FakeDump().iter_random(articles_per_block=3, seed=2))
    assert len({document.doc_id for document in first}) == 12


def test_fetching_pages_reads_only_their_blocks_and_only_once(tmp_path: Path) -> None:
    dump = FakeDump()
    documents = dump.fetch_pages([25, 3, 25, 21, 999], DiskCache(tmp_path))
    assert [document.title for document in documents] == ["Article 3", "Article 21", "Article 25"]
    assert {document.source for document in documents} == {"wikipedia_subject"}
    assert sorted(dump.reads) == [0, 2]
    assert dump.fetch_pages([3, 21, 25], DiskCache(tmp_path)) == documents
    assert sorted(dump.reads) == [0, 2]


def test_blocks_with_unknown_ranges_are_the_last_resort() -> None:
    assert wikipedia.parse_id_range("2466", "4568") == (2466, 4568)
    assert wikipedia.parse_id_range("1000", "994") is None
    known = wikipedia.Block("f", 1, (2466, 4568))
    unknown = wikipedia.Block("f", 0, None)
    assert wikipedia.group_by_block([3000, 995], [unknown, known]) == {
        known: [3000],
        unknown: [995],
    }


def test_subject_articles_join_the_corpus(
    config: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(corpus, "WikipediaDump", lambda settings: FakeDump())
    monkeypatch.setattr(corpus, "popqa_subject_pages", lambda data, seed: [7, 8])

    def sources(subjects: str) -> dict[str, int]:
        changed = load_config(
            TINY,
            [
                f"runtime.index_dir={tmp_path.as_posix()}",
                f"runtime.cache_dir={tmp_path.as_posix()}/cache",
                "data.corpus.mode=wiki_subset",
                "data.corpus.wiki_passages=38",
                f"data.corpus.popqa_subject_articles={subjects}",
            ],
        )
        passages = build_corpus(changed, index_layout(changed))
        assert len({passage.passage_id for passage in passages}) == len(passages)
        return corpus.corpus_stats(passages)["passages_by_source"]

    # All 40 articles are needed for 2 + 38, so no subject can be counted twice.
    assert sources("true") == {"squad2": 5, "wikipedia_subject": 2, "wikipedia": 38}
    assert sources("false") == {"squad2": 5, "wikipedia": 38}
