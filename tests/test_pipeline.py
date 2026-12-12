"""Tests for retrieval, generation helpers and the pipeline, with fake models."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from grounded_qa.config import load_config
from grounded_qa.indexing.index import PassageIndex
from grounded_qa.pipeline import generator as generator_module
from grounded_qa.pipeline.generator import Generator, fit_passages, format_evidence
from grounded_qa.pipeline.retriever import HybridRetriever, reciprocal_rank_fusion, rerank
from grounded_qa.pipeline.runner import Pipeline
from grounded_qa.types import Claim, Generation, Passage, ScoredPassage
from grounded_qa.utils.cache import DiskCache
from grounded_qa.utils.trace import TraceWriter, read_jsonl

CONFIG = load_config(Path(__file__).parent.parent / "configs" / "tiny.yaml")


def hits(*ids: str) -> list[ScoredPassage]:
    """Passages with the given ids, scored in descending order."""
    return [
        ScoredPassage(
            passage=Passage(passage_id=f"{i}:0", title=i, text=f"text {i}", source="x"),
            score=float(-rank),
        )
        for rank, i in enumerate(ids)
    ]


class FakeIndex(PassageIndex):
    """Fixed rankings that count how often they are searched."""

    def __init__(self) -> None:
        self.searches = 0

    @property
    def fingerprint(self) -> str:
        return "fake"

    def search_dense(self, query: str, k: int) -> list[ScoredPassage]:
        self.searches += 1
        return hits("a", "b", "c")[:k]

    def search_bm25(self, query: str, k: int) -> list[ScoredPassage]:
        self.searches += 1
        return hits("c", "a", "d")[:k]


def test_rrf_sums_reciprocal_ranks() -> None:
    fused = reciprocal_rank_fusion([hits("a", "b", "c"), hits("c", "a", "d")], rrf_k=60)
    assert [hit.passage.title for hit in fused] == ["a", "c", "b", "d"]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)
    # b and d tie on 1/63: the passage id decides.
    tied = reciprocal_rank_fusion([hits("x", "b"), hits("y", "d")], rrf_k=60)
    assert [hit.passage.title for hit in tied] == ["x", "y", "b", "d"]


def test_rerank_orders_by_reranker_score() -> None:
    def length(query: str, texts: Sequence[str]) -> list[float]:
        return [float(len(text)) if "b" in text else 0.0 for text in texts]

    reranked = rerank("q", hits("a", "b", "c"), length)
    assert [hit.passage.title for hit in reranked] == ["b", "a", "c"]
    assert reranked[0].score == float(len("b\ntext b"))
    assert rerank("q", [], length) == []


def test_hybrid_retriever_caches_per_question(tmp_path: Path) -> None:
    index = FakeIndex()
    plain = CONFIG.retriever.model_copy(update={"reranker_model": None})
    retriever = HybridRetriever(index, plain, DiskCache(tmp_path), reranker=None)
    first = retriever.retrieve("who?", top_k=2)
    assert [hit.passage.title for hit in first] == ["a", "c"]
    assert retriever.retrieve("who?", top_k=2) == first
    assert index.searches == 2  # One BM25 and one dense search, then the cache.
    retriever.retrieve("what?", top_k=2)
    assert index.searches == 4


def test_retriever_needs_a_reranker_exactly_when_configured(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="reranker"):
        HybridRetriever(FakeIndex(), CONFIG.retriever, DiskCache(tmp_path), reranker=None)


def test_evidence_is_numbered_from_one() -> None:
    assert format_evidence(hits("a", "b")) == "[1] a\ntext a\n\n[2] b\ntext b"


def test_fit_passages_drops_whole_passages_from_the_end() -> None:
    def render(kept: Sequence[ScoredPassage]) -> str:
        return "question " + format_evidence(kept)

    def count(text: str) -> int:
        return len(text.split())

    passages = hits("a", "b", "c")
    assert fit_passages(passages, render, count, limit=100) == passages
    assert fit_passages(passages, render, count, limit=9) == passages[:2]
    with pytest.raises(ValueError, match="without passages"):
        fit_passages(passages, render, count, limit=0)


class FakeGenerator(Generator):
    """Echoes what it was asked."""

    def closed_book(self, question: str) -> Generation:
        return Generation(
            text=f"closed: {question}", prompt_tokens=5, completion_tokens=2, passages_used=0
        )

    def cited_answer(self, question: str, passages: Sequence[ScoredPassage]) -> Generation:
        return Generation(
            text="cited [1].",
            prompt_tokens=50,
            completion_tokens=3,
            passages_used=len(passages) - 1,
        )

    def rewrite_answer(
        self, question: str, draft: str, passages: Sequence[ScoredPassage]
    ) -> Generation:
        raise AssertionError("the baselines never rewrite")

    def repair(self, question: str, claim: Claim, evidence: Sequence[ScoredPassage]) -> Generation:
        raise AssertionError("the baselines never repair")


def test_pipeline_methods(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path)
    plain = CONFIG.retriever.model_copy(update={"reranker_model": None})
    retriever = HybridRetriever(FakeIndex(), plain, cache, reranker=None)

    closed = Pipeline("no_rag", FakeGenerator(), None, 3, cache).run("1", "popqa", "Who?")
    assert closed.final_answer == "closed: Who?"
    assert closed.passages == ()
    assert set(closed.stage_seconds) == {"generate"}

    rag = Pipeline("vanilla_rag", FakeGenerator(), retriever, 3, cache)
    result = rag.run("1", "popqa", "Who?")
    assert result.final_answer == "cited [1]."
    assert [hit.passage.title for hit in result.passages] == ["a", "c"]  # Only those used.
    assert set(result.stage_seconds) == {"retrieve", "generate"}
    assert (result.cache_hits, rag.run("1", "popqa", "Who?").cache_hits) == (0, 1)

    with pytest.raises(ValueError, match="retriever"):
        Pipeline("vanilla_rag", FakeGenerator(), None, 3, cache)

    path = tmp_path / "trace.jsonl"
    with TraceWriter(path) as writer:
        writer.write(result)
    assert [type(result).model_validate(row) for row in read_jsonl(path)] == [result]


def test_greedy_generation_sets_every_decoding_option(monkeypatch: pytest.MonkeyPatch) -> None:
    # Qwen's own generation config samples at temperature 0.7: greedy must override it.
    calls: dict[str, object] = {}

    class FakeTensor:
        shape = (1, 3)

        def __getitem__(self, index: object) -> list[int]:
            return [7, 8]

    class FakeModel:
        device = "cpu"

        def generate(self, **kwargs: object) -> FakeTensor:
            calls.update(kwargs)
            return FakeTensor()

    class Encoded(dict):  # type: ignore[type-arg]
        def to(self, device: str) -> Encoded:
            return self

    class FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 1

        def __call__(self, text: str, **kwargs: object) -> Encoded:
            return Encoded(input_ids=FakeTensor())

        def decode(self, tokens: list[int], skip_special_tokens: bool) -> str:
            return " Paris "

    generator = generator_module.HFGenerator.__new__(generator_module.HFGenerator)
    generator.config, generator.seed = CONFIG.generator, 1
    generator.tokenizer, generator._model = FakeTokenizer(), FakeModel()
    reply = generator._run_model("prompt")
    assert reply == {"text": "Paris", "prompt_tokens": 3, "completion_tokens": 2}
    assert calls["do_sample"] is False
    assert calls["temperature"] is None and calls["top_p"] is None and calls["top_k"] is None
    assert calls["repetition_penalty"] == 1.0
    assert calls["pad_token_id"] == 0
