"""Wiring of the online pipeline."""

from __future__ import annotations

from grounded_qa.config import Config
from grounded_qa.pipeline.generator import Generator, HFGenerator
from grounded_qa.pipeline.retriever import HybridRetriever, Retriever, load_reranker
from grounded_qa.types import Method, PipelineResult
from grounded_qa.utils.cache import DiskCache
from grounded_qa.utils.device import resolve_device
from grounded_qa.utils.timing import StageTimer

METHODS: tuple[Method, ...] = ("no_rag", "vanilla_rag")


class Pipeline:
    """Answers questions with one method. Tests can pass fakes for any stage.

    no_rag:       generate (closed book)
    vanilla_rag:  retrieve -> generate (cited answer)
    """

    def __init__(
        self,
        method: Method,
        generator: Generator,
        retriever: Retriever | None,
        top_k: int,
        cache: DiskCache,
    ) -> None:
        if (method == "vanilla_rag") != (retriever is not None):
            raise ValueError("vanilla_rag needs a retriever, and no_rag must not have one")
        self.method = method
        self.generator = generator
        self.retriever = retriever
        self.top_k = top_k
        self.cache = cache

    def run(self, example_id: str, dataset: str, question: str) -> PipelineResult:
        """Answer one question, timing each stage.

        Gold answers are deliberately not a parameter: the pipeline cannot see them.
        """
        timer = StageTimer()
        hits_before = self.cache.hits
        passages = []
        if self.retriever is None:
            with timer.stage("generate"):
                draft = self.generator.closed_book(question)
        else:
            with timer.stage("retrieve"):
                passages = self.retriever.retrieve(question, self.top_k)
            with timer.stage("generate"):
                draft = self.generator.cited_answer(question, passages)
        return PipelineResult(
            example_id=example_id,
            dataset=dataset,
            question=question,
            method=self.method,
            passages=tuple(passages[: draft.passages_used]),
            draft=draft,
            final_answer=draft.text,
            stage_seconds=timer.totals(),
            cache_hits=self.cache.hits - hits_before,
        )


def build_pipeline(config: Config, method: Method) -> Pipeline:
    """Create the components a method needs. no_rag loads no index."""
    from grounded_qa.indexing.index import FaissBM25Index  # Imports FAISS.

    runtime = config.runtime
    cache = DiskCache(runtime.cache_dir, runtime.cache_enabled)
    generator = HFGenerator(
        config.generator,
        resolve_device(runtime.generator_device or runtime.device),
        cache,
        runtime.seed,
    )
    retriever = None
    if method == "vanilla_rag":
        reranker = None
        if config.retriever.reranker_model is not None:
            reranker = load_reranker(
                config.retriever.reranker_model,
                resolve_device(runtime.device),
                runtime.rerank_batch_size,
                config.retriever.reranker_max_tokens,
            )
        retriever = HybridRetriever(FaissBM25Index.load(config), config.retriever, cache, reranker)
    return Pipeline(method, generator, retriever, config.retriever.top_k, cache)
