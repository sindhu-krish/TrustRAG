"""Wiring of the online pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from grounded_qa.config import Config
from grounded_qa.pipeline.gate import AnswerGate, SupportFractionGate, supported_fraction
from grounded_qa.pipeline.generator import Generator, HFGenerator
from grounded_qa.pipeline.policies import CorrectionPolicy, build_policy
from grounded_qa.pipeline.retriever import HybridRetriever, Retriever, load_reranker
from grounded_qa.pipeline.splitter import ClaimSplitter, build_splitter
from grounded_qa.pipeline.verifier import Verifier, build_verifier
from grounded_qa.types import Method, PipelineResult, ScoredPassage
from grounded_qa.utils.cache import DiskCache
from grounded_qa.utils.device import resolve_device
from grounded_qa.utils.timing import StageTimer

METHODS: tuple[Method, ...] = ("no_rag", "vanilla_rag", "verified_rag")


@dataclass(frozen=True)
class CorrectionStages:
    """The stages verified_rag adds after the draft.

    `gate` is None when its threshold is calibrated: it is fitted afterwards on
    calibration-split traces, so the run records the support fraction only.
    """

    splitter: ClaimSplitter
    verifier: Verifier
    policy: CorrectionPolicy
    gate: AnswerGate | None


class Pipeline:
    """Answers questions with one method. Tests can pass fakes for any stage.

    no_rag:        generate (closed book)
    vanilla_rag:   retrieve -> generate (cited answer)
    verified_rag:  retrieve -> generate -> split -> verify -> correct -> gate
    """

    def __init__(
        self,
        method: Method,
        generator: Generator,
        retriever: Retriever | None,
        top_k: int,
        cache: DiskCache,
        correction: CorrectionStages | None = None,
    ) -> None:
        if (method == "no_rag") != (retriever is None):
            raise ValueError("the RAG methods need a retriever, and no_rag must not have one")
        if (method == "verified_rag") != (correction is not None):
            raise ValueError("verified_rag, and only it, needs the correction stages")
        self.method = method
        self.generator = generator
        self.retriever = retriever
        self.top_k = top_k
        self.cache = cache
        self.correction = correction

    def run(self, example_id: str, dataset: str, question: str) -> PipelineResult:
        """Answer one question, timing each stage.

        Gold answers are deliberately not a parameter: the pipeline cannot see them.
        """
        timer = StageTimer()
        hits_before = self.cache.hits
        passages: list[ScoredPassage] = []
        if self.retriever is None:
            with timer.stage("generate"):
                draft = self.generator.closed_book(question)
        else:
            with timer.stage("retrieve"):
                passages = self.retriever.retrieve(question, self.top_k)
            with timer.stage("generate"):
                draft = self.generator.cited_answer(question, passages)
        shown = passages[: draft.passages_used]
        if self.correction is None:
            return PipelineResult(
                example_id=example_id,
                dataset=dataset,
                question=question,
                method=self.method,
                passages=tuple(shown),
                draft=draft,
                final_answer=draft.text,
                stage_seconds=timer.totals(),
                cache_hits=self.cache.hits - hits_before,
            )

        stages, retriever = self.correction, self.retriever
        assert retriever is not None  # noqa: S101  Checked in __init__.
        with timer.stage("split"):
            claims = stages.splitter.split(draft.text, shown)
        with timer.stage("verify"):
            verifications = stages.verifier.verify_batch(claims, [hit.passage for hit in shown])
        with timer.stage("correct"):
            correction = stages.policy.apply(
                question,
                draft,
                claims,
                verifications,
                shown,
                retriever,
                self.generator,
                stages.verifier,
            )
        with timer.stage("gate"):
            fraction = supported_fraction(correction, len(claims))
            decision = stages.gate.decide(correction, len(claims)) if stages.gate else None
        text = correction.text.strip()
        answered = bool(text) and (decision is None or decision.answer)
        return PipelineResult(
            example_id=example_id,
            dataset=dataset,
            question=question,
            method=self.method,
            passages=tuple(shown),
            draft=draft,
            final_answer=text if answered else None,
            stage_seconds=timer.totals(),
            cache_hits=self.cache.hits - hits_before,
            claims=tuple(claims),
            verifications=tuple(verifications),
            correction=correction,
            support_fraction=fraction,
            decision=decision,
        )


def build_gate(config: Config) -> AnswerGate | None:
    """The gate a run applies, or None when its threshold is to be calibrated later."""
    settings = config.gate
    if settings.enabled and settings.threshold_source == "calibrated":
        return None
    return SupportFractionGate(settings.min_supported_fraction, settings.enabled)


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
    if method != "no_rag":
        reranker = None
        if config.retriever.reranker_model is not None:
            reranker = load_reranker(
                config.retriever.reranker_model,
                resolve_device(runtime.device),
                runtime.rerank_batch_size,
                config.retriever.reranker_max_tokens,
            )
        retriever = HybridRetriever(FaissBM25Index.load(config), config.retriever, cache, reranker)
    correction = None
    if method == "verified_rag":
        splitter = build_splitter(config.verifier.splitter)
        correction = CorrectionStages(
            splitter=splitter,
            verifier=build_verifier(config, cache),
            policy=build_policy(config.policy, splitter),
            gate=build_gate(config),
        )
    return Pipeline(method, generator, retriever, config.retriever.top_k, cache, correction)
