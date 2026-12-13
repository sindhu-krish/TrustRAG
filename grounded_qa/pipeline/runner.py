"""Wiring of the online pipeline."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from grounded_qa.config import Config, GateConfig
from grounded_qa.pipeline.gate import (
    AnswerGate,
    DraftScorer,
    ThresholdGate,
    has_answer,
    logprob_confidence,
    mean_support_score,
    supported_fraction,
)
from grounded_qa.pipeline.generator import Generator, HFGenerator
from grounded_qa.pipeline.policies import CorrectionPolicy, build_policy
from grounded_qa.pipeline.retriever import HybridRetriever, Retriever, load_reranker
from grounded_qa.pipeline.splitter import ClaimSplitter, build_splitter
from grounded_qa.pipeline.verifier import Verifier, build_verifier
from grounded_qa.types import (
    Claim,
    Generation,
    Method,
    PipelineResult,
    ScoredPassage,
    VerificationResult,
)
from grounded_qa.utils.cache import DiskCache
from grounded_qa.utils.device import resolve_device
from grounded_qa.utils.timing import StageTimer

METHODS: tuple[Method, ...] = ("no_rag", "vanilla_rag", "verified_rag")


@dataclass(frozen=True)
class CorrectionStages:
    """The stages verified_rag adds after the draft.

    `gate` is None when its threshold is calibrated: it is fitted afterwards on
    calibration-split traces, so the run records the signals only. `scorer` is the
    model-confidence baseline signal, or None when it is not recorded.
    """

    splitter: ClaimSplitter
    verifier: Verifier
    policy: CorrectionPolicy
    gate: AnswerGate | None
    abstention_message: str
    scorer: DraftScorer | None = None


@dataclass(frozen=True)
class VerifiedDraft:
    """A draft with everything computed before correction: shared by every policy."""

    passages: tuple[ScoredPassage, ...]  # Those in the prompt.
    draft: Generation
    claims: tuple[Claim, ...]
    verifications: tuple[VerificationResult, ...]
    model_logprob: float | None
    stage_seconds: dict[str, float]
    cache_hits: int


class Pipeline:
    """Answers questions with one method. Tests can pass fakes for any stage.

    no_rag:        generate (closed book)
    vanilla_rag:   retrieve -> generate (cited answer)
    verified_rag:  retrieve -> generate -> split -> verify -> correct -> gate,
                   where the policy reassembles the answer from its claims.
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
        if self.correction is not None:
            verified = self.verified_draft(question)
            return self.finish(example_id, dataset, question, verified, self.correction.policy)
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
        return PipelineResult(
            example_id=example_id,
            dataset=dataset,
            question=question,
            method=self.method,
            passages=tuple(passages[: draft.passages_used]),
            draft=draft,
            draft_answer=draft.text,
            final_answer=draft.text,
            stage_seconds=timer.totals(),
            cache_hits=self.cache.hits - hits_before,
            abstained=False,
            output=draft.text,
        )

    def run_policies(
        self,
        example_id: str,
        dataset: str,
        question: str,
        policies: Mapping[str, CorrectionPolicy],
    ) -> dict[str, PipelineResult]:
        """Answer one question once per policy, all from the SAME draft.

        The draft is generated, split and verified once, so every policy corrects
        the identical draft, whether or not the cache is on.
        """
        verified = self.verified_draft(question)
        return {
            name: self.finish(example_id, dataset, question, verified, policy)
            for name, policy in policies.items()
        }

    def verified_draft(self, question: str) -> VerifiedDraft:
        """Retrieve, draft, split and verify: the stages before correction."""
        stages, retriever = self.correction, self.retriever
        if stages is None or retriever is None:
            raise ValueError("only verified_rag verifies its draft")
        timer = StageTimer()
        hits_before = self.cache.hits
        with timer.stage("retrieve"):
            passages = retriever.retrieve(question, self.top_k)
        with timer.stage("generate"):
            draft = self.generator.cited_answer(question, passages)
        shown = tuple(passages[: draft.passages_used])
        with timer.stage("split"):
            claims = stages.splitter.split(draft.text, shown)
        with timer.stage("verify"):
            verifications = stages.verifier.verify_batch(claims, [hit.passage for hit in shown])
        logprob = None
        if stages.scorer is not None and draft.text.strip():
            with timer.stage("model_confidence"):
                logprob = stages.scorer.mean_logprob(question, shown, draft)
        return VerifiedDraft(
            passages=shown,
            draft=draft,
            claims=tuple(claims),
            verifications=tuple(verifications),
            model_logprob=logprob,
            stage_seconds=timer.totals(),
            cache_hits=self.cache.hits - hits_before,
        )

    def finish(
        self,
        example_id: str,
        dataset: str,
        question: str,
        verified: VerifiedDraft,
        policy: CorrectionPolicy,
    ) -> PipelineResult:
        """Correct a verified draft with one policy, then gate the result."""
        stages, retriever = self.correction, self.retriever
        if stages is None or retriever is None:
            raise ValueError("only verified_rag corrects its draft")
        timer = StageTimer()
        hits_before = self.cache.hits
        with timer.stage("correct"):
            correction = policy.apply(
                question,
                verified.draft,
                verified.claims,
                verified.verifications,
                verified.passages,
                retriever,
                self.generator,
                stages.verifier,
            )
        draft_claims = len(verified.claims)
        logprob = verified.model_logprob
        confidence = None if logprob is None else logprob_confidence(min(logprob, 0.0))
        fraction = supported_fraction(correction, draft_claims)
        with timer.stage("gate"):
            decision = None
            if stages.gate is not None:
                value = fraction if stages.gate.signal == "support_fraction" else confidence
                if value is None:
                    raise ValueError("the gate's signal model_confidence was not recorded")
                decision = stages.gate.decide(correction, value)
        text = correction.text.strip()
        if not has_answer(correction):
            abstained: bool | None = True
        else:
            abstained = None if decision is None else not decision.answer
        final_answer = None if abstained else text
        output = None
        if abstained is not None:
            output = stages.abstention_message if abstained else text
        return PipelineResult(
            example_id=example_id,
            dataset=dataset,
            question=question,
            method=self.method,
            passages=verified.passages,
            draft=verified.draft,
            draft_answer=verified.draft.text,
            final_answer=final_answer,
            stage_seconds={**verified.stage_seconds, **timer.totals()},
            cache_hits=verified.cache_hits + self.cache.hits - hits_before,
            claims=verified.claims,
            verifications=verified.verifications,
            correction=correction,
            support_fraction=fraction,
            mean_support_score=mean_support_score(correction, draft_claims),
            model_logprob=None if logprob is None else min(logprob, 0.0),
            model_confidence=confidence,
            decision=decision,
            abstained=abstained,
            output=output,
        )


def build_gate(settings: GateConfig) -> AnswerGate | None:
    """The gate a run applies, or None when its threshold is to be calibrated later."""
    if settings.enabled and settings.threshold_source == "calibrated":
        return None
    return ThresholdGate(settings.fixed_threshold, settings.enabled, settings.signal)


def build_generator(config: Config, cache: DiskCache) -> HFGenerator:
    """The configured generator on the generator device."""
    device = resolve_device(config.runtime.generator_device or config.runtime.device)
    return HFGenerator(config.generator, device, cache, config.runtime.seed)


def build_retriever(config: Config, cache: DiskCache) -> HybridRetriever:
    """The hybrid retriever over the built index, with its reranker if configured."""
    from grounded_qa.indexing.index import FaissBM25Index  # Imports FAISS.

    reranker = None
    if config.retriever.reranker_model is not None:
        reranker = load_reranker(
            config.retriever.reranker_model,
            resolve_device(config.runtime.device),
            config.runtime.rerank_batch_size,
            config.retriever.reranker_max_tokens,
        )
    return HybridRetriever(FaissBM25Index.load(config), config.retriever, cache, reranker)


def build_pipeline(config: Config, method: Method) -> Pipeline:
    """Create the components a method needs. no_rag loads no index."""
    runtime = config.runtime
    cache = DiskCache(runtime.cache_dir, runtime.cache_enabled)
    generator = build_generator(config, cache)
    retriever = build_retriever(config, cache) if method != "no_rag" else None
    correction = None
    if method == "verified_rag":
        splitter = build_splitter(config.verifier.splitter)
        scorer = None
        if config.gate.record_model_confidence:
            # The baseline signal. Imported only here: the method never depends on it.
            from grounded_qa.ablations.model_confidence import HFDraftScorer

            scorer = HFDraftScorer(generator, cache)
        correction = CorrectionStages(
            splitter=splitter,
            verifier=build_verifier(config, cache),
            policy=build_policy(config.policy, splitter),
            gate=build_gate(config.gate),
            abstention_message=config.gate.abstention_message,
            scorer=scorer,
        )
    return Pipeline(method, generator, retriever, config.retriever.top_k, cache, correction)
