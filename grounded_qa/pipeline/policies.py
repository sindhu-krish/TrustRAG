"""Correction policies: what to do with claims the verifier rejects.

`SelectivePolicy` is the proposed method. The others are the baselines it is
compared with, and share its interface so that only the policy differs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from grounded_qa.config import PolicyConfig
from grounded_qa.pipeline.generator import Generator
from grounded_qa.pipeline.retriever import Retriever
from grounded_qa.pipeline.splitter import ClaimSplitter
from grounded_qa.pipeline.verifier import Verifier
from grounded_qa.types import CorrectionResult, Generation, ScoredPassage, VerificationResult


class CorrectionPolicy(ABC):
    """Turns a verified draft into a corrected answer."""

    @abstractmethod
    def apply(
        self,
        question: str,
        draft: Generation,
        verdicts: Sequence[VerificationResult],
        evidence: Sequence[ScoredPassage],
    ) -> CorrectionResult:
        """Correct the draft and return one outcome per verdict, in order.

        Supported claims must keep their exact wording, except under
        `RegeneratePolicy`. If every claim is supported, the result text must
        equal the draft text.
        """


class NoCorrectionPolicy(CorrectionPolicy):
    """Baseline: return the draft unchanged."""

    def apply(
        self,
        question: str,
        draft: Generation,
        verdicts: Sequence[VerificationResult],
        evidence: Sequence[ScoredPassage],
    ) -> CorrectionResult:
        raise NotImplementedError  # TODO


class DeletePolicy(CorrectionPolicy):
    """Baseline: delete unsupported claims without trying to repair them."""

    def apply(
        self,
        question: str,
        draft: Generation,
        verdicts: Sequence[VerificationResult],
        evidence: Sequence[ScoredPassage],
    ) -> CorrectionResult:
        raise NotImplementedError  # TODO


class RegeneratePolicy(CorrectionPolicy):
    """Baseline: rewrite the whole answer if any claim is unsupported."""

    def __init__(
        self,
        config: PolicyConfig,
        retriever: Retriever,
        generator: Generator,
        splitter: ClaimSplitter,
        verifier: Verifier,
    ) -> None:
        self.config = config
        self.retriever = retriever
        self.generator = generator
        self.splitter = splitter
        self.verifier = verifier

    def apply(
        self,
        question: str,
        draft: Generation,
        verdicts: Sequence[VerificationResult],
        evidence: Sequence[ScoredPassage],
    ) -> CorrectionResult:
        # TODO: new claims do not map one-to-one to draft claims. Decide how to
        # report their outcomes before implementing this baseline.
        raise NotImplementedError


class SelectivePolicy(CorrectionPolicy):
    """Proposed method: re-retrieve and repair only the unsupported claims."""

    def __init__(
        self,
        config: PolicyConfig,
        retriever: Retriever,
        generator: Generator,
        verifier: Verifier,
    ) -> None:
        self.config = config
        self.retriever = retriever
        self.generator = generator
        self.verifier = verifier

    def apply(
        self,
        question: str,
        draft: Generation,
        verdicts: Sequence[VerificationResult],
        evidence: Sequence[ScoredPassage],
    ) -> CorrectionResult:
        # TODO: for each unsupported claim, up to `max_repair_rounds` times:
        #   1. retrieve `repair_top_k` passages for the claim,
        #   2. verify the original claim on them: if it is supported now, only the
        #      evidence was missing and the claim is kept as it is,
        #   3. otherwise ask the generator for a rewrite and verify that rewrite.
        # A claim that is still unsupported follows `on_failed_repair`.
        raise NotImplementedError
