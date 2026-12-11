"""External claim verification.

Verifiers are separate models trained for fact checking or NLI. The generator
LLM must never be used here; `Config` rejects a verifier that is the generator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from grounded_qa.config import VerifierConfig
from grounded_qa.types import Claim, ScoredPassage, Verdict


class Verifier(ABC):
    """Scores how well evidence supports each claim."""

    @abstractmethod
    def verify(self, claims: Sequence[Claim], evidence: Sequence[ScoredPassage]) -> list[Verdict]:
        """Return one verdict per claim, in the same order.

        A claim's `support_score` is its best score over all evidence passages,
        not only the cited ones. It is `supported` when that score reaches
        `support_threshold`. Without evidence the score is 0.
        """


class MiniCheckVerifier(Verifier):
    """MiniCheck (Flan-T5), scored as the probability of the "supported" label."""

    def __init__(self, config: VerifierConfig, device: str) -> None:
        raise NotImplementedError  # TODO: load the tokenizer and seq2seq model.

    def verify(self, claims: Sequence[Claim], evidence: Sequence[ScoredPassage]) -> list[Verdict]:
        # TODO: batch all (passage, claim) pairs and use MiniCheck's own prompt.
        raise NotImplementedError


class NLIVerifier(Verifier):
    """An NLI cross-encoder, scored as the probability of entailment."""

    def __init__(self, config: VerifierConfig, device: str) -> None:
        # TODO: find the entailment index in the model's `id2label`. The label
        # order differs between NLI models, so it must not be hard-coded.
        raise NotImplementedError

    def verify(self, claims: Sequence[Claim], evidence: Sequence[ScoredPassage]) -> list[Verdict]:
        # TODO: the passage is the premise and the claim the hypothesis. Truncate
        # only the premise.
        raise NotImplementedError
