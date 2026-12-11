"""Splitting an answer into sentence-level claims."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from grounded_qa.config import SplitterConfig
from grounded_qa.types import Claim, ScoredPassage


class ClaimSplitter(ABC):
    """Turns answer text into claims that can be checked one at a time."""

    @abstractmethod
    def split(self, text: str, evidence: Sequence[ScoredPassage]) -> list[Claim]:
        """Return the claims in order of appearance, with `index` from 0.

        Citation markers such as [2] are removed from the claim text and turned
        into passage ids using the numbering of `evidence`.
        """


class SpacyClaimSplitter(ClaimSplitter):
    """One claim per spaCy sentence. Deterministic, and makes no LLM calls."""

    def __init__(self, config: SplitterConfig) -> None:
        # TODO: load `spacy_model`, or a blank English pipeline with the
        # rule-based sentencizer when it is None.
        raise NotImplementedError

    def split(self, text: str, evidence: Sequence[ScoredPassage]) -> list[Claim]:
        # TODO: ignore citation numbers outside the evidence. Decide what to do
        # with sentences under `min_claim_words`: short answers such as "Paris."
        # are real claims and must not be lost.
        raise NotImplementedError
