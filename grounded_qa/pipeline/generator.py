"""Text generation with a small open LLM.

The generator writes text and nothing else. It must never score, verify or rank
answers or claims: that is the job of `verifier.py`, with a different model.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from grounded_qa.config import GeneratorConfig
from grounded_qa.types import Claim, DraftAnswer, ScoredPassage


class Generator(ABC):
    """Writes cited drafts and rewrites single claims."""

    @abstractmethod
    def draft(self, question: str, evidence: Sequence[ScoredPassage]) -> DraftAnswer:
        """Write an answer whose sentences cite passages as [1], [2], ..."""

    @abstractmethod
    def repair(
        self, question: str, claim: Claim, evidence: Sequence[ScoredPassage]
    ) -> str | None:
        """Rewrite one unsupported claim from new evidence.

        Returns None if the model offers no rewrite. A returned sentence is only
        a proposal: the policy must send it through the verifier.
        """


class HFGenerator(Generator):
    """A Hugging Face causal LM, optionally loaded in 4-bit with bitsandbytes."""

    def __init__(self, config: GeneratorConfig, device: str) -> None:
        # TODO: load the tokenizer and model (NF4 when `load_in_4bit`).
        raise NotImplementedError

    def draft(self, question: str, evidence: Sequence[ScoredPassage]) -> DraftAnswer:
        # TODO: fill `draft_prompt` and apply the chat template. If the prompt is
        # over `max_input_tokens`, drop whole passages, never part of the question.
        raise NotImplementedError

    def repair(
        self, question: str, claim: Claim, evidence: Sequence[ScoredPassage]
    ) -> str | None:
        # TODO: fill `repair_prompt` and map a NONE reply to None.
        raise NotImplementedError


def format_evidence(evidence: Sequence[ScoredPassage]) -> str:
    """Number passages from [1], in the form the prompts and citations use."""
    raise NotImplementedError  # TODO
