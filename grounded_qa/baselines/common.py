"""Pieces both baselines share."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from grounded_qa.types import Generation, Method, PipelineResult, ScoredPassage
from grounded_qa.utils.timing import StageTimer

# The reflection and markup tokens Self-RAG's postprocessing removes (its utils.py).
CONTROL_TOKENS = (
    "[Fully supported]",
    "[Partially supported]",
    "[No support / Contradictory]",
    "[No Retrieval]",
    "[Retrieval]",
    "[Irrelevant]",
    "[Relevant]",
    "<paragraph>",
    "</paragraph>",
    "[Utility:1]",
    "[Utility:2]",
    "[Utility:3]",
    "[Utility:4]",
    "[Utility:5]",
)


def clean_answer(text: str) -> str:
    """Postprocess an answer as both released codebases do.

    Removes the control tokens, end-of-text markers and newlines
    (`postprocess_answer_option_conditioned`), then a leading "#" or ":" as
    run_short_form.py does, and outer spaces.
    """
    for token in (*CONTROL_TOKENS, "</s>", "<|endoftext|>", "<|im_end|>"):
        text = text.replace(token, "")
    text = text.replace("\n", "")
    if text[:1] in ("#", ":"):
        text = text[1:]
    return text.strip()


def combined(generations: Sequence[Generation], text: str, passages_used: int) -> Generation:
    """One `Generation` holding the answer and the tokens of every call that led to it."""
    return Generation(
        text=text,
        prompt_tokens=sum(g.prompt_tokens for g in generations),
        completion_tokens=sum(g.completion_tokens for g in generations),
        passages_used=passages_used,
    )


def baseline_result(
    method: Method,
    example_id: str,
    dataset: str,
    question: str,
    passages: Sequence[ScoredPassage],
    draft: Generation,
    stage_seconds: dict[str, float],
    cache_hits: int,
    log: dict[str, Any],
) -> PipelineResult:
    """A baseline's answer as a trace result. The baselines never abstain."""
    return PipelineResult(
        example_id=example_id,
        dataset=dataset,
        question=question,
        method=method,
        passages=tuple(passages),
        draft=draft,
        draft_answer=draft.text,
        final_answer=draft.text,
        stage_seconds=stage_seconds,
        cache_hits=cache_hits,
        baseline=log,
        abstained=False,
        output=draft.text,
    )


class Baseline(ABC):
    """Answers one question end to end. Gold answers are never passed in."""

    method: Method

    @abstractmethod
    def run(self, example_id: str, dataset: str, question: str) -> PipelineResult:
        """Retrieve with our retriever, then answer as the baseline does."""

    @abstractmethod
    def answer(
        self,
        example_id: str,
        dataset: str,
        question: str,
        passages: Sequence[ScoredPassage],
        timer: StageTimer | None = None,
    ) -> PipelineResult:
        """Answer from passages already retrieved by our retriever.

        `run` passes its timer, so the trace also holds the retrieval time.
        """
