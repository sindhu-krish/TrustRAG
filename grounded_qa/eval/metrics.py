"""Metrics over scored questions. Every function here is pure.

Harm and fix rates compare the draft with the corrected text BEFORE the gate, so
they measure the correction policy alone. Abstaining on a correct answer is a
different kind of failure, reported by `over_abstention_rate`.

Rates return None when their denominator is empty, because 0 would look like a
real result.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from grounded_qa.config import EvalConfig
from grounded_qa.types import QAExample, Record


class ScoredExample(Record):
    """The correctness of one question at each point of the pipeline."""

    example_id: str
    answerable: bool
    draft_correct: bool
    corrected_correct: bool
    answered: bool
    confidence: float


def is_correct(prediction: str, example: QAExample, config: EvalConfig) -> bool:
    """Compare a prediction with the gold answers using `correctness_metric`.

    Any prediction for an unanswerable question is wrong.
    """
    raise NotImplementedError  # TODO


def harm_rate(examples: Sequence[ScoredExample]) -> float | None:
    """P(corrected answer is wrong | draft was correct). The key metric."""
    raise NotImplementedError  # TODO


def fix_rate(examples: Sequence[ScoredExample]) -> float | None:
    """P(corrected answer is correct | draft was wrong and question is answerable)."""
    raise NotImplementedError  # TODO


def over_abstention_rate(examples: Sequence[ScoredExample]) -> float | None:
    """P(abstained | corrected answer is correct)."""
    raise NotImplementedError  # TODO


def coverage(examples: Sequence[ScoredExample]) -> float | None:
    """Share of questions that are answered."""
    raise NotImplementedError  # TODO


def selective_risk(examples: Sequence[ScoredExample]) -> float | None:
    """Error rate among the answered questions."""
    raise NotImplementedError  # TODO


def expected_calibration_error(examples: Sequence[ScoredExample], bins: int) -> float | None:
    """Mean gap between confidence and accuracy over equal-width bins."""
    raise NotImplementedError  # TODO


def bootstrap_interval(
    examples: Sequence[ScoredExample],
    metric: Callable[[Sequence[ScoredExample]], float | None],
    config: EvalConfig,
    seed: int,
) -> tuple[float, float] | None:
    """Percentile bootstrap interval for `metric`, resampling questions."""
    # TODO: decide how to treat resamples where the metric is None.
    raise NotImplementedError
