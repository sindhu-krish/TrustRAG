"""Metrics. Every function here is pure.

Answer metrics compare a prediction with a list of gold answers and take the best
match. An abstention (None) scores 0 on all of them.

Harm and fix rates compare the draft with the corrected text BEFORE the gate, so
they measure the correction policy alone. Abstaining on a correct answer is a
different kind of failure, reported by `over_abstention_rate`. Rates return None
when their denominator is empty, because 0 would look like a real result.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Callable, Sequence

from grounded_qa.config import EvalConfig
from grounded_qa.types import QAExample, Record

ARTICLES = re.compile(r"\b(a|an|the)\b")
PUNCTUATION = str.maketrans("", "", string.punctuation)
SENTENCE_END = re.compile(r"(?<=[.!?\]])\s+")
CITATION = re.compile(r"\[\d+\]")
CITED_ENDING = re.compile(r"(\[\d+\])+[\"')]*[.!?]?[\"')]*$")


def normalize_answer(text: str) -> str:
    """Drop citation markers, then normalize as SQuAD does.

    SQuAD lowercases, drops punctuation and articles, and collapses whitespace.
    Without the first step, "Paris [1]" would not match "Paris".
    """
    text = CITATION.sub(" ", text).lower().translate(PUNCTUATION)
    return " ".join(ARTICLES.sub(" ", text).split())


def exact_match(prediction: str | None, golds: Sequence[str]) -> float:
    """1 if the normalized prediction equals a normalized gold answer, else 0."""
    if prediction is None:
        return 0.0
    normalized = normalize_answer(prediction)
    return float(any(normalized == normalize_answer(gold) for gold in golds))


def token_f1(prediction: str | None, golds: Sequence[str]) -> float:
    """Best F1 of word overlap between the prediction and one gold answer (as in SQuAD)."""
    if prediction is None:
        return 0.0
    predicted = normalize_answer(prediction).split()
    return max((_f1(predicted, normalize_answer(gold).split()) for gold in golds), default=0.0)


def contains_answer(prediction: str | None, golds: Sequence[str]) -> float:
    """1 if a gold answer appears in the prediction as whole words, after normalizing.

    This is PopQA's accuracy, but stricter than its original substring test, where
    the alias "pol" counts as found in "politician".
    """
    if prediction is None:
        return 0.0
    haystack = f" {normalize_answer(prediction)} "
    return float(
        any(f" {needle} " in haystack for needle in map(normalize_answer, golds) if needle)
    )


def citation_rate(text: str | None) -> float | None:
    """Share of sentences that end with citations such as [1] or [1][3].

    None for an abstention or an empty answer, which have no sentences.
    """
    sentences = [part for part in SENTENCE_END.split(text or "") if part.strip()]
    if not sentences:
        return None
    return sum(bool(CITED_ENDING.search(sentence.strip())) for sentence in sentences) / len(
        sentences
    )


def is_correct(prediction: str | None, example: QAExample, config: EvalConfig) -> bool:
    """Judge a prediction with `correctness_metric`.

    Any prediction for an unanswerable question is wrong.
    """
    return judge(prediction, example.gold_answers, example.answerable, config)


def judge(
    prediction: str | None, golds: Sequence[str], answerable: bool, config: EvalConfig
) -> bool:
    """`is_correct` for a prediction whose gold answers come from a trace."""
    if not answerable:
        return False
    if config.correctness_metric == "contains":
        return bool(contains_answer(prediction, golds))
    if config.correctness_metric == "exact_match":
        return bool(exact_match(prediction, golds))
    return token_f1(prediction, golds) >= config.token_f1_threshold


def _f1(predicted: list[str], gold: list[str]) -> float:
    common = sum((Counter(predicted) & Counter(gold)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(predicted), common / len(gold)
    return 2 * precision * recall / (precision + recall)


class ScoredExample(Record):
    """The correctness of one question at each point of the pipeline."""

    example_id: str
    answerable: bool
    draft_correct: bool
    corrected_correct: bool
    answered: bool
    confidence: float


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
