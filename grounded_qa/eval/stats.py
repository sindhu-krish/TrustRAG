"""Uncertainty: bootstrap intervals, and paired tests between two policies.

Resampling is over questions. A resample in which a metric is undefined (its
denominator is empty) is left out of that metric's interval, and the number kept is
reported, so a wide or missing interval is visible rather than hidden.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from grounded_qa.eval.rates import Metric
from grounded_qa.eval.scoring import QuestionScore


@dataclass(frozen=True)
class Interval:
    """A percentile bootstrap interval."""

    low: float
    high: float
    resamples: int  # Resamples in which the metric was defined.


def percentile_interval(values: Sequence[float], level: float) -> Interval | None:
    """The central `level` share of `values`; None for no values."""
    if not values:
        return None
    tail = (1 - level) / 2 * 100
    return Interval(
        float(np.percentile(values, tail)), float(np.percentile(values, 100 - tail)), len(values)
    )


def bootstrap_intervals(
    questions: Sequence[QuestionScore],
    metrics: Mapping[str, Metric],
    rounds: int,
    level: float,
    seed: int,
) -> dict[str, Interval | None]:
    """Percentile intervals of several metrics, from the same question resamples."""
    found: dict[str, list[float]] = {name: [] for name in metrics}
    generator = np.random.default_rng(seed)
    for _ in range(rounds if questions else 0):
        index = generator.integers(0, len(questions), len(questions))
        sample = [questions[i] for i in index]
        for name, metric in metrics.items():
            if (value := metric(sample)) is not None:
                found[name].append(value)
    return {name: percentile_interval(values, level) for name, values in found.items()}


def bootstrap_interval(
    questions: Sequence[QuestionScore], metric: Metric, rounds: int, level: float, seed: int
) -> Interval | None:
    """Percentile interval of `metric`, resampling questions with replacement."""
    return bootstrap_intervals(questions, {"metric": metric}, rounds, level, seed)["metric"]


@dataclass(frozen=True)
class PairedDifference:
    """metric(b) - metric(a) on the same questions, with its bootstrap interval."""

    a: float | None
    b: float | None
    difference: float | None
    interval: Interval | None
    p_value: float | None  # Two-sided, from the bootstrap distribution of the difference.
    pairs: int


def pair_up(
    a: Sequence[QuestionScore], b: Sequence[QuestionScore]
) -> tuple[list[QuestionScore], list[QuestionScore]]:
    """The questions both runs answered, in one order, matched by example id."""
    by_id = {q.example_id: q for q in b}
    shared = sorted(set(by_id) & {q.example_id for q in a})
    mine = {q.example_id: q for q in a}
    return [mine[i] for i in shared], [by_id[i] for i in shared]


def paired_bootstrap(
    a: Sequence[QuestionScore],
    b: Sequence[QuestionScore],
    metric: Metric,
    rounds: int,
    level: float,
    seed: int,
) -> PairedDifference:
    """Bootstrap the difference of a metric between two runs on the same questions.

    Each resample draws the same questions for both runs. The p-value is twice the
    smaller share of resampled differences on either side of 0, each counted as
    (k + 1) / (B + 1) so it is never 0, capped at 1.
    """
    left, right = pair_up(a, b)
    value_a, value_b = metric(left), metric(right)
    difference = None if value_a is None or value_b is None else value_b - value_a
    generator = np.random.default_rng(seed)
    diffs = []
    for _ in range(rounds if left else 0):
        index = generator.integers(0, len(left), len(left))
        found_a = metric([left[i] for i in index])
        found_b = metric([right[i] for i in index])
        if found_a is not None and found_b is not None:
            diffs.append(found_b - found_a)
    interval, p_value = percentile_interval(diffs, level), None
    if diffs:
        array = np.asarray(diffs)
        sides = min((array <= 0).sum(), (array >= 0).sum())
        p_value = float(min(1.0, 2 * (sides + 1) / (len(array) + 1)))
    return PairedDifference(value_a, value_b, difference, interval, p_value, len(left))


@dataclass(frozen=True)
class McNemar:
    """Exact McNemar test on paired correct/incorrect outcomes."""

    only_a: int  # Correct in run a only.
    only_b: int  # Correct in run b only.
    p_value: float | None  # None when no pair disagrees.


def mcnemar(a: Sequence[bool], b: Sequence[bool]) -> McNemar:
    """Exact two-sided McNemar test: a binomial test on the discordant pairs."""
    if len(a) != len(b):
        raise ValueError("McNemar needs paired outcomes")
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    if not only_a + only_b:
        return McNemar(only_a, only_b, None)
    from scipy.stats import binomtest  # Slow to import.

    return McNemar(only_a, only_b, float(binomtest(only_a, only_a + only_b, 0.5).pvalue))
