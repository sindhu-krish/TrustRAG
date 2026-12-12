"""Verifier accuracy metrics, with "unsupported" as the positive class.

A claim is flagged unsupported when its support score is below the threshold, the
same rule the pipeline uses. Metrics that are undefined for the data (no
unsupported claims, say) are None, never 0.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Bools = NDArray[np.bool_]
Floats = NDArray[np.float64]
METRICS = ("balanced_accuracy", "precision", "recall", "f1", "roc_auc")


def ratio(numerator: float, denominator: float) -> float | None:
    """Divide, or return None when the denominator is 0."""
    return float(numerator / denominator) if denominator else None


def confusion(unsupported: Bools, scores: Floats, threshold: float) -> tuple[int, int, int, int]:
    """Return (tp, fp, fn, tn) for flagging scores below `threshold` as unsupported."""
    flagged = scores < threshold
    tp = int(np.sum(flagged & unsupported))
    fp = int(np.sum(flagged & ~unsupported))
    fn = int(np.sum(~flagged & unsupported))
    tn = int(np.sum(~flagged & ~unsupported))
    return tp, fp, fn, tn


def threshold_metrics(
    unsupported: Bools, scores: Floats, threshold: float
) -> dict[str, float | None]:
    """Balanced accuracy, and precision, recall and F1 of the unsupported class."""
    tp, fp, fn, tn = confusion(unsupported, scores, threshold)
    recall = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    return {
        "balanced_accuracy": None
        if recall is None or specificity is None
        else (recall + specificity) / 2,
        "precision": ratio(tp, tp + fp),
        "recall": recall,
        "f1": ratio(2 * tp, 2 * tp + fp + fn) if tp + fn else None,
        "flagged_share": ratio(tp + fp, len(scores)),
    }


def roc_auc(unsupported: Bools, scores: Floats) -> float | None:
    """The chance that an unsupported claim scores below a supported one (ties: half).

    The Mann-Whitney form of ROC-AUC for detecting unsupported claims by low score.
    """
    positives, negatives = scores[unsupported], scores[~unsupported]
    if not len(positives) or not len(negatives):
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    # Average ranks over ties, counted from the highest score down.
    _, start, counts = np.unique(sorted_scores, return_index=True, return_counts=True)
    for first, count in zip(start, counts, strict=True):
        ranks[order[first : first + count]] = first + (count + 1) / 2
    high_ranks = len(scores) + 1 - ranks  # Rank 1 is the highest score.
    rank_sum = high_ranks[unsupported].sum()
    n_pos, n_neg = len(positives), len(negatives)
    return float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(unsupported: Bools, scores: Floats) -> float | None:
    """Area under the precision-recall curve of the unsupported class."""
    if not unsupported.any():
        return None
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(unsupported, 1 - scores))


def all_metrics(unsupported: Bools, scores: Floats, threshold: float) -> dict[str, float | None]:
    """Every reported metric at one threshold."""
    return {
        **threshold_metrics(unsupported, scores, threshold),
        "roc_auc": roc_auc(unsupported, scores),
        "average_precision": average_precision(unsupported, scores),
    }


def candidate_thresholds(scores: Floats) -> Floats:
    """0, the midpoints between distinct scores, and 1: every distinct decision."""
    distinct = np.unique(scores)
    return np.unique(np.concatenate([[0.0], (distinct[:-1] + distinct[1:]) / 2, [1.0]]))


def choose_threshold(unsupported: Bools, scores: Floats, objective: str, default: float) -> float:
    """The threshold with the best objective on these (dev) examples.

    Ties go to the threshold closest to `default`, then to the lower one.
    """
    best: tuple[float, float, float] | None = None
    for threshold in candidate_thresholds(scores):
        value = threshold_metrics(unsupported, scores, float(threshold))[
            "balanced_accuracy" if objective == "balanced_accuracy" else "f1"
        ]
        if value is None:
            continue
        key = (value, -abs(threshold - default), -threshold)
        if best is None or key > best:
            best = key
    if best is None:
        raise ValueError(f"{objective} is undefined on the dev examples: both labels are needed")
    return -best[2]


def bootstrap_intervals(
    unsupported: Bools,
    scores: Floats,
    threshold: float,
    rounds: int,
    level: float,
    seed: int,
) -> dict[str, tuple[float, float] | None]:
    """Percentile intervals of the metrics, resampling examples with replacement.

    Resamples where a metric is undefined are left out of its interval.
    """
    generator = np.random.default_rng(seed)
    values: dict[str, list[float]] = {name: [] for name in METRICS}
    compute: dict[str, Callable[[Bools, Floats], float | None]] = {
        "roc_auc": roc_auc,
    }
    for _ in range(rounds):
        index = generator.integers(0, len(scores), len(scores))
        labels, sample = unsupported[index], scores[index]
        metrics = threshold_metrics(labels, sample, threshold)
        for name in METRICS:
            value = compute[name](labels, sample) if name in compute else metrics[name]
            if value is not None:
                values[name].append(value)
    tail = (1 - level) / 2 * 100
    return {
        name: (float(np.percentile(found, tail)), float(np.percentile(found, 100 - tail)))
        if found
        else None
        for name, found in values.items()
    }


@dataclass(frozen=True)
class CalibrationBin:
    """Claims whose support score falls in [low, high)."""

    low: float
    high: float
    count: int
    mean_score: float | None
    supported_share: float | None


def calibration(supported: Bools, scores: Floats, bins: int) -> list[CalibrationBin]:
    """Group scores into equal-width bins; the last bin includes 1."""
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.searchsorted(edges, scores, side="right") - 1, 0, bins - 1)
    result = []
    for number in range(bins):
        members = index == number
        count = int(members.sum())
        result.append(
            CalibrationBin(
                low=float(edges[number]),
                high=float(edges[number + 1]),
                count=count,
                mean_score=float(scores[members].mean()) if count else None,
                supported_share=float(supported[members].mean()) if count else None,
            )
        )
    return result


def expected_calibration_error(bins: list[CalibrationBin]) -> float | None:
    """The count-weighted gap between mean score and supported share."""
    total = sum(b.count for b in bins)
    if not total:
        return None
    return float(
        sum(
            b.count * abs(b.mean_score - b.supported_share)  # type: ignore[operator]
            for b in bins
            if b.count
        )
        / total
    )
