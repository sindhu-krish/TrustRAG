"""The answer gate: calibrated abstention."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from grounded_qa.types import ClaimStatus, CorrectionResult, GateDecision

# Claims that count as supported after correction. RESUPPORTED claims have status
# SUPPORTED; REPAIRED ones passed the verifier after their rewrite.
SUPPORTED_STATUSES = frozenset({ClaimStatus.SUPPORTED, ClaimStatus.REPAIRED})


class AnswerGate(ABC):
    """Decides whether a corrected answer is shown or withheld."""

    @abstractmethod
    def decide(self, correction: CorrectionResult, draft_claims: int) -> GateDecision:
        """Return the decision with the confidence and threshold behind it.

        `draft_claims` is the number of claims in the draft, the denominator of
        the support fraction.
        """


class SupportFractionGate(AnswerGate):
    """Abstain when too few of the draft's claims ended up supported.

    An answer with no text left is always withheld. A disabled gate answers
    everything else, and reports threshold 0.
    """

    def __init__(self, threshold: float, enabled: bool) -> None:
        if not 0 <= threshold <= 1:
            raise ValueError("the threshold must be in [0, 1]")
        self.threshold = threshold
        self.enabled = enabled

    def decide(self, correction: CorrectionResult, draft_claims: int) -> GateDecision:
        confidence = supported_fraction(correction, draft_claims)
        threshold = self.threshold if self.enabled else 0.0
        answer = bool(correction.text.strip()) and confidence >= threshold
        return GateDecision(answer=answer, confidence=confidence, threshold=threshold)


def supported_fraction(correction: CorrectionResult, draft_claims: int) -> float:
    """Return supported claims after correction divided by claims in the DRAFT.

    Deleted claims stay in the denominator. Dividing by the remaining claims
    would give every answer a perfect score after deletion, and the gate would
    never abstain. A draft without claims scores 0.

    The `rewrite` baseline's claims are those of its new answer, which may be more
    than the draft had, so the denominator is the larger of the two counts.
    """
    if draft_claims < 0:
        raise ValueError("draft_claims must not be negative")
    total = max(draft_claims, len(correction.final_claims))
    if not total:
        return 0.0
    supported = sum(claim.status in SUPPORTED_STATUSES for claim in correction.final_claims)
    return supported / total


@dataclass(frozen=True)
class ThresholdFit:
    """A fitted threshold and the calibration numbers behind it."""

    threshold: float
    examples: int  # Calibration answers it was fitted on.
    answered: int  # Of those, how many the threshold answers.
    errors: int  # Wrong answers among them.
    risk_upper_bound: float  # Clopper-Pearson upper bound on their error rate.


def risk_upper_bound(errors: int, answered: int, confidence: float) -> float:
    """One-sided Clopper-Pearson upper bound on an error rate, at `confidence`."""
    if not 0 <= errors <= answered:
        raise ValueError("errors must be between 0 and answered")
    if answered == 0 or errors == answered:
        return 1.0
    from scipy.stats import beta  # Slow to import.

    return float(beta.ppf(confidence, errors + 1, answered - errors))


def fit_threshold(
    confidences: Sequence[float],
    correct: Sequence[bool],
    target_risk: float,
    confidence: float,
) -> ThresholdFit | None:
    """Return the lowest threshold whose answered questions meet `target_risk`.

    Must be called with calibration-split data only, and only with answers that
    have text: an empty answer is withheld at every threshold. Risk is the error
    rate among the questions that would be answered, and a threshold meets the
    target when the Clopper-Pearson upper bound on that rate, at `confidence`, is
    at most `target_risk`.

    The candidate thresholds are the distinct confidences, tested from the highest
    down, and the search stops at the first that fails (fixed-sequence testing, as
    in Learn then Test). So with probability at least `confidence` the returned
    threshold's true risk is within the target, without a correction for testing
    many thresholds. Returns None when even the highest threshold fails.
    """
    if len(confidences) != len(correct):
        raise ValueError("one correctness label per confidence")
    if not 0 < target_risk < 1 or not 0 < confidence < 1:
        raise ValueError("target_risk and confidence must be in (0, 1)")
    scores = np.asarray(confidences, dtype=float)
    right = np.asarray(correct, dtype=bool)
    best: ThresholdFit | None = None
    for threshold in sorted(set(scores.tolist()), reverse=True):
        answered = scores >= threshold
        count, errors = int(answered.sum()), int((answered & ~right).sum())
        bound = risk_upper_bound(errors, count, confidence)
        if bound > target_risk:
            break
        best = ThresholdFit(float(threshold), len(scores), count, errors, bound)
    return best
