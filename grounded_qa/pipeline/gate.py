"""The answer gate: calibrated abstention.

The method's signal is the support fraction: supported and repaired claims over the
claims of the draft, from the external verifier. The mean verifier score is recorded
beside it. The model's own confidence, its mean token log-probability on the draft,
is a baseline signal for comparison only: it is computed in
`grounded_qa.ablations.model_confidence`, which the main method never imports.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from grounded_qa.types import (
    ClaimStatus,
    CorrectionResult,
    GateDecision,
    GateSignal,
    Generation,
    PipelineResult,
    ScoredPassage,
)

# Claims that count as supported after correction. RESUPPORTED claims have status
# SUPPORTED; REPAIRED ones passed the verifier after their rewrite.
SUPPORTED_STATUSES = frozenset({ClaimStatus.SUPPORTED, ClaimStatus.REPAIRED})


class DraftScorer(ABC):
    """Scores a draft by the generator's own token probabilities (a baseline signal)."""

    @abstractmethod
    def mean_logprob(
        self, question: str, passages: Sequence[ScoredPassage], draft: Generation
    ) -> float:
        """The mean log-probability of the draft's tokens, given its prompt."""


class AnswerGate(ABC):
    """Decides whether a corrected answer is shown or withheld."""

    signal: GateSignal

    @abstractmethod
    def decide(self, correction: CorrectionResult, confidence: float) -> GateDecision:
        """Return the decision for a correction whose `signal` has this value."""


class ThresholdGate(AnswerGate):
    """Answer when the signal reaches the threshold and some claim is left.

    An answer with no text or no claim left is always withheld. A disabled gate
    answers everything else, and reports threshold 0.
    """

    def __init__(self, threshold: float, enabled: bool, signal: GateSignal) -> None:
        if not 0 <= threshold <= 1:
            raise ValueError("the threshold must be in [0, 1]")
        self.threshold = threshold
        self.enabled = enabled
        self.signal = signal

    def decide(self, correction: CorrectionResult, confidence: float) -> GateDecision:
        threshold = self.threshold if self.enabled else 0.0
        answer = has_answer(correction) and confidence >= threshold
        return GateDecision(
            answer=answer, confidence=confidence, threshold=threshold, signal=self.signal
        )


def has_answer(correction: CorrectionResult) -> bool:
    """Whether any text and any claim is left to show."""
    left = any(claim.status is not ClaimStatus.DELETED for claim in correction.final_claims)
    return bool(correction.text.strip()) and left


def denominator(correction: CorrectionResult, draft_claims: int) -> int:
    """The claims a signal is averaged over: those of the DRAFT.

    Deleted claims stay in it. Dividing by the remaining claims would give every
    answer a perfect score after deletion, and the gate would never abstain. The
    `rewrite` baseline's claims are those of its new answer, which may be more than
    the draft had, so it is the larger of the two counts.
    """
    if draft_claims < 0:
        raise ValueError("draft_claims must not be negative")
    return max(draft_claims, len(correction.final_claims))


def supported_fraction(correction: CorrectionResult, draft_claims: int) -> float:
    """Supported and repaired claims after correction over the draft's claims.

    A draft without claims scores 0.
    """
    total = denominator(correction, draft_claims)
    if not total:
        return 0.0
    supported = sum(claim.status in SUPPORTED_STATUSES for claim in correction.final_claims)
    return supported / total


def mean_support_score(correction: CorrectionResult, draft_claims: int) -> float:
    """The verifier's mean support score over the draft's claims; deleted ones score 0."""
    total = denominator(correction, draft_claims)
    if not total:
        return 0.0
    scores = [v.score for v in correction.final_verifications if v is not None]
    return sum(scores) / total


def logprob_confidence(mean_logprob: float) -> float:
    """Turn a mean token log-probability into the geometric-mean token probability."""
    if mean_logprob > 0:
        raise ValueError("a log-probability is never positive")
    return math.exp(mean_logprob)


def signal_value(result: PipelineResult, signal: GateSignal) -> float:
    """The value of a gate signal in a verified_rag result.

    Raises:
        ValueError: if the result did not record that signal.
    """
    value = result.support_fraction if signal == "support_fraction" else result.model_confidence
    if value is None:
        raise ValueError(f"{result.example_id}: the trace did not record {signal}")
    return value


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
