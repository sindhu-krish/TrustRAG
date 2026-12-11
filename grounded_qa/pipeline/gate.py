"""The answer gate: calibrated abstention."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from grounded_qa.types import CorrectionResult, GateDecision


class AnswerGate(ABC):
    """Decides whether a corrected answer is shown or withheld."""

    @abstractmethod
    def decide(self, correction: CorrectionResult) -> GateDecision:
        """Return the decision with the confidence and threshold behind it."""


class SupportFractionGate(AnswerGate):
    """Abstain when too few of the draft's claims ended up supported."""

    def __init__(self, threshold: float, enabled: bool = True) -> None:
        self.threshold = threshold
        self.enabled = enabled

    def decide(self, correction: CorrectionResult) -> GateDecision:
        # TODO: use `supported_fraction`. An answer with no text left is always
        # withheld. A disabled gate answers everything else.
        raise NotImplementedError


def supported_fraction(correction: CorrectionResult) -> float:
    """Return supported claims after correction divided by claims in the DRAFT.

    Deleted claims stay in the denominator. Dividing by the remaining claims
    would give every answer a perfect score after deletion, and the gate would
    never abstain. A draft without claims scores 0.
    """
    raise NotImplementedError  # TODO


def fit_threshold(
    confidences: Sequence[float], correct: Sequence[bool], target_risk: float
) -> float:
    """Return the lowest threshold whose answered questions meet `target_risk`.

    Must be called with calibration-split data only. Risk is the error rate among
    the questions that would be answered.
    """
    # TODO: decide between plain empirical risk and an upper confidence bound,
    # and what to return when no threshold reaches the target.
    raise NotImplementedError
