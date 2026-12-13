"""Question-level metrics over `QuestionScore`s. Every function here is pure.

Conventions:
- Correctness, harm and fix rates count answerable questions only: an unanswerable
  question has no correct answer to keep or break.
- Harm and fix rates compare the draft with the CORRECTED answer, before the gate,
  so they measure the policy alone. Abstaining on a correct answer is reported
  apart, as over-abstention. `harm_after_gate` counts both: draft correct, final
  answer wrong or withheld.
- Coverage, selective accuracy and the risk-coverage curve count every question:
  answering an unanswerable question is an error.
- Metrics that need the gate's decision are None while a calibrated gate has not
  decided. Every rate is None, never 0, when its denominator is empty.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from grounded_qa.eval.claims import ClaimCounts
from grounded_qa.eval.scoring import AnswerScore, QuestionScore
from grounded_qa.validation.metrics import calibration, expected_calibration_error

Metric = Callable[[Sequence[QuestionScore]], float | None]
STAGES = ("draft", "corrected", "final")


def ratio(numerator: float, denominator: float) -> float | None:
    """Divide, or None when the denominator is 0."""
    return numerator / denominator if denominator else None


def answer(question: QuestionScore, stage: str) -> AnswerScore:
    """The score of one of the question's three answers."""
    return getattr(question, stage)  # type: ignore[no-any-return]


def answerable(questions: Sequence[QuestionScore]) -> list[QuestionScore]:
    """The questions that have a correct answer."""
    return [q for q in questions if q.answerable]


def decided(questions: Sequence[QuestionScore]) -> bool:
    """Whether the gate decided every question, so gate metrics are defined."""
    return bool(questions) and all(q.abstained is not None for q in questions)


def accuracy(stage: str) -> Metric:
    """Share of answerable questions whose answer at `stage` is correct."""

    def metric(questions: Sequence[QuestionScore]) -> float | None:
        pool = answerable(questions)
        return ratio(sum(answer(q, stage).correct for q in pool), len(pool))

    return metric


def mean_answer(stage: str, field: str) -> Metric:
    """Mean EM or F1 of the answer at `stage`, over answerable questions."""

    def metric(questions: Sequence[QuestionScore]) -> float | None:
        pool = answerable(questions)
        return ratio(sum(getattr(answer(q, stage), field) for q in pool), len(pool))

    return metric


def harm_rate(questions: Sequence[QuestionScore]) -> float | None:
    """P(corrected answer wrong | draft correct), before the gate. The key metric."""
    pool = [q for q in answerable(questions) if q.draft.correct]
    return ratio(sum(not q.corrected.correct for q in pool), len(pool))


def fix_rate(questions: Sequence[QuestionScore]) -> float | None:
    """P(corrected answer correct | draft wrong), before the gate."""
    pool = [q for q in answerable(questions) if not q.draft.correct]
    return ratio(sum(q.corrected.correct for q in pool), len(pool))


def harm_after_gate(questions: Sequence[QuestionScore]) -> float | None:
    """P(final answer wrong or withheld | draft correct)."""
    if not decided(questions):
        return None
    pool = [q for q in answerable(questions) if q.draft.correct]
    return ratio(sum(not q.final.correct for q in pool), len(pool))


def fix_after_gate(questions: Sequence[QuestionScore]) -> float | None:
    """P(final answer correct | draft wrong)."""
    if not decided(questions):
        return None
    pool = [q for q in answerable(questions) if not q.draft.correct]
    return ratio(sum(q.final.correct for q in pool), len(pool))


def over_abstention_rate(questions: Sequence[QuestionScore]) -> float | None:
    """P(withheld | corrected answer correct)."""
    if not decided(questions):
        return None
    pool = [q for q in answerable(questions) if q.corrected.correct]
    return ratio(sum(bool(q.abstained) for q in pool), len(pool))


def coverage(questions: Sequence[QuestionScore]) -> float | None:
    """Share of all questions that are answered."""
    if not decided(questions):
        return None
    return ratio(sum(not q.abstained for q in questions), len(questions))


def selective_accuracy(questions: Sequence[QuestionScore]) -> float | None:
    """Share of answered questions answered correctly (unanswerable ones count wrong)."""
    if not decided(questions):
        return None
    pool = [q for q in questions if not q.abstained]
    return ratio(sum(q.final.correct for q in pool), len(pool))


@dataclass(frozen=True)
class Detection:
    """Unanswerable-question detection: positive = unanswerable, flagged = withheld."""

    precision: float | None
    recall: float | None
    f1: float | None
    unanswerable: int


def unanswerable_detection(questions: Sequence[QuestionScore]) -> Detection | None:
    """How well withholding picks out the unanswerable questions (SQuAD 2.0)."""
    if not decided(questions) or all(q.answerable for q in questions):
        return None
    tp = sum(not q.answerable and bool(q.abstained) for q in questions)
    fp = sum(q.answerable and bool(q.abstained) for q in questions)
    fn = sum(not q.answerable and not q.abstained for q in questions)
    return Detection(
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        unanswerable=tp + fn,
    )


def unanswerable_f1(questions: Sequence[QuestionScore]) -> float | None:
    """F1 of unanswerable-question detection."""
    found = unanswerable_detection(questions)
    return found.f1 if found else None


def claim_totals(questions: Sequence[QuestionScore], stage: str) -> ClaimCounts | None:
    """Summed claim counts of the draft or the final answers; None without claims."""
    counts = [q.draft_claims if stage == "draft" else q.final_claims for q in questions]
    if any(c is None for c in counts):
        return None
    return sum((c for c in counts if c is not None), ClaimCounts())


def claim_rate(stage: str, numerator: str, denominator: str, complement: bool = False) -> Metric:
    """A ratio of two claim counts, pooled over the questions' answers."""

    def metric(questions: Sequence[QuestionScore]) -> float | None:
        totals = claim_totals(questions, stage)
        if totals is None:
            return None
        value = ratio(getattr(totals, numerator), getattr(totals, denominator))
        return None if value is None else (1 - value if complement else value)

    return metric


def unsupported_claim_rate(stage: str) -> Metric:
    """Share of the answers' claims the verifier does not support."""
    return claim_rate(stage, "unsupported", "claims")


def citing(metric: Metric, stage: str) -> Metric:
    """None for a group whose answers cite nothing at all: a method that does not cite
    (CRAG) has no citation quality to measure, rather than a quality of 0."""

    def wrapped(questions: Sequence[QuestionScore]) -> float | None:
        totals = claim_totals(questions, stage)
        if totals is None or totals.citations == 0:
            return None
        return metric(questions)

    return wrapped


def citation_recall(stage: str) -> Metric:
    """ALCE citation recall: share of claims supported by the passages they cite."""
    return citing(claim_rate(stage, "citation_supported", "claims"), stage)


def citation_precision(stage: str) -> Metric:
    """ALCE citation precision: share of valid citations that are needed."""
    return citing(claim_rate(stage, "precise_citations", "valid_citations"), stage)


def invalid_citation_rate(stage: str) -> Metric:
    """Share of citation numbers that name no passage."""
    return claim_rate(stage, "invalid_citations", "citations")


def cited_sentences(questions: Sequence[QuestionScore]) -> float | None:
    """Mean share of cited sentences in the shown answers that have sentences."""
    shares = [q.cited_sentences for q in questions if q.cited_sentences is not None]
    return ratio(sum(shares), len(shares))


def transitions(questions: Sequence[QuestionScore]) -> dict[str, int]:
    """Counts of answerable questions by draft and corrected (2x2) and final outcome.

    Keys: `draft_<c|w>_corrected_<c|w>`, and `draft_<c|w>_final_<c|w|withheld>` when
    the gate decided every question.
    """
    pool = answerable(questions)
    counts: dict[str, int] = {}
    for draft in (True, False):
        mine = [q for q in pool if q.draft.correct == draft]
        d = "c" if draft else "w"
        for corrected in (True, False):
            key = f"draft_{d}_corrected_{'c' if corrected else 'w'}"
            counts[key] = sum(q.corrected.correct == corrected for q in mine)
        if decided(questions):
            counts[f"draft_{d}_final_c"] = sum(q.final.correct for q in mine)
            counts[f"draft_{d}_final_w"] = sum(
                not q.final.correct and not q.abstained for q in mine
            )
            counts[f"draft_{d}_final_withheld"] = sum(bool(q.abstained) for q in mine)
    return counts


@dataclass(frozen=True)
class CurvePoint:
    """Answering the questions whose signal reaches `threshold`."""

    threshold: float
    answered: int
    coverage: float
    risk: float


def risk_coverage(questions: Sequence[QuestionScore], signal: str) -> list[CurvePoint] | None:
    """The risk-coverage curve of a gate signal, from a sweep of thresholds.

    Uses the stored signal values and the corrected answers, so no model is run.
    A question without an answer left is withheld at every threshold. Each
    distinct signal value is one threshold, from the highest down. None if the
    signal was not recorded.

    Raises:
        ValueError: if only some questions recorded the signal.
    """
    candidates = [q for q in questions if q.has_answer]
    values = [q.signals.get(signal) for q in candidates]
    if not questions or all(v is None for v in values):
        return None
    if any(v is None for v in values):
        raise ValueError(f"{signal} is missing from some traces of one group")
    scores = np.array(values, dtype=float)
    wrong = np.array([not q.corrected.correct for q in candidates])
    points = []
    for threshold in sorted(set(scores.tolist()), reverse=True):
        answered = scores >= threshold
        count = int(answered.sum())
        points.append(
            CurvePoint(
                threshold=float(threshold),
                answered=count,
                coverage=count / len(questions),
                risk=float(wrong[answered].mean()),
            )
        )
    return points


def area_under_risk_coverage(points: Sequence[CurvePoint] | None) -> float | None:
    """Mean risk over the coverage range the signal reaches (lower is better).

    The trapezoid area under risk against coverage, with the first point's risk
    held from coverage 0, divided by the largest coverage reached. None without
    points.
    """
    if not points:
        return None
    coverages = [0.0] + [p.coverage for p in points]
    risks = [points[0].risk] + [p.risk for p in points]
    area = sum(
        (coverages[i] - coverages[i - 1]) * (risks[i] + risks[i - 1]) / 2
        for i in range(1, len(coverages))
    )
    return area / coverages[-1]


def aurc(signal: str) -> Metric:
    """The area under the risk-coverage curve of one signal, as a metric."""

    def metric(questions: Sequence[QuestionScore]) -> float | None:
        return area_under_risk_coverage(risk_coverage(questions, signal))

    return metric


def signal_calibration_error(signal: str, bins: int) -> Metric:
    """ECE of a signal against the corrected answer's correctness."""

    def metric(questions: Sequence[QuestionScore]) -> float | None:
        pool = [q for q in questions if q.has_answer and q.signals.get(signal) is not None]
        if not pool:
            return None
        scores = np.array([q.signals[signal] for q in pool], dtype=float)
        correct = np.array([q.corrected.correct for q in pool])
        return expected_calibration_error(calibration(correct, scores, bins))

    return metric


@dataclass(frozen=True)
class Spread:
    """Mean and 95th percentile of a per-question quantity."""

    mean: float
    p95: float
    n: int


def spread(values: Sequence[float]) -> Spread | None:
    """Mean and linear-interpolation 95th percentile; None for no values."""
    if not values:
        return None
    array = np.asarray(values, dtype=float)
    return Spread(float(array.mean()), float(np.percentile(array, 95)), len(values))


def stage_latency(questions: Sequence[QuestionScore]) -> dict[str, Spread]:
    """Latency per stage, and `total`, over the questions that ran each stage."""
    stages = sorted({stage for q in questions for stage in q.stage_seconds})
    found = {
        stage: spread([q.stage_seconds[stage] for q in questions if stage in q.stage_seconds])
        for stage in stages
    }
    found["total"] = spread([sum(q.stage_seconds.values()) for q in questions])
    return {stage: value for stage, value in found.items() if value is not None}


def tokens_per_query(questions: Sequence[QuestionScore]) -> Spread | None:
    """Generator tokens per question, correction included."""
    return spread([float(q.tokens) for q in questions])
