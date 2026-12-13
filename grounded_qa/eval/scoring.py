"""Turn trace records into per-question scores. Everything comes from the traces.

Three answers are scored for every question:

- draft:     what the generator wrote first.
- corrected: the answer after the correction policy, before the gate. Harm and fix
             rates compare it with the draft, so they do not depend on the gate.
- final:     what is shown after the gate. An abstention scores as wrong.

For the methods without correction (no_rag, vanilla_rag, self_rag, crag) all three
are the draft. Their claims come from splitting the answer, and are only scored by
the independent verifier: the pipeline's own scores exist for verified_rag only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from grounded_qa.config import EvalConfig
from grounded_qa.eval.claims import AnswerClaims, ClaimCounts, Rescorer, stored_counts
from grounded_qa.eval.metrics import citation_rate, exact_match, judge, token_f1
from grounded_qa.pipeline.gate import has_answer
from grounded_qa.pipeline.splitter import ClaimSplitter
from grounded_qa.types import TraceRecord


@dataclass(frozen=True)
class AnswerScore:
    """The scores of one answer to one question."""

    em: float
    f1: float
    correct: bool  # By `eval.correctness_metric`; never for an unanswerable question.


@dataclass(frozen=True)
class QuestionScore:
    """Everything the metrics need about one question, from one trace record."""

    group: str  # The method, with the policy for verified_rag: the table's row label.
    dataset: str
    example_id: str
    answerable: bool
    draft: AnswerScore
    corrected: AnswerScore
    final: AnswerScore
    has_answer: bool  # Text and a claim are left: answered at a low enough threshold.
    abstained: bool | None  # None while a calibrated gate has not decided.
    signals: Mapping[str, float | None]  # Gate signals, by name.
    stage_seconds: Mapping[str, float]
    tokens: int  # Prompt and generated tokens of every generator call.
    cache_hits: int
    draft_claims: ClaimCounts | None  # None for methods that do not split claims.
    final_claims: ClaimCounts | None  # Of the shown answer; empty when it abstained.
    cited_sentences: float | None  # Share of the shown answer's sentences with citations.


def method_label(record: TraceRecord) -> str:
    """The method, with the correction policy for verified_rag."""
    correction = record.result.correction
    return f"{record.result.method}:{correction.policy}" if correction else record.result.method


def answer_score(
    prediction: str | None, record: TraceRecord, config: EvalConfig
) -> AnswerScore:
    """Score one answer against the record's gold answers."""
    golds = record.gold_answers
    return AnswerScore(
        em=exact_match(prediction, golds) if record.answerable else 0.0,
        f1=token_f1(prediction, golds) if record.answerable else 0.0,
        correct=judge(prediction, golds, record.answerable, config),
    )


def split_answer(record: TraceRecord, splitter: ClaimSplitter) -> AnswerClaims:
    """The claims of an answer without stored verifications, with its passages."""
    result = record.result
    text = (result.final_answer or "") if result.abstained is not True else ""
    claims = splitter.split(text, result.passages) if text.strip() else []
    return AnswerClaims(
        claims=tuple(claims), verifications=(), passages=tuple(h.passage for h in result.passages)
    )


def claim_answers(
    record: TraceRecord, splitter: ClaimSplitter | None
) -> tuple[AnswerClaims, AnswerClaims] | None:
    """The draft's claims and the shown answer's claims.

    For a method without correction they are the same split of its answer, and
    exist only when a splitter is given (with independent re-scoring); no_rag
    has no passages and no claims to check.
    """
    result, correction = record.result, record.result.correction
    if correction is None:
        if splitter is None or result.method == "no_rag":
            return None
        answer = split_answer(record, splitter)
        return answer, answer
    draft = AnswerClaims.of(
        result.claims, result.verifications, [hit.passage for hit in result.passages]
    )
    if result.abstained:
        shown = AnswerClaims(claims=(), verifications=(), passages=())
    else:
        shown = AnswerClaims.of(
            correction.final_claims,
            correction.final_verifications,
            [hit.passage for hit in correction.passages],
        )
    return draft, shown


def score_records(
    records: Sequence[TraceRecord],
    config: EvalConfig,
    rescorer: Rescorer | None,
    splitter: ClaimSplitter | None = None,
) -> list[QuestionScore]:
    """Score every record. With a rescorer, claims are judged by it, else self-graded.

    `splitter` splits the answers of methods without correction; it is needed
    exactly when there is a rescorer, since only the rescorer can score them.

    Raises:
        ValueError: if a splitter comes without a rescorer.
    """
    if splitter is not None and rescorer is None:
        raise ValueError("answers without stored scores can only be re-scored")
    answers = [claim_answers(record, splitter) for record in records]
    flat = [answer for pair in answers if pair for answer in pair]
    counted = rescorer.counts(flat) if rescorer else [stored_counts(a) for a in flat]
    found = iter(counted)
    scores = []
    for record, pair in zip(records, answers, strict=True):
        result, correction = record.result, record.result.correction
        draft_claims = final_claims = None
        if pair is not None:
            draft_claims, final_claims = next(found), next(found)
        corrected_text = (correction.text.strip() or None) if correction else result.draft.text
        abstained = result.abstained
        if abstained is None and correction is None:
            abstained = False  # Traces of the baselines from before `abstained`.
        shown = None if abstained else result.final_answer
        scores.append(
            QuestionScore(
                group=method_label(record),
                dataset=result.dataset,
                example_id=result.example_id,
                answerable=record.answerable,
                draft=answer_score(result.draft.text, record, config),
                corrected=answer_score(corrected_text, record, config),
                final=answer_score(shown, record, config),
                has_answer=has_answer(correction) if correction else bool(corrected_text),
                abstained=abstained,
                signals={
                    "support_fraction": result.support_fraction,
                    "model_confidence": result.model_confidence,
                },
                stage_seconds=dict(result.stage_seconds),
                tokens=result.prompt_tokens + result.completion_tokens,
                cache_hits=result.cache_hits,
                draft_claims=draft_claims,
                final_claims=final_claims,
                cited_sentences=None if result.method == "no_rag" else citation_rate(shown),
            )
        )
    return scores
