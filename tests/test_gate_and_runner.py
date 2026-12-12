"""Tests for the answer gate and for verified_rag wired through the pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
from test_policies import (
    CONFIG,
    DRAFT_TEXT,
    P1,
    P2,
    P4,
    QUESTION,
    SPLITTER,
    FakeGenerator,
    FakeVerifier,
    policy_config,
)

from grounded_qa.pipeline.gate import SupportFractionGate, supported_fraction
from grounded_qa.pipeline.policies import build_policy
from grounded_qa.pipeline.retriever import Retriever
from grounded_qa.pipeline.runner import CorrectionStages, Pipeline, build_gate
from grounded_qa.types import (
    Claim,
    ClaimStatus,
    CorrectionResult,
    Generation,
    PipelineResult,
    ScoredPassage,
)
from grounded_qa.utils.cache import DiskCache


def claim(number: int, status: ClaimStatus) -> Claim:
    """A claim with a status."""
    return Claim(claim_id=number, text=f"Claim {number}.", cited_passage_ids=(), sentence_index=0)\
        .with_status(status)  # fmt: skip


def correction(statuses: Sequence[ClaimStatus], text: str = "Some text.") -> CorrectionResult:
    """A correction whose final claims have these statuses."""
    claims = [claim(n, status) for n, status in enumerate(statuses)]
    verifier = FakeVerifier()
    checks = [
        None
        if c.status is ClaimStatus.DELETED
        else verifier.verify(c, [P1.passage]).model_copy(update={"claim": c})
        for c in claims
    ]
    return CorrectionResult(
        policy="selective",
        text=text,
        final_claims=tuple(claims),
        final_verifications=tuple(checks),
        passages=(),
        actions=(),
        rewrite=None,
        extra_seconds=0,
        extra_prompt_tokens=0,
        extra_completion_tokens=0,
    )


S, R, D, U = (
    ClaimStatus.SUPPORTED,
    ClaimStatus.REPAIRED,
    ClaimStatus.DELETED,
    ClaimStatus.UNSUPPORTED,
)


@pytest.mark.parametrize(
    ("statuses", "draft_claims", "fraction"),
    [
        ([S, R, D, U], 4, 0.5),  # Deleted claims stay in the denominator.
        ([S, D, D], 3, 1 / 3),
        ([D, D], 2, 0.0),
        ([], 0, 0.0),  # No claims: nothing is supported.
        ([S, S, S], 2, 1.0),  # A rewrite with more claims than the draft.
        ([S], 3, 1 / 3),  # A rewrite with fewer claims than the draft.
    ],
)
def test_supported_fraction_divides_by_the_draft_claims(
    statuses: list[ClaimStatus], draft_claims: int, fraction: float
) -> None:
    assert supported_fraction(correction(statuses), draft_claims) == pytest.approx(fraction)


def test_gate_answers_at_or_above_its_threshold() -> None:
    gate = SupportFractionGate(0.5, enabled=True)
    assert gate.decide(correction([S, D]), 2).answer
    decision = gate.decide(correction([S, D, D]), 3)
    assert not decision.answer
    assert (decision.confidence, decision.threshold) == (pytest.approx(1 / 3), 0.5)


def test_gate_always_withholds_an_empty_answer() -> None:
    for gate in (SupportFractionGate(0.0, True), SupportFractionGate(0.9, False)):
        assert not gate.decide(correction([S], text="  "), 1).answer


def test_a_disabled_gate_answers_everything_with_text() -> None:
    decision = SupportFractionGate(0.9, enabled=False).decide(correction([D, D, S]), 3)
    assert decision.answer and decision.threshold == 0.0


def test_a_calibrated_gate_is_left_to_the_calibration_step() -> None:
    assert build_gate(CONFIG) is not None  # tiny.yaml uses a fixed threshold.
    calibrated = CONFIG.gate.model_copy(update={"threshold_source": "calibrated"})
    assert build_gate(CONFIG.model_copy(update={"gate": calibrated})) is None
    disabled = calibrated.model_copy(update={"enabled": False})
    assert isinstance(build_gate(CONFIG.model_copy(update={"gate": disabled})), SupportFractionGate)


class DraftingGenerator(FakeGenerator):
    """Drafts a fixed cited answer, then repairs with scripted replies."""

    def __init__(self, draft: str, repairs: Sequence[str] = ()) -> None:
        super().__init__(repairs)
        self.draft = draft

    def cited_answer(self, question: str, passages: Sequence[ScoredPassage]) -> Generation:
        return Generation(
            text=self.draft, prompt_tokens=50, completion_tokens=10, passages_used=len(passages)
        )


class ScriptedRetriever(Retriever):
    """Returns the draft's passages for the first query and others afterwards."""

    def __init__(self, first: Sequence[ScoredPassage], later: Sequence[ScoredPassage]) -> None:
        self.answers = [list(first), list(later)]
        self.queries: list[str] = []

    def retrieve(self, query: str, top_k: int) -> list[ScoredPassage]:
        self.queries.append(query)
        return self.answers[min(len(self.queries) - 1, 1)][:top_k]


def verified_pipeline(
    tmp_path: Path,
    generator: DraftingGenerator,
    later: Sequence[ScoredPassage] = (),
    threshold: float | None = 0.5,
    **policy: object,
) -> tuple[Pipeline, ScriptedRetriever]:
    """A verified_rag pipeline built from fakes."""
    retriever = ScriptedRetriever([P1, P2], later)
    gate = None if threshold is None else SupportFractionGate(threshold, enabled=True)
    stages = CorrectionStages(
        splitter=SPLITTER,
        verifier=FakeVerifier(),
        policy=build_policy(policy_config(**policy), SPLITTER),
        gate=gate,
    )
    pipeline = Pipeline("verified_rag", generator, retriever, 2, DiskCache(tmp_path), stages)
    return pipeline, retriever


def test_verified_rag_repairs_and_answers(tmp_path: Path) -> None:
    generator = DraftingGenerator(DRAFT_TEXT, ["The Seine flows through Paris [2]."])
    pipeline, retriever = verified_pipeline(tmp_path, generator)
    result = pipeline.run("q1", "popqa", QUESTION)
    assert result.draft.text == DRAFT_TEXT  # Kept for the harm rate.
    assert [v.supported for v in result.verifications] == [True, False]
    assert result.final_answer == (
        "Paris is the capital of France [1]. The Seine flows through Paris [2]."
    )
    assert result.support_fraction == 1.0
    assert result.decision is not None and result.decision.answer
    assert set(result.stage_seconds) == {
        "retrieve",
        "generate",
        "split",
        "verify",
        "correct",
        "gate",
    }
    assert result.prompt_tokens == 50 + 30 and result.completion_tokens == 10 + 5
    assert retriever.queries == [QUESTION, f"{QUESTION} The Seine flows through Lyon."]
    again = PipelineResult.model_validate_json(result.model_dump_json())
    assert again == result


def test_verified_rag_abstains_when_deletion_leaves_too_little(tmp_path: Path) -> None:
    generator = DraftingGenerator(DRAFT_TEXT, ["NONE"])
    pipeline, _ = verified_pipeline(tmp_path, generator, threshold=0.75)
    result = pipeline.run("q1", "popqa", QUESTION)
    assert result.correction is not None
    assert result.correction.text == "Paris is the capital of France [1]."  # Before the gate.
    assert result.support_fraction == 0.5
    assert result.decision is not None and not result.decision.answer
    assert result.final_answer is None


def test_verified_rag_never_answers_with_nothing_left(tmp_path: Path) -> None:
    draft = "The Seine flows through Lyon [2]."
    pipeline, _ = verified_pipeline(tmp_path, DraftingGenerator(draft), repair=False)
    result = pipeline.run("q1", "popqa", QUESTION)
    assert result.support_fraction == 0.0
    assert result.final_answer is None


def test_a_calibrated_gate_leaves_the_decision_for_later(tmp_path: Path) -> None:
    generator = DraftingGenerator(DRAFT_TEXT, ["NONE"])
    pipeline, _ = verified_pipeline(tmp_path, generator, threshold=None)
    result = pipeline.run("q1", "popqa", QUESTION)
    assert result.decision is None
    assert result.support_fraction == 0.5
    assert result.final_answer == "Paris is the capital of France [1]."


def test_the_correction_can_use_passages_found_for_a_claim(tmp_path: Path) -> None:
    generator = DraftingGenerator(DRAFT_TEXT, ["The Seine also flows through Troyes [3]."])
    pipeline, _ = verified_pipeline(tmp_path, generator, later=[P4])
    result = pipeline.run("q1", "popqa", QUESTION)
    assert [p.passage.passage_id for p in result.passages] == ["d1:0", "d2:0"]  # The draft's.
    assert result.correction is not None
    assert [p.passage.passage_id for p in result.correction.passages] == ["d1:0", "d2:0", "d4:0"]
    assert result.final_answer is not None and result.final_answer.endswith("Troyes [3].")


def test_pipeline_checks_the_stages_match_the_method(tmp_path: Path) -> None:
    generator = DraftingGenerator(DRAFT_TEXT)
    retriever = ScriptedRetriever([P1], [])
    with pytest.raises(ValueError, match="correction stages"):
        Pipeline("verified_rag", generator, retriever, 2, DiskCache(tmp_path))
    with pytest.raises(ValueError, match="retriever"):
        Pipeline("no_rag", generator, retriever, 2, DiskCache(tmp_path))
