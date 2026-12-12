"""Tests for the package structure and the rules built into the data types."""

from __future__ import annotations

import importlib
import pkgutil

import pytest
from pydantic import ValidationError

import grounded_qa
from grounded_qa.pipeline.gate import AnswerGate
from grounded_qa.pipeline.generator import Generator
from grounded_qa.pipeline.policies import CorrectionPolicy
from grounded_qa.pipeline.retriever import Retriever
from grounded_qa.pipeline.splitter import ClaimSplitter
from grounded_qa.pipeline.verifier import Verifier
from grounded_qa.types import (
    ActionLog,
    Claim,
    ClaimAction,
    ClaimStatus,
    CorrectionResult,
    Generation,
    PassageScore,
    PipelineResult,
    RepairAttempt,
    SupportLabel,
    VerificationResult,
)

VERDICT = VerificationResult(
    claim=Claim(claim_id=0, text="Paris is in France.", cited_passage_ids=(), sentence_index=0),
    score=0.9,
    label=SupportLabel.SUPPORTED,
    threshold=0.5,
    best_passage_id="p1",
    evidence_span=None,
    scope="retrieved",
    verifier="minicheck:test",
    passage_scores=(PassageScore(passage_id="p1", score=0.9, cited=False),),
)


def make_result(final_answer: str | None) -> PipelineResult:
    """Build a no_rag result with the given final answer."""
    return PipelineResult(
        example_id="q1",
        dataset="popqa",
        question="Where is Paris?",
        method="no_rag",
        passages=(),
        draft=Generation(text="Paris.", prompt_tokens=9, completion_tokens=3, passages_used=0),
        final_answer=final_answer,
        stage_seconds={"generate": 0.5},
        cache_hits=0,
    )


def test_every_module_imports() -> None:
    for module in pkgutil.walk_packages(grounded_qa.__path__, "grounded_qa."):
        importlib.import_module(module.name)


@pytest.mark.parametrize(
    "interface", [Retriever, Generator, ClaimSplitter, Verifier, CorrectionPolicy, AnswerGate]
)
def test_interfaces_are_abstract(interface: type) -> None:
    with pytest.raises(TypeError, match="abstract"):
        interface()


def test_generator_interface_only_writes_text() -> None:
    assert Generator.__abstractmethods__ == {
        "closed_book",
        "cited_answer",
        "rewrite_answer",
        "repair",
    }


@pytest.mark.parametrize(
    ("action", "after"), [(ClaimAction.DELETED, VERDICT), (ClaimAction.KEPT, None)]
)
def test_only_deleted_claims_lack_a_final_claim(
    action: ClaimAction, after: VerificationResult | None
) -> None:
    with pytest.raises(ValidationError, match="exactly when"):
        ActionLog(
            claim_id=0,
            action=action,
            before=VERDICT.claim,
            after=after.claim if after else None,
            verification_before=VERDICT,
            verification_after=after,
            query=None,
            passages_added=(),
            attempts=(),
        )


def test_correction_result_needs_no_verdict_exactly_for_deleted_claims() -> None:
    deleted = VERDICT.claim.with_status(ClaimStatus.DELETED)
    with pytest.raises(ValidationError, match="deleted claims"):
        CorrectionResult(
            policy="selective",
            text="",
            final_claims=(deleted,),
            final_verifications=(VERDICT,),
            passages=(),
            actions=(),
            rewrite=None,
            extra_seconds=0,
            extra_prompt_tokens=0,
            extra_completion_tokens=0,
        )


def test_pipeline_result_survives_json() -> None:
    for result in (make_result("Paris."), make_result(None)):
        assert PipelineResult.model_validate_json(result.model_dump_json()) == result
    assert make_result("Paris.").completion_tokens == 3


def test_old_repair_attempts_get_an_outcome() -> None:
    proposal = Generation(text="NONE", prompt_tokens=1, completion_tokens=1, passages_used=0)
    old = {"proposal": proposal, "claim": None, "verification": None, "accepted": False}
    assert RepairAttempt.model_validate(old).outcome == "no_rewrite"
    with pytest.raises(ValidationError, match="accepted exactly"):
        RepairAttempt(
            proposal=proposal, claim=None, verification=None, accepted=True, outcome="no_rewrite"
        )
