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
    Claim,
    ClaimAction,
    ClaimOutcome,
    CorrectionResult,
    DraftAnswer,
    GateDecision,
    PipelineResult,
    Verdict,
)

VERDICT = Verdict(
    claim=Claim(index=0, text="Paris is in France."),
    support_score=0.9,
    supported=True,
    best_passage_id="p1",
)


def make_result(answer: bool) -> PipelineResult:
    """Build a one-claim result with the given gate decision."""
    outcome = ClaimOutcome(before=VERDICT, action=ClaimAction.KEPT, after=VERDICT)
    return PipelineResult(
        example_id="q1",
        question="Where is Paris?",
        evidence=(),
        draft=DraftAnswer(text=VERDICT.claim.text),
        correction=CorrectionResult(text=VERDICT.claim.text, outcomes=(outcome,)),
        decision=GateDecision(answer=answer, confidence=1.0, threshold=0.5),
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
    assert Generator.__abstractmethods__ == {"draft", "repair"}


@pytest.mark.parametrize(
    ("action", "after"), [(ClaimAction.DELETED, VERDICT), (ClaimAction.KEPT, None)]
)
def test_only_deleted_claims_lack_a_final_verdict(
    action: ClaimAction, after: Verdict | None
) -> None:
    with pytest.raises(ValidationError, match="exactly when"):
        ClaimOutcome(before=VERDICT, action=action, after=after)


def test_final_answer_is_none_when_abstaining() -> None:
    assert make_result(answer=True).final_answer == "Paris is in France."
    assert make_result(answer=False).final_answer is None


def test_pipeline_result_survives_json() -> None:
    result = make_result(answer=True)
    assert PipelineResult.model_validate_json(result.model_dump_json()) == result
