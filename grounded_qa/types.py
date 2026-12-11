"""Data passed between pipeline stages. All types are immutable and JSON-ready."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Record(BaseModel):
    """Base for pipeline data: immutable, and unknown fields are errors."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class QAExample(Record):
    """One question with its gold answers. `gold_answers` is empty if unanswerable."""

    example_id: str
    question: str
    gold_answers: tuple[str, ...]

    @property
    def answerable(self) -> bool:
        """Whether the corpus is expected to contain an answer."""
        return bool(self.gold_answers)


class Document(Record):
    """A source document before chunking."""

    doc_id: str
    title: str
    text: str


class Passage(Record):
    """A chunk of a document: the unit of retrieval and of evidence."""

    passage_id: str
    doc_id: str
    title: str
    text: str


class ScoredPassage(Record):
    """A retrieved passage. Lists of these are ordered best first."""

    passage: Passage
    score: float


class DraftAnswer(Record):
    """The generator's cited answer, before any verification."""

    text: str


class Claim(Record):
    """One sentence-level claim taken from an answer."""

    index: int = Field(ge=0)
    text: str = Field(min_length=1)
    cited_passage_ids: tuple[str, ...] = ()


class Verdict(Record):
    """The external verifier's judgement of one claim."""

    claim: Claim
    support_score: float = Field(ge=0, le=1)
    supported: bool
    best_passage_id: str | None  # None only when there was no evidence at all.


class ClaimAction(str, Enum):
    """What the correction policy did with a claim."""

    KEPT = "kept"
    REPAIRED = "repaired"
    DELETED = "deleted"


class ClaimOutcome(Record):
    """The history of one draft claim through correction."""

    before: Verdict
    action: ClaimAction
    after: Verdict | None  # None exactly when the claim was deleted.

    @model_validator(mode="after")
    def _deleted_claims_have_no_verdict(self) -> ClaimOutcome:
        if (self.action is ClaimAction.DELETED) != (self.after is None):
            raise ValueError("`after` must be None exactly when the claim was deleted")
        return self


class CorrectionResult(Record):
    """The corrected answer, with one outcome per draft claim (deleted ones too)."""

    text: str
    outcomes: tuple[ClaimOutcome, ...]


class GateDecision(Record):
    """Whether to answer, and the numbers behind the decision."""

    answer: bool
    confidence: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)


class PipelineResult(Record):
    """Everything produced for one question.

    The draft, the corrected text and the gate decision are all kept, because
    harm rate compares the first two and must not depend on the third.
    """

    example_id: str
    question: str
    evidence: tuple[ScoredPassage, ...]
    draft: DraftAnswer
    correction: CorrectionResult
    decision: GateDecision

    @property
    def final_answer(self) -> str | None:
        """The text shown to the user, or None when the system abstains."""
        return self.correction.text if self.decision.answer else None


class TraceRecord(Record):
    """One line of a trace file."""

    run_id: str
    experiment_hash: str
    tiny_mode: bool
    result: PipelineResult
    stage_seconds: dict[str, float]
    cache_hits: int = Field(ge=0)  # Latencies are only valid when this is 0.
