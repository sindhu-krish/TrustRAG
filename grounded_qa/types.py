"""Data passed between pipeline stages. All types are immutable and JSON-ready."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Record(BaseModel):
    """Base for pipeline data: immutable, and unknown fields are errors."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Document(Record):
    """A source text before chunking. Build it with `create`."""

    doc_id: str
    title: str
    text: str
    source: str

    @classmethod
    def create(cls, title: str, text: str, source: str) -> Document:
        """Normalize whitespace and derive `doc_id` from the content.

        The same text always gets the same id, whichever dataset it came from.
        """
        title, text = " ".join(title.split()), " ".join(text.split())
        doc_id = hashlib.sha256(f"{title}\n{text}".encode()).hexdigest()[:16]
        return cls(doc_id=doc_id, title=title, text=text, source=source)


class Passage(Record):
    """A chunk of a document: the unit of retrieval and of evidence."""

    passage_id: str  # "<doc_id>:<chunk number>"
    title: str
    text: str
    source: str

    @property
    def doc_id(self) -> str:
        """The document this passage was cut from."""
        return self.passage_id.partition(":")[0]

    @property
    def search_text(self) -> str:
        """What both indexes see: the title gives a chunk its missing context."""
        return f"{self.title}\n{self.text}"


@dataclass(frozen=True)
class QAExample:
    """One question in the format shared by all datasets.

    `gold_passages` holds whole documents; a retrieved passage is gold when its
    `doc_id` matches one. None means the dataset names no gold passages, and an
    empty list means that no passage answers the question.
    """

    id: str
    question: str
    gold_answers: list[str]
    answerable: bool
    dataset: str
    gold_passages: list[Document] | None = None

    def __post_init__(self) -> None:
        if self.answerable != bool(self.gold_answers):
            raise ValueError(f"{self.dataset} {self.id}: answerable must match gold_answers")


class ScoredPassage(Record):
    """A retrieved passage. Lists of these are ordered best first."""

    passage: Passage
    score: float


class Generation(Record):
    """Text written by the generator, with its token counts."""

    text: str
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    passages_used: int = Field(ge=0)  # The first n passages, numbered [1] to [n].


class ClaimStatus(str, Enum):
    """Where a claim stands in verification and correction."""

    PENDING = "pending"  # Not verified yet.
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    REPAIRED = "repaired"  # Rewritten, and the rewrite was verified.
    DELETED = "deleted"


@dataclass(frozen=True)
class Claim:
    """One claim taken from an answer: a sentence, or several merged ones.

    `citations` keeps every number written in the answer, in order, so the
    answer can be rebuilt as it was. Numbers that name no retrieved passage are
    also listed in `invalid_citations`, for citation precision.
    """

    claim_id: int  # Position among the answer's claims, from 0.
    text: str  # Without citation markers.
    cited_passage_ids: tuple[str, ...]  # From the valid citations, in order.
    sentence_index: int  # The answer sentence this claim starts at, from 0.
    status: ClaimStatus = ClaimStatus.PENDING
    citations: tuple[int, ...] = ()
    invalid_citations: tuple[int, ...] = ()
    bullet: bool = False  # Written as a list item.

    def __post_init__(self) -> None:
        if self.claim_id < 0 or self.sentence_index < 0:
            raise ValueError("claim_id and sentence_index must not be negative")
        if not self.text.strip():
            raise ValueError("a claim needs text")
        if not set(self.invalid_citations) <= set(self.citations):
            raise ValueError("invalid_citations must be a subset of citations")

    def with_status(self, status: ClaimStatus) -> Claim:
        """Return a copy with another status."""
        return replace(self, status=status)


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


Method = Literal["no_rag", "vanilla_rag"]


class PipelineResult(Record):
    """Everything produced for one question.

    The baselines answer with their draft. The full method will also fill
    `correction` and `decision`, and keep the draft, because harm rate compares the
    draft with the corrected text and must not depend on the gate.
    """

    example_id: str
    dataset: str
    question: str
    method: Method
    passages: tuple[ScoredPassage, ...]  # Those in the prompt; empty for no_rag.
    draft: Generation
    final_answer: str | None  # None when the system abstains.
    stage_seconds: dict[str, float]
    cache_hits: int = Field(ge=0)  # Latencies are only real when this is 0.
    correction: CorrectionResult | None = None
    decision: GateDecision | None = None

    @property
    def prompt_tokens(self) -> int:
        """Prompt tokens of all generator calls."""
        return self.draft.prompt_tokens

    @property
    def completion_tokens(self) -> int:
        """Generated tokens of all generator calls."""
        return self.draft.completion_tokens


class TraceRecord(Record):
    """One line of a trace file.

    The gold answers are added after the pipeline has run, for evaluation only.
    """

    run_id: str
    experiment_hash: str
    tiny_mode: bool
    gold_answers: tuple[str, ...]
    answerable: bool
    result: PipelineResult
