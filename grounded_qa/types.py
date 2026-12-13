"""Data passed between pipeline stages. All types are immutable and JSON-ready."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Literal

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


class SupportLabel(str, Enum):
    """The verifier's decision about one claim."""

    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"


VerifierScope = Literal["cited", "retrieved"]


class PassageScore(Record):
    """How well one passage supports a claim: its best chunk's score."""

    passage_id: str
    score: float = Field(ge=0, le=1)
    cited: bool  # Whether the claim cites this passage.


class VerificationResult(Record):
    """The external verifier's judgement of one claim.

    `passage_scores` lists every passage that was checked, cited ones first. It
    is what the citation metrics need: which cited passages support the claim,
    and whether an uncited one does.
    """

    claim: Claim
    score: float = Field(ge=0, le=1)  # The best passage score, or 0 if none was checked.
    label: SupportLabel
    threshold: float = Field(ge=0, le=1)  # `label` is supported when `score` reaches it.
    best_passage_id: str | None  # None exactly when no passage was checked.
    evidence_span: str | None  # The best chunk, when the best passage was split.
    scope: VerifierScope
    verifier: str  # "<kind>:<model name>", so that traces show which verifier judged.
    passage_scores: tuple[PassageScore, ...]

    @model_validator(mode="after")
    def _consistent(self) -> VerificationResult:
        if (self.score >= self.threshold) != (self.label is SupportLabel.SUPPORTED):
            raise ValueError("label must be supported exactly when score >= threshold")
        best = max((p.score for p in self.passage_scores), default=0.0)
        if self.score != best:
            raise ValueError("score must be the best passage score")
        ids = [p.passage_id for p in self.passage_scores]
        if (self.best_passage_id is None) != (not ids) or (
            self.best_passage_id is not None and self.best_passage_id not in ids
        ):
            raise ValueError("best_passage_id must name a checked passage")
        return self

    @property
    def supported(self) -> bool:
        """Whether the claim counts as supported."""
        return self.label is SupportLabel.SUPPORTED

    @property
    def supporting_passage_ids(self) -> tuple[str, ...]:
        """The checked passages that reach the threshold on their own."""
        return tuple(p.passage_id for p in self.passage_scores if p.score >= self.threshold)

    @property
    def supported_by_citation(self) -> bool:
        """Whether a passage the claim cites reaches the threshold."""
        return any(p.cited and p.score >= self.threshold for p in self.passage_scores)


class ClaimAction(str, Enum):
    """What a correction policy did with one draft claim."""

    KEPT = "kept"  # Supported from the start; untouched.
    RESUPPORTED = "resupported"  # Supported by re-retrieved passages; only citations changed.
    REPAIRED = "repaired"  # Rewritten, and the rewrite passed the verifier.
    DELETED = "deleted"  # Still unsupported after every allowed step.
    UNCHANGED = "unchanged"  # Unsupported, but the policy does not correct (`none`).


RepairOutcome = Literal["accepted", "no_rewrite", "unsupported", "uncited"]


class RepairAttempt(Record):
    """One generator rewrite of a claim and the verifier's judgement of it.

    `outcome` says why it was accepted or not: `no_rewrite` (NONE or an empty
    reply), `unsupported` (the verifier rejects it), or `uncited` (supported, but
    by no passage it cites, when `policy.repair_requires_citation` is on).
    """

    proposal: Generation  # The generator's raw reply.
    claim: Claim | None  # The parsed rewrite; None when the reply was NONE or empty.
    verification: VerificationResult | None  # None when there was nothing to verify.
    accepted: bool
    outcome: RepairOutcome

    @model_validator(mode="before")
    @classmethod
    def _fill_outcome(cls, data: Any) -> Any:
        # Traces from before `outcome` existed had no citation requirement.
        if isinstance(data, dict) and "outcome" not in data:
            if data.get("accepted"):
                outcome = "accepted"
            elif data.get("claim") is None:
                outcome = "no_rewrite"
            else:
                outcome = "unsupported"
            return {**data, "outcome": outcome}
        return data

    @model_validator(mode="after")
    def _consistent(self) -> RepairAttempt:
        if self.accepted != (self.outcome == "accepted"):
            raise ValueError("accepted exactly when the outcome is accepted")
        if (self.outcome == "no_rewrite") != (self.claim is None):
            raise ValueError("only an attempt without a rewrite has no claim")
        return self


class ActionLog(Record):
    """Everything a policy did to one draft claim, for auditing it later."""

    claim_id: int
    action: ClaimAction
    before: Claim
    after: Claim | None  # None exactly when the claim was deleted.
    verification_before: VerificationResult
    verification_after: VerificationResult | None  # The final claim's verification.
    query: str | None  # The re-retrieval query, if one was sent.
    passages_added: tuple[str, ...]  # Ids of the passages re-retrieval added.
    attempts: tuple[RepairAttempt, ...]

    @property
    def score_before(self) -> float:
        """The draft claim's support score."""
        return self.verification_before.score

    @property
    def score_after(self) -> float | None:
        """The final claim's support score, or None if the claim was deleted."""
        return self.verification_after.score if self.verification_after else None

    @model_validator(mode="after")
    def _deleted_claims_have_no_after(self) -> ActionLog:
        deleted = self.action is ClaimAction.DELETED
        if deleted != (self.after is None) or deleted != (self.verification_after is None):
            raise ValueError("`after` must be None exactly when the claim was deleted")
        if self.before.claim_id != self.claim_id:
            raise ValueError("`before` must be the logged claim")
        return self


class CorrectionResult(Record):
    """A corrected answer, with the record of how it came about.

    For `none` and `selective`, `final_claims` has one entry per draft claim, in
    order, deleted ones included with status deleted, and `actions` one entry per
    draft claim. For `rewrite`, the final claims are those of the new answer, and
    `actions` is empty: its claims do not map onto the draft's.
    Citation numbers in `text` refer to `passages`, numbered from [1].
    """

    policy: str
    text: str
    final_claims: tuple[Claim, ...]
    final_verifications: tuple[VerificationResult | None, ...]  # None for deleted claims.
    passages: tuple[ScoredPassage, ...]
    actions: tuple[ActionLog, ...]
    rewrite: Generation | None  # The whole-answer rewrite, for `rewrite` only.
    extra_seconds: float = Field(ge=0)  # Wall time of the policy. Cached calls make it small.
    extra_prompt_tokens: int = Field(ge=0)
    extra_completion_tokens: int = Field(ge=0)

    @property
    def extra_tokens(self) -> int:
        """All generator tokens spent on correction."""
        return self.extra_prompt_tokens + self.extra_completion_tokens

    @model_validator(mode="after")
    def _aligned(self) -> CorrectionResult:
        if len(self.final_claims) != len(self.final_verifications):
            raise ValueError("one final verification per final claim")
        for claim, verification in zip(self.final_claims, self.final_verifications, strict=True):
            if (claim.status is ClaimStatus.DELETED) != (verification is None):
                raise ValueError("deleted claims, and only they, have no final verification")
        return self


GateSignal = Literal["support_fraction", "model_confidence"]


class GateDecision(Record):
    """Whether to answer, and the numbers behind the decision."""

    answer: bool
    confidence: float = Field(ge=0, le=1)  # The value of `signal`.
    threshold: float = Field(ge=0, le=1)
    signal: GateSignal = "support_fraction"  # Traces from before this field used it.


Method = Literal["no_rag", "vanilla_rag", "verified_rag", "self_rag", "crag"]
BASELINE_METHODS = ("self_rag", "crag")  # External baselines, in grounded_qa/baselines.


class PipelineResult(Record):
    """Everything produced for one question.

    The baselines answer with their draft. The external baselines (self_rag, crag)
    log their own decisions in `baseline`. `verified_rag` also fills the draft's
    claims and verifications, `correction` and `support_fraction`, and keeps the
    draft, because harm rate compares the draft with the corrected text and must not
    depend on the gate.

    `decision` is None for `verified_rag` when the gate threshold is calibrated:
    it is fitted on calibration-split traces afterwards and applied to
    `support_fraction` then. Until that, `final_answer` is the corrected text.
    """

    example_id: str
    dataset: str
    question: str
    method: Method
    passages: tuple[ScoredPassage, ...]  # Those in the prompt; empty for no_rag.
    draft: Generation
    draft_answer: str  # The draft's text: the answer before correction and the gate.
    final_answer: str | None  # The answer after both; None when the system abstains.
    stage_seconds: dict[str, float]
    cache_hits: int = Field(ge=0)  # Latencies are only real when this is 0.
    claims: tuple[Claim, ...] = ()  # The draft's claims, for verified_rag.
    verifications: tuple[VerificationResult, ...] = ()  # One per draft claim.
    correction: CorrectionResult | None = None
    # What an external baseline decided: retrieval, scores, actions. JSON only.
    baseline: dict[str, Any] | None = None
    # The gate's signals, for verified_rag. See `pipeline/gate.py`.
    support_fraction: float | None = Field(default=None, ge=0, le=1)
    mean_support_score: float | None = Field(default=None, ge=0, le=1)
    model_logprob: float | None = Field(default=None, le=0)  # Mean over draft tokens.
    model_confidence: float | None = Field(default=None, ge=0, le=1)  # exp(model_logprob)
    decision: GateDecision | None = None
    # What the user sees: the answer, or the abstention message. None for both while
    # a calibrated gate has not decided yet, and in traces from before these fields.
    abstained: bool | None = None
    output: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _fill_draft_answer(cls, data: Any) -> Any:
        # Traces from before `draft_answer` existed: it is the draft's text.
        if isinstance(data, dict) and "draft_answer" not in data and "draft" in data:
            draft = data["draft"]
            text = draft.text if isinstance(draft, Generation) else draft["text"]
            return {**data, "draft_answer": text}
        return data

    @model_validator(mode="after")
    def _verified_rag_is_complete(self) -> PipelineResult:
        verified = self.method == "verified_rag"
        if self.draft_answer != self.draft.text:
            raise ValueError("draft_answer must be the draft's text")
        if verified != (self.correction is not None) or verified != (
            self.support_fraction is not None
        ):
            raise ValueError("verified_rag, and only it, has a correction and a support fraction")
        if len(self.claims) != len(self.verifications):
            raise ValueError("one verification per draft claim")
        if (self.method in BASELINE_METHODS) != (self.baseline is not None):
            raise ValueError("the external baselines, and only they, log `baseline`")
        if self.decision is not None and not verified:
            raise ValueError("only verified_rag has a gate decision")
        if self.decision is not None and not self.decision.answer and self.final_answer is not None:
            raise ValueError("a withheld answer must have final_answer None")
        if (self.model_logprob is None) != (self.model_confidence is None):
            raise ValueError("model_logprob and model_confidence come together")
        if self.abstained is True and self.final_answer is not None:
            raise ValueError("an abstention has final_answer None")
        if self.abstained is False and self.output != self.final_answer:
            raise ValueError("an answer's output is the final answer")
        if (self.abstained is None) != (self.output is None):
            raise ValueError("output is set exactly when abstained is")
        return self

    @property
    def prompt_tokens(self) -> int:
        """Prompt tokens of all generator calls, correction included."""
        extra = self.correction.extra_prompt_tokens if self.correction else 0
        return self.draft.prompt_tokens + extra

    @property
    def completion_tokens(self) -> int:
        """Generated tokens of all generator calls, correction included."""
        extra = self.correction.extra_completion_tokens if self.correction else 0
        return self.draft.completion_tokens + extra


class TraceRecord(Record):
    """One line of a trace file.

    The gold answers are added after the pipeline has run, for evaluation only.
    """

    run_id: str
    experiment_hash: str
    tiny_mode: bool
    split: Literal["calibration", "eval"] = "eval"  # Traces from before this field: eval.
    gold_answers: tuple[str, ...]
    answerable: bool
    result: PipelineResult
