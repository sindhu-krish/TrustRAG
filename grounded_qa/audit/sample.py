"""The audit sample: items built from verified_rag traces, drawn by stratum.

An item is one traced answer under one correction policy. Annotators label:

- every draft claim, against the passages the draft was written from;
- every claim of the corrected answer that the correction changed (new wording,
  as from a repair or a rewrite, or new citations, as from re-retrieval), against
  all passages, those added during correction included;
- the draft and the corrected answer as correct or incorrect.

The corrected answer is the one before the gate, as in the harm and fix rates;
whether the gate withheld it is shown separately. Items keep the verifier's
labels for the agreement script, but the annotation app never shows them.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from grounded_qa.types import (
    Claim,
    ClaimAction,
    Record,
    SupportLabel,
    TraceRecord,
    VerificationResult,
)
from grounded_qa.utils.trace import read_jsonl

Outcome = Literal["abstained", "repaired", "deleted", "rewritten", "unchanged"]
ClaimLabel = Literal["supported", "partially", "unsupported"]
AnswerLabel = Literal["correct", "incorrect"]


class AuditSpec(BaseModel):
    """configs/audit.yaml."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_size: int = Field(gt=0)
    seed: int  # Of the sample alone: the same traces and seed give the same sample.
    outcomes: list[Outcome] = Field(min_length=1)  # Kept strata, in priority order.
    partial_counts_as: Literal["supported", "unsupported"]  # For binary comparisons.
    sample_path: Path
    labels_dir: Path  # One <annotator>.jsonl per annotator.
    report_dir: Path

    @model_validator(mode="after")
    def _outcomes_are_distinct(self) -> AuditSpec:
        if len(set(self.outcomes)) != len(self.outcomes):
            raise ValueError("outcomes must be distinct")
        return self


def load_audit_spec(path: Path) -> AuditSpec:
    """Read configs/audit.yaml."""
    return AuditSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


class AuditPassage(Record):
    """A passage as the annotator sees it, numbered as the answers cite it."""

    number: int = Field(ge=1)
    passage_id: str
    title: str
    text: str
    added: bool  # Added by re-retrieval during correction, not seen by the draft.


class AuditClaim(Record):
    """One claim to label, with the verifier's decision for the agreement script."""

    key: str  # "d<n>" for draft claims, "f<n>" for changed final claims.
    text: str
    citations: tuple[int, ...]
    evidence: Literal["draft", "all"]  # Which passages the annotator judges it against.
    verifier_label: SupportLabel
    verifier_score: float = Field(ge=0, le=1)
    action: str | None  # What the policy did with it, for draft claims of selective.


class AuditItem(Record):
    """One traced answer to annotate."""

    item_id: str
    source: str  # The trace file's name.
    experiment_hash: str
    dataset: str
    policy: str
    outcome: Outcome
    stratum_size: int = Field(ge=1)  # Records in its stratum, for reweighting.
    stratum_sampled: int = Field(ge=1)
    example_id: str
    question: str
    gold_answers: tuple[str, ...]
    answerable: bool
    passages: tuple[AuditPassage, ...]
    draft_answer: str
    corrected_answer: str  # Before the gate; empty when nothing was left.
    withheld: bool  # The gate withheld the corrected answer.
    draft_claims: tuple[AuditClaim, ...]
    final_claims: tuple[AuditClaim, ...]  # The changed ones only.
    verifier: str

    @property
    def answer_changed(self) -> bool:
        """Whether the correction changed the answer's text."""
        return self.corrected_answer.strip() != self.draft_answer.strip()

    def claims(self) -> tuple[AuditClaim, ...]:
        """Every claim to label, draft claims first."""
        return self.draft_claims + self.final_claims


def outcomes_of(record: TraceRecord) -> set[Outcome]:
    """Every outcome type that applies to a record.

    repaired: some claim was repaired or re-supported (re-cited after
    re-retrieval: both change what the answer rests on); deleted: some claim was
    deleted; rewritten: the rewrite policy changed the text; abstained: the
    answer is withheld (by the gate, or because nothing was left); unchanged:
    the correction changed nothing.

    Raises:
        ValueError: for a record without a correction.
    """
    result, correction = record.result, record.result.correction
    if correction is None:
        raise ValueError(f"{result.example_id}: only verified_rag traces can be audited")
    actions = {log.action for log in correction.actions}
    found: set[Outcome] = set()
    if actions & {ClaimAction.REPAIRED, ClaimAction.RESUPPORTED}:
        found.add("repaired")
    if ClaimAction.DELETED in actions:
        found.add("deleted")
    if correction.policy == "rewrite" and correction.text.strip() != result.draft.text.strip():
        found.add("rewritten")
    if not found:
        found.add("unchanged")
    if result.abstained:
        found.add("abstained")
    return found


def outcome_of(record: TraceRecord, priority: Sequence[Outcome]) -> Outcome | None:
    """The record's outcome: the first in `priority` that applies, or None if none does.

    With the default order (configs/audit.yaml) a repaired answer the gate
    withheld is "repaired": the audit checks corrections, which the harm rate
    measures before the gate.
    """
    found = outcomes_of(record)
    return next((outcome for outcome in priority if outcome in found), None)


def audit_claim(
    key: str,
    claim: Claim,
    verification: VerificationResult,
    evidence: Literal["draft", "all"],
    action: str | None,
) -> AuditClaim:
    """A claim with the verifier's decision on it."""
    return AuditClaim(
        key=key,
        text=claim.text,
        citations=claim.citations,
        evidence=evidence,
        verifier_label=verification.label,
        verifier_score=verification.score,
        action=action,
    )


def build_item(
    record: TraceRecord, item_id: str, source: str, outcome: Outcome, stratum: tuple[int, int]
) -> AuditItem:
    """The audit item of one verified_rag record.

    Args:
        stratum: (records in the stratum, records sampled from it).
    """
    result, correction = record.result, record.result.correction
    if correction is None:
        raise ValueError(f"{result.example_id}: only verified_rag traces can be audited")
    draft_ids = {hit.passage.passage_id for hit in result.passages}
    passages = tuple(
        AuditPassage(
            number=number,
            passage_id=hit.passage.passage_id,
            title=hit.passage.title,
            text=hit.passage.text,
            added=hit.passage.passage_id not in draft_ids,
        )
        for number, hit in enumerate(correction.passages or result.passages, start=1)
    )
    actions = {log.claim_id: log.action.value for log in correction.actions}
    draft = tuple(
        audit_claim(f"d{claim.claim_id}", claim, check, "draft", actions.get(claim.claim_id))
        for claim, check in zip(result.claims, result.verifications, strict=True)
    )
    unchanged = {(c.text, c.cited_passage_ids) for c in result.claims}
    final = tuple(
        audit_claim(f"f{claim.claim_id}", claim, check, "all", None)
        for claim, check in zip(
            correction.final_claims, correction.final_verifications, strict=True
        )
        if check is not None and (claim.text, claim.cited_passage_ids) not in unchanged
    )
    verifiers = {v.verifier for v in result.verifications}
    return AuditItem(
        item_id=item_id,
        source=source,
        experiment_hash=record.experiment_hash,
        dataset=result.dataset,
        policy=correction.policy,
        outcome=outcome,
        stratum_size=stratum[0],
        stratum_sampled=stratum[1],
        example_id=result.example_id,
        question=result.question,
        gold_answers=record.gold_answers,
        answerable=record.answerable,
        passages=passages,
        draft_answer=result.draft.text,
        corrected_answer=correction.text,
        withheld=bool(result.abstained),
        draft_claims=draft,
        final_claims=final,
        verifier=", ".join(sorted(verifiers)) or "-",
    )


Stratum = tuple[str, str, Outcome]  # (dataset, policy, outcome)


def strata(
    records: Iterable[tuple[str, TraceRecord]], priority: Sequence[Outcome]
) -> dict[Stratum, list[tuple[str, TraceRecord]]]:
    """Records by (dataset, policy, outcome), each stratum in a fixed order.

    Records with no outcome in `priority` are left out.
    """
    found: defaultdict[Stratum, list[tuple[str, TraceRecord]]] = defaultdict(list)
    for source, record in records:
        correction = record.result.correction
        if correction is None:
            continue
        outcome = outcome_of(record, priority)
        if outcome is not None:
            found[(record.result.dataset, correction.policy, outcome)].append((source, record))
    return {
        key: sorted(members, key=lambda m: (m[0], m[1].result.example_id))
        for key, members in sorted(found.items())
    }


def allocate(sizes: Mapping[Stratum, int], total: int, rng: random.Random) -> dict[Stratum, int]:
    """Spread `total` as evenly as the strata allow: one per stratum per round.

    Each round visits the strata that still have records, in a random order, so
    small strata (often the interesting outcomes) are fully represented and the
    remainder goes to the larger ones. A round that cannot be completed is
    shared by the random order.
    """
    taken = dict.fromkeys(sizes, 0)
    left = min(total, sum(sizes.values()))
    while left:
        open_strata = [key for key in sizes if taken[key] < sizes[key]]
        rng.shuffle(open_strata)
        for key in open_strata[:left]:
            taken[key] += 1
        left -= min(left, len(open_strata))
    return taken


def draw_sample(
    records: Sequence[tuple[str, TraceRecord]], spec: AuditSpec
) -> tuple[list[AuditItem], dict[Stratum, tuple[int, int]]]:
    """The stratified sample, shuffled so annotators cannot tell the strata apart.

    Args:
        records: (trace file name, record) pairs.

    Returns:
        The items, and (records, sampled) per stratum.
    """
    rng = random.Random(spec.seed)
    groups = strata(records, spec.outcomes)
    counts = allocate({key: len(members) for key, members in groups.items()}, spec.sample_size, rng)
    chosen: list[tuple[Stratum, str, TraceRecord]] = []
    for key, members in groups.items():
        chosen += [(key, source, record) for source, record in rng.sample(members, counts[key])]
    rng.shuffle(chosen)
    width = len(str(len(chosen)))
    items = [
        build_item(record, f"item-{n:0{width}d}", source, key[2], (len(groups[key]), counts[key]))
        for n, (key, source, record) in enumerate(chosen, start=1)
    ]
    return items, {key: (len(groups[key]), counts[key]) for key in groups}


def read_records(paths: Sequence[Path]) -> list[tuple[str, TraceRecord]]:
    """(file name, record) for every verified_rag record of the trace files."""
    found = []
    for path in paths:
        for row in read_jsonl(path):
            record = TraceRecord.model_validate(row)
            if record.result.method == "verified_rag":
                found.append((path.name, record))
    return found


def read_sample(path: Path) -> list[AuditItem]:
    """The items of a sample file."""
    return [AuditItem.model_validate(row) for row in read_jsonl(path)]
