"""Error analysis: rule-based failure categories, from trace fields alone.

Each record is tagged with every category it falls in; the categories look at
different stages, so one question can be in several. Each category also has an
eligibility rule, its denominator:

- retrieval_miss: no gold answer appears in any passage the draft was given.
  Eligible: answerable questions with passages.
- generation_error: a passage the draft was given contains a gold answer, but
  the draft is wrong. Eligible: answerable questions with the gold in a passage.
- verifier_false_positive / verifier_false_negative (claims): the verifier calls
  a claim supported that humans judge unsupported, or the reverse. The verifier's
  positive label is "supported". Eligible: claims with a human label (the audit,
  `human_claim_labels`). The audit report's detection rates take "unsupported" as
  the positive class instead: its precision is about this category's opposite.
- harmful_correction: the draft was correct and the corrected answer, before the
  gate, is not (the harm rate's numerator). Eligible: answerable verified_rag
  questions with a correct draft.
- unnecessary_abstention: the answer before the gate was correct but withheld.
  Eligible: answerable questions with a correct answer and a gate decision.
- should_have_abstained: an answer was shown and it is wrong (every answer to an
  unanswerable question is). Eligible: answered questions.

"Gold appears" is the correctness metric's whole-word containment, so aliases
missing from the gold list count as misses.

Harmful corrections are traced to their source through the claims that carried
the gold answer and lost it (deleted, or repaired into a claim without it), in
pipeline order (`HARM_SOURCES`): the verifier wrongly rejected a supported claim;
re-retrieval brought the passages a repair was rewritten from; the repair lost
the answer although its passages held it; or no passage held the answer, so the
claim really was unsupported and the correction did what the method intends.
With human labels for the claim, they decide whether the verifier erred. Without
them, "verifier_error" is a proxy: a passage the verifier checked contains the
gold answer, though the rest of the claim may still be unsupported.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from grounded_qa.audit.labels import ItemLabel
from grounded_qa.audit.sample import AuditItem
from grounded_qa.config import EvalConfig
from grounded_qa.eval.metrics import contains_answer, judge
from grounded_qa.eval.scoring import method_label
from grounded_qa.types import ActionLog, ClaimAction, Passage, TraceRecord, VerificationResult

QUESTION = "questions"
CLAIM = "claims"


@dataclass(frozen=True)
class Category:
    """A failure category and the unit it counts."""

    name: str
    unit: str
    description: str


CATEGORIES: tuple[Category, ...] = (
    Category("retrieval_miss", QUESTION, "no retrieved passage contains a gold answer"),
    Category("generation_error", QUESTION, "a passage has the answer, the draft is wrong"),
    Category("verifier_false_positive", CLAIM, "verifier: supported; humans: unsupported"),
    Category("verifier_false_negative", CLAIM, "verifier: unsupported; humans: supported"),
    Category("harmful_correction", QUESTION, "correct draft, wrong corrected answer"),
    Category("unnecessary_abstention", QUESTION, "correct answer withheld by the gate"),
    Category("should_have_abstained", QUESTION, "wrong answer shown"),
)
NAMES = tuple(category.name for category in CATEGORIES)

HARM_SOURCES: tuple[str, ...] = (
    "verifier_error",  # A claim holding the answer, with evidence, was rejected.
    "bad_reretrieval",  # A repair was rewritten from re-retrieved passages without the answer.
    "bad_repair",  # The repair lost the answer although its passages held it.
    "no_evidence",  # No passage held the answer: the claim really was unsupported.
    "rewrite",  # The rewrite baseline, which logs no claim actions.
    "unattributed",  # No single claim carried the answer away.
)

HumanLabels = Mapping[tuple[str, str, str, str], Mapping[str, bool]]


def record_key(record: TraceRecord) -> tuple[str, str, str, str]:
    """(experiment hash, dataset, policy, example id): how audit items name records."""
    correction = record.result.correction
    policy = correction.policy if correction else record.result.method
    return (record.experiment_hash, record.result.dataset, policy, record.result.example_id)


def human_claim_labels(
    items: Iterable[AuditItem],
    labels: Mapping[str, Mapping[str, ItemLabel]],
    partial_counts_as: str,
) -> dict[tuple[str, str, str, str], dict[str, bool]]:
    """Human verdicts per audited record: claim key ("d0", "f1") -> supported.

    A claim counts only if every annotator who labelled it agrees on supported
    against not ("partially" counts as `partial_counts_as`); disputed claims are
    left out.
    """
    found: dict[tuple[str, str, str, str], dict[str, bool]] = {}
    for item in items:
        verdicts: defaultdict[str, set[bool]] = defaultdict(set)
        for by_item in labels.values():
            label = by_item.get(item.item_id)
            for key, value in (label.claims if label else {}).items():
                verdicts[key].add(
                    (partial_counts_as if value == "partially" else value) == "supported"
                )
        agreed = {key: next(iter(seen)) for key, seen in verdicts.items() if len(seen) == 1}
        if agreed:
            found[(item.experiment_hash, item.dataset, item.policy, item.example_id)] = agreed
    return found


@dataclass(frozen=True)
class LostClaim:
    """A draft claim that held the gold answer and lost it in correction."""

    claim_id: int
    action: str
    source: str
    reason: str


@dataclass(frozen=True)
class ClaimError:
    """A claim the verifier and humans disagree on."""

    key: str
    category: str
    text: str
    score: float


@dataclass(frozen=True)
class RecordAnalysis:
    """The categories of one record, and why."""

    record: TraceRecord
    group: str
    dataset: str
    eligible: frozenset[str]
    categories: frozenset[str]
    reasons: Mapping[str, str]
    claim_errors: tuple[ClaimError, ...] = ()
    human_claims: int = 0  # Human-labelled claims: the verifier categories' denominator.
    lost: tuple[LostClaim, ...] = ()
    harm_source: str | None = None
    gold_passages: frozenset[str] = field(default_factory=frozenset)  # Ids with the answer.


def holds_gold(text: str | None, golds: Sequence[str]) -> bool:
    """Whether a gold answer appears in the text as whole words."""
    return bool(golds) and bool(contains_answer(text, golds))


def all_passages(record: TraceRecord) -> dict[str, Passage]:
    """Every passage of the record, by id: the draft's and those added in correction."""
    hits = list(record.result.passages)
    if record.result.correction:
        hits += list(record.result.correction.passages)
    return {hit.passage.passage_id: hit.passage for hit in hits}


def checked_ids(verification: VerificationResult) -> set[str]:
    """The passages the verifier scored the claim against."""
    return {score.passage_id for score in verification.passage_scores}


def harm_source_of(
    log: ActionLog, available: set[str], gold: set[str], human_supported: bool | None
) -> tuple[str, str]:
    """(source, reason) for one claim that lost the gold answer.

    Args:
        available: passages the correction had when it handled this claim.
        gold: passages that contain a gold answer.
        human_supported: the humans' verdict on the draft claim, if any.
    """
    seen = checked_ids(log.verification_before) & gold
    if human_supported or (human_supported is None and seen):
        why = (
            "humans judge it supported"
            if human_supported
            else f"checked passages {sorted(seen)} hold the answer"
        )
        return "verifier_error", f"rejected although {why}"
    added_gold = set(log.passages_added) & gold
    if log.action is ClaimAction.REPAIRED:
        if available & gold:
            return "bad_repair", "the repair's passages held the answer, the rewrite dropped it"
        cited = set(log.after.cited_passage_ids) if log.after else set()
        if cited & set(log.passages_added):
            return "bad_reretrieval", "rewritten from re-retrieved passages without the answer"
        return "no_evidence", "no passage held the answer"
    if added_gold:
        return (
            "verifier_error",
            f"re-retrieved {sorted(added_gold)} hold the answer, still rejected",
        )
    if log.attempts and available & gold:
        return "bad_repair", "the repair's passages held the answer, no rewrite was accepted"
    if human_supported is False:
        return "no_evidence", "humans judge the claim unsupported: deleting it was right"
    if available & gold:
        return "verifier_error", "passages outside the verifier's scope held the answer"
    return "no_evidence", "no passage held the answer"


def lost_claims(
    record: TraceRecord, gold: set[str], human: Mapping[str, bool]
) -> tuple[LostClaim, ...]:
    """The draft claims that held the gold answer and lost it, with their sources."""
    correction = record.result.correction
    if correction is None:
        return ()
    available = {hit.passage.passage_id for hit in record.result.passages}
    found = []
    for log in correction.actions:
        available |= set(log.passages_added)
        if log.action not in (ClaimAction.DELETED, ClaimAction.REPAIRED):
            continue
        if not holds_gold(log.before.text, record.gold_answers):
            continue
        if log.after is not None and holds_gold(log.after.text, record.gold_answers):
            continue
        source, reason = harm_source_of(log, set(available), gold, human.get(f"d{log.claim_id}"))
        found.append(LostClaim(log.claim_id, log.action.value, source, reason))
    return tuple(found)


def claim_errors(record: TraceRecord, human: Mapping[str, bool]) -> tuple[ClaimError, ...]:
    """Claims where the verifier and humans disagree, draft and changed final ones."""
    result, correction = record.result, record.result.correction
    checks: dict[str, VerificationResult] = {
        f"d{c.claim_id}": v for c, v in zip(result.claims, result.verifications, strict=True)
    }
    if correction is not None:
        for c, v in zip(correction.final_claims, correction.final_verifications, strict=True):
            if v is not None:
                checks[f"f{c.claim_id}"] = v
    found = []
    for key, supported in sorted(human.items()):
        check = checks.get(key)
        if check is None or check.supported == supported:
            continue
        name = "verifier_false_positive" if check.supported else "verifier_false_negative"
        found.append(ClaimError(key, name, check.claim.text, check.score))
    return tuple(found)


def analyse(
    record: TraceRecord, config: EvalConfig, human: Mapping[str, bool] | None = None
) -> RecordAnalysis:
    """Categorise one record."""
    result, correction = record.result, record.result.correction
    golds, human = record.gold_answers, human or {}
    gold = {pid for pid, p in all_passages(record).items() if holds_gold(p.text, golds)}
    drafted = {hit.passage.passage_id for hit in result.passages}
    draft_ok = judge(result.draft.text, golds, record.answerable, config)
    before_gate = (correction.text.strip() or None) if correction else result.draft.text
    corrected_ok = judge(before_gate, golds, record.answerable, config)
    eligible: set[str] = set()
    hits: dict[str, str] = {}

    if record.answerable and drafted:
        eligible.add("retrieval_miss")
        if not drafted & gold:
            hits["retrieval_miss"] = "no passage given to the draft contains a gold answer"
        else:
            eligible.add("generation_error")
            if not draft_ok:
                hits["generation_error"] = f"passages {sorted(drafted & gold)} hold the answer"
    errors = claim_errors(record, human)
    if human:
        eligible |= {"verifier_false_positive", "verifier_false_negative"}
        for error in errors:
            hits.setdefault(error.category, f"claim {error.key}: {error.text!r}")
    lost: tuple[LostClaim, ...] = ()
    source = None
    if correction is not None and record.answerable and draft_ok:
        eligible.add("harmful_correction")
        if not corrected_ok:
            lost = lost_claims(record, gold, human)
            if lost:
                source = min((c.source for c in lost), key=HARM_SOURCES.index)
            else:
                source = "rewrite" if correction.policy == "rewrite" else "unattributed"
            hits["harmful_correction"] = f"source: {source}"
    if result.abstained is not None:
        if record.answerable and corrected_ok:
            eligible.add("unnecessary_abstention")
            if result.abstained:
                hits["unnecessary_abstention"] = "a correct answer was withheld"
        if not result.abstained:
            eligible.add("should_have_abstained")
            shown_ok = judge(result.final_answer, golds, record.answerable, config)
            if not shown_ok:
                hits["should_have_abstained"] = (
                    "answered an unanswerable question"
                    if not record.answerable
                    else "wrong answer shown"
                )
    return RecordAnalysis(
        record=record,
        group=method_label(record),
        dataset=result.dataset,
        eligible=frozenset(eligible),
        categories=frozenset(hits),
        reasons=hits,
        claim_errors=errors,
        human_claims=len(human),
        lost=lost,
        harm_source=source,
        gold_passages=frozenset(gold),
    )


def analyse_all(
    records: Sequence[TraceRecord], config: EvalConfig, human: HumanLabels | None = None
) -> list[RecordAnalysis]:
    """Categorise every record; human labels are matched by `record_key`."""
    human = human or {}
    return [analyse(record, config, human.get(record_key(record))) for record in records]


@dataclass(frozen=True)
class CategoryCount:
    """One category in one (dataset, group): count over eligible units."""

    dataset: str
    group: str
    category: str
    unit: str
    count: int
    eligible: int

    @property
    def rate(self) -> float | None:
        """count / eligible, or None with nothing eligible."""
        return self.count / self.eligible if self.eligible else None


def count_categories(analyses: Sequence[RecordAnalysis]) -> list[CategoryCount]:
    """Counts per (dataset, group, category). Claim categories count claims."""
    by_group: defaultdict[tuple[str, str], list[RecordAnalysis]] = defaultdict(list)
    for a in analyses:
        by_group[(a.dataset, a.group)].append(a)
    rows = []
    for (dataset, group), members in sorted(by_group.items()):
        for category in CATEGORIES:
            if category.unit == CLAIM:
                count = sum(
                    sum(e.category == category.name for e in a.claim_errors) for a in members
                )
                eligible = sum(a.human_claims for a in members)
            else:
                count = sum(category.name in a.categories for a in members)
                eligible = sum(category.name in a.eligible for a in members)
            rows.append(
                CategoryCount(dataset, group, category.name, category.unit, count, eligible)
            )
    return rows


def harm_sources(analyses: Sequence[RecordAnalysis]) -> dict[tuple[str, str], Counter[str]]:
    """Harmful corrections per (dataset, group), by source."""
    found: defaultdict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for a in analyses:
        if a.harm_source is not None:
            found[(a.dataset, a.group)][a.harm_source] += 1
    return dict(sorted(found.items()))


def examples(
    analyses: Sequence[RecordAnalysis], per_category: int, seed: int
) -> dict[str, list[RecordAnalysis]]:
    """Up to `per_category` records per category, drawn with `seed` from a fixed order."""
    rng = random.Random(seed)
    chosen = {}
    for name in NAMES:
        members = sorted(
            (a for a in analyses if name in a.categories),
            key=lambda a: (a.dataset, a.group, a.record.result.example_id),
        )
        chosen[name] = rng.sample(members, min(per_category, len(members)))
    return chosen
