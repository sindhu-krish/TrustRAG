"""Agreement between annotators, and between humans and the automatic metrics.

- Cohen's kappa between two annotators, on claims (three labels, and supported
  against not) and on answers (correct against incorrect).
- The verifier against human claim labels. Flagging unsupported claims is the
  verifier's job, so "unsupported" is the positive class: precision is the
  share of the claims it flags that humans also judge unsupported, recall the
  share of human-unsupported claims it flags. Draft claims and changed final
  claims (whose verifier label is always "supported": accepted rewrites) are
  reported apart. "Partially" counts as `partial_counts_as` here.
- The automatic correctness metric against human answer labels.
- Corrections humans judged to help (draft incorrect, corrected answer correct)
  or hurt (draft correct, corrected incorrect), per policy, beside the same
  counts by the automatic metric on the same items.

Rates are over the sample, which is stratified: they describe the sample, not
the population, unless reweighted by `stratum_size / stratum_sampled`.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

from grounded_qa.audit.labels import ItemLabel
from grounded_qa.audit.sample import AuditItem
from grounded_qa.config import EvalConfig
from grounded_qa.eval.metrics import judge
from grounded_qa.types import SupportLabel

Z95 = 1.959963984540054


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float | None:
    """Cohen's kappa of two raters' labels on the same units.

    None without units, or when chance agreement is 1 (both raters always gave
    the same single label), where kappa is undefined.

    Raises:
        ValueError: if the sequences differ in length.
    """
    if len(a) != len(b):
        raise ValueError("both raters must label the same units")
    if not a:
        return None
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    count_a, count_b = Counter(a), Counter(b)
    expected = sum(count_a[label] * count_b[label] for label in count_a) / (n * n)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


@dataclass(frozen=True)
class Proportion:
    """k of n, with a 95% Wilson score interval."""

    k: int
    n: int

    @property
    def value(self) -> float | None:
        """k / n, or None for n = 0."""
        return self.k / self.n if self.n else None

    @property
    def interval(self) -> tuple[float, float] | None:
        """The Wilson score interval, or None for n = 0."""
        if not self.n:
            return None
        p, n = self.k / self.n, self.n
        centre = (p + Z95**2 / (2 * n)) / (1 + Z95**2 / n)
        half = Z95 * math.sqrt(p * (1 - p) / n + Z95**2 / (4 * n * n)) / (1 + Z95**2 / n)
        return max(0.0, centre - half), min(1.0, centre + half)


def is_supported(label: str, partial_counts_as: str) -> bool:
    """A human claim label as supported or not."""
    return (partial_counts_as if label == "partially" else label) == "supported"


@dataclass(frozen=True)
class ClaimUnit:
    """One claim one annotator labelled, with the verifier's label."""

    item_id: str
    key: str
    kind: str  # "draft" or "final"
    human: str
    human_supported: bool
    verifier_supported: bool


def claim_units(
    items: Mapping[str, AuditItem], labels: Mapping[str, ItemLabel], partial_counts_as: str
) -> list[ClaimUnit]:
    """Every labelled claim of one annotator."""
    units = []
    for item_id, label in sorted(labels.items()):
        item = items[item_id]
        for claim in item.claims():
            if claim.key not in label.claims:
                continue
            human = label.claims[claim.key]
            units.append(
                ClaimUnit(
                    item_id=item_id,
                    key=claim.key,
                    kind="draft" if claim.evidence == "draft" else "final",
                    human=human,
                    human_supported=is_supported(human, partial_counts_as),
                    verifier_supported=claim.verifier_label is SupportLabel.SUPPORTED,
                )
            )
    return units


@dataclass(frozen=True)
class AnnotatorAgreement:
    """Agreement of two annotators on the units both labelled."""

    items: int
    claims: int
    claim_kappa: float | None  # Three labels.
    claim_kappa_binary: float | None  # Supported against not.
    claim_agreement: float | None  # Share of claims with the same three-way label.
    answers: int  # Draft and corrected answers, pooled.
    answer_kappa: float | None
    answer_agreement: float | None


def answer_pairs(item: AuditItem, label: ItemLabel) -> dict[str, str]:
    """The answer labels of an item: "draft", and "corrected" when one was shown."""
    found: dict[str, str] = {"draft": label.draft_answer}
    if label.corrected_answer is not None and item.corrected_answer.strip():
        found["corrected"] = label.corrected_answer
    return found


def between_annotators(
    items: Mapping[str, AuditItem],
    first: Mapping[str, ItemLabel],
    second: Mapping[str, ItemLabel],
    partial_counts_as: str,
) -> AnnotatorAgreement:
    """Kappa and raw agreement on the items both annotators labelled."""
    shared = sorted(set(first) & set(second))
    a_claims, b_claims, a_answers, b_answers = [], [], [], []
    for item_id in shared:
        x, y, item = first[item_id], second[item_id], items[item_id]
        for key in sorted(set(x.claims) & set(y.claims)):
            a_claims.append(x.claims[key])
            b_claims.append(y.claims[key])
        x_answers, y_answers = answer_pairs(item, x), answer_pairs(item, y)
        for key in sorted(set(x_answers) & set(y_answers)):
            a_answers.append(x_answers[key])
            b_answers.append(y_answers[key])
    binary_a = [is_supported(label, partial_counts_as) for label in a_claims]
    binary_b = [is_supported(label, partial_counts_as) for label in b_claims]
    return AnnotatorAgreement(
        items=len(shared),
        claims=len(a_claims),
        claim_kappa=cohen_kappa(a_claims, b_claims),
        claim_kappa_binary=cohen_kappa(binary_a, binary_b),
        claim_agreement=agreement(a_claims, b_claims),
        answers=len(a_answers),
        answer_kappa=cohen_kappa(a_answers, b_answers),
        answer_agreement=agreement(a_answers, b_answers),
    )


def agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> float | None:
    """Share of units with the same label."""
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a) if a else None


@dataclass(frozen=True)
class Detection:
    """The verifier's flags of unsupported claims against human labels."""

    claims: int
    precision: Proportion  # Flagged unsupported that humans judge unsupported.
    recall: Proportion  # Human-unsupported that the verifier flagged.
    accuracy: Proportion
    kappa: float | None

    @property
    def f1(self) -> float | None:
        """Harmonic mean of precision and recall."""
        p, r = self.precision.value, self.recall.value
        if p is None or r is None or p + r == 0:
            return None
        return 2 * p * r / (p + r)


def detection(human_supported: Sequence[bool], verifier_supported: Sequence[bool]) -> Detection:
    """Precision and recall of the verifier's "unsupported", humans as truth."""
    pairs = list(zip(human_supported, verifier_supported, strict=True))
    flagged = [h for h, v in pairs if not v]
    unsupported = [v for h, v in pairs if not h]
    return Detection(
        claims=len(pairs),
        precision=Proportion(sum(not h for h in flagged), len(flagged)),
        recall=Proportion(sum(not v for v in unsupported), len(unsupported)),
        accuracy=Proportion(sum(h == v for h, v in pairs), len(pairs)),
        kappa=cohen_kappa(list(human_supported), list(verifier_supported)),
    )


def verifier_agreement(units: Sequence[ClaimUnit]) -> dict[str, Detection]:
    """Detection on draft claims, changed final claims and all claims."""
    groups = {
        "draft claims": [u for u in units if u.kind == "draft"],
        "changed final claims": [u for u in units if u.kind == "final"],
        "all claims": list(units),
    }
    return {
        name: detection([u.human_supported for u in group], [u.verifier_supported for u in group])
        for name, group in groups.items()
    }


def consensus_units(first: Sequence[ClaimUnit], second: Sequence[ClaimUnit]) -> list[ClaimUnit]:
    """The claims both annotators labelled alike (supported or not): a firmer truth."""
    other = {(u.item_id, u.key): u for u in second}
    return [
        u
        for u in first
        if (match := other.get((u.item_id, u.key))) and match.human_supported == u.human_supported
    ]


Transition = str  # "helped", "hurt", "stayed correct", "stayed incorrect"


def transition(draft_correct: bool, corrected_correct: bool) -> Transition:
    """What the correction did to correctness."""
    if draft_correct == corrected_correct:
        return "stayed correct" if draft_correct else "stayed incorrect"
    return "helped" if corrected_correct else "hurt"


@dataclass(frozen=True)
class AnswerJudgement:
    """Human and automatic correctness of one item's two answers."""

    item_id: str
    policy: str
    changed: bool
    human_draft: bool
    human_corrected: bool | None  # None when nothing was left to show.
    auto_draft: bool
    auto_corrected: bool


def answer_judgements(
    items: Mapping[str, AuditItem], labels: Mapping[str, ItemLabel], config: EvalConfig
) -> list[AnswerJudgement]:
    """One annotator's answer labels beside the automatic metric's verdicts."""
    found = []
    for item_id, label in sorted(labels.items()):
        item = items[item_id]
        corrected = item.corrected_answer.strip() or None
        found.append(
            AnswerJudgement(
                item_id=item_id,
                policy=item.policy,
                changed=item.answer_changed,
                human_draft=label.draft_answer == "correct",
                human_corrected=(
                    None if label.corrected_answer is None else label.corrected_answer == "correct"
                ),
                auto_draft=judge(item.draft_answer, item.gold_answers, item.answerable, config),
                auto_corrected=judge(corrected, item.gold_answers, item.answerable, config),
            )
        )
    return found


def consensus_answers(
    first: Sequence[AnswerJudgement], second: Sequence[AnswerJudgement]
) -> list[AnswerJudgement]:
    """Items where both annotators agree on both answers."""
    other = {j.item_id: j for j in second}
    return [
        j
        for j in first
        if (match := other.get(j.item_id))
        and (match.human_draft, match.human_corrected) == (j.human_draft, j.human_corrected)
    ]


@dataclass(frozen=True)
class CorrectionEffect:
    """Help and harm of corrections on items whose answer changed, for one policy."""

    policy: str
    changed: int
    human: dict[Transition, int]
    automatic: dict[Transition, int]

    def share(self, who: str, what: Transition) -> Proportion:
        """`what` among the changed answers, by the humans or the automatic metric."""
        counts = self.human if who == "human" else self.automatic
        return Proportion(counts.get(what, 0), sum(counts.values()))


def correction_effects(judgements: Sequence[AnswerJudgement]) -> list[CorrectionEffect]:
    """Per policy, and over all policies: what corrections did to correctness.

    A corrected answer that is empty (everything deleted) counts as incorrect,
    as in the harm rate before the gate.
    """
    by_policy: defaultdict[str, list[AnswerJudgement]] = defaultdict(list)
    for j in judgements:
        if j.changed:
            by_policy[j.policy].append(j)
            by_policy["all"].append(j)
    effects = []
    for policy in sorted(by_policy, key=lambda name: (name == "all", name)):
        group = by_policy[policy]
        effects.append(
            CorrectionEffect(
                policy=policy,
                changed=len(group),
                human=dict(
                    Counter(transition(j.human_draft, bool(j.human_corrected)) for j in group)
                ),
                automatic=dict(Counter(transition(j.auto_draft, j.auto_corrected) for j in group)),
            )
        )
    return effects


def metric_agreement(
    judgements: Sequence[AnswerJudgement],
) -> tuple[int, float | None, float | None]:
    """(answers, raw agreement, kappa) of the automatic correctness metric with humans."""
    human, auto = [], []
    for j in judgements:
        human.append(j.human_draft)
        auto.append(j.auto_draft)
        if j.human_corrected is not None:
            human.append(j.human_corrected)
            auto.append(j.auto_corrected)
    return len(human), agreement(human, auto), cohen_kappa(human, auto)
