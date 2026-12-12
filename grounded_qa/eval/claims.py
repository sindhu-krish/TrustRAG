"""Claim-level faithfulness and citation counts for one answer.

Two sources of scores:

- `stored_counts` reads the scores the pipeline's own verifier left in the trace.
  They are what steered the method, so results from them are self-graded.
- `Rescorer` scores again with `eval.faithfulness_verifier`, another model.

Citation metrics follow ALCE (Gao et al., 2023):

- Citation recall: a claim is supported by the concatenation of the passages it
  cites. A claim without a valid citation has recall 0.
- Citation precision: a citation of a claim with recall 1 is precise if its passage
  supports the claim alone, or if the claim's other citations do not support it
  without it. Citations of claims with recall 0 are not precise.
- Citation numbers that name no passage are counted apart, as invalid citations;
  they are not in the precision denominator.

The stored scores are per passage, not per concatenation, so `stored_counts`
approximates: recall is "some cited passage supports the claim alone", and a
citation is precise exactly when its passage supports the claim alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields

from grounded_qa.pipeline.verifier import Pair, Verifier, premise
from grounded_qa.types import Claim, ClaimStatus, Passage, VerificationResult


@dataclass(frozen=True)
class ClaimCounts:
    """Counts over the claims of one answer, so they can be summed over answers."""

    claims: int = 0
    unsupported: int = 0  # By the verifier, against all of the answer's passages.
    citation_supported: int = 0  # Claims whose cited passages support them (recall).
    citations: int = 0  # Citation numbers written, valid or not.
    invalid_citations: int = 0  # Numbers that name no passage.
    valid_citations: int = 0  # Distinct cited passages, summed over claims.
    precise_citations: int = 0

    def __add__(self, other: ClaimCounts) -> ClaimCounts:
        return ClaimCounts(
            *(getattr(self, f.name) + getattr(other, f.name) for f in fields(ClaimCounts))
        )


@dataclass(frozen=True)
class AnswerClaims:
    """The claims of one answer, with the passages their citations name."""

    claims: tuple[Claim, ...]  # Deleted claims are left out.
    verifications: tuple[VerificationResult, ...]  # The pipeline's, one per claim.
    passages: tuple[Passage, ...]  # All the answer's evidence, numbered from [1].

    @classmethod
    def of(
        cls,
        claims: Sequence[Claim],
        verifications: Sequence[VerificationResult | None],
        passages: Sequence[Passage],
    ) -> AnswerClaims:
        """Keep the claims that are not deleted, with their verifications."""
        kept = [
            (claim, check)
            for claim, check in zip(claims, verifications, strict=True)
            if claim.status is not ClaimStatus.DELETED and check is not None
        ]
        return cls(
            claims=tuple(claim for claim, _ in kept),
            verifications=tuple(check for _, check in kept),
            passages=tuple(passages),
        )

    def cited(self, claim: Claim) -> list[Passage]:
        """The passages a claim cites, in citation order."""
        by_id = {passage.passage_id: passage for passage in self.passages}
        return [by_id[i] for i in dict.fromkeys(claim.cited_passage_ids) if i in by_id]


def marks(claim: Claim) -> ClaimCounts:
    """The citation numbers of one claim."""
    return ClaimCounts(
        citations=len(claim.citations), invalid_citations=len(claim.invalid_citations)
    )


def stored_counts(answer: AnswerClaims) -> ClaimCounts:
    """Counts from the pipeline's own verification scores (self-graded)."""
    total = ClaimCounts()
    for claim, check in zip(answer.claims, answer.verifications, strict=True):
        scores = {p.passage_id: p.score for p in check.passage_scores}
        cited = [p.passage_id for p in answer.cited(claim)]
        alone = [scores.get(i, 0.0) >= check.threshold for i in cited]
        recall = any(alone)
        total += marks(claim) + ClaimCounts(
            claims=1,
            unsupported=int(not check.supported),
            citation_supported=int(recall),
            valid_citations=len(cited),
            precise_citations=sum(alone) if recall else 0,
        )
    return total


def joined(passages: Sequence[Passage]) -> str:
    """Passages as one premise, as ALCE concatenates them."""
    return "\n\n".join(premise(passage, passage.text) for passage in passages)


class Rescorer:
    """Scores answers again with an independent verifier, batching across answers."""

    def __init__(self, verifier: Verifier) -> None:
        self.verifier = verifier

    @property
    def threshold(self) -> float:
        """A claim is supported when its score reaches this."""
        return self.verifier.config.support_threshold

    def counts(self, answers: Sequence[AnswerClaims]) -> list[ClaimCounts]:
        """One `ClaimCounts` per answer."""
        checks = self.verifier.verify_groups(
            [(answer.claims, answer.passages) for answer in answers]
        )
        pairs: list[Pair] = []
        for answer in answers:
            for claim in answer.claims:
                pairs += citation_pairs(claim.text, answer.cited(claim))
        scores = self.verifier.score_all(list(dict.fromkeys(pairs)))
        return [
            sum(
                (
                    marks(claim)
                    + self.claim_counts(claim.text, answer.cited(claim), check, scores)
                    for claim, check in zip(answer.claims, found, strict=True)
                ),
                ClaimCounts(),
            )
            for answer, found in zip(answers, checks, strict=True)
        ]

    def claim_counts(
        self,
        text: str,
        cited: Sequence[Passage],
        check: VerificationResult,
        scores: dict[Pair, float],
    ) -> ClaimCounts:
        """ALCE recall and precision for one claim."""

        def supports(passages: Sequence[Passage]) -> bool:
            return bool(passages) and scores[(joined(passages), text)] >= self.threshold

        recall = supports(cited)
        precise = 0
        if recall:
            for number, passage in enumerate(cited):
                others = [*cited[:number], *cited[number + 1 :]]
                precise += int(supports([passage]) or not supports(others))
        return ClaimCounts(
            claims=1,
            unsupported=int(not check.supported),
            citation_supported=int(recall),
            valid_citations=len(cited),
            precise_citations=precise,
        )


def citation_pairs(text: str, cited: Sequence[Passage]) -> list[Pair]:
    """The (premise, claim) pairs ALCE needs for one claim."""
    if not cited:
        return []
    pairs = [(joined(cited), text)]
    for number, passage in enumerate(cited):
        pairs.append((joined([passage]), text))
        others = [*cited[:number], *cited[number + 1 :]]
        if others:
            pairs.append((joined(others), text))
    return pairs
