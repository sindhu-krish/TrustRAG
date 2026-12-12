"""Correction policies: what to do with claims the verifier rejects.

`SelectiveRepair` is the method. `NoCorrection` (the vanilla RAG answer) and
`WholeAnswerRewrite` (intrinsic self-refine) are baselines, and `SelectiveRepair`
with re-retrieval and repair both off is the delete-only baseline. All share one
interface, so that only the policy differs between runs.

The rules from CLAUDE.md that apply here:
- Only the external verifier decides whether a claim is supported. The generator
  writes proposals and is never asked whether they are right.
- Every rewrite goes back through the verifier before it is accepted.
- `SelectiveRepair` never touches a supported claim: its wording and citations
  stay exactly as drafted.
"""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import replace

from grounded_qa.config import PolicyConfig
from grounded_qa.pipeline.generator import Generator
from grounded_qa.pipeline.retriever import Retriever
from grounded_qa.pipeline.splitter import ClaimSplitter, parse_claim, reassemble
from grounded_qa.pipeline.verifier import Verifier
from grounded_qa.types import (
    ActionLog,
    Claim,
    ClaimAction,
    ClaimStatus,
    CorrectionResult,
    Generation,
    Passage,
    RepairAttempt,
    RepairOutcome,
    ScoredPassage,
    VerificationResult,
)

# The repair prompt asks for this word when the evidence supports no version of
# the claim. Upper case only: a rewrite may well begin with the word "None".
REFUSAL = re.compile(r"\s*NONE\b")


class CorrectionPolicy(ABC):
    """Turns a verified draft into a corrected answer, and logs how."""

    name: str

    def __init__(self, config: PolicyConfig) -> None:
        self.config = config

    def apply(
        self,
        question: str,
        draft: Generation,
        claims: Sequence[Claim],
        verifications: Sequence[VerificationResult],
        passages: Sequence[ScoredPassage],
        retriever: Retriever,
        generator: Generator,
        verifier: Verifier,
    ) -> CorrectionResult:
        """Correct the draft.

        Args:
            question: The user's question.
            draft: The generator's cited draft.
            claims: The draft's claims, in order.
            verifications: One verification per claim, in the same order.
            passages: The passages the draft cites, numbered from [1].
            retriever, generator, verifier: The pipeline's stages.

        Returns:
            The corrected answer. `extra_seconds` is the policy's wall time.
        """
        if [v.claim.claim_id for v in verifications] != [c.claim_id for c in claims]:
            raise ValueError("verifications must match the claims one to one, in order")
        start = time.perf_counter()
        result = self.correct(
            question, draft, claims, verifications, passages, retriever, generator, verifier
        )
        return result.model_copy(update={"extra_seconds": time.perf_counter() - start})

    @abstractmethod
    def correct(
        self,
        question: str,
        draft: Generation,
        claims: Sequence[Claim],
        verifications: Sequence[VerificationResult],
        passages: Sequence[ScoredPassage],
        retriever: Retriever,
        generator: Generator,
        verifier: Verifier,
    ) -> CorrectionResult:
        """Do the policy's work. `apply` checks the inputs and times this."""


class NoCorrection(CorrectionPolicy):
    """Baseline: return the draft unchanged, the vanilla RAG answer."""

    name = "none"

    def correct(
        self,
        question: str,
        draft: Generation,
        claims: Sequence[Claim],
        verifications: Sequence[VerificationResult],
        passages: Sequence[ScoredPassage],
        retriever: Retriever,
        generator: Generator,
        verifier: Verifier,
    ) -> CorrectionResult:
        finals = [settled(claim, v) for claim, v in zip(claims, verifications, strict=True)]
        actions = [
            ActionLog(
                claim_id=claim.claim_id,
                action=ClaimAction.KEPT if v.supported else ClaimAction.UNCHANGED,
                before=claim,
                after=final,
                verification_before=v,
                verification_after=v,
                query=None,
                passages_added=(),
                attempts=(),
            )
            for claim, v, final in zip(claims, verifications, finals, strict=True)
        ]
        return CorrectionResult(
            policy=self.name,
            text=draft.text,
            final_claims=tuple(finals),
            final_verifications=tuple(verifications),
            passages=tuple(passages),
            actions=tuple(actions),
            rewrite=None,
            extra_seconds=0,
            extra_prompt_tokens=0,
            extra_completion_tokens=0,
        )


class WholeAnswerRewrite(CorrectionPolicy):
    """Baseline: intrinsic self-refine. The generator reviews its whole draft.

    It sees its draft and the passages, and is asked to fix any errors, with no
    verifier signal: the literature finds this unreliable without external
    feedback. Afterwards the new answer is split and verified for reporting only;
    nothing from that verification reaches the generator.
    """

    name = "rewrite"

    def __init__(self, config: PolicyConfig, splitter: ClaimSplitter) -> None:
        super().__init__(config)
        self.splitter = splitter

    def correct(
        self,
        question: str,
        draft: Generation,
        claims: Sequence[Claim],
        verifications: Sequence[VerificationResult],
        passages: Sequence[ScoredPassage],
        retriever: Retriever,
        generator: Generator,
        verifier: Verifier,
    ) -> CorrectionResult:
        rewrite = generator.rewrite_answer(question, draft.text, passages)
        evidence = list(passages[: rewrite.passages_used])
        text = rewrite.text.strip()
        new_claims = self.splitter.split(text, evidence)
        checked = verifier.verify_batch(new_claims, plain(evidence))
        return CorrectionResult(
            policy=self.name,
            text=text,
            final_claims=tuple(settled(c, v) for c, v in zip(new_claims, checked, strict=True)),
            final_verifications=tuple(checked),
            passages=tuple(evidence),
            actions=(),
            rewrite=rewrite,
            extra_seconds=0,
            extra_prompt_tokens=rewrite.prompt_tokens,
            extra_completion_tokens=rewrite.completion_tokens,
        )


class SelectiveRepair(CorrectionPolicy):
    """The method: correct only the claims the verifier rejects.

    For each unsupported claim, in order:
    1. If `reretrieval`: search with the claim (after the question, if
       `query_with_question`), add the passages that are new, and verify the claim
       again with them. If it is supported now, keep its wording and cite the
       passages that support it.
    2. Else, if `repair`: ask the generator to rewrite the sentence from the
       passages, up to `max_repairs` times, each time from the last failed
       version. Accept the first rewrite the verifier supports, and, with
       `repair_requires_citation`, only if a passage it cites supports it.
    3. Else delete the claim.

    Added passages go after the draft's, so its citation numbers stay valid, and
    the evidence grows from claim to claim.
    """

    name = "selective"

    def correct(
        self,
        question: str,
        draft: Generation,
        claims: Sequence[Claim],
        verifications: Sequence[VerificationResult],
        passages: Sequence[ScoredPassage],
        retriever: Retriever,
        generator: Generator,
        verifier: Verifier,
    ) -> CorrectionResult:
        evidence = list(passages)
        finals: list[Claim] = []
        final_checks: list[VerificationResult | None] = []
        actions: list[ActionLog] = []
        repairs: list[Generation] = []
        for claim, verification in zip(claims, verifications, strict=True):
            if verification.supported:
                log = untouched(claim, verification)
            else:
                log = self.correct_claim(
                    question, claim, verification, evidence, retriever, generator, verifier
                )
                repairs += [attempt.proposal for attempt in log.attempts]
            actions.append(log)
            finals.append(log.after or claim.with_status(ClaimStatus.DELETED))
            final_checks.append(log.verification_after)
        changed = any(log.action is not ClaimAction.KEPT for log in actions)
        return CorrectionResult(
            policy=self.name,
            text=reassemble(finals) if changed else draft.text,
            final_claims=tuple(finals),
            final_verifications=tuple(final_checks),
            passages=tuple(evidence),
            actions=tuple(actions),
            rewrite=None,
            extra_seconds=0,
            extra_prompt_tokens=sum(g.prompt_tokens for g in repairs),
            extra_completion_tokens=sum(g.completion_tokens for g in repairs),
        )

    def correct_claim(
        self,
        question: str,
        claim: Claim,
        verification: VerificationResult,
        evidence: list[ScoredPassage],
        retriever: Retriever,
        generator: Generator,
        verifier: Verifier,
    ) -> ActionLog:
        """Re-retrieve, repair or delete one unsupported claim. Extends `evidence`."""
        query: str | None = None
        added: list[str] = []
        if self.config.reretrieval:
            query = f"{question} {claim.text}" if self.config.query_with_question else claim.text
            added = extend(evidence, retriever.retrieve(query, self.config.repair_top_k))
            if added:
                # Let the claim cite the new passages too, so that a verifier with
                # scope `cited` also checks them.
                probe = replace(claim, cited_passage_ids=(*claim.cited_passage_ids, *added))
                found = verifier.verify(probe, plain(evidence))
                if found.supported:
                    recited = cite_supporting(claim, found, evidence)
                    check = verifier.verify(recited, plain(evidence))
                    if check.supported:
                        return self.log(
                            claim, verification, ClaimAction.RESUPPORTED,
                            recited.with_status(ClaimStatus.SUPPORTED), check, query, added, [],
                        )  # fmt: skip
        attempts: list[RepairAttempt] = []
        if self.config.repair:
            target = claim
            for _ in range(self.config.max_repairs):
                attempt = self.attempt(question, claim, target, evidence, generator, verifier)
                attempts.append(attempt)
                if attempt.accepted and attempt.claim and attempt.verification:
                    return self.log(
                        claim, verification, ClaimAction.REPAIRED,
                        attempt.claim.with_status(ClaimStatus.REPAIRED), attempt.verification,
                        query, added, attempts,
                    )  # fmt: skip
                if attempt.claim is None:
                    break  # NONE: the same prompt would give the same answer.
                target = attempt.claim
        return self.log(
            claim, verification, ClaimAction.DELETED, None, None, query, added, attempts
        )

    def attempt(
        self,
        question: str,
        claim: Claim,
        target: Claim,
        evidence: Sequence[ScoredPassage],
        generator: Generator,
        verifier: Verifier,
    ) -> RepairAttempt:
        """Ask for one rewrite of `target` and verify it. It replaces `claim`."""
        proposal = generator.repair(question, target, evidence)
        # Only the passages that fitted in the prompt were numbered for the model.
        shown = [hit.passage.passage_id for hit in evidence[: proposal.passages_used]]
        rewrite = parse_rewrite(proposal.text, claim, shown)
        if rewrite is None:
            return RepairAttempt(
                proposal=proposal,
                claim=None,
                verification=None,
                accepted=False,
                outcome="no_rewrite",
            )
        check = verifier.verify(rewrite, plain(evidence))
        outcome: RepairOutcome = "accepted"
        if not check.supported:
            outcome = "unsupported"
        elif self.config.repair_requires_citation and not check.supported_by_citation:
            outcome = "uncited"  # Supported, but not by any passage it cites.
        return RepairAttempt(
            proposal=proposal,
            claim=rewrite,
            verification=check,
            accepted=outcome == "accepted",
            outcome=outcome,
        )

    def log(
        self,
        claim: Claim,
        verification: VerificationResult,
        action: ClaimAction,
        after: Claim | None,
        check: VerificationResult | None,
        query: str | None,
        added: Sequence[str],
        attempts: Sequence[RepairAttempt],
    ) -> ActionLog:
        """Record what happened to one claim."""
        return ActionLog(
            claim_id=claim.claim_id,
            action=action,
            before=claim,
            after=after,
            verification_before=verification,
            verification_after=check,
            query=query,
            passages_added=tuple(added),
            attempts=tuple(attempts),
        )


def build_policy(config: PolicyConfig, splitter: ClaimSplitter) -> CorrectionPolicy:
    """Create the configured policy."""
    if config.kind == "none":
        return NoCorrection(config)
    if config.kind == "rewrite":
        return WholeAnswerRewrite(config, splitter)
    return SelectiveRepair(config)


def settled(claim: Claim, verification: VerificationResult) -> Claim:
    """The claim with the status its verification gives it."""
    status = ClaimStatus.SUPPORTED if verification.supported else ClaimStatus.UNSUPPORTED
    return claim.with_status(status)


def untouched(claim: Claim, verification: VerificationResult) -> ActionLog:
    """The log of a supported claim, which the policy leaves exactly as it is."""
    final = claim.with_status(ClaimStatus.SUPPORTED)
    return ActionLog(
        claim_id=claim.claim_id,
        action=ClaimAction.KEPT,
        before=claim,
        after=final,
        verification_before=verification,
        verification_after=verification,
        query=None,
        passages_added=(),
        attempts=(),
    )


def plain(evidence: Sequence[ScoredPassage]) -> list[Passage]:
    """The passages, without retrieval scores, as the verifier takes them."""
    return [hit.passage for hit in evidence]


def extend(evidence: list[ScoredPassage], found: Sequence[ScoredPassage]) -> list[str]:
    """Append the passages that are not in `evidence` yet, and return their ids."""
    known = {hit.passage.passage_id for hit in evidence}
    added = []
    for hit in found:
        if hit.passage.passage_id not in known:
            evidence.append(hit)
            known.add(hit.passage.passage_id)
            added.append(hit.passage.passage_id)
    return added


def cite_supporting(
    claim: Claim, verification: VerificationResult, evidence: Sequence[ScoredPassage]
) -> Claim:
    """The claim, same wording, citing the passages that support it, best first."""
    numbers = {hit.passage.passage_id: n for n, hit in enumerate(evidence, start=1)}
    scores = {p.passage_id: p.score for p in verification.passage_scores}
    ids = sorted(verification.supporting_passage_ids, key=lambda i: (-scores[i], numbers[i]))
    return replace(
        claim,
        cited_passage_ids=tuple(ids),
        citations=tuple(numbers[i] for i in ids),
        invalid_citations=(),
    )


def parse_rewrite(text: str, claim: Claim, passage_ids: Sequence[str]) -> Claim | None:
    """The rewrite in a repair reply, or None when the reply is NONE or empty.

    Only the first non-empty line counts: the prompt asks for one sentence, and
    anything after it is commentary.
    """
    if REFUSAL.match(text):
        return None
    line = next((line for line in text.splitlines() if line.strip()), "")
    return parse_claim(line, claim.claim_id, claim.sentence_index, passage_ids, claim.bullet)
