"""Tests for the correction policies, with a fake generator, verifier and retriever.

The fake verifier is the real `Verifier` base with a scoring rule: a claim is
supported by a premise that contains all of its words. So the chunking, scope and
aggregation code the policies rely on runs as in the pipeline.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from grounded_qa.config import PolicyConfig, load_config
from grounded_qa.pipeline.generator import Generator
from grounded_qa.pipeline.policies import (
    NoCorrection,
    SelectiveRepair,
    WholeAnswerRewrite,
    build_policy,
    parse_rewrite,
)
from grounded_qa.pipeline.retriever import Retriever
from grounded_qa.pipeline.splitter import SentenceSplitter
from grounded_qa.pipeline.verifier import Pair, Verifier
from grounded_qa.types import (
    Claim,
    ClaimAction,
    ClaimStatus,
    CorrectionResult,
    Generation,
    Passage,
    ScoredPassage,
    VerificationResult,
)
from grounded_qa.utils.cache import DiskCache

CONFIG = load_config(Path(__file__).parent.parent / "configs" / "tiny.yaml")
SPLITTER = SentenceSplitter(CONFIG.verifier.splitter)
QUESTION = "Where is Paris?"


def hit(passage_id: str, text: str, score: float = 1.0) -> ScoredPassage:
    """A retrieved passage."""
    return ScoredPassage(
        passage=Passage(passage_id=passage_id, title="", text=text, source="test"), score=score
    )


P1 = hit("d1:0", "Paris is the capital of France.")
P2 = hit("d2:0", "The Seine flows through Paris.")
P3 = hit("d3:0", "The Seine flows through Lyon as well.")  # Supports the wrong claim.
P4 = hit("d4:0", "The Seine also flows through Troyes.")  # Supports only a rewrite.
DRAFT_TEXT = "Paris is the capital of France [1]. The Seine flows through Lyon [2]."


def words(text: str) -> set[str]:
    """Lower-case words without punctuation."""
    return set(text.lower().replace(".", " ").replace(",", " ").split())


class FakeVerifier(Verifier):
    """Supports a claim when the premise holds all of its words. Counts tokens as words."""

    def __init__(self, scope: str = "retrieved") -> None:
        config = CONFIG.verifier.model_copy(update={"scope": scope})
        super().__init__(config, DiskCache(Path("unused"), enabled=False))
        self.claims_checked: list[str] = []

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def score_pairs(self, pairs: Sequence[Pair]) -> list[float]:
        self.claims_checked += [claim for _, claim in pairs]
        return [0.95 if words(claim) <= words(premise) else 0.05 for premise, claim in pairs]


class FakeRetriever(Retriever):
    """Returns fixed passages for every query and records the queries."""

    def __init__(self, found: Sequence[ScoredPassage] = ()) -> None:
        self.found = list(found)
        self.queries: list[tuple[str, int]] = []

    def retrieve(self, query: str, top_k: int) -> list[ScoredPassage]:
        self.queries.append((query, top_k))
        return self.found[:top_k]


class FakeGenerator(Generator):
    """Replies to repairs with scripted text and records what it was shown."""

    def __init__(self, repairs: Sequence[str] = (), rewrite: str = "") -> None:
        self.replies = list(repairs)
        self.rewrite = rewrite
        self.repair_calls: list[tuple[str, Claim, list[str]]] = []
        self.rewrite_calls: list[tuple[str, str, list[str]]] = []

    def closed_book(self, question: str) -> Generation:
        raise AssertionError("policies never answer closed-book")

    def cited_answer(self, question: str, passages: Sequence[ScoredPassage]) -> Generation:
        raise AssertionError("policies never draft")

    def rewrite_answer(
        self, question: str, draft: str, passages: Sequence[ScoredPassage]
    ) -> Generation:
        self.rewrite_calls.append((question, draft, [p.passage.passage_id for p in passages]))
        return Generation(
            text=self.rewrite, prompt_tokens=100, completion_tokens=20, passages_used=len(passages)
        )

    def repair(self, question: str, claim: Claim, evidence: Sequence[ScoredPassage]) -> Generation:
        self.repair_calls.append((question, claim, [p.passage.passage_id for p in evidence]))
        return Generation(
            text=self.replies.pop(0),
            prompt_tokens=30,
            completion_tokens=5,
            passages_used=len(evidence),
        )


def policy_config(**changes: object) -> PolicyConfig:
    """The tiny policy settings with some changed."""
    return CONFIG.policy.model_copy(update=changes)


def draft(text: str = DRAFT_TEXT, passages: Sequence[ScoredPassage] = (P1, P2)) -> tuple[
    Generation, list[Claim], list[ScoredPassage]
]:  # fmt: skip
    """A draft, its claims and its passages."""
    generation = Generation(
        text=text, prompt_tokens=50, completion_tokens=10, passages_used=len(passages)
    )
    return generation, SPLITTER.split(text, passages), list(passages)


def run(
    policy: NoCorrection | SelectiveRepair | WholeAnswerRewrite,
    retriever: FakeRetriever,
    generator: FakeGenerator,
    verifier: FakeVerifier | None = None,
    text: str = DRAFT_TEXT,
) -> tuple[CorrectionResult, list[VerificationResult], FakeVerifier]:
    """Verify a draft as the pipeline would, then apply the policy."""
    verifier = verifier or FakeVerifier()
    generation, claims, passages = draft(text)
    verifications = verifier.verify_batch(claims, [p.passage for p in passages])
    verifier.claims_checked.clear()
    result = policy.apply(
        QUESTION, generation, claims, verifications, passages, retriever, generator, verifier
    )
    return result, verifications, verifier


def test_the_draft_has_one_supported_and_one_unsupported_claim() -> None:
    _, verifications, _ = run(NoCorrection(policy_config()), FakeRetriever(), FakeGenerator())
    assert [v.supported for v in verifications] == [True, False]


def test_no_correction_returns_the_draft() -> None:
    retriever, generator = FakeRetriever([P3]), FakeGenerator()
    result, verifications, verifier = run(NoCorrection(policy_config()), retriever, generator)
    assert result.text == DRAFT_TEXT
    assert [a.action for a in result.actions] == [ClaimAction.KEPT, ClaimAction.UNCHANGED]
    assert [c.status for c in result.final_claims] == [
        ClaimStatus.SUPPORTED,
        ClaimStatus.UNSUPPORTED,
    ]
    assert result.final_verifications == tuple(verifications)
    assert (result.extra_tokens, retriever.queries, verifier.claims_checked) == (0, [], [])
    assert not generator.repair_calls


def test_selective_leaves_a_fully_supported_draft_alone() -> None:
    text = "Paris is the capital of France [1]. The Seine flows through Paris [2]."
    retriever, generator = FakeRetriever([P3]), FakeGenerator()
    result, _, verifier = run(SelectiveRepair(policy_config()), retriever, generator, text=text)
    assert result.text == text
    assert all(a.action is ClaimAction.KEPT for a in result.actions)
    assert (retriever.queries, generator.repair_calls, verifier.claims_checked) == ([], [], [])
    assert result.extra_tokens == 0


@pytest.mark.parametrize("scope", ["retrieved", "cited"])
def test_reretrieval_can_support_a_claim_without_changing_its_words(scope: str) -> None:
    retriever, generator = FakeRetriever([P1, P3]), FakeGenerator()
    result, verifications, _ = run(
        SelectiveRepair(policy_config()), retriever, generator, FakeVerifier(scope)
    )
    kept, fixed = result.actions
    assert kept.action is ClaimAction.KEPT
    assert fixed.action is ClaimAction.RESUPPORTED
    assert fixed.after is not None and fixed.after.text == fixed.before.text
    assert fixed.after.cited_passage_ids == ("d3:0",)
    assert fixed.after.status is ClaimStatus.SUPPORTED
    assert fixed.passages_added == ("d3:0",)  # P1 was already there.
    assert fixed.score_before == verifications[1].score < 0.5 <= (fixed.score_after or 0)
    assert result.text == "Paris is the capital of France [1]. The Seine flows through Lyon [3]."
    assert [p.passage.passage_id for p in result.passages] == ["d1:0", "d2:0", "d3:0"]
    assert not generator.repair_calls
    assert result.extra_tokens == 0


@pytest.mark.parametrize(
    ("with_question", "query"),
    [
        (True, f"{QUESTION} The Seine flows through Lyon."),
        (False, "The Seine flows through Lyon."),
    ],
)
def test_reretrieval_query(with_question: bool, query: str) -> None:
    retriever = FakeRetriever([P3])
    config = policy_config(query_with_question=with_question)
    result, _, _ = run(SelectiveRepair(config), retriever, FakeGenerator())
    assert retriever.queries == [(query, config.repair_top_k)]  # Only the unsupported claim.
    assert result.actions[1].query == query


def test_a_verified_rewrite_replaces_only_the_unsupported_claim() -> None:
    generator = FakeGenerator(["The Seine flows through Paris [2]."])
    result, _, verifier = run(SelectiveRepair(policy_config()), FakeRetriever(), generator)
    kept, fixed = result.actions
    assert fixed.action is ClaimAction.REPAIRED
    assert fixed.after is not None and fixed.after.status is ClaimStatus.REPAIRED
    assert fixed.after.cited_passage_ids == ("d2:0",)
    assert result.text == "Paris is the capital of France [1]. The Seine flows through Paris [2]."
    assert kept.after is not None and kept.after.text == kept.before.text
    assert kept.after.citations == kept.before.citations
    # One verification of the rewrite: one pair per passage.
    assert verifier.claims_checked.count("The Seine flows through Paris.") == 2
    assert "Paris is the capital of France." not in verifier.claims_checked
    assert (result.extra_prompt_tokens, result.extra_completion_tokens) == (30, 5)
    assert [c.claim_id for _, c, _ in generator.repair_calls] == [1]


def test_a_rewrite_can_cite_a_passage_reretrieval_added() -> None:
    retriever = FakeRetriever([P4])  # Does not support the claim as written.
    generator = FakeGenerator(["The Seine also flows through Troyes [3]."])
    result, _, _ = run(SelectiveRepair(policy_config()), retriever, generator)
    fixed = result.actions[1]
    assert fixed.action is ClaimAction.REPAIRED
    assert fixed.passages_added == ("d4:0",)
    assert generator.repair_calls[0][2] == ["d1:0", "d2:0", "d4:0"]
    assert fixed.after is not None and fixed.after.cited_passage_ids == ("d4:0",)
    assert result.text.endswith("The Seine also flows through Troyes [3].")


def test_a_rewrite_the_verifier_rejects_is_deleted_and_logged() -> None:
    generator = FakeGenerator(["The Seine flows through Lyon and Paris [2]."])
    result, _, _ = run(SelectiveRepair(policy_config()), FakeRetriever(), generator)
    fixed = result.actions[1]
    assert fixed.action is ClaimAction.DELETED
    assert (fixed.after, fixed.verification_after, fixed.score_after) == (None, None, None)
    (attempt,) = fixed.attempts
    assert (
        attempt.claim is not None
        and attempt.claim.text == "The Seine flows through Lyon and Paris."
    )
    assert attempt.verification is not None and not attempt.verification.supported
    assert not attempt.accepted
    assert result.text == "Paris is the capital of France [1]."
    assert [c.status for c in result.final_claims] == [ClaimStatus.SUPPORTED, ClaimStatus.DELETED]
    assert result.final_verifications[1] is None
    assert result.extra_tokens == 35  # A failed attempt still costs tokens.


def test_at_most_max_repairs_rewrites_each_from_the_last_one() -> None:
    failing = ["The Seine flows through Lyon and Paris [2].", "The Seine is in Lyon [2]."]
    generator = FakeGenerator([*failing, "The Seine flows through Paris [2]."])
    result, _, _ = run(SelectiveRepair(policy_config(max_repairs=2)), FakeRetriever(), generator)
    assert result.actions[1].action is ClaimAction.DELETED
    assert len(generator.repair_calls) == 2
    targets = [claim.text for _, claim, _ in generator.repair_calls]
    assert targets == ["The Seine flows through Lyon.", "The Seine flows through Lyon and Paris."]


def test_a_second_attempt_can_succeed() -> None:
    generator = FakeGenerator(["The Seine is in Lyon [2].", "The Seine flows through Paris [2]."])
    result, _, _ = run(SelectiveRepair(policy_config(max_repairs=2)), FakeRetriever(), generator)
    fixed = result.actions[1]
    assert fixed.action is ClaimAction.REPAIRED
    assert [a.accepted for a in fixed.attempts] == [False, True]
    assert fixed.after is not None and fixed.after.claim_id == 1


def test_a_none_reply_ends_the_repair() -> None:
    generator = FakeGenerator(["NONE", "The Seine flows through Paris [2]."])
    result, _, verifier = run(
        SelectiveRepair(policy_config(max_repairs=3)), FakeRetriever(), generator
    )
    fixed = result.actions[1]
    assert fixed.action is ClaimAction.DELETED
    assert len(generator.repair_calls) == 1
    assert fixed.attempts[0].claim is None and fixed.attempts[0].verification is None
    assert verifier.claims_checked == []


def test_delete_only_mode_calls_neither_retriever_nor_generator() -> None:
    retriever, generator = FakeRetriever([P3]), FakeGenerator()
    config = policy_config(reretrieval=False, repair=False)
    result, _, verifier = run(SelectiveRepair(config), retriever, generator)
    assert [a.action for a in result.actions] == [ClaimAction.KEPT, ClaimAction.DELETED]
    assert (retriever.queries, generator.repair_calls, verifier.claims_checked) == ([], [], [])
    assert result.text == "Paris is the capital of France [1]."
    assert result.actions[1].query is None


def test_reretrieval_without_repair_deletes_what_it_cannot_support() -> None:
    retriever, generator = FakeRetriever([P4]), FakeGenerator()
    result, _, _ = run(SelectiveRepair(policy_config(repair=False)), retriever, generator)
    assert result.actions[1].action is ClaimAction.DELETED
    assert result.actions[1].passages_added == ("d4:0",)
    assert not generator.repair_calls


def test_repair_without_reretrieval_keeps_the_draft_evidence() -> None:
    retriever = FakeRetriever([P3])
    generator = FakeGenerator(["The Seine flows through Paris [2]."])
    result, _, _ = run(SelectiveRepair(policy_config(reretrieval=False)), retriever, generator)
    assert retriever.queries == []
    assert result.actions[1].action is ClaimAction.REPAIRED
    assert generator.repair_calls[0][2] == ["d1:0", "d2:0"]


def test_whole_answer_rewrite_sees_no_verifier_signal() -> None:
    rewrite = "Paris is the capital of France [1]. The Seine flows through Paris [2]."
    retriever, generator = FakeRetriever([P3]), FakeGenerator(rewrite=rewrite)
    result, _, verifier = run(WholeAnswerRewrite(policy_config(), SPLITTER), retriever, generator)
    # The generator gets the question, its own draft and the passages, and nothing else.
    assert generator.rewrite_calls == [(QUESTION, DRAFT_TEXT, ["d1:0", "d2:0"])]
    assert (retriever.queries, generator.repair_calls) == ([], [])
    assert result.text == rewrite
    assert result.actions == ()
    assert result.rewrite is not None and result.extra_tokens == 120
    # Its claims are verified afterwards, for the report only.
    assert [c.status for c in result.final_claims] == [ClaimStatus.SUPPORTED] * 2
    assert len(verifier.claims_checked) >= 2


def test_whole_answer_rewrite_may_break_supported_claims() -> None:
    rewrite = "Paris is the capital of Spain [1]."
    result, _, _ = run(
        WholeAnswerRewrite(policy_config(), SPLITTER),
        FakeRetriever(),
        FakeGenerator(rewrite=rewrite),
    )
    assert [c.status for c in result.final_claims] == [ClaimStatus.UNSUPPORTED]


def test_policies_reject_verifications_out_of_order() -> None:
    generation, claims, passages = draft()
    verifications = FakeVerifier().verify_batch(claims, [p.passage for p in passages])
    with pytest.raises(ValueError, match="one to one"):
        SelectiveRepair(policy_config()).apply(
            QUESTION,
            generation,
            claims,
            verifications[::-1],
            passages,
            FakeRetriever(),
            FakeGenerator(),
            FakeVerifier(),
        )


def test_the_correction_survives_json() -> None:
    generator = FakeGenerator(["The Seine flows through Lyon and Paris [2]."])
    result, _, _ = run(SelectiveRepair(policy_config()), FakeRetriever([P4]), generator)
    again = CorrectionResult.model_validate_json(result.model_dump_json())
    assert again == result


@pytest.mark.parametrize(
    ("kind", "policy"),
    [("none", NoCorrection), ("rewrite", WholeAnswerRewrite), ("selective", SelectiveRepair)],
)
def test_build_policy(kind: str, policy: type) -> None:
    assert isinstance(build_policy(policy_config(kind=kind), SPLITTER), policy)


CLAIM = Claim(claim_id=4, text="Old.", cited_passage_ids=(), sentence_index=7, bullet=True)


@pytest.mark.parametrize(
    "reply", ["NONE", "  NONE.", "NONE - the passages say nothing.", "", " \n"]
)
def test_parse_rewrite_returns_none_for_refusals_and_empty_replies(reply: str) -> None:
    assert parse_rewrite(reply, CLAIM, ["a", "b"]) is None


def test_parse_rewrite_keeps_the_claim_position_and_resolves_citations() -> None:
    parsed = parse_rewrite("- None of them won it [2][5].\nI hope this helps.", CLAIM, ["a", "b"])
    assert parsed is not None
    assert parsed.text == "None of them won it."  # "None" as a word is a rewrite.
    assert (parsed.claim_id, parsed.sentence_index, parsed.bullet) == (4, 7, True)
    assert parsed.cited_passage_ids == ("b",)
    assert (parsed.citations, parsed.invalid_citations) == ((2, 5), (5,))


@pytest.mark.parametrize(
    "reply",
    [
        "The Seine flows through Paris.",  # No citation at all.
        "The Seine flows through Paris [1].",  # Cites a passage that does not support it.
        "The Seine flows through Paris [7].",  # Cites a number that names no passage.
    ],
)
def test_a_supported_rewrite_without_a_supporting_citation_is_rejected(reply: str) -> None:
    result, _, _ = run(SelectiveRepair(policy_config()), FakeRetriever(), FakeGenerator([reply]))
    fixed = result.actions[1]
    assert fixed.action is ClaimAction.DELETED
    (attempt,) = fixed.attempts
    assert attempt.verification is not None and attempt.verification.supported
    assert (attempt.accepted, attempt.outcome) == (False, "uncited")


def test_the_citation_requirement_can_be_switched_off() -> None:
    config = policy_config(repair_requires_citation=False)
    generator = FakeGenerator(["The Seine flows through Paris."])
    result, _, _ = run(SelectiveRepair(config), FakeRetriever(), generator)
    assert result.actions[1].action is ClaimAction.REPAIRED
    assert result.actions[1].attempts[0].outcome == "accepted"


def test_an_uncited_rewrite_leaves_room_for_another_attempt() -> None:
    generator = FakeGenerator(
        ["The Seine flows through Paris.", "The Seine flows through Paris [2]."]
    )
    result, _, _ = run(SelectiveRepair(policy_config(max_repairs=2)), FakeRetriever(), generator)
    fixed = result.actions[1]
    assert fixed.action is ClaimAction.REPAIRED
    assert [a.outcome for a in fixed.attempts] == ["uncited", "accepted"]


def test_attempt_outcomes_are_logged() -> None:
    generator = FakeGenerator(["The Seine is in Lyon [2].", "NONE"])
    result, _, _ = run(SelectiveRepair(policy_config(max_repairs=3)), FakeRetriever(), generator)
    assert [a.outcome for a in result.actions[1].attempts] == ["unsupported", "no_rewrite"]
