"""Error analysis: failure categories, harm sources and examples (grounded_qa/eval/analysis.py)."""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from test_evaluation import EVAL, P1, P2, check, claim, generation, policy_records, trace

from grounded_qa.audit.labels import ItemLabel
from grounded_qa.audit.sample import AuditItem
from grounded_qa.eval import rates
from grounded_qa.eval.analysis import (
    analyse,
    analyse_all,
    count_categories,
    examples,
    harm_sources,
    human_claim_labels,
    record_key,
)
from grounded_qa.eval.scoring import score_records
from grounded_qa.types import (
    ActionLog,
    Claim,
    ClaimAction,
    Passage,
    RepairAttempt,
    ScoredPassage,
    TraceRecord,
    VerificationResult,
)

P4 = Passage(passage_id="d:3", title="Docks", text="Marseille has a large port.", source="t")
P5 = Passage(passage_id="d:4", title="Rome", text="Rome is in Italy.", source="t")


def numbered(text: str, cited: Sequence[Passage], number: int = 0) -> Claim:
    """A claim citing any passages, P4 and P5 included."""
    order = {"d:0": 1, "d:1": 2, "d:2": 3, "d:3": 4, "d:4": 5}
    return replace(
        claim(text),
        claim_id=number,
        sentence_index=number,
        cited_passage_ids=tuple(p.passage_id for p in cited),
        citations=tuple(order[p.passage_id] for p in cited),
    )


def action(
    target: Claim,
    verification: VerificationResult,
    kind: ClaimAction,
    after: Claim | None = None,
    added: Sequence[str] = (),
    tried: bool = False,
) -> ActionLog:
    """A logged action on one draft claim."""
    attempts = ()
    if tried:
        attempts = (
            RepairAttempt(
                proposal=generation("NONE"),
                claim=None,
                verification=None,
                accepted=False,
                outcome="no_rewrite",
            ),
        )
    return ActionLog(
        claim_id=target.claim_id,
        action=kind,
        before=target,
        after=after,
        verification_before=verification,
        verification_after=check(after, {"d:3": 0.9}) if after else None,
        query="q" if added else None,
        passages_added=tuple(added),
        attempts=attempts,
    )


def corrected(
    record: TraceRecord, logs: Sequence[ActionLog], extra: Sequence[Passage] = ()
) -> TraceRecord:
    """The record with these actions, and `extra` passages added during correction."""
    correction = record.result.correction
    assert correction is not None
    passages = (*correction.passages, *(ScoredPassage(passage=p, score=0.5) for p in extra))
    updated = correction.model_copy(update={"actions": tuple(logs), "passages": passages})
    return record.model_copy(
        update={"result": record.result.model_copy(update={"correction": updated})}
    )


def harmful(
    draft_claim: Claim,
    seen: dict[str, float],
    kind: ClaimAction,
    gold: str,
    after: Claim | None = None,
    added: Sequence[Passage] = (),
    tried: bool = False,
    final_text: str = "Something else.",
) -> TraceRecord:
    """A correct one-claim draft whose correction lost the answer."""
    verification = check(draft_claim, seen)
    record = trace(
        0,
        draft_claim.text,
        final_text,
        gold=gold,
        claims=[(draft_claim, verification)],
        answer=True,
    )
    log = action(draft_claim, verification, kind, after, [p.passage_id for p in added], tried)
    return corrected(record, [log], added)


# Retrieval and generation


def test_retrieval_miss_and_generation_error() -> None:
    miss = analyse(trace(0, "Berlin.", "Berlin.", gold="Berlin"), EVAL)
    assert "retrieval_miss" in miss.categories and "generation_error" not in miss.eligible
    wrong = analyse(trace(1, "Lyon.", "Lyon.", gold="Paris"), EVAL)
    assert wrong.categories >= {"generation_error"} and "retrieval_miss" not in wrong.categories
    assert wrong.gold_passages == {"d:0", "d:1"}
    right = analyse(trace(2, "Paris.", "Paris."), EVAL)
    assert "generation_error" in right.eligible and not right.categories
    unanswerable = analyse(trace(3, "Paris.", "Paris.", gold=None), EVAL)
    assert "retrieval_miss" not in unanswerable.eligible
    assert unanswerable.categories == {"should_have_abstained"}


# Harm, and the gate


def test_harmful_corrections_match_the_harm_rate() -> None:
    records = policy_records()
    found = analyse_all(records, EVAL)
    harmed = [a.record.result.example_id for a in found if "harmful_correction" in a.categories]
    assert harmed == ["q5"]
    questions = score_records(records, EVAL, None)
    eligible = sum("harmful_correction" in a.eligible for a in found)
    assert rates.harm_rate(questions) == len(harmed) / eligible


def test_gate_categories() -> None:
    found = {a.record.result.example_id: a for a in analyse_all(policy_records(), EVAL)}
    over = [k for k, a in found.items() if "unnecessary_abstention" in a.categories]
    assert over == ["q4"]  # Correct and withheld; q9 is withheld but wrong.
    shown_wrong = sorted(k for k, a in found.items() if "should_have_abstained" in a.categories)
    assert shown_wrong == ["q5", "q8"]
    undecided = analyse_all(policy_records(answer=False), EVAL)
    assert not any(
        a.eligible & {"unnecessary_abstention", "should_have_abstained"} for a in undecided
    )


# Where harm comes from


def test_rejecting_a_claim_whose_checked_passage_holds_the_answer_is_a_verifier_error() -> None:
    record = harmful(
        numbered("Paris is the capital.", [P1]), {"d:0": 0.1}, ClaimAction.DELETED, "Paris"
    )
    found = analyse(record, EVAL)
    assert found.harm_source == "verifier_error"
    assert [lost.claim_id for lost in found.lost] == [0]


def test_humans_decide_whether_the_verifier_erred() -> None:
    record = harmful(
        numbered("Paris is the capital.", [P1]), {"d:0": 0.1}, ClaimAction.DELETED, "Paris"
    )
    assert analyse(record, EVAL, {"d0": False}).harm_source == "no_evidence"
    unseen = harmful(numbered("Marseille is big.", []), {}, ClaimAction.DELETED, "Marseille")
    assert analyse(unseen, EVAL).harm_source == "no_evidence"
    assert analyse(unseen, EVAL, {"d0": True}).harm_source == "verifier_error"


def test_a_repair_that_drops_an_available_answer_is_a_bad_repair() -> None:
    # The verifier saw only P2; P1, also in the draft's passages, holds the answer.
    record = harmful(
        numbered("Paris is the capital.", [P2]),
        {"d:1": 0.1},
        ClaimAction.REPAIRED,
        "capital",
        after=numbered("The Seine flows through it.", [P2]),
    )
    assert analyse(record, EVAL).harm_source == "bad_repair"
    deleted = harmful(
        numbered("Paris is the capital.", [P2]), {"d:1": 0.1}, ClaimAction.DELETED, "capital",
        tried=True,
    )  # fmt: skip
    assert analyse(deleted, EVAL).harm_source == "bad_repair"


def test_a_repair_from_re_retrieved_passages_without_the_answer_is_bad_re_retrieval() -> None:
    record = harmful(
        numbered("Marseille is big.", []),
        {"d:0": 0.1},
        ClaimAction.REPAIRED,
        "Marseille",
        after=numbered("Rome is in Italy.", [P5]),
        added=[P5],
    )
    found = analyse(record, EVAL)
    assert found.harm_source == "bad_reretrieval"
    from_draft = harmful(
        numbered("Marseille is big.", []), {"d:0": 0.1}, ClaimAction.REPAIRED, "Marseille",
        after=numbered("Lyon is in France.", [P1]),
    )  # fmt: skip
    assert analyse(from_draft, EVAL).harm_source == "no_evidence"


def test_re_retrieved_evidence_rejected_again_is_a_verifier_error() -> None:
    record = harmful(
        numbered("Marseille is big.", []), {"d:0": 0.1}, ClaimAction.DELETED, "Marseille",
        added=[P4],
    )  # fmt: skip
    assert analyse(record, EVAL).harm_source == "verifier_error"


def test_the_earliest_faulty_stage_wins_and_unlogged_harm_is_named() -> None:
    first = numbered("Paris is the capital.", [P2], 0)
    second = numbered("Paris is old.", [P1], 1)
    checks = [check(first, {"d:2": 0.1}), check(second, {"d:0": 0.1})]  # P3 lacks Paris.
    record = trace(
        0, "Paris is the capital. Paris is old.", "Lyon.",
        claims=list(zip([first, second], checks, strict=True)),
    )  # fmt: skip
    logs = [
        action(first, checks[0], ClaimAction.REPAIRED, numbered("Lyon is big.", [P2])),
        action(second, checks[1], ClaimAction.DELETED),
    ]
    found = analyse(corrected(record, logs), EVAL)
    assert [lost.source for lost in found.lost] == ["bad_repair", "verifier_error"]
    assert found.harm_source == "verifier_error"
    rewrite = analyse(trace(1, "Paris.", "Lyon.", policy="rewrite"), EVAL)
    assert rewrite.harm_source == "rewrite"
    assert analyse(trace(2, "Paris.", "Lyon."), EVAL).harm_source == "unattributed"
    counted = harm_sources([found, rewrite])
    assert counted[("popqa", "verified_rag:selective")] == {"verifier_error": 1}


# Human labels and the verifier


def test_verifier_errors_against_human_labels() -> None:
    good = numbered("Paris is the capital.", [P1], 0)
    bad = numbered("Paris has ten bridges.", [P2], 1)
    record = trace(
        0, "Paris is the capital. Paris has ten bridges.", "Paris is the capital.",
        claims=[(good, check(good, {"d:0": 0.2})), (bad, check(bad, {"d:1": 0.9}))],
    )  # fmt: skip
    found = analyse(record, EVAL, {"d0": True, "d1": False})
    assert [(e.key, e.category) for e in found.claim_errors] == [
        ("d0", "verifier_false_negative"),
        ("d1", "verifier_false_positive"),
    ]
    counts = {c.category: c for c in count_categories([found])}
    assert (
        counts["verifier_false_positive"].count,
        counts["verifier_false_positive"].eligible,
    ) == (1, 2)
    assert counts["verifier_false_negative"].rate == 0.5
    assert counts["retrieval_miss"].unit == "questions"
    assert counts["verifier_false_positive"].eligible == 2
    assert count_categories([analyse(record, EVAL)])[2].eligible == 0


def test_human_labels_keep_claims_all_annotators_agree_on() -> None:
    record = trace(0, "Paris.", "Paris.")
    item = AuditItem.model_construct(
        item_id="item-1", experiment_hash="h", dataset="popqa", policy="selective", example_id="q0"
    )

    def label(name: str, claims: dict) -> ItemLabel:
        return ItemLabel(
            item_id="item-1", annotator=name, saved_at="t", claims=claims,
            draft_answer="correct", corrected_answer="correct",
        )  # fmt: skip

    labels = {
        "a": {"item-1": label("a", {"d0": "partially", "d1": "supported", "d2": "supported"})},
        "b": {"item-1": label("b", {"d0": "unsupported", "d1": "unsupported", "d2": "supported"})},
    }
    found = human_claim_labels([item], labels, "unsupported")
    assert found == {record_key(record): {"d0": False, "d2": True}}
    lenient = human_claim_labels([item], labels, "supported")
    assert lenient[record_key(record)] == {"d2": True}


# Examples and the report


def test_examples_are_capped_and_reproducible() -> None:
    found = analyse_all([trace(i, "Lyon.", "Lyon.") for i in range(6)], EVAL)
    chosen = examples(found, 3, seed=1)
    assert len(chosen["generation_error"]) == 3 and chosen["harmful_correction"] == []
    again = examples(list(reversed(found)), 3, seed=1)
    ids = [a.record.result.example_id for a in chosen["generation_error"]]
    assert ids == [a.record.result.example_id for a in again["generation_error"]]


def test_examples_markdown_shows_the_trace() -> None:
    spec = importlib.util.spec_from_file_location(
        "error_analysis", Path("scripts/error_analysis.py")
    )
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    record = harmful(
        numbered("Paris is the capital.", [P1]), {"d:0": 0.1}, ClaimAction.DELETED, "Paris"
    )
    chosen = examples([analyse(record, EVAL)], 3, seed=1)
    text = script.examples_markdown(chosen, 40, ["a warning"])
    for expected in (
        "## harmful_correction",
        "**Question:** ?",
        "`Paris`",
        "verifier_error",
        "| d0",
        "deleted",
        "**Corrected answer** (selective",
        "> a warning",
        "No cases.",
    ):
        assert expected in text, expected
    assert "✓ **Paris**" in text
