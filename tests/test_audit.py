"""The human audit: sampling, labels, the annotation view and agreement statistics."""

from __future__ import annotations

import importlib.util
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from test_evaluation import EVAL, P1, P2, check, claim, trace

from grounded_qa.audit.agreement import (
    Proportion,
    answer_judgements,
    between_annotators,
    claim_units,
    cohen_kappa,
    consensus_units,
    correction_effects,
    detection,
    transition,
)
from grounded_qa.audit.labels import (
    ItemLabel,
    check_against,
    labels_path,
    read_all,
    read_labels,
    save_label,
)
from grounded_qa.audit.sample import (
    AuditItem,
    AuditSpec,
    allocate,
    build_item,
    draw_sample,
    load_audit_spec,
    outcome_of,
    outcomes_of,
    strata,
)
from grounded_qa.audit.view import STYLE, answers_html, collect_label, form_state, highlight
from grounded_qa.types import (
    ActionLog,
    ClaimAction,
    CorrectionResult,
    Passage,
    ScoredPassage,
    TraceRecord,
)

PRIORITY = ["repaired", "rewritten", "deleted", "abstained", "unchanged"]
P4 = Passage(passage_id="d:3", title="Louvre", text="The Louvre is in Paris.", source="t")


def spec(tmp_path: Path, n: int = 10, **changes: object) -> AuditSpec:
    """A spec writing under tmp_path."""
    values: dict[str, object] = {
        "sample_size": n,
        "seed": 7,
        "outcomes": PRIORITY,
        "partial_counts_as": "unsupported",
        "sample_path": tmp_path / "sample.jsonl",
        "labels_dir": tmp_path / "labels",
        "report_dir": tmp_path / "report",
    }
    return AuditSpec.model_validate(values | changes)


def with_actions(record: TraceRecord, *actions: ClaimAction, added: bool = False) -> TraceRecord:
    """The record with one logged action per draft claim, and P4 re-retrieved if `added`."""
    result = record.result
    correction = result.correction
    assert correction is not None
    logs = tuple(
        ActionLog(
            claim_id=c.claim_id,
            action=action,
            before=c,
            after=None if action is ClaimAction.DELETED else c,
            verification_before=v,
            verification_after=None if action is ClaimAction.DELETED else v,
            query=None,
            passages_added=(),
            attempts=(),
        )
        for c, v, action in zip(result.claims, result.verifications, actions, strict=False)
    )
    passages = correction.passages
    if added:
        passages = (*passages, ScoredPassage(passage=P4, score=0.5))
    updated: CorrectionResult = correction.model_copy(
        update={"actions": logs, "passages": passages}
    )
    return record.model_copy(update={"result": result.model_copy(update={"correction": updated})})


def two_claims() -> list:
    """Two draft claims: one supported by P1, one unsupported."""
    first = claim("Paris is the capital.", (P1,))
    second = replace(claim("It has ten bridges.", (P2,)), claim_id=1, sentence_index=1)
    return [(first, check(first, {"d:0": 0.9})), (second, check(second, {"d:1": 0.1}))]


# Outcomes


def test_outcomes_of_each_kind_and_their_priority() -> None:
    plain = trace(0, "Paris.", "Paris.")
    assert outcomes_of(plain) == {"unchanged"}
    claims = two_claims()
    deleted = with_actions(
        trace(1, "A. B.", "A.", claims=claims, answer=False), ClaimAction.KEPT, ClaimAction.DELETED
    )
    assert outcomes_of(deleted) == {"deleted", "abstained"}
    assert outcome_of(deleted, PRIORITY) == "deleted"
    assert outcome_of(deleted, ["abstained", "deleted"]) == "abstained"
    both = with_actions(
        trace(2, "A. B.", "A.", claims=claims), ClaimAction.REPAIRED, ClaimAction.DELETED
    )
    assert outcome_of(both, PRIORITY) == "repaired"
    resupported = with_actions(trace(3, "A. B.", "A. B.", claims=claims), ClaimAction.RESUPPORTED)
    assert outcome_of(resupported, PRIORITY) == "repaired"
    rewritten = trace(4, "Lyon.", "Paris.", policy="rewrite")
    assert outcome_of(rewritten, PRIORITY) == "rewritten"
    assert outcome_of(trace(5, "Paris.", "Paris.", policy="rewrite"), PRIORITY) == "unchanged"
    assert outcome_of(plain, ["deleted"]) is None


# Sampling


def test_allocation_fills_small_strata_first_and_never_exceeds_a_stratum() -> None:
    sizes = {("a", "p", "deleted"): 2, ("a", "p", "unchanged"): 50, ("b", "p", "repaired"): 1}
    counts = allocate(sizes, 20, random.Random(0))
    assert counts == {
        ("a", "p", "deleted"): 2,
        ("a", "p", "unchanged"): 17,
        ("b", "p", "repaired"): 1,
    }
    assert sum(allocate(sizes, 500, random.Random(0)).values()) == 53
    uneven = allocate({("a", "p", "unchanged"): 9, ("b", "p", "unchanged"): 9}, 5, random.Random(1))
    assert sorted(uneven.values()) == [2, 3]


def records() -> list[tuple[str, TraceRecord]]:
    """30 unchanged and 4 deleted on popqa, 6 rewritten on squad2."""
    claims = two_claims()
    found = [("a.jsonl", trace(i, "Paris.", "Paris.")) for i in range(30)]
    found += [
        (
            "a.jsonl",
            with_actions(
                trace(30 + i, "A. B.", "A.", claims=claims), ClaimAction.KEPT, ClaimAction.DELETED
            ),
        )
        for i in range(4)
    ]
    found += [
        ("b.jsonl", trace(40 + i, "Lyon.", "Paris.", policy="rewrite", dataset="squad2"))
        for i in range(6)
    ]
    return found


def test_sample_is_stratified_reproducible_and_shuffled(tmp_path: Path) -> None:
    items, counts = draw_sample(records(), spec(tmp_path, n=12))
    assert len(items) == 12
    assert counts == {
        ("popqa", "selective", "deleted"): (4, 4),
        ("popqa", "selective", "unchanged"): (30, 4),
        ("squad2", "rewrite", "rewritten"): (6, 4),
    }
    assert Counter(item.outcome for item in items) == {"deleted": 4, "unchanged": 4, "rewritten": 4}
    assert [item.item_id for item in items][:2] == ["item-01", "item-02"]
    again, _ = draw_sample(list(reversed(records())), spec(tmp_path, n=12))
    assert [i.example_id for i in again] == [i.example_id for i in items]
    other, _ = draw_sample(records(), spec(tmp_path, n=12, seed=8))
    assert [i.example_id for i in other] != [i.example_id for i in items]
    assert [i.outcome for i in items] != sorted(i.outcome for i in items)
    unchanged = next(item for item in items if item.outcome == "unchanged")
    assert (unchanged.stratum_size, unchanged.stratum_sampled) == (30, 4)


def test_spec_outcomes_restrict_the_strata(tmp_path: Path) -> None:
    kept = strata(records(), ["deleted", "rewritten"])
    assert sorted(key[2] for key in kept) == ["deleted", "rewritten"]
    with pytest.raises(ValueError, match="distinct"):
        spec(tmp_path, outcomes=["deleted", "deleted"])


def test_shipped_audit_spec_loads() -> None:
    shipped = load_audit_spec(Path("configs/audit.yaml"))
    assert shipped.sample_size == 150
    assert set(shipped.outcomes) >= {"repaired", "deleted", "abstained", "unchanged"}


def test_item_marks_added_passages_and_keeps_only_changed_final_claims() -> None:
    claims = two_claims()
    repaired = replace(
        claim("It has 37 bridges."),
        claim_id=1,
        sentence_index=1,
        cited_passage_ids=(P4.passage_id,),
        citations=(4,),
    )
    final = [claims[0], (repaired, check(repaired, {"d:3": 0.8}))]
    record = with_actions(
        trace(
            0,
            "Paris is the capital. It has ten bridges.",
            "Paris is the capital. It has 37 bridges.",
            claims=claims,
            final=final,
        ),
        ClaimAction.KEPT,
        ClaimAction.REPAIRED,
        added=True,
    )
    item = build_item(record, "item-1", "a.jsonl", "repaired", (1, 1))
    assert [p.added for p in item.passages] == [False, False, False, True]
    assert [p.number for p in item.passages] == [1, 2, 3, 4]
    assert [c.key for c in item.draft_claims] == ["d0", "d1"]
    assert [c.verifier_label.value for c in item.draft_claims] == ["supported", "unsupported"]
    assert [c.action for c in item.draft_claims] == ["kept", "repaired"]
    assert [(c.key, c.evidence) for c in item.final_claims] == [("f1", "all")]
    assert item.answer_changed


# Labels


def item_with_claims(tmp_path: Path) -> AuditItem:
    """A sampled item with two draft claims and a shorter corrected answer."""
    claims = two_claims()
    record = with_actions(
        trace(
            0,
            "Paris is the capital. It has ten bridges.",
            "Paris is the capital.",
            claims=claims,
            final=[claims[0]],
        ),
        ClaimAction.KEPT,
        ClaimAction.DELETED,
    )
    return build_item(record, "item-1", "a.jsonl", "deleted", (1, 1))


def label(
    annotator: str, claims: dict, draft: str = "correct", corrected: str | None = "correct"
) -> ItemLabel:
    """A label for item-1."""
    return ItemLabel(
        item_id="item-1",
        annotator=annotator,
        saved_at="2026-01-01T00:00:00+00:00",
        claims=claims,
        draft_answer=draft,  # type: ignore[arg-type]
        corrected_answer=corrected,  # type: ignore[arg-type]
    )


def test_labels_are_saved_per_annotator_and_the_latest_wins(tmp_path: Path) -> None:
    item = item_with_claims(tmp_path)
    labels_dir = tmp_path / "labels"
    save_label(labels_dir, item, label("ann_a", {"d0": "supported", "d1": "partially"}))
    save_label(labels_dir, item, label("ann_a", {"d0": "supported", "d1": "unsupported"}))
    save_label(
        labels_dir, item, label("ann_b", {"d0": "supported", "d1": "supported"}, "incorrect")
    )
    assert labels_path(labels_dir, "ann_a").read_text("utf-8").count("\n") == 2
    assert read_labels(labels_path(labels_dir, "ann_a"))["item-1"].claims["d1"] == "unsupported"
    both = read_all(labels_dir)
    assert sorted(both) == ["ann_a", "ann_b"]
    assert both["ann_b"]["item-1"].draft_answer == "incorrect"
    assert read_labels(tmp_path / "nobody.jsonl") == {}


def test_incomplete_or_foreign_labels_are_refused(tmp_path: Path) -> None:
    item = item_with_claims(tmp_path)
    with pytest.raises(ValueError, match="d1"):
        save_label(tmp_path, item, label("ann_a", {"d0": "supported"}))
    with pytest.raises(ValueError, match="corrected answer"):
        save_label(
            tmp_path, item, label("ann_a", {"d0": "supported", "d1": "supported"}, corrected=None)
        )
    with pytest.raises(ValueError, match="no claims"):
        save_label(
            tmp_path,
            item,
            label("ann_a", {"d0": "supported", "d1": "supported", "d9": "supported"}),
        )
    with pytest.raises(ValueError, match="annotator id"):
        label("../etc", {})
    with pytest.raises(ValueError, match="not in the sample"):
        check_against({}, {"item-1": label("ann_a", {"d0": "supported", "d1": "supported"})})


# The annotation view


def test_view_hides_verifier_output_and_highlights_every_claim(tmp_path: Path) -> None:
    item = item_with_claims(tmp_path)
    draft, corrected = answers_html(item)
    assert draft.count("<mark") == 2 and "D1" in draft and "D2" in draft
    assert "Paris is the capital." in corrected
    shown = (draft + corrected).replace(STYLE, "")
    for hidden in ("unsupported", "0.9", "0.1", "deleted", "selective"):
        assert hidden not in shown
    odd = highlight("Paris & Lyon.", [item.draft_claims[0]])
    assert "not found verbatim" in odd and "&amp;" in odd


def test_form_copies_the_draft_label_to_an_unchanged_answer(tmp_path: Path) -> None:
    item = item_with_claims(tmp_path)
    unchanged = item.model_copy(update={"corrected_answer": item.draft_answer})
    made = collect_label(
        unchanged, "ann_a", ["supported", "unsupported"], "incorrect", None, " x ", 3.0
    )
    assert (made.draft_answer, made.corrected_answer, made.notes) == ("incorrect", "incorrect", "x")
    empty = item.model_copy(update={"corrected_answer": ""})
    assert (
        collect_label(
            empty, "ann_a", ["supported", "supported"], "correct", "correct", "", None
        ).corrected_answer
        is None
    )
    with pytest.raises(ValueError, match="D2, corrected answer"):
        collect_label(item, "ann_a", ["supported", None], "correct", None, "", None)
    state = form_state(item, made)
    assert state.claim_values == ["supported", "unsupported"] and state.ask_corrected
    assert not form_state(unchanged, None).ask_corrected


# Agreement


def test_cohen_kappa_by_hand_and_against_sklearn() -> None:
    a = ["s", "s", "u", "u", "s", "p", "u", "s"]
    b = ["s", "u", "u", "u", "s", "p", "s", "s"]
    # observed 6/8; expected (4*4 + 3*3 + 1*1) / 64 = 26/64.
    assert cohen_kappa(a, b) == pytest.approx((6 / 8 - 26 / 64) / (1 - 26 / 64))
    sklearn = pytest.importorskip("sklearn.metrics")
    assert cohen_kappa(a, b) == pytest.approx(sklearn.cohen_kappa_score(a, b))
    assert cohen_kappa([], []) is None
    assert cohen_kappa(["s", "s"], ["s", "s"]) is None
    with pytest.raises(ValueError):
        cohen_kappa(["s"], [])


def test_wilson_interval() -> None:
    assert Proportion(0, 0).value is None and Proportion(0, 0).interval is None
    low, high = Proportion(8, 10).interval or (0, 0)
    assert (round(low, 3), round(high, 3)) == (0.49, 0.943)


def test_detection_treats_unsupported_as_positive() -> None:
    # Humans: S S U U U; verifier: S U U U S. Flags 3, of which 2 are human-unsupported.
    found = detection([True, True, False, False, False], [True, False, False, False, True])
    assert (found.precision.k, found.precision.n) == (2, 3)
    assert (found.recall.k, found.recall.n) == (2, 3)
    assert found.f1 == pytest.approx(2 / 3)
    assert (found.accuracy.k, found.accuracy.n) == (3, 5)


def test_agreement_between_annotators_and_with_the_verifier(tmp_path: Path) -> None:
    item = item_with_claims(tmp_path)
    items = {item.item_id: item}
    a = {"item-1": label("ann_a", {"d0": "supported", "d1": "partially"})}
    b = {"item-1": label("ann_b", {"d0": "supported", "d1": "unsupported"}, corrected="incorrect")}
    between = between_annotators(items, a, b, "unsupported")
    assert (between.claims, between.answers) == (2, 2)
    # Three-way they differ on d1; supported-or-not they agree on both.
    assert between.claim_agreement == 0.5 and between.claim_kappa_binary == 1.0
    assert between.answer_agreement == 0.5
    units_a = claim_units(items, a, "unsupported")
    assert [u.human_supported for u in units_a] == [True, False]
    assert [u.verifier_supported for u in units_a] == [True, False]
    assert [u.human_supported for u in claim_units(items, a, "supported")] == [True, True]
    assert len(consensus_units(units_a, claim_units(items, b, "unsupported"))) == 2


def test_correction_effects_count_help_and_harm(tmp_path: Path) -> None:
    item = item_with_claims(tmp_path)
    items = {item.item_id: item}
    judged = answer_judgements(items, {"item-1": label("ann_a", {}, "correct", "incorrect")}, EVAL)
    effect = correction_effects(judged)
    assert [e.policy for e in effect] == ["selective", "all"]
    assert effect[0].human == {"hurt": 1}
    # The automatic metric ("contains" Paris) finds both answers correct.
    assert effect[0].automatic == {"stayed correct": 1}
    assert transition(False, True) == "helped" and transition(True, True) == "stayed correct"
    unchanged = item.model_copy(update={"corrected_answer": item.draft_answer})
    assert (
        correction_effects(
            answer_judgements({"item-1": unchanged}, {"item-1": label("x", {})}, EVAL)
        )
        == []
    )


def test_annotation_app_builds_offline(tmp_path: Path) -> None:
    pytest.importorskip("gradio")
    path = Path("demo/annotate.py")
    module_spec = importlib.util.spec_from_file_location("annotate", path)
    assert module_spec is not None and module_spec.loader is not None
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    app = module.build_app([item_with_claims(tmp_path)], tmp_path / "labels")
    assert app is not None
