"""Headline metrics on synthetic traces whose right answers are worked out by hand."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from grounded_qa.config import load_config
from grounded_qa.eval import rates
from grounded_qa.eval.claims import AnswerClaims, ClaimCounts, Rescorer, stored_counts
from grounded_qa.eval.report import write_report
from grounded_qa.eval.scoring import QuestionScore, score_records
from grounded_qa.eval.stats import bootstrap_interval, mcnemar, paired_bootstrap
from grounded_qa.pipeline.verifier import Verifier
from grounded_qa.types import (
    Claim,
    ClaimStatus,
    CorrectionResult,
    GateDecision,
    Generation,
    Passage,
    PassageScore,
    PipelineResult,
    ScoredPassage,
    SupportLabel,
    TraceRecord,
    VerificationResult,
)

CONFIG = load_config("configs/tiny.yaml")
EVAL = CONFIG.eval.model_copy(update={"correctness_metric": "contains", "num_bootstrap": 200})
P1 = Passage(passage_id="d:0", title="Paris", text="Paris is the capital of France.", source="t")
P2 = Passage(passage_id="d:1", title="Seine", text="The Seine flows through Paris.", source="t")
P3 = Passage(passage_id="d:2", title="Lyon", text="Lyon is a city in France.", source="t")


def claim(
    text: str, cited: Sequence[Passage] = (), invalid: Sequence[int] = (), **changes: object
) -> Claim:
    """A claim citing `cited`, numbered as the passages P1..P3 are."""
    numbers = {P1.passage_id: 1, P2.passage_id: 2, P3.passage_id: 3}
    return Claim(
        claim_id=0,
        text=text,
        cited_passage_ids=tuple(p.passage_id for p in cited),
        sentence_index=0,
        citations=(*(numbers[p.passage_id] for p in cited), *invalid),
        invalid_citations=tuple(invalid),
        **changes,  # type: ignore[arg-type]
    )


def check(target: Claim, scores: dict[str, float], threshold: float = 0.5) -> VerificationResult:
    """A verification with per-passage scores."""
    best = max(scores.values(), default=0.0)
    return VerificationResult(
        claim=target,
        score=best,
        label=SupportLabel.SUPPORTED if best >= threshold else SupportLabel.UNSUPPORTED,
        threshold=threshold,
        best_passage_id=max(scores, key=scores.__getitem__) if scores else None,
        evidence_span=None,
        scope="retrieved",
        verifier="nli:fake",
        passage_scores=tuple(
            PassageScore(passage_id=i, score=s, cited=i in target.cited_passage_ids)
            for i, s in scores.items()
        ),
    )


def generation(text: str, tokens: int = 10) -> Generation:
    """A generator reply."""
    return Generation(text=text, prompt_tokens=tokens, completion_tokens=2, passages_used=3)


def trace(
    number: int,
    draft: str,
    corrected: str,
    gold: str | None = "Paris",
    support: float = 1.0,
    answer: bool | None = True,
    claims: Sequence[tuple[Claim, VerificationResult]] = (),
    final: Sequence[tuple[Claim, VerificationResult | None]] | None = None,
    policy: str = "selective",
    seconds: float = 1.0,
    dataset: str = "popqa",
) -> TraceRecord:
    """One verified_rag record. `answer` None: the gate has not decided."""
    passages = tuple(ScoredPassage(passage=p, score=1.0) for p in (P1, P2, P3))
    final = list(claims) if final is None else final
    if not final and corrected:
        final = [(claim(corrected), check(claim(corrected), {}))]
    shown = corrected if answer else None
    return TraceRecord(
        run_id="r",
        experiment_hash="h",
        tiny_mode=False,
        gold_answers=(gold,) if gold else (),
        answerable=gold is not None,
        result=PipelineResult(
            example_id=f"q{number}",
            dataset=dataset,
            question="?",
            method="verified_rag",
            passages=passages,
            draft=generation(draft),
            draft_answer=draft,
            final_answer=shown,
            stage_seconds={"retrieve": 0.1 * seconds, "generate": 0.9 * seconds},
            cache_hits=0,
            claims=tuple(c for c, _ in claims),
            verifications=tuple(v for _, v in claims),
            correction=CorrectionResult(
                policy=policy,
                text=corrected,
                final_claims=tuple(c for c, _ in final),
                final_verifications=tuple(v for _, v in final),
                passages=passages,
                actions=(),
                rewrite=None,
                extra_seconds=0.0,
                extra_prompt_tokens=5,
                extra_completion_tokens=1,
            ),
            support_fraction=support,
            decision=None if answer is None else GateDecision(
                answer=answer, confidence=support, threshold=0.5
            ),
            abstained=None if answer is None else not answer,
            output=None if answer is None else (shown if answer else "I don't know."),
        ),
    )


# Ten answerable questions. Draft correct (C) or wrong (W), corrected C or W:
#   q0-q4: C -> C;  q5: C -> W (harm);  q6, q7: W -> C (fix);  q8, q9: W -> W.
# The gate withholds q4 (correct, over-abstention) and q9 (wrong).
OUTCOMES = [
    ("Paris.", "Paris."),
    ("Paris.", "Paris."),
    ("Paris.", "Paris."),
    ("Paris.", "Paris."),
    ("Paris.", "Paris."),
    ("Paris.", "Lyon."),
    ("Lyon.", "Paris."),
    ("Lyon.", "Paris."),
    ("Lyon.", "Lyon."),
    ("Lyon.", "Lyon."),
]
SUPPORT = [0.9, 0.8, 0.7, 0.6, 0.2, 0.75, 0.65, 0.55, 0.5, 0.1]


def policy_records(answer: bool = True) -> list[TraceRecord]:
    """The ten questions above."""
    return [
        trace(i, d, c, support=s, answer=(i not in (4, 9)) if answer else None)
        for i, ((d, c), s) in enumerate(zip(OUTCOMES, SUPPORT, strict=True))
    ]


def scored(records: Sequence[TraceRecord]) -> list[QuestionScore]:
    """Scores from the pipeline's own claim scores."""
    return score_records(records, EVAL, None)


def test_correctness_harm_and_fix_counts() -> None:
    questions = scored(policy_records())
    assert rates.accuracy("draft")(questions) == 0.6
    assert rates.accuracy("corrected")(questions) == 0.7
    assert rates.accuracy("final")(questions) == 0.6  # q4 is withheld.
    assert rates.mean_answer("draft", "em")(questions) == 0.6
    assert rates.harm_rate(questions) == pytest.approx(1 / 6)
    assert rates.fix_rate(questions) == pytest.approx(2 / 4)
    assert rates.harm_after_gate(questions) == pytest.approx(2 / 6)  # q4 and q5.
    assert rates.fix_after_gate(questions) == pytest.approx(2 / 4)
    assert rates.over_abstention_rate(questions) == pytest.approx(1 / 7)
    assert rates.transitions(questions) == {
        "draft_c_corrected_c": 5,
        "draft_c_corrected_w": 1,
        "draft_c_final_c": 4,
        "draft_c_final_w": 1,
        "draft_c_final_withheld": 1,
        "draft_w_corrected_c": 2,
        "draft_w_corrected_w": 2,
        "draft_w_final_c": 2,
        "draft_w_final_w": 1,
        "draft_w_final_withheld": 1,
    }


def test_coverage_and_selective_accuracy() -> None:
    questions = scored(policy_records())
    assert rates.coverage(questions) == 0.8
    # Answered: q0-q3 and q6, q7 correct; q5 and q8 wrong.
    assert rates.selective_accuracy(questions) == 0.75


def test_gate_metrics_are_undefined_before_the_gate_decides() -> None:
    questions = scored(policy_records(answer=False))
    assert rates.harm_rate(questions) == pytest.approx(1 / 6)  # Needs no gate.
    for metric in (
        rates.coverage,
        rates.selective_accuracy,
        rates.over_abstention_rate,
        rates.harm_after_gate,
        rates.unanswerable_f1,
    ):
        assert metric(questions) is None
    assert "draft_c_final_c" not in rates.transitions(questions)


def test_rates_with_an_empty_denominator_are_none() -> None:
    questions = scored([trace(0, "Paris.", "Paris.")])
    assert rates.fix_rate(questions) is None
    assert rates.harm_rate(questions) == 0.0
    assert rates.accuracy("draft")([]) is None


def test_risk_coverage_sweep_and_its_area() -> None:
    questions = scored(policy_records())
    points = rates.risk_coverage(questions, "support_fraction")
    assert points is not None
    # Sorted by support, the corrected answers are C C C W C C W C W W (q0, q1, q5 at
    # 0.75 between q1 and q2, ...): q0 .9 C, q1 .8 C, q5 .75 W, q2 .7 C, q6 .65 C,
    # q3 .6 C, q7 .55 C, q8 .5 W, q4 .2 C, q9 .1 W.
    assert [p.answered for p in points] == list(range(1, 11))
    assert [round(p.risk, 4) for p in points[:3]] == [0.0, 0.0, round(1 / 3, 4)]
    assert points[-1].coverage == 1.0 and points[-1].risk == pytest.approx(0.3)
    assert points[0].threshold == 0.9
    risks = [0, 0, 1 / 3, 1 / 4, 1 / 5, 1 / 6, 1 / 7, 2 / 8, 2 / 9, 3 / 10]
    coverages = [0.0] + [(i + 1) / 10 for i in range(10)]
    padded = [0.0, *risks]
    area = sum(
        (coverages[i] - coverages[i - 1]) * (padded[i] + padded[i - 1]) / 2 for i in range(1, 11)
    )
    assert rates.area_under_risk_coverage(points) == pytest.approx(area)


def test_risk_coverage_withholds_answers_with_nothing_left() -> None:
    records = [trace(0, "Paris.", "Paris.", support=0.9), trace(1, "Paris.", "", support=0.0)]
    points = rates.risk_coverage(scored(records), "support_fraction")
    assert points is not None
    assert [(p.answered, p.coverage) for p in points] == [(1, 0.5)]
    assert rates.risk_coverage(scored(records), "model_confidence") is None


def test_unanswerable_detection_on_squad2() -> None:
    records = [
        trace(0, "Paris.", "Paris.", gold=None, answer=False),  # TP
        trace(1, "Paris.", "Paris.", gold=None, answer=False),  # TP
        trace(2, "Paris.", "Paris.", gold=None, answer=True),  # FN
        trace(3, "Paris.", "Paris.", answer=False),  # FP
        trace(4, "Paris.", "Paris.", answer=True),  # TN
    ]
    found = rates.unanswerable_detection(scored(records))
    assert found is not None
    assert (found.precision, found.recall, found.unanswerable) == (2 / 3, 2 / 3, 3)
    assert found.f1 == pytest.approx(2 / 3)
    assert rates.unanswerable_detection(scored(records[3:])) is None


def test_stored_claim_counts_follow_alce_on_single_passages() -> None:
    supported = claim("Paris is the capital of France.", cited=[P1, P2])
    wrong_cite = claim("Lyon is a city in France.", cited=[P1], invalid=[7])
    uncited = claim("The Seine flows through Paris.")
    answer = AnswerClaims.of(
        [supported, wrong_cite, uncited],
        [
            check(supported, {"d:0": 0.9, "d:1": 0.1, "d:2": 0.0}),
            check(wrong_cite, {"d:0": 0.1, "d:1": 0.0, "d:2": 0.95}),
            check(uncited, {"d:0": 0.0, "d:1": 0.8, "d:2": 0.0}),
        ],
        [P1, P2, P3],
    )
    assert stored_counts(answer) == ClaimCounts(
        claims=3,
        unsupported=0,  # Each claim has a supporting passage somewhere.
        citation_supported=1,  # Only the first claim's citations support it.
        citations=4,  # [1][2], [1][7], none.
        invalid_citations=1,
        valid_citations=3,
        precise_citations=1,  # [1] of the first claim; [2] is not needed.
    )


def test_deleted_claims_and_abstentions_have_no_final_claims() -> None:
    kept = claim("Paris is the capital of France.", cited=[P1])
    wrong = claim("Lyon is the capital.", cited=[P3], status=ClaimStatus.UNSUPPORTED)
    gone = replace(wrong, status=ClaimStatus.DELETED)
    record = trace(
        0,
        "Paris is the capital of France [1]. Lyon is the capital [3].",
        "Paris is the capital of France [1].",
        claims=[(kept, check(kept, {"d:0": 0.9})), (wrong, check(wrong, {"d:2": 0.1}))],
        final=[(kept, check(kept, {"d:0": 0.9})), (gone, None)],
    )
    (question,) = scored([record])
    assert question.draft_claims is not None and question.final_claims is not None
    assert (question.draft_claims.claims, question.draft_claims.unsupported) == (2, 1)
    assert (question.final_claims.claims, question.final_claims.unsupported) == (1, 0)
    withheld = trace(1, "Paris [1].", "Paris [1].", answer=False)
    (question,) = scored([withheld])
    assert question.final_claims == ClaimCounts()
    assert rates.unsupported_claim_rate("final")([question]) is None


class WordVerifier(Verifier):
    """Supports a claim when the premise contains each of its words; counts pairs."""

    def __init__(self) -> None:
        settings = CONFIG.with_verifier(CONFIG.eval.faithfulness_verifier, 0.5)  # type: ignore[arg-type]
        from grounded_qa.utils.cache import DiskCache

        super().__init__(settings.verifier, DiskCache(Path("unused"), enabled=False))
        self.scored: list[tuple[str, str]] = []

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        self.scored += pairs
        words = [
            set(claim.lower().strip(".").split()) <= set(premise.lower().replace(".", " ").split())
            for premise, claim in pairs
        ]
        return [0.95 if ok else 0.05 for ok in words]

    def count_tokens(self, text: str) -> int:
        return len(text.split())


def test_rescoring_uses_concatenated_citations_as_alce_does() -> None:
    # Supported only by P1 and P2 together: recall 1, and both citations are needed.
    both = claim("capital of France flows through", cited=[P1, P2])
    # P1 alone supports it; P3 adds nothing: precision 1 of 2.
    extra = claim("Paris is the capital", cited=[P1, P3])
    answer = AnswerClaims.of(
        [both, extra], [check(both, {}), check(extra, {})], [P1, P2, P3]
    )
    (counts,) = Rescorer(WordVerifier()).counts([answer])
    assert counts.claims == 2
    assert counts.citation_supported == 2
    assert counts.valid_citations == 4
    assert counts.precise_citations == 3
    # Against single passages, the first claim is unsupported.
    assert counts.unsupported == 1


def test_bootstrap_interval_is_reproducible_and_skips_undefined_resamples() -> None:
    questions = scored(policy_records())
    first = bootstrap_interval(questions, rates.harm_rate, 300, 0.95, seed=3)
    assert first == bootstrap_interval(questions, rates.harm_rate, 300, 0.95, seed=3)
    assert first is not None and first.low <= 1 / 6 <= first.high
    one = scored([trace(0, "Lyon.", "Lyon.")])  # Harm is undefined in every resample.
    assert bootstrap_interval(one, rates.harm_rate, 50, 0.95, seed=3) is None


def test_mcnemar_counts_discordant_pairs() -> None:
    found = mcnemar([True, True, True, False, True], [False, False, False, False, True])
    assert (found.only_a, found.only_b) == (3, 0)
    assert found.p_value == pytest.approx(0.25)  # 2 * 0.5**3
    assert mcnemar([True, False], [True, False]).p_value is None
    with pytest.raises(ValueError):
        mcnemar([True], [])


def test_paired_bootstrap_pairs_questions_by_id() -> None:
    none = scored([trace(i, d, d, policy="none") for i, (d, _) in enumerate(OUTCOMES)])
    selective = scored(policy_records())
    test = paired_bootstrap(
        none, list(reversed(selective)), rates.accuracy("corrected"), 300, 0.95, seed=1
    )
    assert test.pairs == 10
    assert (test.a, test.b) == (0.6, 0.7)
    assert test.difference == pytest.approx(0.1)
    assert test.interval is not None and test.p_value is not None and test.p_value > 0


def test_report_writes_markdown_and_csvs(tmp_path: Path) -> None:
    none = [trace(i, d, d, policy="none", support=0.5) for i, (d, _) in enumerate(OUTCOMES)]
    records = none + policy_records()
    text = write_report(tmp_path, scored(records), EVAL, 0, "self", ["note"])
    assert (tmp_path / "results.md").read_text(encoding="utf-8") == text
    assert "| verified_rag:selective | popqa   | 10 | 1/6 (16.7%)" in text
    with (tmp_path / "main.csv").open(encoding="utf-8") as handle:
        rows = {row["method"]: row for row in csv.DictReader(handle)}
    selective = rows["verified_rag:selective"]
    assert (selective["harm_count"], selective["harm_denominator"]) == ("1", "6")
    assert float(selective["accuracy_corrected"]) == pytest.approx(0.7)
    assert float(selective["seconds_mean"]) == pytest.approx(1.0)
    assert float(selective["tokens_mean"]) == pytest.approx(18)  # 10 + 2 + 5 + 1.
    assert rows["verified_rag:none"]["harm_rate"] == "0.0"
    for name in ("transitions", "risk_coverage", "latency", "paired"):
        assert (tmp_path / f"{name}.csv").stat().st_size > 0
    with (tmp_path / "paired.csv").open(encoding="utf-8") as handle:
        paired = list(csv.DictReader(handle))
    accuracy = next(row for row in paired if row["metric"] == "accuracy_corrected")
    assert (accuracy["mcnemar_only_a"], accuracy["mcnemar_only_b"]) == ("1", "2")


def test_duplicate_questions_in_a_group_are_rejected(tmp_path: Path) -> None:
    records = policy_records()
    with pytest.raises(ValueError, match="duplicate"):
        write_report(tmp_path, scored(records + records[:1]), EVAL, 0, "self", [])


def test_latency_spread_per_stage() -> None:
    records = [trace(i, "Paris.", "Paris.", seconds=float(i + 1)) for i in range(20)]
    latency = rates.stage_latency(scored(records))
    assert latency["total"].mean == pytest.approx(10.5)
    assert latency["total"].p95 == pytest.approx(19.05)
    assert latency["retrieve"].mean == pytest.approx(1.05)


def test_faithfulness_verifier_must_be_independent() -> None:
    with pytest.raises(ValueError, match="grade itself"):
        load_config(
            "configs/tiny.yaml",
            [f"eval.faithfulness_verifier.model_name={CONFIG.verifier.model_name}"],
        )
    with pytest.raises(ValueError, match="minicheck or nli"):
        load_config("configs/tiny.yaml", ["eval.faithfulness_verifier.kind=llm_judge"])
