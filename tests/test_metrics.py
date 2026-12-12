"""Tests for answer metrics and the results table."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from grounded_qa.config import load_config
from grounded_qa.eval.metrics import (
    citation_rate,
    contains_answer,
    exact_match,
    normalize_answer,
    token_f1,
)
from grounded_qa.eval.report import write_report
from grounded_qa.eval.scoring import score_records
from grounded_qa.types import Generation, PipelineResult, TraceRecord


def test_normalize_answer_follows_squad() -> None:
    assert normalize_answer("  The Eiffel-Tower!  ") == "eiffeltower"
    assert normalize_answer("An apple a day") == "apple day"


def test_citations_do_not_count_as_answer_words() -> None:
    assert normalize_answer("Paris [1][3].") == "paris"
    assert exact_match("Paris [2].", ["Paris"]) == 1.0
    assert contains_answer("It was 1348 [1].", ["1"]) == 0.0


@pytest.mark.parametrize(
    ("prediction", "golds", "em", "f1"),
    [
        ("The Beatles", ["beatles"], 1.0, 1.0),
        ("Paris, France", ["Paris"], 0.0, 2 / 3),
        ("Rome", ["Paris", "rome"], 1.0, 1.0),
        ("nothing", ["Paris"], 0.0, 0.0),
        (None, ["Paris"], 0.0, 0.0),
    ],
)
def test_exact_match_and_f1(prediction: str | None, golds: list[str], em: float, f1: float) -> None:
    assert exact_match(prediction, golds) == em
    assert token_f1(prediction, golds) == pytest.approx(f1)


def test_contains_needs_whole_words() -> None:
    assert contains_answer("He was a British politician [1].", ["politician"]) == 1.0
    assert contains_answer("He was a British politician.", ["pol"]) == 0.0
    assert contains_answer("Born in New York City.", ["new york"]) == 1.0
    assert contains_answer("Born in York.", ["new york", ""]) == 0.0
    assert contains_answer(None, ["York"]) == 0.0


@pytest.mark.parametrize(
    ("text", "rate"),
    [
        ("Paris is the capital [1]. It is in France [1][3].", 1.0),
        ("Paris is the capital [1]. It is in France.", 0.5),
        ("Paris is the capital.[2] It is big.", 0.5),
        ('He said "yes" [2].', 1.0),
        ("No citations here", 0.0),
        ("", None),
        (None, None),
    ],
)
def test_citation_rate(text: str | None, rate: float | None) -> None:
    assert citation_rate(text) == rate


def record(method: str, answer: str | None, golds: tuple[str, ...], hits: int = 0) -> TraceRecord:
    """Build a trace line for a popqa question."""
    result = PipelineResult(
        example_id=answer or "none",
        dataset="popqa",
        question="?",
        method=method,  # type: ignore[arg-type]
        passages=(),
        draft=Generation(text=answer or "", prompt_tokens=10, completion_tokens=4, passages_used=0),
        final_answer=answer,
        stage_seconds={"retrieve": 0.5, "generate": 1.5},
        cache_hits=hits,
    )
    return TraceRecord(
        run_id="r",
        experiment_hash="h",
        tiny_mode=True,
        gold_answers=golds,
        answerable=bool(golds),
        result=result,
    )


def test_baselines_are_scored_from_their_drafts(tmp_path: Path) -> None:
    records = [
        record("vanilla_rag", "Paris [1].", ("Paris",)),
        record("vanilla_rag", "Rome.", ("Paris",), hits=2),
        record("vanilla_rag", "No idea.", ()),
        record("no_rag", "Paris.", ("Paris",)),
    ]
    config = load_config("configs/tiny.yaml").eval
    write_report(tmp_path, score_records(records, config, None), config, 0, "self", [])
    with (tmp_path / "main.csv").open(encoding="utf-8") as handle:
        rows = {row["method"]: row for row in csv.DictReader(handle)}
    rag = rows["vanilla_rag"]
    assert (rag["n"], rag["unanswerable"], rag["em_final"]) == ("3", "1", "0.5")
    assert (rag["accuracy_draft"], rag["accuracy_final"], rag["harm_rate"]) == ("0.5", "0.5", "0.0")
    assert rag["coverage"] == "1.0"
    assert float(rag["cited_sentences"]) == pytest.approx(1 / 3)
    assert (rag["seconds_mean"], rag["cached_questions"]) == ("2.0", "1")
    assert rag["unsupported_final"] == ""  # No claims: undefined, not 0.
    assert rows["no_rag"]["cited_sentences"] == ""
