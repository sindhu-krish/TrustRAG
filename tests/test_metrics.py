"""Tests for answer metrics and the results table."""

from __future__ import annotations

import pytest

from grounded_qa.eval.metrics import (
    citation_rate,
    contains_answer,
    exact_match,
    normalize_answer,
    token_f1,
)
from grounded_qa.eval.report import format_table, summarize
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


def test_summary_rows() -> None:
    rows = summarize(
        [
            record("vanilla_rag", "Paris [1].", ("Paris",)),
            record("vanilla_rag", "Rome.", ("Paris",), hits=2),
            record("vanilla_rag", "No idea.", ()),
            record("no_rag", "Paris.", ("Paris",)),
        ]
    )
    rag = next(row for row in rows if row["method"] == "vanilla_rag")
    assert (rag["n"], rag["unans."], rag["EM"], rag["contains"]) == ("3", "1", "50.0", "50.0")
    assert (rag["cited"], rag["seconds"], rag["cached"]) == ("33.3", "2.00", "1")
    closed = next(row for row in rows if row["method"] == "no_rag")
    assert closed["cited"] == "-"
    table = format_table(rows)
    assert table.splitlines()[0].startswith("| method")
    assert len(table.splitlines()) == 4
