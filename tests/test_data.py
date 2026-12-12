"""Tests for the dataset loaders, with small hand-made rows instead of downloads."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from datasets import Dataset

from grounded_qa.config import load_config
from grounded_qa.data import get_loader, load_examples, popqa
from grounded_qa.data.base import sample_indices
from grounded_qa.data.popqa import assign_split
from grounded_qa.types import QAExample

CONFIG = load_config(
    Path(__file__).parent.parent / "configs" / "tiny.yaml",
    ["data.datasets=[popqa, hotpotqa, squad2, asqa]"],
)

ROWS: dict[str, list[dict[str, Any]]] = {
    "popqa": [
        {
            "id": i,
            "question": f"Who is {i % 30}?",
            "possible_answers": '["a", "b", "a"]',
            "s_wiki_title": f"Subject {i}",
        }
        for i in range(40)
    ],
    "hotpotqa": [
        {
            "id": "h1",
            "question": "Same nationality?",
            "answer": "yes",
            "supporting_facts": {"title": ["Ann", "Bob", "Ann"], "sent_id": [0, 0, 1]},
            "context": {
                "title": ["Ann", "Cat", "Bob"],
                "sentences": [["Ann is Irish.", " She sings."], ["Cats purr."], ["Bob is Irish."]],
            },
        }
    ],
    "squad2": [
        {
            "id": "s1",
            "title": "Black_Death",
            "context": "It peaked in 1348.",
            "question": " When? ",
            "answers": {"text": ["1348", "1348"], "answer_start": [13, 13]},
        },
        {
            "id": "s2",
            "title": "Black_Death",
            "context": "It peaked in 1348.",
            "question": "Who?",
            "answers": {"text": [], "answer_start": []},
        },
    ],
    "asqa": [
        {
            "sample_id": -7,
            "ambiguous_question": "Who scored most?",
            "qa_pairs": [
                {"context": "No context provided", "wikipage": None, "short_answers": ["Daei"]},
                {"context": "Sinclair has 187.", "wikipage": "Sinclair", "short_answers": ["S."]},
            ],
            "annotations": [
                {
                    "knowledge": [
                        {"content": None, "wikipage": "Empty"},
                        {"content": "Sinclair  has 187.", "wikipage": "Sinclair"},
                        {"content": "Untitled text.", "wikipage": None},
                    ]
                }
            ],
        }
    ],
}


@pytest.fixture(autouse=True)
def fake_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    """Serve `ROWS` instead of downloading."""
    by_path = {source.path: ROWS[name] for name, source in CONFIG.data.sources.items()}

    def load(path: str, config_name: str | None, *, split: str, revision: str) -> Dataset:
        return Dataset.from_list(by_path[path])

    monkeypatch.setattr("grounded_qa.data.base.load_dataset", load)


@pytest.fixture
def load() -> Callable[..., list[QAExample]]:
    """Load the eval split of one dataset."""

    def run(name: str, limit: int = 100, seed: int = 0) -> list[QAExample]:
        loader = get_loader(CONFIG.data, name)  # type: ignore[arg-type]
        return loader.load(loader.source.eval_split, limit, seed)

    return run


def test_hotpotqa_separates_gold_from_distractors(load: Callable[..., list[QAExample]]) -> None:
    (example,) = load("hotpotqa")
    assert example.gold_answers == ["yes"]
    assert [doc.title for doc in example.gold_passages or []] == ["Ann", "Bob"]
    assert example.gold_passages[0].text == "Ann is Irish. She sings."
    documents = get_loader(CONFIG.data, "hotpotqa").to_documents(ROWS["hotpotqa"][0])
    assert [doc.title for doc in documents] == ["Ann", "Cat", "Bob"]


def test_squad2_keeps_unanswerable_questions(load: Callable[..., list[QAExample]]) -> None:
    examples = {example.id: example for example in load("squad2")}
    assert examples["s1"].gold_answers == ["1348"]
    assert examples["s1"].question == "When?"
    assert examples["s1"].gold_passages[0].title == "Black Death"
    assert not examples["s2"].answerable
    assert examples["s2"].gold_passages == []


def test_asqa_skips_placeholders_and_duplicates(load: Callable[..., list[QAExample]]) -> None:
    (example,) = load("asqa")
    assert example.gold_answers == ["Daei", "S."]
    assert [doc.text for doc in example.gold_passages] == ["Sinclair has 187.", "Untitled text."]


def test_popqa_halves_share_no_question_text() -> None:
    loader = get_loader(CONFIG.data, "popqa")
    halves = [{e.question for e in loader.load(s, 100, 0)} for s in ("calibration", "eval")]
    assert all(halves)
    assert not halves[0] & halves[1]
    assert len(halves[0] | halves[1]) == 30
    assert assign_split("Who is 1?") == assign_split("Who is 1?")


def test_popqa_rejects_the_undivided_split() -> None:
    with pytest.raises(ValueError, match="calibration"):
        get_loader(CONFIG.data, "popqa").load("test", 5, 0)


def test_sampling_is_deterministic_and_nested() -> None:
    assert sample_indices(1000, 50, seed=1) == sample_indices(1000, 50, seed=1)
    assert sample_indices(1000, 50, seed=1) != sample_indices(1000, 50, seed=2)
    assert sample_indices(1000, 50, seed=1) == sample_indices(1000, 80, seed=1)[:50]
    assert len(sample_indices(10, 50, seed=1)) == 10


def test_load_examples_covers_every_dataset() -> None:
    examples = load_examples(CONFIG.data, "eval", seed=0)
    assert {example.dataset for example in examples} == set(CONFIG.data.datasets)


def test_answerable_must_match_the_answers() -> None:
    with pytest.raises(ValueError, match="answerable"):
        QAExample(id="x", question="?", gold_answers=[], answerable=True, dataset="squad2")


def test_popqa_subject_pages_follow_the_sampled_questions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pages = tmp_path / "pages.json"
    pages.write_text('{"Subject 0": 10, "Subject 1": 11, "Subject 2": 12}', encoding="utf-8")
    monkeypatch.setattr(popqa, "PAGES_PATH", pages)
    loader = popqa.PopQALoader(CONFIG.data.sources["popqa"])
    expected = {int(example.id) + 10 for example in loader.load("eval", 100, 0)} & {10, 11, 12}
    assert expected
    assert set(loader.load_subject_pages("eval", 100, 0)) == expected


def test_stored_popqa_pages_are_valid() -> None:
    pages = json.loads(popqa.PAGES_PATH.read_text(encoding="utf-8"))
    assert len(pages) > 10_000
    assert all(isinstance(page_id, int) and page_id > 0 for page_id in pages.values())
