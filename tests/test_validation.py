"""Tests for verifier validation: RAGTruth conversion, sampling, metrics and the report."""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from grounded_qa.config import load_config
from grounded_qa.pipeline.splitter import regex_sentences
from grounded_qa.utils.cache import DiskCache
from grounded_qa.validation.data import (
    CheckExample,
    download_ragtruth,
    overlaps,
    ragtruth_examples,
    render_source,
    response_sentences,
    stratified_sample,
)
from grounded_qa.validation.metrics import (
    all_metrics,
    bootstrap_intervals,
    calibration,
    choose_threshold,
    expected_calibration_error,
    roc_auc,
    threshold_metrics,
)
from grounded_qa.validation.report import VerifierRun, blank, metric_rows, summary
from tests.test_verifier import FakeVerifier, settings

TINY = Path(__file__).parent.parent / "configs" / "tiny.yaml"
SCRIPT = Path(__file__).parent.parent / "scripts" / "validate_verifier.py"


def load_script():  # noqa: ANN201
    """Import scripts/validate_verifier.py as a module."""
    spec = importlib.util.spec_from_file_location("validate_verifier", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def texts(text: str, spans: list[tuple[int, int]]) -> list[str]:
    """The text of each span."""
    return [text[a:b] for a, b in spans]


def test_response_sentences_keep_exact_offsets() -> None:
    text = (
        "Paris is the capital of France. It has 2.1 million people.\n- It lies on the Seine.\nYes."
    )
    spans = response_sentences(text, regex_sentences, min_words=3)
    assert texts(text, spans) == [
        "Paris is the capital of France.",
        "It has 2.1 million people.",
        "It lies on the Seine.",
        "Yes.",  # Alone on its line: kept, as the claim splitter keeps it.
    ]


def test_short_sentences_merge_into_a_neighbour() -> None:
    text = "Mike Leigh wrote the film. Yes, him. It came out in 2010."
    spans = response_sentences(text, regex_sentences, min_words=3)
    assert texts(text, spans) == ["Mike Leigh wrote the film. Yes, him.", "It came out in 2010."]


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ((0, 5), (4, 9), True),
        ((0, 5), (5, 9), False),
        ((3, 4), (0, 10), True),
        ((0, 0), (0, 3), False),
    ],
)
def test_overlaps(first: tuple[int, int], second: tuple[int, int], expected: bool) -> None:
    assert overlaps(first, second) is expected


def record(
    response: str, labels: list[tuple[int, int]], split: str = "train", **extra: object
) -> dict:
    """A RAGTruth response record."""
    return {
        "id": extra.get("id", "r1"),
        "source_id": extra.get("source_id", "s1"),
        "quality": extra.get("quality", "good"),
        "split": split,
        "response": response,
        "labels": [
            {"start": a, "end": b, "text": response[a:b], "implicit_true": True} for a, b in labels
        ],
    }


SOURCES = [
    {"source_id": "s1", "task_type": "QA", "source_info": {"question": "Where?", "passages": "p"}},
    {"source_id": "s2", "task_type": "Data2txt", "source_info": {"name": "Apna", "stars": 4.5}},
]


def test_ragtruth_labels_sentences_that_overlap_a_span() -> None:
    text = "Paris is in France. It has ten million people. It lies on the Seine."
    start = text.index("ten")
    examples = ragtruth_examples(
        [
            record(text, [(start, start + 3)]),
            record("Bad answer here.", [], id="r2", quality="truncated"),
            record("Apna is in Santa Barbara.", [], split="test", id="r3", source_id="s2"),
        ],
        SOURCES,
        regex_sentences,
        min_words=3,
    )
    assert [(e.claim, e.supported, e.split, e.group) for e in examples] == [
        ("Paris is in France.", True, "dev", "QA"),
        ("It has ten million people.", False, "dev", "QA"),  # implicit_true still counts
        ("It lies on the Seine.", True, "dev", "QA"),
        ("Apna is in Santa Barbara.", True, "test", "Data2txt"),
    ]
    assert examples[0].title == "Where?" and examples[0].context == "p"
    assert examples[0].context_id == examples[1].context_id == "ragtruth:s1"
    assert len({e.example_id for e in examples}) == 4


def test_a_span_across_two_sentences_marks_both() -> None:
    text = "Paris is in France. It has ten million people. It lies on the Seine."
    examples = ragtruth_examples(
        [record(text, [(text.index("France"), text.index("ten"))])],
        SOURCES,
        regex_sentences,
        3,
    )
    assert [e.supported for e in examples] == [False, False, True]


def test_render_source() -> None:
    assert render_source("Summary", "An article.") == ("", "An article.")
    assert render_source("Data2txt", {"name": "Café"}) == ("", '{"name": "Café"}')
    with pytest.raises(ValueError, match="unknown"):
        render_source("Dialogue", {})


def example(number: int, group: str, supported: bool, split: str = "dev") -> CheckExample:
    """A validation example."""
    return CheckExample(
        dataset="ragtruth",
        split=split,
        group=group,
        example_id=f"e{number:04d}",
        context_id=f"c{number // 3}",
        title="",
        context=f"context {number // 3}",
        claim=f"claim {number}",
        supported=supported,
    )


POOL = [example(n, ("QA", "Summary", "Data2txt")[n % 3], n % 4 != 0) for n in range(600)]


def test_stratified_sample_keeps_the_cell_shares() -> None:
    sample = stratified_sample(POOL, 60, seed=13)
    assert len(sample) == 60 and len({e.example_id for e in sample}) == 60
    for group in ("QA", "Summary", "Data2txt"):
        for label in (True, False):
            pool = sum(e.group == group and e.supported is label for e in POOL)
            drawn = sum(e.group == group and e.supported is label for e in sample)
            assert abs(drawn - 60 * pool / len(POOL)) < 1
    shuffled = random.Random(1).sample(POOL, len(POOL))
    assert stratified_sample(shuffled, 60, seed=13) == sample
    assert stratified_sample(POOL, 60, seed=14) != sample
    assert stratified_sample(POOL[:10], 60, seed=13) == sorted(
        POOL[:10], key=lambda e: e.example_id
    )


def test_ragtruth_download_checks_the_hash(tmp_path: Path) -> None:
    source = load_config(TINY).validation.ragtruth
    for name in ("response", "source_info"):
        path = tmp_path / "ragtruth" / source.revision / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        download_ragtruth(source, tmp_path)


UNSUPPORTED = np.array([True, True, False, False, False, True])
SCORES = np.array([0.1, 0.6, 0.7, 0.9, 0.4, 0.3])


def test_threshold_metrics_by_hand() -> None:
    # Flag below 0.5: e0, e4, e5. tp=2 (e0, e5), fp=1 (e4), fn=1 (e1), tn=2.
    metrics = threshold_metrics(UNSUPPORTED, SCORES, 0.5)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["f1"] == pytest.approx(2 / 3)
    assert metrics["balanced_accuracy"] == pytest.approx((2 / 3 + 2 / 3) / 2)
    assert metrics["flagged_share"] == pytest.approx(0.5)


def test_undefined_metrics_are_none() -> None:
    all_supported = np.zeros(4, dtype=bool)
    metrics = all_metrics(all_supported, np.array([0.2, 0.4, 0.6, 0.8]), 0.5)
    assert metrics["recall"] is None and metrics["balanced_accuracy"] is None
    assert (
        metrics["roc_auc"] is None
        and metrics["average_precision"] is None
        and metrics["f1"] is None
    )
    assert threshold_metrics(UNSUPPORTED, SCORES, 0.0)["precision"] is None  # nothing flagged


def test_roc_auc_matches_sklearn_with_ties() -> None:
    generator = np.random.default_rng(0)
    for _ in range(20):
        labels = generator.random(50) < 0.3
        scores = np.round(generator.random(50), 1)  # Many ties.
        assert roc_auc(labels, scores) == pytest.approx(roc_auc_score(labels, 1 - scores))
    assert all_metrics(UNSUPPORTED, SCORES, 0.5)["average_precision"] == pytest.approx(
        average_precision_score(UNSUPPORTED, 1 - SCORES)
    )


def test_threshold_is_chosen_on_dev_and_ties_go_to_the_default() -> None:
    labels = np.array([True, True, False, False])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    # Every threshold in (0.2, 0.8] separates perfectly: the default wins the tie.
    assert choose_threshold(labels, scores, "balanced_accuracy", default=0.5) == 0.5
    assert choose_threshold(labels, scores, "f1_unsupported", default=0.0) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="undefined"):
        choose_threshold(np.zeros(4, dtype=bool), scores, "balanced_accuracy", 0.5)


def test_bootstrap_is_deterministic_and_brackets_the_estimate() -> None:
    generator = np.random.default_rng(1)
    labels = generator.random(300) < 0.4
    scores = np.clip(np.where(labels, 0.3, 0.7) + generator.normal(0, 0.2, 300), 0, 1)
    first = bootstrap_intervals(labels, scores, 0.5, 200, 0.95, seed=13)
    assert first == bootstrap_intervals(labels, scores, 0.5, 200, 0.95, seed=13)
    point = all_metrics(labels, scores, 0.5)
    for name in ("balanced_accuracy", "precision", "recall", "f1", "roc_auc"):
        low, high = first[name]  # type: ignore[misc]
        assert low <= point[name] <= high  # type: ignore[operator]


def test_calibration_bins_and_ece() -> None:
    supported = np.array([True, False, True, True])
    scores = np.array([0.05, 0.15, 0.95, 1.0])
    bins = calibration(supported, scores, 10)
    assert [b.count for b in bins] == [1, 1, 0, 0, 0, 0, 0, 0, 0, 2]
    assert bins[9].mean_score == pytest.approx(0.975) and bins[9].supported_share == 1.0
    assert bins[2].mean_score is None
    # |0.05 - 1| + |0.15 - 0| + 2 * |0.975 - 1|, over 4.
    assert expected_calibration_error(bins) == pytest.approx((0.95 + 0.15 + 0.05) / 4)


def test_summary_numbers_come_from_the_rows() -> None:
    dev = [(example(n, "QA", n % 2 == 0), 0.8 if n % 2 == 0 else 0.2) for n in range(20)]
    groups = ["QA", "QA", "Summary", "Summary", "QA", "Summary"]
    scores = [0.9, 0.3, 0.8, 0.2, 0.7, 0.6]
    test = [
        (example(n, group, n % 3 != 0, "test"), score)
        for n, (group, score) in enumerate(zip(groups, scores, strict=True))
    ]
    run = VerifierRun("ragtruth", "Fake", dev, test, 0.5, 0.5, "balanced_accuracy")
    rows = metric_rows(run, rounds=50, level=0.95, bins=10, seed=13)
    overall = next(
        r
        for r in rows
        if (r["split"], r["group"], r["threshold_source"]) == ("test", "all", "dev_tuned")
    )
    expected = all_metrics(*[np.array(x) for x in (
        [not e.supported for e, _ in test], [s for _, s in test]
    )], 0.5)  # fmt: skip
    assert overall["precision"] == expected["precision"]
    text = summary([run], rows, 0.95)
    assert f"precision {overall['precision']:.2f}" in text
    assert f"recall {overall['recall']:.2f}" in text
    assert "n = 6" in text and "QA" in text and "Summary" in text
    assert {r["group"] for r in rows if r["split"] == "test"} == {"all", "QA", "Summary"}
    assert blank(None) == "" and blank(0.1234567) == 0.123457


def test_script_scores_each_sentence_against_its_own_context(tmp_path: Path) -> None:
    script = load_script()
    paris, rome = "Paris is in France.", "Rome lies on the Tiber."
    examples = [
        CheckExample("ragtruth", "test", "QA", "a", "c1", "", paris, paris, True),
        CheckExample("ragtruth", "test", "QA", "b", "c2", "", rome, paris, False),
        CheckExample("ragtruth", "test", "QA", "c", "c1", "", paris, rome, False),
    ]
    verifier = FakeVerifier(settings(batch_size=8), DiskCache(tmp_path))
    scored = script.score(verifier, examples)
    assert [(e.example_id, s) for e, s in scored] == [("a", 1.0), ("b", 0.0), ("c", 0.0)]
    assert len(verifier.batches) == 1  # One model batch across both contexts.


def test_each_verifier_gets_its_own_checked_config() -> None:
    script = load_script()
    config = load_config(TINY)
    judge = script.config_for(config, config.validation.llm_judge)
    assert judge.verifier.kind == "llm_judge" and judge.verifier.scope == "retrieved"
    assert judge.verifier.model_name == "HuggingFaceTB/SmolLM2-135M-Instruct"
    qwen_judge = config.validation.llm_judge.model_copy(update={"model_name": "Qwen/Qwen2.5-3B"})
    with pytest.raises(ValueError, match="another model family"):
        script.config_for(config, qwen_judge)
