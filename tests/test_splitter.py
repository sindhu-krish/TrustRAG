"""Tests for claim splitting and reassembly. Every case runs on both backends."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

import pytest

from grounded_qa.config import SplitterConfig, load_config
from grounded_qa.pipeline import splitter as splitter_module
from grounded_qa.pipeline.splitter import (
    SentenceSplitter,
    build_splitter,
    reassemble,
    regex_sentences,
    remove_citations,
)
from grounded_qa.types import Claim, ClaimStatus, Passage, ScoredPassage

TINY = load_config(Path(__file__).parent.parent / "configs" / "tiny.yaml").verifier.splitter
SPACY = importlib.util.find_spec("en_core_web_sm") is not None
BACKENDS = [
    "regex",
    pytest.param(
        "en_core_web_sm",
        marks=pytest.mark.skipif(not SPACY, reason="python -m spacy download en_core_web_sm"),
    ),
]
EVIDENCE = [
    ScoredPassage(passage=Passage(passage_id=f"p{n}", title="t", text="x", source="s"), score=0.0)
    for n in (1, 2, 3)
]


@pytest.fixture(params=BACKENDS)
def split(request: pytest.FixtureRequest):  # noqa: ANN201
    """Split with the regex splitter or spaCy, on the three passages p1 to p3."""
    model = None if request.param == "regex" else request.param
    splitter = SentenceSplitter(TINY.model_copy(update={"spacy_model": model}))
    assert splitter.backend == ("regex" if model is None else f"spacy:{model}")
    return lambda text: splitter.split(text, EVIDENCE)


def texts(claims: list[Claim]) -> list[str]:
    """The claim texts."""
    return [claim.text for claim in claims]


def test_sentences_with_citations(split) -> None:  # noqa: ANN001
    claims = split("Paris is the capital of France [1]. It has 2.1 million people [2][3].")
    assert texts(claims) == ["Paris is the capital of France.", "It has 2.1 million people."]
    assert [c.cited_passage_ids for c in claims] == [("p1",), ("p2", "p3")]
    assert [(c.claim_id, c.sentence_index, c.status) for c in claims] == [
        (0, 0, ClaimStatus.PENDING),
        (1, 1, ClaimStatus.PENDING),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Paris is the capital of France.[1] It has 2.1 million people.[2][3]",
        "Paris is the capital of France. [1] It has 2.1 million people. [2] [3]",
        "Paris is the capital of France [1]. It has 2.1 million people [2, 3].",
    ],
)
def test_citations_after_the_period_belong_to_that_sentence(split, text: str) -> None:  # noqa: ANN001
    claims = split(text)
    assert texts(claims) == ["Paris is the capital of France.", "It has 2.1 million people."]
    assert [c.citations for c in claims] == [(1,), (2, 3)]


def test_citations_inside_a_sentence(split) -> None:  # noqa: ANN001
    (claim,) = split("Paris [1] and Rome [2] are both capitals.")
    assert claim.text == "Paris and Rome are both capitals."
    assert claim.cited_passage_ids == ("p1", "p2")


def test_leading_citation_belongs_to_the_first_sentence(split) -> None:  # noqa: ANN001
    claims = split("[1] Under Heavy Fire is a 2001 war film. It was directed by Sidney Furie.")
    assert [c.citations for c in claims] == [(1,), ()]
    assert claims[0].text.startswith("Under Heavy Fire")


@pytest.mark.parametrize(
    ("text", "count"),
    [
        ("Dr. Smith works at St. Mary's hospital [1]. He was born in 1950 [2].", 2),
        ("It is based in the U.S. Army museum in Washington [1]. It opened in 1976 [2].", 2),
        ("J. K. Rowling wrote it, e.g. the first book [1]. It sold 120.5 million copies [2].", 2),
        ("The budget was $3.5 million in 2010 [1]. Revenue grew by 4.25 percent [2].", 2),
    ],
)
def test_abbreviations_and_decimals_do_not_end_sentences(split, text: str, count: int) -> None:  # noqa: ANN001
    claims = split(text)
    assert len(claims) == count
    assert [c.citations for c in claims] == [(1,), (2,)]


def test_draft_without_citations(split) -> None:  # noqa: ANN001
    claims = split("Paris is the capital of France. It is on the Seine.")
    assert len(claims) == 2
    assert all(c.citations == () and c.cited_passage_ids == () for c in claims)


def test_invalid_citations_are_recorded(split) -> None:  # noqa: ANN001
    (claim,) = split("Paris is the capital of France [0][2][7][2].")
    assert claim.citations == (0, 2, 7)
    assert claim.invalid_citations == (0, 7)
    assert claim.cited_passage_ids == ("p2",)


def test_short_fragments_merge_into_the_previous_sentence(split) -> None:  # noqa: ANN001
    claims = split("Mike Leigh wrote the film [1]. Yes, him [2]. It came out in 2010 [3].")
    assert texts(claims) == ["Mike Leigh wrote the film. Yes, him.", "It came out in 2010."]
    assert [(c.citations, c.sentence_index) for c in claims] == [((1, 2), 0), ((3,), 2)]


def test_a_short_first_sentence_merges_into_the_next(split) -> None:  # noqa: ANN001
    (claim,) = split("No [1]. Both directors were born in different countries [1][2].")
    assert claim.text == "No. Both directors were born in different countries."
    assert claim.citations == (1, 2)


def test_a_short_answer_alone_is_kept(split) -> None:  # noqa: ANN001
    (claim,) = split("Mike Leigh [1].")
    assert (claim.text, claim.cited_passage_ids) == ("Mike Leigh.", ("p1",))


@pytest.mark.parametrize("text", ["", "   ", "[1] [1][3]", "[2]."])
def test_text_without_words_has_no_claims(split, text: str) -> None:  # noqa: ANN001
    assert split(text) == []


def test_bullet_lists(split) -> None:  # noqa: ANN001
    text = "\n".join(
        [
            "The film has three writers:",
            "- Mike Leigh wrote the script [1].",
            "* Jane Doe [2]",
            "\u2022 John Roe edited it [3]. He also produced it [3].",
            "  This line continues the item above.",
            "2) Ann Poe helped [1].",
            "",
            "All of them are British [2].",
        ]
    )
    claims = split(text)
    assert texts(claims) == [
        "The film has three writers:",
        "Mike Leigh wrote the script.",
        "Jane Doe",
        "John Roe edited it.",
        "He also produced it.",
        "This line continues the item above.",
        "Ann Poe helped.",
        "All of them are British.",
    ]
    assert [c.bullet for c in claims] == [False, True, True, True, True, True, True, False]
    assert [c.claim_id for c in claims] == list(range(8))


def test_wrapped_list_item_is_one_item(split) -> None:  # noqa: ANN001
    claims = split("- Mike Leigh wrote and directed\n  the film [1].\n- Jane Doe [2]")
    assert texts(claims) == ["Mike Leigh wrote and directed the film.", "Jane Doe"]
    assert [c.citations for c in claims] == [(1,), (2,)]


def test_wrapped_lines_of_a_paragraph_are_one_block(split) -> None:  # noqa: ANN001
    claims = split("Paris is the capital\nof France [1]. It is on\nthe Seine [2].")
    assert texts(claims) == ["Paris is the capital of France.", "It is on the Seine."]


def test_reassemble_round_trip(split) -> None:  # noqa: ANN001
    text = "Paris is the capital of France [1]. It has 2.1 million people [2][3]."
    assert reassemble(split(text)) == text


def test_reassemble_skips_deleted_claims_and_keeps_citations(split) -> None:  # noqa: ANN001
    claims = split("Paris is in France [1]. Paris is in Peru [9]. It is on the Seine [2][3].")
    claims[1] = claims[1].with_status(ClaimStatus.DELETED)
    assert reassemble(claims) == "Paris is in France [1]. It is on the Seine [2][3]."
    assert reassemble([c.with_status(ClaimStatus.DELETED) for c in claims]) == ""


def test_reassemble_restores_lists(split) -> None:  # noqa: ANN001
    claims = split("Three writers:\n- Mike Leigh wrote it [1].\n- Jane Doe [2]\nThat is all.")
    expected = "Three writers:\n- Mike Leigh wrote it [1].\n- Jane Doe [2]\nThat is all."
    assert reassemble(claims) == expected


def test_citations_go_before_quotes_and_brackets() -> None:
    claim = Claim(0, 'He said "yes."', (), 0, citations=(2,))
    assert reassemble([claim]) == 'He said "yes [2]."'
    assert reassemble([Claim(0, "Paris", (), 0, citations=(1, 3))]) == "Paris [1][3]"


def test_remove_citations_reports_positions() -> None:
    clean, markers = remove_citations("Paris [1] is big.[2, 3] [4]")
    assert clean == "Paris is big."
    assert markers == [(5, [1]), (13, [2, 3]), (13, [4])]
    assert remove_citations("[5] Rome.") == ("Rome.", [(0, [5])])


def test_regex_sentences_spans() -> None:
    text = 'He left. "Then she came." (It rained.) 3 days passed!'
    assert [text[a:b] for a, b in regex_sentences(text)] == [
        "He left.",
        '"Then she came."',
        "(It rained.)",
        "3 days passed!",
    ]


def test_claim_rules() -> None:
    claim = Claim(0, "Paris.", ("p1",), 0, citations=(1, 9), invalid_citations=(9,))
    assert claim.with_status(ClaimStatus.SUPPORTED).status is ClaimStatus.SUPPORTED
    assert claim.status is ClaimStatus.PENDING
    with pytest.raises(ValueError, match="text"):
        Claim(0, "  ", (), 0)
    with pytest.raises(ValueError, match="subset"):
        Claim(0, "Paris.", (), 0, citations=(1,), invalid_citations=(2,))


def test_missing_spacy_model_falls_back_to_regex(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        splitter = SentenceSplitter(TINY.model_copy(update={"spacy_model": "no_such_model_xx"}))
    assert splitter.backend == "regex"
    assert "spacy download no_such_model_xx" in caplog.text


def test_atomic_granularity_is_a_stub() -> None:
    config = TINY.model_copy(update={"granularity": "atomic"})
    with pytest.raises(NotImplementedError, match="atomic"):
        build_splitter(config)
    assert isinstance(build_splitter(TINY), SentenceSplitter)
    assert "MiniCheck" in (splitter_module.AtomicClaimSplitter.__doc__ or "")


def test_granularity_must_be_known() -> None:
    with pytest.raises(ValueError, match="sentence"):
        SplitterConfig.model_validate({**TINY.model_dump(), "granularity": "word"})
