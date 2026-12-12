"""Tests for claim verification.

The first part uses a fake scorer and runs offline. The second scores hand-written
pairs with real models, and is skipped for any model that is not in the local
Hugging Face cache, so the suite never downloads anything. To run those tests:

    python -c "from huggingface_hub import snapshot_download as d; [d(m) for m in [
        'cross-encoder/nli-deberta-v3-xsmall', 'lytang/MiniCheck-RoBERTa-Large',
        'lytang/MiniCheck-Flan-T5-Large', 'HuggingFaceTB/SmolLM2-135M-Instruct']]"
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest
from huggingface_hub import try_to_load_from_cache
from pydantic import ValidationError

from grounded_qa.config import VerifierConfig, load_config
from grounded_qa.pipeline.verifier import (
    MiniCheckVerifier,
    NLIVerifier,
    Pair,
    Verifier,
    entailment_index,
    positional_limit,
)
from grounded_qa.types import Claim, Passage, PassageScore, SupportLabel, VerificationResult
from grounded_qa.utils.cache import DiskCache

TINY_PATH = Path(__file__).parent.parent / "configs" / "tiny.yaml"
TINY = load_config(TINY_PATH).verifier


def settings(**changes: object) -> VerifierConfig:
    """The tiny verifier settings with some fields changed."""
    return VerifierConfig.model_validate({**TINY.model_dump(), **changes})


def passage(passage_id: str, text: str, title: str = "T") -> Passage:
    """A passage from the test corpus."""
    return Passage(passage_id=passage_id, title=title, text=text, source="test")


def claim(text: str, *cited: str) -> Claim:
    """A claim citing the given passages."""
    return Claim(claim_id=0, text=text, cited_passage_ids=cited, sentence_index=0)


class FakeVerifier(Verifier):
    """Scores a pair by the share of claim words found in the premise. Words are tokens."""

    def __init__(self, config: VerifierConfig, cache: DiskCache) -> None:
        super().__init__(config, cache)
        self.batches: list[list[Pair]] = []

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def score_pairs(self, pairs: Sequence[Pair]) -> list[float]:
        self.batches.append(list(pairs))
        return [overlap(premise, claim) for premise, claim in pairs]


def overlap(premise: str, claim: str) -> float:
    """The share of the claim's words that occur in the premise."""
    words = claim.lower().rstrip(".").split()
    known = set(premise.lower().replace(".", " ").split())
    return sum(word in known for word in words) / len(words)


@pytest.fixture
def make(tmp_path: Path):  # noqa: ANN201
    """Build a fake verifier with changed settings and a fresh or shared cache."""
    cache = DiskCache(tmp_path / "cache")

    def build(**changes: object) -> FakeVerifier:
        return FakeVerifier(settings(**changes), cache)

    return build


PASSAGES = [
    passage("p1", "Rome lies on the Tiber."),
    passage("p2", "Paris is the capital of France."),
    passage("p3", "Paris is in France."),
]


def test_retrieved_scope_checks_cited_passages_first(make) -> None:  # noqa: ANN001
    result = make(scope="retrieved").verify(claim("Paris is in France.", "p3"), PASSAGES)
    assert [(p.passage_id, p.cited) for p in result.passage_scores] == [
        ("p3", True),
        ("p1", False),
        ("p2", False),
    ]
    assert result.score == 1.0 and result.best_passage_id == "p3"
    assert result.label is SupportLabel.SUPPORTED and result.supported_by_citation


def test_retrieved_scope_finds_support_the_claim_does_not_cite(make) -> None:  # noqa: ANN001
    result = make(scope="retrieved").verify(claim("Paris is in France.", "p1"), PASSAGES)
    assert result.supported and result.best_passage_id == "p3"
    assert not result.supported_by_citation
    assert result.supporting_passage_ids == ("p2", "p3")


def test_cited_scope_checks_only_cited_passages(make) -> None:  # noqa: ANN001
    verifier = make(scope="cited")
    result = verifier.verify(claim("Paris is in France.", "p1"), PASSAGES)
    assert [p.passage_id for p in result.passage_scores] == ["p1"]
    assert not result.supported
    uncited = verifier.verify(claim("Paris is in France."), PASSAGES)
    assert (uncited.score, uncited.best_passage_id, uncited.passage_scores) == (0.0, None, ())
    assert uncited.label is SupportLabel.UNSUPPORTED


def test_ties_go_to_the_cited_passage(make) -> None:  # noqa: ANN001
    tied = [passage("a", "Paris is in France."), passage("b", "Paris is in France.")]
    assert make().verify(claim("Paris is in France.", "b"), tied).best_passage_id == "b"
    assert make().verify(claim("Paris is in France."), tied).best_passage_id == "a"


def test_no_passages_means_unsupported(make) -> None:  # noqa: ANN001
    result = make().verify(claim("Paris is in France."), [])
    assert (result.score, result.label, result.best_passage_id) == (
        0.0,
        SupportLabel.UNSUPPORTED,
        None,
    )


def test_threshold_changes_decisions_but_reuses_scores(make) -> None:  # noqa: ANN001
    question = claim("Paris is the capital of Italy.")  # 5 of 6 words in p2
    lenient = make(support_threshold=0.5)
    assert lenient.verify(question, PASSAGES).supported
    strict = make(support_threshold=0.9)
    result = strict.verify(question, PASSAGES)
    assert not result.supported and result.threshold == 0.9
    assert strict.batches == []  # Every score came from the cache.


def test_long_passages_are_chunked_and_the_best_chunk_is_the_span(make) -> None:  # noqa: ANN001
    text = "Rome is old. Milan is busy. Paris is in France. Lyon is south."
    verifier = make(chunk_tokens=4)
    result = verifier.verify(claim("Paris is in France."), [passage("p", text, title="Cities")])
    assert result.evidence_span == "Paris is in France."
    assert result.score == 1.0
    premises = [premise for batch in verifier.batches for premise, _ in batch]
    assert sorted(premises) == sorted(
        f"Cities\n{chunk}"
        for chunk in ["Rome is old.", "Milan is busy.", "Paris is in France.", "Lyon is south."]
    )
    short = make().verify(claim("Paris is in France."), [passage("q", "Paris is in France.")])
    assert short.evidence_span is None  # The whole passage is the evidence.


def test_pairs_are_batched_across_claims_and_scored_once(make) -> None:  # noqa: ANN001
    verifier = make(batch_size=4)
    claims = [
        claim("Paris is in France."),
        claim("Rome lies on the Tiber."),
        claim("Paris is in France."),
    ]
    results = verifier.verify_batch(claims, PASSAGES[:2])
    assert [len(batch) for batch in verifier.batches] == [4]  # 2 distinct claims x 2 passages
    assert [r.best_passage_id for r in results] == ["p2", "p1", "p2"]
    verifier.verify_batch([claim(f"Claim number {n}.") for n in range(3)], PASSAGES[:2])
    assert [len(batch) for batch in verifier.batches] == [4, 4, 2]


def test_scores_are_cached_per_pair_and_model(make) -> None:  # noqa: ANN001
    first = make()
    expected = first.verify_batch([claim("Paris is in France.")], PASSAGES)
    again = make(scope="cited", batch_size=1)
    assert again.verify_batch([claim("Paris is in France.", "p3")], PASSAGES)[0].score == 1.0
    assert again.batches == [] and again.cache.hits > 0
    other_model = make(model_name="another/model")
    assert other_model.verify_batch([claim("Paris is in France.")], PASSAGES) == [
        r.model_copy(update={"verifier": "nli:another/model"}) for r in expected
    ]
    assert other_model.batches != []


def test_bad_scores_and_duplicate_passages_are_errors(make) -> None:  # noqa: ANN001
    verifier = make()
    verifier.score_pairs = lambda pairs: [1.5 for _ in pairs]  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="outside"):
        verifier.verify(claim("Paris."), PASSAGES)
    with pytest.raises(ValueError, match="distinct"):
        make().verify(claim("Paris."), [PASSAGES[0], PASSAGES[0]])


def test_results_are_self_consistent() -> None:
    fields = {
        "claim": claim("Paris."),
        "score": 0.7,
        "label": SupportLabel.SUPPORTED,
        "threshold": 0.5,
        "best_passage_id": "p1",
        "evidence_span": None,
        "scope": "retrieved",
        "verifier": "nli:x",
        "passage_scores": (PassageScore(passage_id="p1", score=0.7, cited=False),),
    }
    VerificationResult(**fields)
    for change, message in [
        ({"label": SupportLabel.UNSUPPORTED}, "label"),
        ({"score": 0.6, "label": SupportLabel.SUPPORTED}, "best passage score"),
        ({"best_passage_id": "p9"}, "best_passage_id"),
    ]:
        with pytest.raises(ValidationError, match=message):
            VerificationResult(**{**fields, **change})


@pytest.mark.parametrize(
    ("labels", "index"),
    [
        ({0: "contradiction", 1: "entailment", 2: "neutral"}, 1),
        ({0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"}, 0),
        ({0: "not_entailment", 1: "entailment"}, None),
        ({0: "LABEL_0", 1: "LABEL_1"}, None),
    ],
)
def test_entailment_label_is_found_by_name(labels: dict[int, str], index: int | None) -> None:
    if index is None:
        with pytest.raises(ValueError, match="entailment"):
            entailment_index(labels)
    else:
        assert entailment_index(labels) == index


def test_positional_limits() -> None:
    roberta = SimpleNamespace(model_type="roberta", max_position_embeddings=514)
    deberta = SimpleNamespace(
        model_type="deberta-v2", max_position_embeddings=512, position_biased_input=False
    )
    t5 = SimpleNamespace(model_type="t5", is_encoder_decoder=True)
    assert [positional_limit(c) for c in (roberta, deberta, t5)] == [512, None, None]


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("verifier.chunk_tokens=512", "chunk_tokens"),
        ("verifier.scope=all", "cited"),
        ("verifier.judge_prompt=Judge {claim}", "placeholders"),
        ("verifier.kind=llm_judge", "another model family"),  # same publisher name check
    ],
)
def test_verifier_config_rules(override: str, message: str) -> None:
    extra = ["verifier.model_name=Qwen/Qwen2.5-1.5B-Instruct"] if "llm_judge" in override else []
    with pytest.raises(ValueError, match=message):
        load_config(TINY_PATH, [override, *extra])


def test_llm_judge_from_another_family_is_accepted() -> None:
    config = load_config(
        TINY_PATH,
        ["verifier.kind=llm_judge", "verifier.model_name=HuggingFaceTB/SmolLM2-135M-Instruct"],
    )
    assert config.verifier.kind == "llm_judge"
    with pytest.raises(ValueError, match="another model family"):
        load_config(  # Another publisher, but still a Qwen model.
            TINY_PATH, ["verifier.kind=llm_judge", "verifier.model_name=someone/qwen2-judge"]
        )


def test_main_method_never_imports_the_ablation() -> None:
    code = (
        "import sys, grounded_qa.pipeline.runner, grounded_qa.pipeline.policies, "
        "grounded_qa.pipeline.verifier, grounded_qa.pipeline.gate\n"
        "print([m for m in sys.modules if m.startswith('grounded_qa.ablations')])"
    )
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert output.returncode == 0, output.stderr
    assert output.stdout.strip() == "[]"


# Hand-written pairs: (passage, claim, supported).
PARIS = "Paris is the capital and largest city of France."
FILM = "Another Year is a 2010 film written and directed by Mike Leigh."
TOWER = "The Eiffel Tower was completed in 1889 for the World's Fair."
RIVER = "The Amazon flows through Peru, Colombia and Brazil."
PAIRS = [
    (PARIS, "Paris is the capital of France.", True),
    (PARIS, "Paris is the capital of Germany.", False),
    (FILM, "Mike Leigh wrote Another Year.", True),
    (FILM, "David Fincher wrote Another Year.", False),
    (TOWER, "The Eiffel Tower was finished in 1889.", True),
    (TOWER, "The Eiffel Tower was completed in 1925.", False),
    (RIVER, "The Amazon flows through Brazil.", True),
    (RIVER, "The Amazon flows through Chile.", False),
    ("Bananas are a good source of potassium.", "Paris is the capital of France.", False),
]


def cached(model: str) -> bool:
    """Whether a model is in the local Hugging Face cache."""
    return isinstance(try_to_load_from_cache(model, "config.json"), str)


def needs(model: str) -> pytest.MarkDecorator:
    """Skip a test when its model would have to be downloaded."""
    return pytest.mark.skipif(not cached(model), reason=f"{model} is not downloaded")


def real_verifier(cls: type, kind: str, model: str, tmp_path: Path) -> Verifier:
    """A real verifier on CPU with the tiny settings."""
    config = settings(kind=kind, model_name=model, dtype="float32", max_input_tokens=512)
    return cls(config, DiskCache(tmp_path), "cpu")  # type: ignore[no-any-return]


def judge_pairs(verifier: Verifier) -> list[tuple[float, bool]]:
    """Score every hand-written pair, and return the score and the expected label."""
    scored = []
    for number, (text, claim_text, expected) in enumerate(PAIRS):
        result = verifier.verify(claim(claim_text), [passage(f"p{number}", text, title="")])
        assert result.label is (SupportLabel.SUPPORTED if expected else SupportLabel.UNSUPPORTED), (
            claim_text,
            result.score,
        )
        scored.append((result.score, expected))
    return scored


@needs("cross-encoder/nli-deberta-v3-xsmall")
def test_nli_verifier_on_hand_written_pairs(tmp_path: Path) -> None:
    verifier = real_verifier(NLIVerifier, "nli", "cross-encoder/nli-deberta-v3-xsmall", tmp_path)
    judge_pairs(verifier)


@needs("lytang/MiniCheck-RoBERTa-Large")
def test_minicheck_roberta_on_hand_written_pairs(tmp_path: Path) -> None:
    verifier = real_verifier(
        MiniCheckVerifier, "minicheck", "lytang/MiniCheck-RoBERTa-Large", tmp_path
    )
    judge_pairs(verifier)


@needs("lytang/MiniCheck-Flan-T5-Large")
def test_minicheck_flan_t5_matches_the_official_example(tmp_path: Path) -> None:
    verifier = real_verifier(
        MiniCheckVerifier, "minicheck", "lytang/MiniCheck-Flan-T5-Large", tmp_path
    )
    document = (
        "A group of students gather in the school library to study for their upcoming final exams."
    )
    scores = verifier.score_pairs(
        [
            (document, "The students are preparing for an examination."),
            (document, "The students are on vacation."),
        ]
    )
    # The probabilities the official README prints for this example.
    assert scores == pytest.approx([0.9805923700332642, 0.007121330592781305], abs=2e-3)
    judge_pairs(verifier)


@needs("HuggingFaceTB/SmolLM2-135M-Instruct")
def test_llm_judge_runs_and_refuses_its_own_family(tmp_path: Path) -> None:
    from grounded_qa.ablations.llm_judge import LLMJudgeVerifier

    model = "HuggingFaceTB/SmolLM2-135M-Instruct"
    config = settings(kind="llm_judge", model_name=model, dtype="float32", max_input_tokens=512)
    with pytest.raises(ValueError, match="architecture"):
        LLMJudgeVerifier(config, DiskCache(tmp_path), "cpu", generator_model=model)
    if not cached("Qwen/Qwen2.5-0.5B-Instruct"):
        pytest.skip("the Qwen generator config is not downloaded")
    judge = LLMJudgeVerifier(config, DiskCache(tmp_path), "cpu", "Qwen/Qwen2.5-0.5B-Instruct")
    # A 135M judge is too weak to grade; this only checks that it runs and is consistent.
    results = judge.verify_batch([claim(text) for _, text, _ in PAIRS], [passage("p", PAIRS[0][0])])
    assert all(0 <= r.score <= 1 and r.verifier == f"llm_judge:{model}" for r in results)
    single = judge.score_pairs([("T\n" + PAIRS[0][0], PAIRS[0][1])])[0]
    batched = judge.score_pairs([("T\n" + PAIRS[0][0], PAIRS[0][1]), ("x", "A much longer claim.")])
    assert single == pytest.approx(batched[0], abs=1e-4)  # Left padding changes nothing.
