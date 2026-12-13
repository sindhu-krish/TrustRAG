"""Self-RAG and CRAG adapters, with fake models whose scores are worked out by hand."""

from __future__ import annotations

import math
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from grounded_qa.baselines.common import clean_answer
from grounded_qa.baselines.crag import (
    CRAG,
    CachedEvaluator,
    Evaluator,
    action_for,
    parse_query,
    select_relevant,
    strips_of,
)
from grounded_qa.baselines.self_rag import (
    GROUNDING_TOKENS,
    REFLECTION_TOKENS,
    RELEVANCE_TOKENS,
    UTILITY_TOKENS,
    Decoded,
    ReflectionLM,
    SelfRAG,
    retrieval_ratio,
    score_candidate,
)
from grounded_qa.config import load_config
from grounded_qa.eval.scoring import score_records
from grounded_qa.pipeline.retriever import Retriever
from grounded_qa.types import Generation, Passage, ScoredPassage, TraceRecord
from grounded_qa.utils.cache import DiskCache

TINY = load_config("configs/tiny.yaml")
SELF_RAG = TINY.baselines.self_rag.model_copy(update={"mode": "adaptive_retrieval"})
CRAG_CONFIG = TINY.baselines.crag.model_copy(
    update={"upper_threshold": 2.0, "lower_threshold": 1.0, "internal_top_n": 2}
)
IDS = {token: 100 + i for i, token in enumerate(REFLECTION_TOKENS)}
WORD = 7  # An ordinary token id.
EOS = 2


def hit(number: int, title: str, text: str) -> ScoredPassage:
    """A retrieved passage."""
    return ScoredPassage(
        passage=Passage(passage_id=f"d{number}:0", title=title, text=text, source="t"), score=1.0
    )


PASSAGES = [
    hit(1, "Lyon", "Lyon is a city in France on the Rhone."),
    hit(2, "Paris", "Paris is the capital of France and its largest city."),
    hit(3, "Seine", "The Seine flows through Paris to the sea."),
]


def step(**probabilities: float) -> dict[str, float]:
    """Log-probabilities of every reflection token at one position; unnamed ones tiny."""
    names = {
        "retrieve": "[Retrieval]",
        "skip": "[No Retrieval]",
        "relevant": "[Relevant]",
        "irrelevant": "[Irrelevant]",
        "full": "[Fully supported]",
        "partial": "[Partially supported]",
        "none": "[No support / Contradictory]",
        **{f"u{i}": f"[Utility:{i}]" for i in range(1, 6)},
    }
    found = {token: math.log(1e-6) for token in REFLECTION_TOKENS}
    for name, p in probabilities.items():
        found[names[name]] = math.log(p)
    return found


def decoded(
    text: str, steps: Sequence[dict[str, float]], ids: Sequence[int], logprob: float
) -> Decoded:
    """A generation of len(ids) tokens, each with log-prob `logprob`."""
    return Decoded(
        text=text,
        token_ids=tuple(ids),
        token_logprobs=tuple(logprob for _ in ids),
        reflection=tuple(steps),
        prompt_tokens=10,
    )


def candidate(text: str, relevant: float, full: float, utility5: float) -> Decoded:
    """[Relevant] answer [grounding] [utility] </s>, with the given probabilities."""
    rest = (1 - utility5) / 4
    return decoded(
        f"[Relevant]{text}[Fully supported][Utility:5]</s>",
        [
            step(relevant=relevant, irrelevant=1 - relevant),
            step(),
            step(full=full, partial=(1 - full) / 2, none=(1 - full) / 2),
            step(u1=rest, u2=rest, u3=rest, u4=rest, u5=utility5),
            step(),
        ],
        [IDS["[Relevant]"], WORD, IDS["[Fully supported]"], IDS["[Utility:5]"], EOS],
        -0.5,
    )


class FakeLM(ReflectionLM):
    """Answers each prompt from a table: by the passage it contains, or the decision."""

    def __init__(self, retrieve: float, by_title: dict[str, Decoded], skip: Decoded) -> None:
        self.token_ids = dict(IDS)
        self.retrieve = retrieve
        self.by_title = by_title
        self.skip = skip
        self.prompts: list[str] = []

    def generate(self, prompts: Sequence[str], max_new_tokens: int) -> list[Decoded]:
        self.prompts += prompts
        replies = []
        for prompt in prompts:
            if prompt.endswith("[No Retrieval]"):
                replies.append(self.skip)
            elif "<paragraph>" in prompt:
                title = prompt.split("<paragraph>")[1].split("\n")[0]
                replies.append(self.by_title[title])
            else:  # The retrieval decision reads the first position only.
                first = step(retrieve=self.retrieve, skip=1 - self.retrieve)
                replies.append(decoded("", [first], [WORD], -1.0))
        return replies


class FixedRetriever(Retriever):
    """Returns the passages it was given, best first, and logs queries."""

    def __init__(self, passages: Sequence[ScoredPassage]) -> None:
        self.passages = list(passages)
        self.queries: list[tuple[str, int]] = []

    def retrieve(self, query: str, top_k: int) -> list[ScoredPassage]:
        self.queries.append((query, top_k))
        return self.passages[:top_k]


SKIP = decoded(
    "[No Retrieval]Paris</s>", [step(), step(), step()], [IDS["[No Retrieval]"], WORD, EOS], -0.1
)


def test_retrieval_ratio_released_and_paper() -> None:
    first = step(retrieve=0.9, skip=0.1)
    released = math.log(0.9) / (math.log(0.9) + math.log(0.1))
    assert retrieval_ratio(first, released=True) == pytest.approx(released)  # 0.0437
    assert retrieval_ratio(first, released=False) == pytest.approx(0.9)


def test_candidate_score_by_hand() -> None:
    found = score_candidate(candidate("Paris", 0.6, 0.5, 0.4), IDS, SELF_RAG)
    assert found.relevance == pytest.approx(0.6)
    assert found.grounding == pytest.approx(0.5 + 0.5 * 0.25)
    # Utility: 0.15 each for 1-4 and 0.4 for 5: -0.15 - 0.075 + 0 + 0.075 + 0.4.
    assert found.utility == pytest.approx(0.25)
    assert found.sequence == pytest.approx(math.exp(-0.5))
    assert found.final == pytest.approx(math.exp(-0.5) + 0.6 + 0.625 + 0.25)
    off = SELF_RAG.model_copy(update={"use_seqscore": False, "use_utility": False})
    assert score_candidate(candidate("Paris", 0.6, 0.5, 0.4), IDS, off).final == pytest.approx(
        0.6 + 0.625
    )


def test_missing_grounding_token_scores_zero() -> None:
    plain = decoded(
        "[Relevant]Paris</s>",
        [step(relevant=0.9, irrelevant=0.1), step(), step()],
        [IDS["[Relevant]"], WORD, EOS],
        -0.2,
    )
    found = score_candidate(plain, IDS, SELF_RAG)
    assert (found.grounding, found.utility) == (0.0, 0.0)


def self_rag(
    retrieve: float, mode: str = "adaptive_retrieval", released: bool = False
) -> tuple[SelfRAG, FakeLM]:
    """Self-RAG with candidates: Lyon is weak, Paris strong, Seine middling."""
    lm = FakeLM(
        retrieve,
        {
            "Lyon": candidate("Lyon", 0.2, 0.1, 0.1),
            "Paris": candidate("Paris", 0.9, 0.9, 0.9),
            "Seine": candidate("Paris is on the Seine", 0.6, 0.5, 0.4),
        },
        SKIP,
    )
    settings = SELF_RAG.model_copy(
        update={"mode": mode, "retrieval_score": "released" if released else "probability"}
    )
    return SelfRAG(settings, lm, FixedRetriever(PASSAGES)), lm


def test_self_rag_keeps_the_best_candidate_and_cites_it() -> None:
    method, lm = self_rag(retrieve=0.9)
    result = method.run("q1", "popqa", "What is the capital of France?")
    assert result.final_answer == "Paris [1]"
    assert [h.passage.passage_id for h in result.passages] == ["d2:0"]
    assert result.baseline is not None and result.baseline["selected"] == "d2:0"
    assert result.baseline["retrieved"] is True
    assert len(result.baseline["candidates"]) == 3
    assert lm.prompts[0] == "### Instruction:\nWhat is the capital of France?\n\n### Response:\n"
    assert lm.prompts[2].endswith(
        "[Retrieval]<paragraph>Paris\nParis is the capital of France "
        "and its largest city.</paragraph>"
    )
    assert result.draft.completion_tokens == 1 + 3 * 5
    assert set(result.stage_seconds) == {"retrieve", "generate"}
    assert result.abstained is False and result.output == "Paris [1]"


def test_self_rag_answers_without_retrieval_when_it_decides_so() -> None:
    method, lm = self_rag(retrieve=0.1)
    result = method.answer("q1", "popqa", "Capital of France?", PASSAGES)
    assert result.final_answer == "Paris"
    assert result.passages == () and result.baseline["retrieved"] is False
    assert lm.prompts[-1].endswith("[No Retrieval]")


def test_released_ratio_inverts_the_decision() -> None:
    # [Retrieval] is likely, but the released log-prob ratio is 0.04 < 0.2: no retrieval.
    method, _ = self_rag(retrieve=0.9, released=True)
    assert method.answer("q1", "popqa", "Q?", PASSAGES).baseline["retrieved"] is False


def test_always_retrieve_makes_no_decision_call() -> None:
    method, lm = self_rag(retrieve=0.0, mode="always_retrieve")
    method.answer("q1", "popqa", "Q?", PASSAGES)
    assert len(lm.prompts) == 3 and all("<paragraph>" in p for p in lm.prompts)


def test_self_rag_needs_reflection_tokens() -> None:
    lm = FakeLM(0.5, {}, SKIP)
    lm.token_ids = {t: i for t, i in IDS.items() if t not in UTILITY_TOKENS}
    with pytest.raises(ValueError, match="reflection tokens"):
        SelfRAG(SELF_RAG, lm, FixedRetriever(PASSAGES))


def test_clean_answer_removes_markup() -> None:
    assert clean_answer("[Relevant]Paris\n[Fully supported][Utility:5]</s>") == "Paris"
    assert clean_answer(": Paris") == "Paris"
    assert set(GROUNDING_TOKENS + RELEVANCE_TOKENS) <= set(REFLECTION_TOKENS)


class WordEvaluator(Evaluator):
    """Scores a text by how many question words it contains."""

    def __init__(self) -> None:
        self.calls = 0

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls += 1
        words = {w.strip("?.,").lower() for w in query.split()} - {"the", "of", "is", "what"}
        return [float(sum(w.strip("?.,:").lower() in words for w in t.split())) for t in texts]


class EchoGenerator:
    """Replies "Paris, France" to keyword prompts and "Paris" otherwise; logs prompts."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def instructed(self, prompt: str, max_new_tokens: int) -> Generation:
        self.prompts.append(prompt)
        text = "capital, France" if "keywords" in prompt else "Paris\n"
        return Generation(text=text, prompt_tokens=20, completion_tokens=3, passages_used=0)


def crag(retriever: Retriever, **changes: object) -> tuple[CRAG, EchoGenerator]:
    """CRAG with the word-count evaluator: thresholds 2 (correct) and 1 (ambiguous)."""
    generator = EchoGenerator()
    settings = CRAG_CONFIG.model_copy(update=changes)
    return CRAG(
        settings, WordEvaluator(), generator, retriever, DiskCache(Path("x"), False)
    ), generator


def test_actions_follow_the_flags() -> None:
    assert action_for([0.0, 2.0], 2.0, 1.0) == "correct"
    assert action_for([1.0, 0.5], 2.0, 1.0) == "ambiguous"
    assert action_for([0.9], 2.0, 1.0) == "incorrect"
    assert action_for([], 2.0, 1.0) == "incorrect"


def test_strips_follow_the_released_decomposition() -> None:
    text = "Paris is the capital of France. It is big. The Seine flows through the city of Paris"
    assert strips_of(text, "selection") == [text]
    # "It is big" (3 words) joins the strip before it; three strips per group.
    assert strips_of(text, "excerption") == [
        "Paris is the capital of FranceIt is big The Seine flows through the city of Paris"
    ]
    words = " ".join(str(i) for i in range(105))
    assert [len(s.split()) for s in strips_of(words, "fixed_num")] == [50, 55]


def test_select_relevant_ranks_strips_and_skips_short_ones() -> None:
    strips = ["Paris capital", "capital of France is Paris", "Lyon is a city in France"]
    found = select_relevant("capital of France?", strips, WordEvaluator(), top_n=2)
    assert found.scores == (-1.0, 2.0, 1.0)
    assert found.text == "capital of France is Paris; Lyon is a city in France"


def test_crag_correct_uses_refined_internal_knowledge() -> None:
    method, generator = crag(FixedRetriever(PASSAGES))
    result = method.answer("q", "popqa", "What is the capital of France?", PASSAGES)
    assert result.baseline is not None and result.baseline["action"] == "correct"
    # Question words: capital, france. Paris passage has both; Lyon only France.
    assert result.baseline["passage_scores"] == {"d1:0": 1.0, "d2:0": 2.0, "d3:0": 0.0}
    knowledge = result.baseline["knowledge"]
    assert knowledge.startswith("Paris: Paris is the capital") and "; Lyon: Lyon" in knowledge
    assert generator.prompts == [
        CRAG_CONFIG.answer_prompt.format(
            question="What is the capital of France?", knowledge=knowledge
        )
    ]
    assert result.final_answer == "Paris"  # The newline is removed.
    assert len(result.passages) == 3


def test_crag_incorrect_searches_our_corpus_for_new_passages() -> None:
    extra = [hit(4, "France", "France has Paris as its capital city."), *PASSAGES]
    retriever = FixedRetriever(extra)
    method, generator = crag(retriever, upper_threshold=9.0, lower_threshold=8.0, external_top_k=2)
    result = method.answer("q", "popqa", "What is the capital of France?", PASSAGES[:1])
    log = result.baseline
    assert log is not None and log["action"] == "incorrect"
    assert retriever.queries == [("capital, France", 2 + 1)]
    assert log["external"]["passages"] == ["d4:0", "d2:0"]  # d1 was already retrieved.
    assert log["knowledge"].startswith("France: France has Paris")
    assert "keywords" in generator.prompts[0]
    assert [h.passage.passage_id for h in result.passages] == ["d1:0", "d4:0", "d2:0"]
    assert result.draft.prompt_tokens == 40  # Keyword rewrite and answer.


def test_crag_ambiguous_combines_both() -> None:
    method, _ = crag(FixedRetriever(PASSAGES), upper_threshold=5.0, lower_threshold=1.0)
    log = method.answer("q", "popqa", "What is the capital of France?", PASSAGES).baseline
    assert log is not None and log["action"] == "ambiguous"
    assert (
        log["knowledge"].startswith("Knowledge1: Paris: ")
        and " [sep] Knowledge2: " in log["knowledge"]
    )


def test_crag_without_external_source_has_empty_external_knowledge() -> None:
    method, generator = crag(
        FixedRetriever(PASSAGES), upper_threshold=9.0, lower_threshold=8.0, external_source="none"
    )
    log = method.answer("q", "popqa", "What is the capital of France?", PASSAGES).baseline
    assert log is not None and log["knowledge"] == "" and log["external"] is None
    assert len(generator.prompts) == 1


def test_evaluator_scores_are_cached(tmp_path: Path) -> None:
    inner = WordEvaluator()
    cached = CachedEvaluator(inner, CRAG_CONFIG, DiskCache(tmp_path))
    first = cached.score("capital of France?", ["Paris capital", "France"])
    again = CachedEvaluator(
        inner, CRAG_CONFIG.model_copy(update={"upper_threshold": 7.0}), DiskCache(tmp_path)
    )
    assert again.score("capital of France?", ["Paris capital", "France"]) == first
    assert inner.calls == 1  # Thresholds are not in the key.


def test_baseline_traces_go_through_the_same_eval() -> None:
    method, _ = self_rag(retrieve=0.9)
    result = method.run("q1", "popqa", "What is the capital of France?")
    record = TraceRecord(
        run_id="r",
        experiment_hash="h",
        tiny_mode=True,
        gold_answers=("Paris",),
        answerable=True,
        result=result,
    )
    (question,) = score_records([record], TINY.eval, None)
    assert question.group == "self_rag"
    assert question.final.correct and question.draft.correct and question.abstained is False
    assert question.cited_sentences == 1.0
    assert question.final_claims is None  # Only the independent verifier scores baselines.


def test_stand_ins_are_rejected_outside_tiny_mode() -> None:
    with pytest.raises(ValueError, match="tiny mode only"):
        load_config("configs/base.yaml", ["baselines.self_rag.add_reflection_tokens=true"])
    with pytest.raises(ValueError, match="stand-in"):
        load_config("configs/base.yaml", ["baselines.crag.evaluator_kind=cross_encoder"])


def test_main_method_never_imports_the_baselines() -> None:
    code = (
        "import sys, grounded_qa.pipeline.runner, grounded_qa.pipeline.policies, "
        "grounded_qa.pipeline.verifier, grounded_qa.pipeline.gate, grounded_qa.eval.report\n"
        "print([m for m in sys.modules if m.startswith('grounded_qa.baselines')])"
    )
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert output.returncode == 0, output.stderr
    assert output.stdout.strip() == "[]"


def test_an_empty_answer_cites_nothing() -> None:
    method, lm = self_rag(retrieve=0.9)
    lm.by_title = {t: candidate("", 0.5, 0.5, 0.5) for t in ("Lyon", "Paris", "Seine")}
    assert method.answer("q1", "popqa", "Q?", PASSAGES).final_answer == ""


def test_rewrite_reply_is_parsed_to_keywords() -> None:
    assert parse_query("query: genre, Escape") == "genre, Escape"
    assert parse_query("\nQuery: Paris, capital\nquestion: next") == "Paris, capital"
    assert parse_query("capital, France</s>") == "capital, France"
    assert parse_query("  \n") == ""
