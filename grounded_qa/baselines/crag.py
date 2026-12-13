"""CRAG (Yan et al., 2024): Corrective Retrieval Augmented Generation.

A port of the official scripts (HuskyInSalt/CRAG): CRAG_Inference.py,
internal_knowledge_preparation.py, external_knowledge_preparation.py and
combined_knowledge_preparation.py.

1. The retrieval evaluator scores every (question, passage) pair: the logit of a
   T5-large fine-tuned as a one-label classifier on "question [SEP] passage".
2. Action (`process_flag`): Correct if some passage scores >= upper threshold,
   else Ambiguous if some passage scores >= lower threshold, else Incorrect.
3. Knowledge:
   - Correct: internal knowledge. Passages are decomposed into strips, the
     evaluator scores each strip against the question, and the top ones are
     joined with "; " (`select_relevants`).
   - Incorrect: external knowledge. The paper rewrites the question into keywords
     with ChatGPT and searches the web; here the generator rewrites it with the
     same few-shot prompt and OUR retriever searches our corpus for passages the
     first retrieval did not return. Their strips are filtered the same way.
   - Ambiguous: "Knowledge1: {internal} [sep] Knowledge2: {external}".
4. The generator answers from the knowledge with CRAG's PopQA prompt.

The released code prepares all three kinds of knowledge for every question
offline; this computes only what the action uses, which gives the same answers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from grounded_qa.baselines.common import Baseline, baseline_result, clean_answer, combined
from grounded_qa.config import CragConfig
from grounded_qa.pipeline.retriever import Retriever
from grounded_qa.types import Generation, PipelineResult, ScoredPassage
from grounded_qa.utils.cache import DiskCache
from grounded_qa.utils.timing import StageTimer

Action = Literal["correct", "ambiguous", "incorrect"]
NAMESPACE = "crag_evaluator"
UNSCORED = -1.0  # select_relevants' score for strips under four words.


class Evaluator(ABC):
    """CRAG's retrieval evaluator: higher means the text is more relevant."""

    @abstractmethod
    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """One score per text."""


class TextGenerator(Protocol):
    """What CRAG needs from a generator: a reply to a prompt written elsewhere."""

    def instructed(self, prompt: str, max_new_tokens: int) -> Generation:
        """Reply to `prompt`."""
        ...


def action_for(scores: Sequence[float], upper: float, lower: float) -> Action:
    """`process_flag`: the best flag over the question's passages."""
    if any(score >= upper for score in scores):
        return "correct"
    if any(score >= lower for score in scores):
        return "ambiguous"
    return "incorrect"


def strips_of(passage: str, mode: str) -> list[str]:
    """`extract_strips_from_psg`, unchanged."""
    if mode == "selection":
        return [passage]
    if mode == "fixed_num":
        window, final, buffer = 50, [], []
        for word in passage.split(" "):
            buffer.append(word)
            if len(buffer) == window:
                final.append(" ".join(buffer))
                buffer = []
        if buffer:
            if len(buffer) < 10 and final:
                final[-1] += " " + " ".join(buffer)
            else:
                final.append(" ".join(buffer))
        return final
    pieces: list[str] = []
    for part in passage.split("?"):
        pieces += part.split(". ")
    strips: list[str] = []
    for piece in pieces:
        if piece in strips:
            continue
        if not strips or len(piece.split()) > 5:
            strips.append(piece)
        else:
            strips[-1] += piece
    concatenated, buffer = [], []
    for strip in strips:
        buffer.append(strip)
        if len(buffer) == 3:
            concatenated.append(" ".join(buffer))
            buffer = []
    if buffer:
        concatenated.append(" ".join(buffer))
    return concatenated


@dataclass(frozen=True)
class Selection:
    """The strips kept for one kind of knowledge."""

    text: str  # The kept strips joined with "; ", newlines removed.
    kept: tuple[str, ...]
    scores: tuple[float, ...]  # Of every strip, in strip order.


def select_relevant(
    query: str, strips: Sequence[str], evaluator: Evaluator, top_n: int
) -> Selection:
    """`select_relevants`: the top strips by evaluator score; short ones score -1."""
    scorable = [i for i, strip in enumerate(strips) if len(strip.split()) >= 4]
    found = evaluator.score(query, [strips[i] for i in scorable]) if scorable else []
    scores = [UNSCORED] * len(strips)
    for i, score in zip(scorable, found, strict=True):
        scores[i] = score
    order = sorted(range(len(strips)), key=lambda i: scores[i], reverse=True)  # Stable.
    kept = tuple(strips[i] for i in order[:top_n])
    return Selection("; ".join(kept).replace("\n", " "), kept, tuple(scores))


def parse_query(reply: str) -> str:
    """The keywords of a rewrite reply: its first non-empty line, without a "query:" label.

    The few-shot prompt ends in "query: ", which a completion model continues and a
    chat model tends to repeat.
    """
    line = next((ln.strip() for ln in clean_answer_lines(reply) if ln.strip()), "")
    if line.lower().startswith("query:"):
        line = line[len("query:") :].strip()
    return line


def clean_answer_lines(reply: str) -> list[str]:
    """The reply's lines with control tokens removed."""
    return [clean_answer(line) for line in reply.splitlines()]


def render(hit: ScoredPassage) -> str:
    """A passage as one text: "title: text", as the web pages' strips are written."""
    return f"{hit.passage.title}: {hit.passage.text}"


class CRAG(Baseline):
    """CRAG with our retriever and our generator."""

    method = "crag"

    def __init__(
        self,
        config: CragConfig,
        evaluator: Evaluator,
        generator: TextGenerator,
        retriever: Retriever,
        cache: DiskCache,
    ) -> None:
        self.config = config
        self.evaluator = evaluator
        self.generator = generator
        self.retriever = retriever
        self.cache = cache

    def run(self, example_id: str, dataset: str, question: str) -> PipelineResult:
        """Retrieve `ndocs` passages, then evaluate, correct and answer."""
        timer = StageTimer()
        with timer.stage("retrieve"):
            passages = self.retriever.retrieve(question, self.config.ndocs)
        return self.answer(example_id, dataset, question, passages, timer)

    def answer(
        self,
        example_id: str,
        dataset: str,
        question: str,
        passages: Sequence[ScoredPassage],
        timer: StageTimer | None = None,
    ) -> PipelineResult:
        """Evaluate the passages, build the action's knowledge and generate."""
        timer = timer or StageTimer()
        hits_before = self.cache.hits
        config = self.config
        with timer.stage("evaluate"):
            scores = self.evaluator.score(question, [render(hit) for hit in passages])
        action = action_for(scores, config.upper_threshold, config.lower_threshold)
        log: dict[str, Any] = {
            "action": action,
            "passage_scores": {
                hit.passage.passage_id: score for hit, score in zip(passages, scores, strict=True)
            },
        }
        calls: list[Generation] = []
        used = list(passages)
        internal = external = ""
        if action in ("correct", "ambiguous"):
            with timer.stage("refine"):
                strips = [
                    s for hit in passages for s in strips_of(render(hit), config.decompose_mode)
                ]
                selected = select_relevant(question, strips, self.evaluator, config.internal_top_n)
            internal = selected.text
            log["internal"] = {"kept": list(selected.kept), "strip_scores": list(selected.scores)}
        if action in ("incorrect", "ambiguous"):
            with timer.stage("search"):
                external, added = self.external(question, passages, calls, log)
            used += added
        knowledge = {
            "correct": internal,
            "incorrect": external,
            "ambiguous": f"Knowledge1: {internal} [sep] Knowledge2: {external}",
        }[action]
        log["knowledge"] = knowledge
        with timer.stage("generate"):
            reply = self.generator.instructed(
                config.answer_prompt.format(question=question, knowledge=knowledge),
                config.max_new_tokens,
            )
        calls.append(reply)
        log["raw"] = reply.text
        return baseline_result(
            "crag",
            example_id,
            dataset,
            question,
            used,
            combined(calls, clean_answer(reply.text), len(used)),
            timer.totals(),
            self.cache.hits - hits_before,
            log,
        )

    def external(
        self,
        question: str,
        passages: Sequence[ScoredPassage],
        calls: list[Generation],
        log: dict[str, Any],
    ) -> tuple[str, list[ScoredPassage]]:
        """External knowledge from our corpus in place of the web, and its passages."""
        config = self.config
        if config.external_source == "none":
            log["external"] = None
            return "", []
        rewrite = self.generator.instructed(
            config.keyword_prompt.format(question=question), config.max_new_tokens
        )
        calls.append(rewrite)
        query = parse_query(rewrite.text) or question
        seen = {hit.passage.passage_id for hit in passages}
        found = self.retriever.retrieve(query, config.external_top_k + len(seen))
        added = [hit for hit in found if hit.passage.passage_id not in seen][
            : config.external_top_k
        ]
        selected = select_relevant(
            question, [render(hit) for hit in added], self.evaluator, config.external_top_n
        )
        log["external"] = {
            "query": query,
            "passages": [hit.passage.passage_id for hit in added],
            "kept": list(selected.kept),
            "strip_scores": list(selected.scores),
        }
        return selected.text, added


class CachedEvaluator(Evaluator):
    """Caches the scores of another evaluator per (query, text)."""

    def __init__(self, inner: Evaluator, config: CragConfig, cache: DiskCache) -> None:
        self.inner = inner
        self.config = config
        self.cache = cache

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Scores, computing only the misses."""
        settings = self.config.model_copy(
            update={"upper_threshold": 0.0, "lower_threshold": 0.0}
        )  # The thresholds do not change a score, so they are not in the key.
        found: dict[int, float] = {}
        for index, text in enumerate(texts):
            cached = self.cache.get(NAMESPACE, {"query": query, "text": text}, settings)
            if cached is not None:
                found[index] = float(cached)
        missing = [i for i in range(len(texts)) if i not in found]
        if missing:
            for index, score in zip(
                missing, self.inner.score(query, [texts[i] for i in missing]), strict=True
            ):
                key = {"query": query, "text": texts[index]}
                found[index] = float(self.cache.put(NAMESPACE, key, settings, score))
        return [found[i] for i in range(len(texts))]


class T5Evaluator(Evaluator):
    """The released evaluator: T5ForSequenceClassification with one label."""

    def __init__(self, config: CragConfig, device: str) -> None:
        import torch
        from transformers import T5ForSequenceClassification, T5Tokenizer

        from grounded_qa.utils.device import gpu_memory_report

        self.config = config
        self.device = device
        self.tokenizer = T5Tokenizer.from_pretrained(config.evaluator_path)
        model: Any = T5ForSequenceClassification.from_pretrained(
            config.evaluator_path, num_labels=1, dtype=torch.float32
        )
        self.model = model.to(device).eval()
        gpu_memory_report(f"crag evaluator {config.evaluator_path}")

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Logits for "query [SEP] text", truncated to `evaluator_max_tokens`."""
        import torch

        scores: list[float] = []
        size = self.config.evaluator_batch_size
        for start in range(0, len(texts), size):
            batch = [f"{query} [SEP] {text}" for text in texts[start : start + size]]
            encoded = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.config.evaluator_max_tokens,
            ).to(self.device)
            with torch.inference_mode():
                logits = self.model(**encoded).logits
            scores += logits[:, 0].float().cpu().tolist()
        return scores


class CrossEncoderEvaluator(Evaluator):
    """A stand-in for tiny mode: an MS MARCO cross-encoder's relevance logits."""

    def __init__(self, config: CragConfig, device: str) -> None:
        from grounded_qa.pipeline.retriever import load_reranker

        self.scorer = load_reranker(
            config.evaluator_path, device, config.evaluator_batch_size, config.evaluator_max_tokens
        )

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Relevance logits."""
        return [float(s) for s in self.scorer(query, texts)]


def build_evaluator(config: CragConfig, device: str, cache: DiskCache) -> Evaluator:
    """The configured evaluator, with cached scores."""
    inner: Evaluator = (
        T5Evaluator(config, device)
        if config.evaluator_kind == "t5"
        else CrossEncoderEvaluator(config, device)
    )
    return CachedEvaluator(inner, config, cache)
