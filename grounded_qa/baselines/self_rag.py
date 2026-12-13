"""Self-RAG (Asai et al., ICLR 2024), short-form inference.

A port of `call_model_rerank_w_scores_batch` in the official
retrieval_lm/run_short_form.py (AkariAsai/self-rag), run with Hugging Face
transformers instead of vLLM:

1. Retrieval decision (adaptive mode): the probabilities of [Retrieval] and
   [No Retrieval] at the first generated position, compared with a threshold.
2. Without retrieval: generate after "[No Retrieval]".
3. With retrieval: one candidate per passage, generated after
   "[Retrieval]<paragraph>{title}\\n{text}</paragraph>". Each is scored by
       final = exp(mean token log-prob)            (use_seqscore)
             + w_rel * P([Relevant]) at the first position
             + w_sup * (P(Fully) + 0.5 P(Partially)) at the first grounding token
             + w_use * sum(u_i P([Utility:i])), u = (-1, -0.5, 0, 0.5, 1),
   each normalized over its token group, and the best candidate is the answer.

The answer cites the passage it was generated from as [1], the convention of
Self-RAG's own ALCE postprocessing, so citation metrics can be computed.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from grounded_qa.baselines.common import Baseline, baseline_result, clean_answer, combined
from grounded_qa.config import SelfRagConfig
from grounded_qa.pipeline.retriever import Retriever
from grounded_qa.types import Generation, PipelineResult, ScoredPassage
from grounded_qa.utils.cache import DiskCache
from grounded_qa.utils.timing import StageTimer

RETRIEVAL_TOKENS = ("[No Retrieval]", "[Retrieval]", "[Continue to Use Evidence]")
RELEVANCE_TOKENS = ("[Irrelevant]", "[Relevant]")
GROUNDING_TOKENS = ("[Fully supported]", "[Partially supported]", "[No support / Contradictory]")
UTILITY_TOKENS = tuple(f"[Utility:{i}]" for i in range(1, 6))
REFLECTION_TOKENS = RETRIEVAL_TOKENS + RELEVANCE_TOKENS + GROUNDING_TOKENS + UTILITY_TOKENS
MARKUP_TOKENS = ("<paragraph>", "</paragraph>")
UTILITY_VALUES = (-1.0, -0.5, 0.0, 0.5, 1.0)
PROMPT = "### Instruction:\n{instruction}\n\n### Response:\n"  # PROMPT_DICT["prompt_no_input"]
NAMESPACE = "self_rag"


@dataclass(frozen=True)
class Decoded:
    """One greedy generation, with the log-probabilities the scoring reads."""

    text: str  # Special tokens kept, as vLLM returns it with skip_special_tokens=False.
    token_ids: tuple[int, ...]  # Up to and including the end-of-text token.
    token_logprobs: tuple[float, ...]  # Of each generated token.
    reflection: tuple[dict[str, float], ...]  # Per position: log-prob of each reflection token.
    prompt_tokens: int

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Decoded:
        """Rebuild from a cache entry."""
        return cls(
            text=data["text"],
            token_ids=tuple(data["token_ids"]),
            token_logprobs=tuple(data["token_logprobs"]),
            reflection=tuple(dict(step) for step in data["reflection"]),
            prompt_tokens=data["prompt_tokens"],
        )

    def generation(self) -> Generation:
        """Token counts as a `Generation`."""
        return Generation(
            text=self.text,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=len(self.token_ids),
            passages_used=0,
        )


class ReflectionLM(ABC):
    """A Self-RAG model: generates and exposes reflection-token log-probabilities."""

    token_ids: dict[str, int]  # Reflection token -> vocabulary id.

    @abstractmethod
    def generate(self, prompts: Sequence[str], max_new_tokens: int) -> list[Decoded]:
        """Greedy generation for each prompt."""


@dataclass(frozen=True)
class CandidateScore:
    """How Self-RAG scored one passage's candidate answer."""

    relevance: float
    grounding: float
    utility: float
    sequence: float  # exp(mean token log-prob)
    final: float


def retrieval_ratio(first: Mapping[str, float], released: bool) -> float:
    """The quantity compared with the threshold to decide on retrieval.

    released=True follows run_short_form.py, which divides LOG-probabilities:
    log p(Retrieval) / (log p(Retrieval) + log p(No Retrieval)). Both are
    negative, so this ratio grows as [Retrieval] gets LESS likely. False uses the
    probabilities, p(Retrieval) / (p(Retrieval) + p(No Retrieval)), as the paper
    describes the threshold.
    """
    retrieve, skip = first["[Retrieval]"], first["[No Retrieval]"]
    if released:
        return retrieve / (retrieve + skip)
    return math.exp(retrieve) / (math.exp(retrieve) + math.exp(skip))


def group_probabilities(step: Mapping[str, float], tokens: Sequence[str]) -> list[float]:
    """Probabilities of a token group at one position, normalized over the group."""
    probabilities = [math.exp(step[token]) for token in tokens]
    total = sum(probabilities)
    return [p / total for p in probabilities]


def first_position(decoded: Decoded, ids: Sequence[int]) -> int | None:
    """Where the first of these tokens was generated, or None."""
    wanted = set(ids)
    return next((i for i, token in enumerate(decoded.token_ids) if token in wanted), None)


def score_candidate(
    decoded: Decoded, token_ids: Mapping[str, int], config: SelfRagConfig
) -> CandidateScore:
    """Score one candidate exactly as `call_model_rerank_w_scores_batch` does."""
    if not decoded.reflection:
        raise ValueError("a candidate needs at least one generated position")
    relevance = group_probabilities(decoded.reflection[0], RELEVANCE_TOKENS)[1]
    grounding = 0.0
    if config.use_groundness:
        position = first_position(decoded, [token_ids[t] for t in GROUNDING_TOKENS])
        if position is not None:
            full, partial, _ = group_probabilities(decoded.reflection[position], GROUNDING_TOKENS)
            grounding = full + 0.5 * partial
    utility = 0.0
    if config.use_utility:
        position = first_position(decoded, [token_ids[t] for t in UTILITY_TOKENS])
        if position is not None:
            shares = group_probabilities(decoded.reflection[position], UTILITY_TOKENS)
            utility = sum(v * p for v, p in zip(UTILITY_VALUES, shares, strict=True))
    sequence = math.exp(sum(decoded.token_logprobs) / max(len(decoded.token_ids), 1))
    final = config.w_rel * relevance + config.w_sup * grounding + config.w_use * utility
    if config.use_seqscore:
        final += sequence
    return CandidateScore(relevance, grounding, utility, sequence, final)


def evidence_prompt(prompt: str, hit: ScoredPassage) -> str:
    """The prompt with one passage inserted, as run_short_form.py formats it."""
    return f"{prompt}[Retrieval]<paragraph>{hit.passage.title}\n{hit.passage.text}</paragraph>"


class SelfRAG(Baseline):
    """Self-RAG over our retrieved passages."""

    method = "self_rag"

    def __init__(self, config: SelfRagConfig, lm: ReflectionLM, retriever: Retriever) -> None:
        missing = [t for t in REFLECTION_TOKENS if t not in lm.token_ids]
        if missing:
            raise ValueError(f"the Self-RAG model lacks reflection tokens: {missing}")
        self.config = config
        self.lm = lm
        self.retriever = retriever

    def run(self, example_id: str, dataset: str, question: str) -> PipelineResult:
        """Retrieve `ndocs` passages, then answer. They are only used if Self-RAG retrieves."""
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
        """Decide on retrieval, generate the candidates and keep the best one."""
        timer = timer or StageTimer()
        hits_before = self.cache_hits()
        prompt = PROMPT.format(instruction=question)
        calls: list[Generation] = []
        log: dict[str, Any] = {"mode": self.config.mode}
        with timer.stage("generate"):
            retrieve = self.decide(prompt, calls, log) and bool(passages)
            if retrieve:
                candidates = self.lm.generate(
                    [evidence_prompt(prompt, hit) for hit in passages], self.config.max_new_tokens
                )
                calls += [c.generation() for c in candidates]
                scores = [score_candidate(c, self.lm.token_ids, self.config) for c in candidates]
                # sorted(..., reverse=True)[0] in the released code: the first of equals.
                best = max(range(len(scores)), key=lambda i: (scores[i].final, -i))
                answer = clean_answer(candidates[best].text)
                text = f"{answer} [1]" if answer else ""  # Nothing to cite in an empty answer.
                used: list[ScoredPassage] = [passages[best]]
                log |= {
                    "candidates": [
                        {
                            "passage_id": hit.passage.passage_id,
                            "raw": c.text,
                            **asdict(score),
                        }
                        for hit, c, score in zip(passages, candidates, scores, strict=True)
                    ],
                    "selected": passages[best].passage.passage_id,
                }
            else:
                (reply,) = self.lm.generate([prompt + "[No Retrieval]"], self.config.max_new_tokens)
                calls.append(reply.generation())
                text, used = clean_answer(reply.text), []
                log["raw"] = reply.text
        log["retrieved"] = retrieve
        return baseline_result(
            "self_rag",
            example_id,
            dataset,
            question,
            used,
            combined(calls, text, len(used)),
            timer.totals(),
            self.cache_hits() - hits_before,
            log,
        )

    def decide(self, prompt: str, calls: list[Generation], log: dict[str, Any]) -> bool:
        """Whether to retrieve, per `mode`; adaptive mode reads one generated position."""
        if self.config.mode != "adaptive_retrieval":
            return self.config.mode == "always_retrieve"
        # Only the first position is read, so one new token gives the same decision.
        (first,) = self.lm.generate([prompt], 1)
        calls.append(first.generation())
        ratio = retrieval_ratio(first.reflection[0], self.config.retrieval_score == "released")
        log["retrieval_ratio"] = ratio
        return ratio > self.config.threshold

    def cache_hits(self) -> int:
        """Cache hits so far, if the model caches."""
        cache = getattr(self.lm, "cache", None)
        return cache.hits if isinstance(cache, DiskCache) else 0


class HFReflectionLM(ReflectionLM):
    """The released checkpoint with transformers, in 4-bit if configured.

    Log-probabilities come from the raw logits (log-softmax), as vLLM reports them.
    Generations are cached per prompt.
    """

    def __init__(self, config: SelfRagConfig, device: str, cache: DiskCache, seed: int) -> None:
        from transformers import AutoTokenizer  # Slow to import.

        self.config = config
        self.device = device
        self.cache = cache
        self.seed = seed
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_name, revision=config.revision, padding_side="left"
        )
        vocabulary = self.tokenizer.get_vocab()
        missing = [t for t in REFLECTION_TOKENS + MARKUP_TOKENS if t not in vocabulary]
        if missing and not config.add_reflection_tokens:
            raise ValueError(f"{config.model_name} has no reflection tokens {missing}")
        self.resize = bool(missing)
        if missing:
            self.tokenizer.add_special_tokens({"additional_special_tokens": missing})
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.token_ids = {
            t: int(self.tokenizer.convert_tokens_to_ids(t))  # type: ignore[arg-type]
            for t in REFLECTION_TOKENS
        }
        self._model: Any = None

    def generate(self, prompts: Sequence[str], max_new_tokens: int) -> list[Decoded]:
        """Generate, reading and filling the cache; misses run in batches."""
        found: dict[int, Decoded] = {}
        missing = []
        for index, prompt in enumerate(prompts):
            cached = self.cache.get(NAMESPACE, self.key(prompt, max_new_tokens), self.config)
            if cached is None:
                missing.append(index)
            else:
                found[index] = Decoded.from_json(cached)
        size = self.config.batch_size
        for start in range(0, len(missing), size):
            batch = missing[start : start + size]
            for index, decoded in zip(
                batch, self.run_model([prompts[i] for i in batch], max_new_tokens), strict=True
            ):
                key = self.key(prompts[index], max_new_tokens)
                self.cache.put(NAMESPACE, key, self.config, asdict(decoded))
                found[index] = decoded
        return [found[i] for i in range(len(prompts))]

    def key(self, prompt: str, max_new_tokens: int) -> dict[str, Any]:
        """Everything a generation depends on besides the model settings."""
        return {"prompt": prompt, "max_new_tokens": max_new_tokens, "seed": self.seed}

    def run_model(self, prompts: Sequence[str], max_new_tokens: int) -> list[Decoded]:
        """One batched greedy generation with per-position log-probabilities."""
        import torch

        encoded = self.tokenizer(list(prompts), return_tensors="pt", padding=True)
        encoded = encoded.to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                output_logits=True,
                return_dict_in_generate=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        steps = torch.stack(output.logits, dim=1).float().log_softmax(dim=-1).cpu()
        prompt_length = encoded["input_ids"].shape[1]
        stops = set(self.stop_ids())
        ids = [self.token_ids[t] for t in REFLECTION_TOKENS]
        results = []
        for row, prompt_tokens in enumerate(encoded["attention_mask"].sum(dim=1).tolist()):
            generated = output.sequences[row, prompt_length:].tolist()
            end = next((i + 1 for i, t in enumerate(generated) if t in stops), len(generated))
            generated = generated[:end]
            logprobs = steps[row, :end]
            reflection = logprobs[:, ids].tolist()
            results.append(
                Decoded(
                    text=str(self.tokenizer.decode(generated, skip_special_tokens=False)),
                    token_ids=tuple(generated),
                    token_logprobs=tuple(
                        float(logprobs[i, token]) for i, token in enumerate(generated)
                    ),
                    reflection=tuple(
                        dict(zip(REFLECTION_TOKENS, values, strict=True)) for values in reflection
                    ),
                    prompt_tokens=int(prompt_tokens),
                )
            )
        return results

    def stop_ids(self) -> list[int]:
        """The tokens that end a generation."""
        configured = self.model.generation_config.eos_token_id
        found = configured if isinstance(configured, list) else [configured]
        return [i for i in [*found, self.tokenizer.eos_token_id] if i is not None]

    @property
    def model(self) -> Any:
        """The model, loaded on first use."""
        if self._model is None:
            self._model = self.load()
        return self._model

    def load(self) -> Any:
        """Load the checkpoint, adding embeddings for added tokens (stand-ins only)."""
        import torch
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        from grounded_qa.utils.device import gpu_memory_report

        dtype = getattr(torch, self.config.dtype)
        quantization = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            )
            if self.config.load_in_4bit
            else None
        )
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            revision=self.config.revision,
            dtype=dtype,
            device_map={"": self.device},
            quantization_config=quantization,
        )
        if self.resize:
            torch.manual_seed(self.seed)
            model.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)
        gpu_memory_report(f"self-rag {self.config.model_name}")
        return model.eval()
