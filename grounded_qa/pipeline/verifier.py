"""External claim verification.

Verifiers are separate models trained for fact checking or NLI. The generator LLM
is never used here: `Config` rejects a verifier that is the generator, and the LLM
judge ablation lives in `grounded_qa.ablations`, which the main method never imports.

Every verifier scores (premise, claim) pairs, where the premise is a passage or a
chunk of one. Around that, all verifiers work the same way:

1. Choose passages by `scope`: the cited ones, or all of them with the cited first.
2. Split passages longer than `chunk_tokens` at sentence ends. The passage title
   goes in front of every chunk, as it did in the generator's prompt.
3. Look up each (chunk, claim) score in the cache, and score the misses in batches
   of `batch_size`, sorted by length so that a batch needs little padding.
4. A passage scores as its best chunk and a claim as its best passage. Ties go to
   the earlier passage, so a cited passage beats an uncited one.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict
from tqdm import tqdm

from grounded_qa.config import Config, VerifierConfig
from grounded_qa.pipeline.splitter import regex_sentences
from grounded_qa.types import Claim, Passage, PassageScore, SupportLabel, VerificationResult
from grounded_qa.utils.cache import DiskCache
from grounded_qa.utils.device import gpu_memory_report, resolve_device

NAMESPACE = "verify"
Pair = tuple[str, str]  # (premise, claim)

# MiniCheck-Flan-T5 reads its label from one decoder step: the logits of these two
# vocabulary entries, as in the official code (minicheck/inference.py).
T5_LABEL_IDS = (3, 209)  # (unsupported, supported)
T5_LABEL_TOKENS = ("▁", "▁1")
MINICHECK_ENCODERS = ("roberta", "deberta-v2")


class ScoringSettings(BaseModel):
    """The settings that decide a pair's score, and therefore its cache key.

    The threshold, scope and batch size are left out: they change decisions, not
    scores, so changing them reuses every cached score.
    """

    model_config = ConfigDict(frozen=True)

    kind: str
    model_name: str
    dtype: str
    max_input_tokens: int
    judge_prompt: str | None


class Verifier(ABC):
    """Scores how well passages support claims. Subclasses only score pairs."""

    def __init__(self, config: VerifierConfig, cache: DiskCache) -> None:
        self.config = config
        self.cache = cache
        self.settings = ScoringSettings(
            kind=config.kind,
            model_name=config.model_name,
            dtype=config.dtype,
            max_input_tokens=config.max_input_tokens,
            judge_prompt=config.judge_prompt if config.kind == "llm_judge" else None,
        )

    @property
    def name(self) -> str:
        """The verifier as traces record it."""
        return f"{self.config.kind}:{self.config.model_name}"

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count the tokens of `text` without special tokens."""

    @abstractmethod
    def score_pairs(self, pairs: Sequence[Pair]) -> list[float]:
        """Return, for each pair, the probability in [0, 1] that the premise supports
        the claim. Called with at most `batch_size` pairs."""

    def verify(self, claim: Claim, passages: Sequence[Passage]) -> VerificationResult:
        """Judge one claim. Use `verify_batch` for several: it batches across claims."""
        return self.verify_batch([claim], passages)[0]

    def verify_batch(
        self, claims: Sequence[Claim], passages: Sequence[Passage]
    ) -> list[VerificationResult]:
        """Judge each claim against `passages`, in order.

        A claim with nothing to check (no passages, or no valid citations with
        scope `cited`) scores 0 and is unsupported.
        """
        return self.verify_groups([(claims, passages)])[0]

    def verify_groups(
        self, groups: Sequence[tuple[Sequence[Claim], Sequence[Passage]]]
    ) -> list[list[VerificationResult]]:
        """Judge several (claims, passages) groups, with model batches across groups.

        Each group is judged as `verify_batch` would judge it. Passage ids need to
        be distinct only within a group.
        """
        plans: list[list[tuple[Claim, list[Passage]]]] = []
        for claims, passages in groups:
            ids = [passage.passage_id for passage in passages]
            if len(set(ids)) != len(ids):
                raise ValueError("passages must have distinct ids")
            plans.append([(claim, self.select(claim, passages)) for claim in claims])
        chunks: dict[str, list[str]] = {}
        for plan in plans:
            for _, selected in plan:
                for passage in selected:
                    if passage.text not in chunks:
                        chunks[passage.text] = self.chunk(passage.text)
        pairs = dict.fromkeys(
            (premise(passage, chunk), claim.text)
            for plan in plans
            for claim, selected in plan
            for passage in selected
            for chunk in chunks[passage.text]
        )
        scores = self.score_all(list(pairs))
        return [
            [self.decide(claim, selected, chunks, scores) for claim, selected in plan]
            for plan in plans
        ]

    def select(self, claim: Claim, passages: Sequence[Passage]) -> list[Passage]:
        """Return the passages to check, cited ones first in the order they are cited."""
        by_id = {passage.passage_id: passage for passage in passages}
        cited = [by_id[i] for i in claim.cited_passage_ids if i in by_id]
        if self.config.scope == "cited":
            return cited
        cited_ids = {passage.passage_id for passage in cited}
        return [*cited, *(p for p in passages if p.passage_id not in cited_ids)]

    def chunk(self, text: str) -> list[str]:
        """Split text longer than `chunk_tokens` into runs of whole sentences.

        Line breaks also end sentences. A sentence longer than `chunk_tokens`, such
        as a JSON record, is cut into runs of whole words first.
        """
        limit = self.config.chunk_tokens
        if self.count_tokens(text) <= limit:
            return [text]
        chunks: list[str] = []
        current: list[str] = []
        size = 0
        for sentence in self.units(text):
            length = self.count_tokens(sentence)
            if current and size + length > limit:
                chunks.append(" ".join(current))
                current, size = [], 0
            current.append(sentence)
            size += length
        if current:
            chunks.append(" ".join(current))
        return chunks

    def units(self, text: str) -> list[str]:
        """Sentences of every line, with sentences over `chunk_tokens` cut into words."""
        limit = self.config.chunk_tokens
        units: list[str] = []
        for line in text.splitlines():
            for start, end in regex_sentences(line):
                sentence = line[start:end]
                if self.count_tokens(sentence) <= limit:
                    units.append(sentence)
                    continue
                # Word counts add up to about the count of the joined words.
                window: list[str] = []
                size = 0
                for word in sentence.split():
                    length = self.count_tokens(word)
                    if window and size + length > limit:
                        units.append(" ".join(window))
                        window, size = [], 0
                    window.append(word)
                    size += length
                if window:
                    units.append(" ".join(window))
        return units

    def score_all(self, pairs: Sequence[Pair]) -> dict[Pair, float]:
        """Score pairs, reading and filling the cache, in length-sorted batches."""
        scores: dict[Pair, float] = {}
        missing: list[Pair] = []
        for pair in pairs:
            cached = self.cache.get(NAMESPACE, pair_inputs(pair), self.settings)
            if cached is None:
                missing.append(pair)
            else:
                scores[pair] = float(cached)
        missing.sort(key=lambda pair: len(pair[0]) + len(pair[1]))
        size = self.config.batch_size
        steps = range(0, len(missing), size)
        for start in tqdm(steps, desc=self.name, unit="batch", disable=len(steps) < 10):
            batch = missing[start : start + size]
            for pair, score in zip(batch, self.score_pairs(batch), strict=True):
                if not (math.isfinite(score) and 0 <= score <= 1):
                    raise ValueError(f"{self.name} returned the score {score}, outside [0, 1]")
                scores[pair] = float(
                    self.cache.put(NAMESPACE, pair_inputs(pair), self.settings, score)
                )
        return scores

    def decide(
        self,
        claim: Claim,
        selected: Sequence[Passage],
        chunks: dict[str, list[str]],
        scores: dict[Pair, float],
    ) -> VerificationResult:
        """Aggregate chunk scores into passage scores, and those into a decision."""
        cited = set(claim.cited_passage_ids)
        passage_scores: list[PassageScore] = []
        best: tuple[float, Passage, str] | None = None
        for passage in selected:
            parts = chunks[passage.text]
            score, span = max(
                ((scores[(premise(passage, chunk), claim.text)], chunk) for chunk in parts),
                key=lambda scored: scored[0],
            )
            passage_scores.append(
                PassageScore(
                    passage_id=passage.passage_id, score=score, cited=passage.passage_id in cited
                )
            )
            if best is None or score > best[0]:
                best = (score, passage, span)
        score = best[0] if best else 0.0
        split = best is not None and len(chunks[best[1].text]) > 1
        return VerificationResult(
            claim=claim,
            score=score,
            label=SupportLabel.SUPPORTED
            if score >= self.config.support_threshold
            else SupportLabel.UNSUPPORTED,
            threshold=self.config.support_threshold,
            best_passage_id=best[1].passage_id if best else None,
            evidence_span=best[2] if best and split else None,
            scope=self.config.scope,
            verifier=self.name,
            passage_scores=tuple(passage_scores),
        )


class HFVerifier(Verifier):
    """A verifier backed by a Hugging Face model. The model loads on first use, so
    a run that only reads the cache never loads it."""

    def __init__(self, config: VerifierConfig, cache: DiskCache, device: str) -> None:
        super().__init__(config, cache)
        from transformers import AutoConfig, AutoTokenizer

        self.device = device
        self.model_config = AutoConfig.from_pretrained(config.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        limit = positional_limit(self.model_config)
        if limit is not None and config.max_input_tokens > limit:
            raise ValueError(
                f"verifier.max_input_tokens is {config.max_input_tokens}, but "
                f"{config.model_name} reads at most {limit} tokens"
            )
        self._model: Any = None

    @property
    def model(self) -> Any:
        """The model, loaded on first use."""
        if self._model is None:
            self._model = self.load_model().eval()
            gpu_memory_report(f"verifier {self.config.model_name}")
        return self._model

    @abstractmethod
    def load_model(self) -> Any:
        """Load the model on `self.device` with the configured dtype."""

    def count_tokens(self, text: str) -> int:
        # verbose=False: counting a long context is fine; only model inputs must fit.
        return len(self.tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"])

    def truncate(self, text: str, max_tokens: int) -> str:
        """Cut text to at most `max_tokens` tokens."""
        if max_tokens < 1:
            raise ValueError("the claim leaves no room for evidence: raise max_input_tokens")
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return text if len(ids) <= max_tokens else str(self.tokenizer.decode(ids[:max_tokens]))

    def dtype(self) -> Any:
        """The configured torch dtype."""
        import torch

        return getattr(torch, self.config.dtype)


class MiniCheckVerifier(HFVerifier):
    """MiniCheck (Tang, Laban and Durrett, EMNLP 2024), the main method's verifier.

    A reimplementation of the official inference code (github.com/Liyan06/MiniCheck,
    commit b58b9fa), so that no extra package is needed. It supports the three
    checkpoints that run with transformers: lytang/MiniCheck-Flan-T5-Large,
    lytang/MiniCheck-RoBERTa-Large and lytang/MiniCheck-DeBERTa-v3-Large. The input
    is the premise, the tokenizer's end token, and the claim, with "predict: " in
    front for Flan-T5. The score is the probability of the "supported" label.

    Unlike the official code, chunks are measured in tokens for all three models
    (it uses 500 words for Flan-T5), and the premise is truncated instead of the
    claim when the input is too long.
    """

    def __init__(self, config: VerifierConfig, cache: DiskCache, device: str) -> None:
        super().__init__(config, cache, device)
        self.seq2seq = bool(getattr(self.model_config, "is_encoder_decoder", False))
        if self.seq2seq:
            tokens = tuple(self.tokenizer.convert_ids_to_tokens(list(T5_LABEL_IDS)))
            if tokens != T5_LABEL_TOKENS:
                raise ValueError(
                    f"{config.model_name} is not a MiniCheck-Flan-T5 checkpoint: its label "
                    f"tokens are {tokens}, expected {T5_LABEL_TOKENS}"
                )
        elif self.model_config.model_type not in MINICHECK_ENCODERS:
            raise ValueError(
                f"{config.model_name} ({self.model_config.model_type}) is not a supported "
                "MiniCheck model. Bespoke-MiniCheck-7B needs vLLM, which is not supported."
            )
        self.prefix = "predict: " if self.seq2seq else ""

    def load_model(self) -> Any:
        from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification

        loader = AutoModelForSeq2SeqLM if self.seq2seq else AutoModelForSequenceClassification
        return loader.from_pretrained(
            self.config.model_name, dtype=self.dtype(), device_map={"": self.device}
        )

    def score_pairs(self, pairs: Sequence[Pair]) -> list[float]:
        import torch

        texts = [self.render(premise, claim) for premise, claim in pairs]
        encoded = self.tokenizer(
            texts,
            max_length=self.config.max_input_tokens,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            if self.seq2seq:
                start = torch.full(
                    (len(texts), 1),
                    self.model.config.decoder_start_token_id,
                    dtype=torch.long,
                    device=self.device,
                )
                logits = self.model(**encoded, decoder_input_ids=start).logits[:, 0, :]
                logits = logits[:, list(T5_LABEL_IDS)]
            else:
                logits = self.model(**encoded).logits
            probabilities = torch.softmax(logits.float(), dim=-1)[:, 1]
        return [float(p) for p in probabilities.cpu()]

    def render(self, premise_text: str, claim: str) -> str:
        """Build MiniCheck's input, cutting the premise so that the claim fits."""
        end = self.tokenizer.eos_token
        room = self.config.max_input_tokens - self.count_tokens(self.prefix + end + claim) - 2
        return f"{self.prefix}{self.truncate(premise_text, room)}{end}{claim}"


class NLIVerifier(HFVerifier):
    """An NLI cross-encoder, the ablation verifier. The score is the probability of
    entailment, with the premise as the first text and the claim as the second."""

    def __init__(self, config: VerifierConfig, cache: DiskCache, device: str) -> None:
        super().__init__(config, cache, device)
        self.entailment = entailment_index(self.model_config.id2label)

    def load_model(self) -> Any:
        from transformers import AutoModelForSequenceClassification

        return AutoModelForSequenceClassification.from_pretrained(
            self.config.model_name, dtype=self.dtype(), device_map={"": self.device}
        )

    def score_pairs(self, pairs: Sequence[Pair]) -> list[float]:
        import torch

        encoded = self.tokenizer(
            [premise for premise, _ in pairs],
            [claim for _, claim in pairs],
            max_length=self.config.max_input_tokens,
            truncation="only_first",
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            logits = self.model(**encoded).logits
        probabilities = torch.softmax(logits.float(), dim=-1)[:, self.entailment]
        return [float(p) for p in probabilities.cpu()]


def build_verifier(config: Config, cache: DiskCache) -> Verifier:
    """Create the configured verifier on the verifier device."""
    device = resolve_device(config.runtime.verifier_device or config.runtime.device)
    settings = config.verifier
    if settings.kind == "minicheck":
        return MiniCheckVerifier(settings, cache, device)
    if settings.kind == "nli":
        return NLIVerifier(settings, cache, device)
    # Imported only here: the main method never depends on the ablation.
    from grounded_qa.ablations.llm_judge import LLMJudgeVerifier

    return LLMJudgeVerifier(settings, cache, device, config.generator.model_name)


def premise(passage: Passage, chunk: str) -> str:
    """The text a claim is checked against: the passage title, then the chunk."""
    return f"{passage.title}\n{chunk}" if passage.title else chunk


def pair_inputs(pair: Pair) -> dict[str, str]:
    """The cache inputs of one pair."""
    return {"premise": pair[0], "claim": pair[1]}


def entailment_index(id2label: dict[int, str]) -> int:
    """Find the entailment label. NLI models order their labels differently."""
    found = [index for index, label in id2label.items() if "entail" in label.lower()]
    if len(found) != 1:
        raise ValueError(f"cannot find one entailment label in {id2label}")
    return int(found[0])


def positional_limit(model_config: Any) -> int | None:
    """Return the most tokens a model can read, or None if it has no fixed limit.

    Models with relative positions (T5, DeBERTa-v3) have none. RoBERTa reserves
    two of its position embeddings.
    """
    if getattr(model_config, "is_encoder_decoder", False):
        return None
    if not getattr(model_config, "position_biased_input", True):
        return None
    limit = getattr(model_config, "max_position_embeddings", None)
    if limit is None:
        return None
    return int(limit) - (2 if model_config.model_type == "roberta" else 0)
