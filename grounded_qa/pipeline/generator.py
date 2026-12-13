"""Text generation with a small open LLM.

The generator writes text and nothing else. It must never score, verify or rank
answers or claims: that is the job of `verifier.py`, with a different model.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any

from grounded_qa.config import GeneratorConfig
from grounded_qa.types import Claim, Generation, ScoredPassage
from grounded_qa.utils.cache import DiskCache
from grounded_qa.utils.device import gpu_memory_report


class Generator(ABC):
    """Writes answers, with or without evidence, and rewrites single claims."""

    @abstractmethod
    def closed_book(self, question: str) -> Generation:
        """Answer from the model's own knowledge: the no-RAG baseline."""

    @abstractmethod
    def cited_answer(self, question: str, passages: Sequence[ScoredPassage]) -> Generation:
        """Answer from numbered passages, ending every sentence with citations like [1][3]."""

    @abstractmethod
    def rewrite_answer(
        self, question: str, draft: str, passages: Sequence[ScoredPassage]
    ) -> Generation:
        """Review a whole draft and fix any errors: the self-refine baseline.

        The prompt shows only the question, the passages and the draft. No
        verifier signal may go into it.
        """

    @abstractmethod
    def repair(self, question: str, claim: Claim, evidence: Sequence[ScoredPassage]) -> Generation:
        """Rewrite one unsupported claim as one sentence from numbered evidence.

        The reply is raw text: a cited sentence, or NONE when the evidence
        supports no version of the claim. It is only a proposal: the policy parses
        it and sends it through the verifier.
        """


class HFGenerator(Generator):
    """A Hugging Face chat model, optionally loaded in 4-bit with bitsandbytes.

    The tokenizer is loaded at once, because cache keys are built from the exact
    chat prompt. The model itself is only loaded on the first cache miss.
    """

    def __init__(self, config: GeneratorConfig, device: str, cache: DiskCache, seed: int) -> None:
        from transformers import AutoTokenizer  # Slow to import.

        self.config = config
        self.device = device
        self.cache = cache
        self.seed = seed
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        self._model: Any = None

    def closed_book(self, question: str) -> Generation:
        prompt = self.chat(self.config.closed_book_prompt.format(question=question))
        return self._generate(prompt, passages_used=0)

    def cited_answer(self, question: str, passages: Sequence[ScoredPassage]) -> Generation:
        def render(kept: Sequence[ScoredPassage]) -> str:
            return self.cited_prompt(question, kept)

        kept = fit_passages(passages, render, self.count_tokens, self.config.max_input_tokens)
        return self._generate(render(kept), passages_used=len(kept))

    def cited_prompt(self, question: str, passages: Sequence[ScoredPassage]) -> str:
        """The chat prompt of a cited answer from exactly these passages."""
        prompt = self.config.cited_answer_prompt.format(
            question=question, evidence=format_evidence(passages)
        )
        return self.chat(prompt)

    def rewrite_answer(
        self, question: str, draft: str, passages: Sequence[ScoredPassage]
    ) -> Generation:
        def render(kept: Sequence[ScoredPassage]) -> str:
            prompt = self.config.rewrite_prompt.format(
                question=question, evidence=format_evidence(kept), draft=draft
            )
            return self.chat(prompt)

        kept = fit_passages(passages, render, self.count_tokens, self.config.max_input_tokens)
        return self._generate(render(kept), passages_used=len(kept))

    def repair(self, question: str, claim: Claim, evidence: Sequence[ScoredPassage]) -> Generation:
        def render(kept: Sequence[ScoredPassage]) -> str:
            prompt = self.config.repair_prompt.format(
                question=question, evidence=format_evidence(kept), claim=claim.text
            )
            return self.chat(prompt)

        # Dropping passages from the end keeps the numbering of the others.
        kept = fit_passages(evidence, render, self.count_tokens, self.config.max_input_tokens)
        return self._generate(render(kept), passages_used=len(kept))

    def instructed(self, prompt: str, max_new_tokens: int) -> Generation:
        """Reply to a prompt written elsewhere (an external baseline's), as a chat turn."""
        return self._generate(self.chat(prompt), passages_used=0, max_new_tokens=max_new_tokens)

    def chat(self, prompt: str) -> str:
        """Wrap a prompt in the model's chat template, ready for the reply."""
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return str(text)

    def count_tokens(self, text: str) -> int:
        """Count the tokens of a fully rendered prompt."""
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def _generate(
        self, prompt: str, passages_used: int, max_new_tokens: int | None = None
    ) -> Generation:
        sampling = self.config.temperature > 0
        inputs: dict[str, Any] = {"prompt": prompt, "seed": self.seed if sampling else None}
        if max_new_tokens is not None:  # Only then, so older cache entries stay valid.
            inputs["max_new_tokens"] = max_new_tokens
        result = self.cache.get_or_compute(
            "generate", inputs, self.config, lambda: self._run_model(prompt, max_new_tokens)
        )
        return Generation.model_validate({**result, "passages_used": passages_used})

    def _run_model(self, prompt: str, max_new_tokens: int | None = None) -> dict[str, Any]:
        """Generate a reply. Returns text and token counts."""
        import torch

        encoded = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        encoded = encoded.to(self.model.device)
        sampling = self.config.temperature > 0
        if sampling:
            torch.manual_seed(self.seed)
        with torch.inference_mode():
            output = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens or self.config.max_new_tokens,
                do_sample=sampling,
                temperature=self.config.temperature if sampling else None,
                top_p=self.config.top_p if sampling else None,
                top_k=None,  # Clear the model's own top-k, which would apply otherwise.
                repetition_penalty=self.config.repetition_penalty,
                pad_token_id=pad_token_id(self.tokenizer),
            )
        prompt_length = encoded["input_ids"].shape[1]
        new_tokens = output[0, prompt_length:]
        return {
            "text": str(self.tokenizer.decode(new_tokens, skip_special_tokens=True)).strip(),
            "prompt_tokens": prompt_length,
            "completion_tokens": len(new_tokens),
        }

    @property
    def model(self) -> Any:
        """The model, loaded on first use."""
        if self._model is None:
            self._model = load_model(self.config, self.device)
        return self._model


def load_model(config: GeneratorConfig, device: str) -> Any:
    """Load the causal LM on one device, in 4-bit if configured."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    dtype = getattr(torch, config.dtype)
    quantization = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        if config.load_in_4bit
        else None
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        dtype=dtype,
        device_map={"": device},
        quantization_config=quantization,
    )
    gpu_memory_report(f"generator {config.model_name}")
    return model.eval()


def pad_token_id(tokenizer: Any) -> int:
    """Return the padding token, falling back to the end-of-text token."""
    return tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id


def format_evidence(passages: Sequence[ScoredPassage]) -> str:
    """Number passages from [1], in the form the prompts and citations use."""
    return "\n\n".join(
        f"[{number}] {hit.passage.title}\n{hit.passage.text}"
        for number, hit in enumerate(passages, start=1)
    )


def fit_passages(
    passages: Sequence[ScoredPassage],
    render: Callable[[Sequence[ScoredPassage]], str],
    count_tokens: Callable[[str], int],
    limit: int,
) -> list[ScoredPassage]:
    """Drop the lowest-ranked passages until the prompt fits in `limit` tokens.

    Whole passages are dropped, never part of one or of the question.
    """
    kept = list(passages)
    while count_tokens(render(kept)) > limit:
        if not kept:
            raise ValueError(f"the prompt is over {limit} tokens even without passages")
        kept.pop()
    return kept
