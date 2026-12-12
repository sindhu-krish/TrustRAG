"""The model's own confidence in its draft: a BASELINE gate signal, never the method.

Gating on the generator's token probabilities is the generator judging itself,
which the main method must never do. It is here only to compare the verifier-based
gate with it. `grounded_qa.pipeline.runner` imports this module only when
`gate.record_model_confidence` is on.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from grounded_qa.pipeline.gate import DraftScorer
from grounded_qa.pipeline.generator import HFGenerator
from grounded_qa.types import Generation, ScoredPassage
from grounded_qa.utils.cache import DiskCache


class HFDraftScorer(DraftScorer):
    """Mean log-probability of the draft under the generator that wrote it.

    The draft's text is scored teacher-forced after its exact prompt, in one forward
    pass with the generator's own model. Re-tokenizing the decoded text can differ
    slightly from the generated tokens; for greedy decoding without repetition
    penalty the scores are otherwise those of generation.
    """

    def __init__(self, generator: HFGenerator, cache: DiskCache) -> None:
        self.generator = generator
        self.cache = cache

    def mean_logprob(
        self, question: str, passages: Sequence[ScoredPassage], draft: Generation
    ) -> float:
        prompt = self.generator.cited_prompt(question, passages[: draft.passages_used])
        inputs = {"prompt": prompt, "text": draft.text}
        value = self.cache.get_or_compute(
            "draft_logprob",
            inputs,
            self.generator.config,
            lambda: score_text(self.generator, prompt, draft.text),
        )
        return float(value)


def score_text(generator: HFGenerator, prompt: str, text: str) -> float:
    """The mean log-probability of `text`'s tokens after `prompt`."""
    import torch

    tokenizer: Any = generator.tokenizer
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    text_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if not text_ids:
        raise ValueError("an empty draft has no token probabilities")
    model = generator.model
    ids = torch.tensor([prompt_ids + text_ids], device=model.device)
    with torch.inference_mode():
        logits = model(input_ids=ids).logits[0].float()
    # The token at position i is predicted by the logits at position i - 1.
    predicted = torch.log_softmax(logits[len(prompt_ids) - 1 : -1], dim=-1)
    targets = ids[0, len(prompt_ids) :]
    return float(predicted.gather(1, targets[:, None]).mean())
