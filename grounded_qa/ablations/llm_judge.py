"""ABLATION ONLY: an LLM judge as the verifier. This is NOT the main method.

The method checks claims with an external fact-checking model (MiniCheck, or NLI as
the ablation). This verifier measures what changes when an instruction-tuned LLM
judges instead. To keep it from becoming self-judging, the judge must come from
another family than the generator: `Config` compares the names and publishers, and
this class compares the architectures (`model_type`) when it loads.

`build_verifier` imports this module only for `verifier.kind: llm_judge`.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from grounded_qa.config import VerifierConfig
from grounded_qa.pipeline.generator import pad_token_id
from grounded_qa.pipeline.verifier import HFVerifier, Pair
from grounded_qa.utils.cache import DiskCache

logger = logging.getLogger(__name__)

ANSWERS = ("SUPPORTED", "NOT_SUPPORTED")


class LLMJudgeVerifier(HFVerifier):
    """Asks an LLM of another family for SUPPORTED or NOT_SUPPORTED.

    The score is not generated text: it is the probability of SUPPORTED's first token
    against NOT_SUPPORTED's, at the first answer position. That gives a score in
    [0, 1] like the other verifiers, with the same threshold and no sampling.
    """

    def __init__(
        self, config: VerifierConfig, cache: DiskCache, device: str, generator_model: str
    ) -> None:
        super().__init__(config, cache, device)
        from transformers import AutoConfig

        logger.warning("verifier.kind is llm_judge: an ablation, not the main method")
        generator_type = AutoConfig.from_pretrained(generator_model).model_type
        if self.model_config.model_type == generator_type:
            raise ValueError(
                f"the judge {config.model_name} has the generator's architecture "
                f"({generator_type}): use a model from another family"
            )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token_id = pad_token_id(self.tokenizer)
        self.answer_ids = [answer_token(self.tokenizer, answer) for answer in ANSWERS]
        if self.answer_ids[0] == self.answer_ids[1]:
            raise ValueError(f"{ANSWERS} start with the same token for {config.model_name}")

    def load_model(self) -> Any:
        from transformers import AutoModelForCausalLM

        return AutoModelForCausalLM.from_pretrained(
            self.config.model_name, dtype=self.dtype(), device_map={"": self.device}
        )

    def prompt(self, premise_text: str, claim: str) -> str:
        """The chat prompt for one pair, cut in the premise if it is too long."""
        text = self.chat(premise_text, claim)
        excess = self.count_tokens(text) - self.config.max_input_tokens
        if excess > 0:
            cut = self.truncate(premise_text, self.count_tokens(premise_text) - excess - 4)
            text = self.chat(cut, claim)
        return text

    def chat(self, premise_text: str, claim: str) -> str:
        """Fill the judge prompt and wrap it in the model's chat template."""
        message = self.config.judge_prompt.format(passage=premise_text, claim=claim)
        return str(
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": message}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )

    def score_pairs(self, pairs: Sequence[Pair]) -> list[float]:
        import torch

        encoded = self.tokenizer(
            [self.prompt(premise, claim) for premise, claim in pairs],
            padding=True,
            add_special_tokens=False,  # The chat template has them.
            return_tensors="pt",
        ).to(self.device)
        # Left padding: count positions from each prompt's first real token, as
        # `generate` does, or padded prompts would read shifted positions.
        positions = (encoded["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        with torch.inference_mode():
            logits = self.model(**encoded, position_ids=positions).logits[:, -1, :]
        probabilities = torch.softmax(logits[:, self.answer_ids].float(), dim=-1)[:, 0]
        return [float(p) for p in probabilities.cpu()]


def answer_token(tokenizer: Any, answer: str) -> int:
    """The first token of an answer at the start of the reply."""
    return int(tokenizer(answer, add_special_tokens=False)["input_ids"][0])
