"""The model-confidence baseline: its score must equal generation's own token scores.

Skipped unless the tiny generator is already downloaded: tests download nothing.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from huggingface_hub import try_to_load_from_cache

from grounded_qa.config import load_config
from grounded_qa.types import Passage, ScoredPassage
from grounded_qa.utils.cache import DiskCache

CONFIG = load_config(Path(__file__).parent.parent / "configs" / "tiny.yaml")
MODEL = CONFIG.generator.model_name


@pytest.mark.skipif(
    not isinstance(try_to_load_from_cache(MODEL, "config.json"), str),
    reason=f"{MODEL} is not downloaded",
)
def test_teacher_forced_score_matches_generation_scores(tmp_path: Path) -> None:
    import torch

    from grounded_qa.ablations.model_confidence import HFDraftScorer
    from grounded_qa.pipeline.generator import HFGenerator, pad_token_id

    generator = HFGenerator(CONFIG.generator, "cpu", DiskCache(tmp_path), 0)
    passage = Passage(
        passage_id="a:0", title="Paris", text="The Seine flows through Paris.", source="t"
    )
    evidence = [ScoredPassage(passage=passage, score=1.0)]
    prompt = generator.cited_prompt("Which river flows through Paris?", evidence)
    encoded = generator.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    with torch.inference_mode():
        output = generator.model.generate(
            **encoded,
            max_new_tokens=CONFIG.generator.max_new_tokens,  # As the draft.
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            repetition_penalty=1.0,
            pad_token_id=pad_token_id(generator.tokenizer),
            output_scores=True,
            return_dict_in_generate=True,
        )
    new = output.sequences[0, encoded["input_ids"].shape[1] :].tolist()
    special = set(generator.tokenizer.all_special_ids)
    scores = [
        torch.log_softmax(step[0].float(), -1)[token].item()
        for step, token in zip(output.scores, new, strict=True)
        if token not in special
    ]
    text = generator.tokenizer.decode(new, skip_special_tokens=True).strip()
    draft = generator.cited_answer("Which river flows through Paris?", evidence)
    assert draft.text == text  # The same greedy draft.
    scored = HFDraftScorer(generator, DiskCache(tmp_path)).mean_logprob(
        "Which river flows through Paris?", evidence, draft
    )
    assert scored == pytest.approx(sum(scores) / len(scores), abs=1e-4)
