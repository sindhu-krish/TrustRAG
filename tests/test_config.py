"""Tests for config loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from grounded_qa.config import deep_merge, load_config

CONFIGS = Path(__file__).parent.parent / "configs"
TINY = CONFIGS / "tiny.yaml"
BASE = CONFIGS / "base.yaml"


# The ablation and audit specs have their own schemas (grounded_qa/ablations/study.py,
# grounded_qa/audit/sample.py).
SPECS = ("ablations", "audit")
SHIPPED = sorted(p for p in CONFIGS.glob("*.yaml") if not p.name.startswith(SPECS))


@pytest.mark.parametrize("path", SHIPPED, ids=lambda path: path.name)
def test_every_shipped_config_loads(path: Path) -> None:
    load_config(path)


def test_tiny_runs_on_cpu_with_few_examples() -> None:
    config = load_config(TINY)
    assert config.runtime.tiny_mode
    assert config.runtime.device == "cpu"
    assert not config.generator.load_in_4bit
    assert config.data.max_eval_examples <= 100


def test_tiny_inherits_from_base() -> None:
    assert (
        load_config(TINY).generator.cited_answer_prompt
        == load_config(BASE).generator.cited_answer_prompt
    )


def test_kaggle_is_the_same_experiment_as_base() -> None:
    kaggle = load_config(CONFIGS / "kaggle.yaml")
    assert kaggle.experiment_hash() == load_config(BASE).experiment_hash()


def test_overrides_are_typed() -> None:
    config = load_config(TINY, ["policy.kind=rewrite", "gate.enabled=false", "retriever.top_k=2"])
    assert config.policy.kind == "rewrite"
    assert config.gate.enabled is False
    assert config.retriever.top_k == 2


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("verifier.model_name=qwen/qwen2.5-0.5b-instruct", "must not be its own verifier"),
        ("verifier.kind=llm", "minicheck"),
        ("data.sources.squad2.calibration_split=validation", "must differ"),
        ("data.datasets=[squad2, squad2]", "duplicates"),
        ("data.datasets=[triviaqa]", "popqa"),
        ("generator.load_in_4bit=true", "needs a CUDA device"),
        ("data.max_eval_examples=1000", "tiny_mode allows at most"),
        ("index.chunk_overlap=120", "must be smaller"),
        ("generator.cited_answer_prompt='{question}'", "placeholders"),
        ("generator.closed_book_prompt='{evidence}'", "placeholders"),
        ("retriever.top_k=21", "candidates"),
        ("data.corpus.wiki.config_name=20231101.simple", "English dump"),
        ("policy.knd=delete", "Extra inputs"),
        ("runtime.device=gpu", "pattern"),
    ],
)
def test_invalid_settings_are_rejected(override: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        load_config(TINY, [override])


def test_malformed_override_is_rejected() -> None:
    with pytest.raises(ValueError, match="section.key=value"):
        load_config(TINY, ["policy.kind"])


def test_missing_key_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "partial.yaml"
    path.write_text("data: {datasets: [squad2]}", encoding="utf-8")
    with pytest.raises(ValidationError, match="Field required"):
        load_config(path)


def test_circular_extends_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("extends: b.yaml", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("extends: a.yaml", encoding="utf-8")
    with pytest.raises(ValueError, match="circular"):
        load_config(tmp_path / "a.yaml")


def test_experiment_hash_ignores_runtime_except_seed() -> None:
    reference = load_config(TINY).experiment_hash()
    assert load_config(TINY, ["runtime.cache_dir=elsewhere"]).experiment_hash() == reference
    assert load_config(TINY, ["runtime.seed=14"]).experiment_hash() != reference
    assert load_config(TINY, ["policy.kind=none"]).experiment_hash() != reference


def test_deep_merge_leaves_its_inputs_unchanged() -> None:
    base = {"a": {"x": 1, "y": 2}, "b": 3}
    assert deep_merge(base, {"a": {"y": 5}}) == {"a": {"x": 1, "y": 5}, "b": 3}
    assert base == {"a": {"x": 1, "y": 2}, "b": 3}


def test_main_config_only_moves_models_between_devices() -> None:
    configs = Path(__file__).parent.parent / "configs"
    main = load_config(configs / "main.yaml")
    kaggle = load_config(configs / "kaggle.yaml")
    assert main.experiment_hash() == kaggle.experiment_hash()
    assert (main.runtime.generator_device, main.runtime.verifier_device) == ("cuda:0", "cuda:1")
