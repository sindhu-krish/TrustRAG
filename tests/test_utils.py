"""Tests for seeding, hashing, caching, tracing and timing."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from grounded_qa.config import load_config
from grounded_qa.types import Passage
from grounded_qa.utils.cache import DiskCache, cache_key
from grounded_qa.utils.hashing import stable_hash, to_json
from grounded_qa.utils.seed import seed_everything
from grounded_qa.utils.timing import StageTimer
from grounded_qa.utils.trace import TraceWriter, read_jsonl

CONFIG = load_config(Path(__file__).parent.parent / "configs" / "tiny.yaml")


class Counter:
    """A computation that counts its calls."""

    def __init__(self, value: Any) -> None:
        self.value = value
        self.calls = 0

    def __call__(self) -> Any:
        self.calls += 1
        return self.value


def test_seed_everything_repeats_all_generators() -> None:
    def draw() -> tuple[float, float, float]:
        seed_everything(7)
        return random.random(), float(np.random.rand()), float(torch.rand(1))

    assert draw() == draw()


def test_hash_ignores_key_order_but_not_values() -> None:
    assert stable_hash({"a": 1, "b": 2}) == stable_hash({"b": 2, "a": 1})
    assert stable_hash({"a": 1}) != stable_hash({"a": 2})


def test_to_json_handles_numpy_and_rejects_the_unknown() -> None:
    assert to_json({"x": np.float32(0.5), "y": np.arange(2)}) == '{"x":0.5,"y":[0,1]}'
    with pytest.raises(TypeError):
        to_json(object())
    with pytest.raises(ValueError):
        to_json(float("nan"))


def test_cache_computes_once_and_survives_a_restart(tmp_path: Path) -> None:
    compute = Counter({"text": "café"})
    cache = DiskCache(tmp_path)
    first = cache.get_or_compute("draft", ["q"], CONFIG.generator, compute)
    second = DiskCache(tmp_path).get_or_compute("draft", ["q"], CONFIG.generator, compute)
    assert first == second == {"text": "café"}
    assert compute.calls == 1
    assert (cache.hits, cache.misses) == (0, 1)
    assert not list(tmp_path.rglob("*.tmp"))


def test_cache_key_covers_namespace_inputs_and_section() -> None:
    changed = CONFIG.generator.model_copy(update={"max_new_tokens": 65})
    keys = {
        cache_key("draft", ["q"], CONFIG.generator),
        cache_key("repair", ["q"], CONFIG.generator),
        cache_key("draft", ["other"], CONFIG.generator),
        cache_key("draft", ["q"], changed),
    }
    assert len(keys) == 4


def test_cache_stores_none_as_a_value(tmp_path: Path) -> None:
    compute = Counter(None)
    cache = DiskCache(tmp_path)
    for _ in range(2):
        assert cache.get_or_compute("repair", ["q"], CONFIG.generator, compute) is None
    assert compute.calls == 1


def test_disabled_cache_always_computes_and_writes_nothing(tmp_path: Path) -> None:
    compute = Counter((1, 2))
    cache = DiskCache(tmp_path, enabled=False)
    for _ in range(2):
        assert cache.get_or_compute("draft", ["q"], CONFIG.generator, compute) == [1, 2]
    assert compute.calls == 2
    assert not list(tmp_path.iterdir())


def test_trace_round_trip_appends(tmp_path: Path) -> None:
    path = tmp_path / "run" / "trace.jsonl"
    passage = Passage(passage_id="d1:0", title="Zürich", text="line\nbreak\u2028end", source="test")
    for _ in range(2):
        with TraceWriter(path) as writer:
            writer.write(passage)
    assert [Passage.model_validate(record) for record in read_jsonl(path)] == [passage, passage]


def test_trace_writer_needs_a_with_block(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        TraceWriter(tmp_path / "trace.jsonl").write({})


def test_timer_keeps_repeated_and_failed_stages() -> None:
    timer = StageTimer()
    with timer.stage("verify"):
        pass
    with pytest.raises(KeyError), timer.stage("verify"):
        raise KeyError
    assert len(timer.durations["verify"]) == 2
    assert timer.totals()["verify"] == sum(timer.durations["verify"])
