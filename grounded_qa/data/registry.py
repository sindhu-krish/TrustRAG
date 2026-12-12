"""Choosing loaders from the config."""

from __future__ import annotations

from typing import Literal

from grounded_qa.config import DataConfig, DatasetName, DatasetSource
from grounded_qa.data.asqa import ASQALoader
from grounded_qa.data.base import DatasetLoader
from grounded_qa.data.hotpotqa import HotpotQALoader
from grounded_qa.data.popqa import PopQALoader
from grounded_qa.data.squad2 import Squad2Loader
from grounded_qa.types import QAExample

Purpose = Literal["calibration", "eval"]

LOADERS: dict[str, type[DatasetLoader]] = {
    loader.name: loader for loader in (PopQALoader, HotpotQALoader, Squad2Loader, ASQALoader)
}


def get_loader(config: DataConfig, name: DatasetName) -> DatasetLoader:
    """Return the loader of one configured dataset."""
    return LOADERS[name](config.sources[name])


def split_and_limit(
    config: DataConfig, source: DatasetSource, purpose: Purpose
) -> tuple[str, int]:
    """Return the split and the example limit that a purpose stands for."""
    if purpose == "calibration":
        return source.calibration_split, config.max_calibration_examples
    return source.eval_split, config.max_eval_examples


def load_examples(config: DataConfig, purpose: Purpose, seed: int) -> list[QAExample]:
    """Return the sampled questions of every configured dataset, in config order."""
    examples: list[QAExample] = []
    for name in config.datasets:
        loader = get_loader(config, name)
        examples += loader.load(*split_and_limit(config, loader.source, purpose), seed)
    return examples
