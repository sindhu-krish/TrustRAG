"""Loading evaluation and calibration questions."""

from __future__ import annotations

from typing import Literal

from grounded_qa.config import DataConfig
from grounded_qa.types import QAExample


def load_examples(
    config: DataConfig, purpose: Literal["calibration", "eval"], seed: int
) -> list[QAExample]:
    """Return a seeded sample from the split that `purpose` selects."""
    # TODO: share the dataset schema mapping with `indexing.corpus`.
    raise NotImplementedError
