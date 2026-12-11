"""Canonical JSON and stable hashes, shared by the cache and the trace writer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel


def to_json(value: Any) -> str:
    """Serialize to canonical one-line JSON: sorted keys, no spaces, no NaN."""
    return json.dumps(
        value,
        default=_encode,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def stable_hash(value: Any) -> str:
    """Return a SHA-256 hex digest that is stable across processes and platforms."""
    return hashlib.sha256(to_json(value).encode("utf-8")).hexdigest()


def _encode(value: Any) -> Any:
    """Encode the non-JSON types this project uses; reject everything else."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value).__name__} to JSON")
