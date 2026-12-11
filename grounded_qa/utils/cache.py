"""Disk cache for expensive model calls."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from grounded_qa.utils.hashing import stable_hash, to_json

# Bump this when code changes make old entries wrong. Config changes do not need
# it, because the config section is part of every key.
CACHE_VERSION = 1


def cache_key(namespace: str, inputs: Any, section: BaseModel) -> str:
    """Hash everything that determines a cached result.

    Args:
        namespace: The kind of result, such as "draft" or "verify".
        inputs: All call inputs. Include the index fingerprint for retrieval and
            the seed for sampled generation, since neither is in `section`.
        section: The config section that controls the computation.
    """
    return stable_hash(
        {
            "version": CACHE_VERSION,
            "namespace": namespace,
            "inputs": inputs,
            "section_type": type(section).__name__,
            "section": section,
        }
    )


class DiskCache:
    """JSON values stored one per file under `root/namespace/`.

    `hits` and `misses` are public because a trace must show whether its
    latencies were measured on real computation or on cache reads.
    """

    def __init__(self, root: Path, enabled: bool = True) -> None:
        self.root = root
        self.enabled = enabled
        self.hits = 0
        self.misses = 0

    def get_or_compute(
        self,
        namespace: str,
        inputs: Any,
        section: BaseModel,
        compute: Callable[[], Any],
    ) -> Any:
        """Return the cached value, or call `compute` and store its result.

        Values come back as plain JSON types on hits and misses alike, so
        callers rebuild pydantic models themselves with `model_validate`.
        """
        if not self.enabled:
            self.misses += 1
            return json.loads(to_json(compute()))

        key = cache_key(namespace, inputs, section)
        path = self.root / namespace / key[:2] / f"{key}.json"
        if path.exists():
            self.hits += 1
            return json.loads(path.read_text(encoding="utf-8"))

        self.misses += 1
        payload = to_json(compute())
        _write_atomic(path, payload)
        return json.loads(payload)


def _write_atomic(path: Path, text: str) -> None:
    """Write via a temporary file so an interrupted run leaves no partial entry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(text)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
