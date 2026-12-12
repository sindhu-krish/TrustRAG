"""Disk cache for expensive model calls."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from grounded_qa.utils.files import atomic_path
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

    def get(self, namespace: str, inputs: Any, section: BaseModel) -> Any | None:
        """Return the cached value, or None when it is missing or caching is off.

        Counts a hit or a miss. Store computed values with `put`. Use this pair
        instead of `get_or_compute` to compute all misses of a batch at once. A
        stored null reads as missing, so only cache values that are never null.
        """
        return self._read(namespace, inputs, section)[1]

    def put(self, namespace: str, inputs: Any, section: BaseModel, value: Any) -> Any:
        """Store a value, unless caching is off, and return it as plain JSON types."""
        payload = to_json(value)
        if self.enabled:
            with atomic_path(self._path(namespace, inputs, section)) as temporary:
                temporary.write_text(payload, encoding="utf-8")
        return json.loads(payload)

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
        found, cached = self._read(namespace, inputs, section)
        if found:
            return cached
        return self.put(namespace, inputs, section, compute())

    def _read(self, namespace: str, inputs: Any, section: BaseModel) -> tuple[bool, Any]:
        if self.enabled:
            path = self._path(namespace, inputs, section)
            if path.exists():
                self.hits += 1
                return True, json.loads(path.read_text(encoding="utf-8"))
        self.misses += 1
        return False, None

    def _path(self, namespace: str, inputs: Any, section: BaseModel) -> Path:
        key = cache_key(namespace, inputs, section)
        return self.root / namespace / key[:2] / f"{key}.json"
