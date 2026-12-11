"""Wall-clock latency per pipeline stage."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager


class StageTimer:
    """Record how long each named stage takes.

    Example:
        timer = StageTimer()
        with timer.stage("retrieve"):
            ...
        timer.totals()  # {"retrieve": 0.12}

    A stage can run more than once per question (claims are verified again after
    a repair), so every duration is kept. CUDA runs asynchronously: a stage must
    move its result to the CPU before it ends, or its time is too low.
    """

    def __init__(self) -> None:
        self.durations: dict[str, list[float]] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time the enclosed block, also when it raises."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.durations.setdefault(name, []).append(time.perf_counter() - start)

    def totals(self) -> dict[str, float]:
        """Return total seconds per stage."""
        return {name: sum(values) for name, values in self.durations.items()}
