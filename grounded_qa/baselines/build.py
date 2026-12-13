"""Build an external baseline from the config, on the configured devices."""

from __future__ import annotations

from grounded_qa.baselines.common import Baseline
from grounded_qa.config import Config
from grounded_qa.pipeline.runner import build_generator, build_retriever
from grounded_qa.utils.cache import DiskCache
from grounded_qa.utils.device import resolve_device


def build_baseline(config: Config, method: str) -> Baseline:
    """Self-RAG or CRAG with our retriever over the built index.

    Raises:
        ValueError: for any other method.
    """
    cache = DiskCache(config.runtime.cache_dir, config.runtime.cache_enabled)
    retriever = build_retriever(config, cache)
    device = resolve_device(config.runtime.generator_device or config.runtime.device)
    if method == "self_rag":
        from grounded_qa.baselines.self_rag import HFReflectionLM, SelfRAG

        self_rag = config.baselines.self_rag
        return SelfRAG(
            self_rag, HFReflectionLM(self_rag, device, cache, config.runtime.seed), retriever
        )
    if method == "crag":
        from grounded_qa.baselines.crag import CRAG, build_evaluator

        crag = config.baselines.crag
        evaluator_device = resolve_device(config.runtime.verifier_device or config.runtime.device)
        return CRAG(
            crag,
            build_evaluator(crag, evaluator_device, cache),
            build_generator(config, cache),
            retriever,
            cache,
        )
    raise ValueError(f"{method} is not an external baseline")
