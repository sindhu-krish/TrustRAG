"""Wiring of the online pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from grounded_qa.config import Config
from grounded_qa.pipeline.gate import AnswerGate
from grounded_qa.pipeline.generator import Generator
from grounded_qa.pipeline.policies import CorrectionPolicy
from grounded_qa.pipeline.retriever import Retriever
from grounded_qa.pipeline.splitter import ClaimSplitter
from grounded_qa.pipeline.verifier import Verifier
from grounded_qa.types import PipelineResult
from grounded_qa.utils.timing import StageTimer


@dataclass(frozen=True)
class Pipeline:
    """The stages of one experiment. Tests can pass fakes for any of them."""

    retriever: Retriever
    generator: Generator
    splitter: ClaimSplitter
    verifier: Verifier
    policy: CorrectionPolicy
    gate: AnswerGate
    top_k: int

    def run(self, example_id: str, question: str, timer: StageTimer) -> PipelineResult:
        """Answer one question, timing each stage.

        Gold answers are deliberately not a parameter: the pipeline cannot see them.
        """
        # TODO: retrieve -> draft -> split -> verify -> correct -> gate.
        raise NotImplementedError


def build_pipeline(config: Config) -> Pipeline:
    """Create every component from the config, reading the index from disk."""
    # TODO: choose classes by `verifier.kind` and `policy.kind`, resolve devices,
    # and share one DiskCache between the model-backed components.
    raise NotImplementedError
