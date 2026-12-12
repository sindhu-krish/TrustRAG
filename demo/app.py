"""Gradio demo that shows the draft, each claim's verdict and the final answer."""

from __future__ import annotations

from typing import TYPE_CHECKING

from grounded_qa.pipeline.runner import Pipeline, build_pipeline
from grounded_qa.utils.cli import parse_config

if TYPE_CHECKING:
    import gradio as gr


def build_demo(pipeline: Pipeline) -> gr.Blocks:
    """Create the interface around a ready pipeline."""
    # TODO: show the draft, a claim table (verdict, action, evidence) and the
    # final answer, with abstention displayed as its own outcome.
    raise NotImplementedError


def main() -> None:
    """Load the pipeline and start the demo."""
    config = parse_config(__doc__)
    build_demo(build_pipeline(config, "vanilla_rag")).launch()


if __name__ == "__main__":
    main()
