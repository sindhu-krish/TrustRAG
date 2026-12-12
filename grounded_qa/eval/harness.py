"""Running experiments over a whole split."""

from __future__ import annotations

from pathlib import Path

from grounded_qa.config import Config


def calibrate_gate(config: Config) -> Path:
    """Fit the abstention threshold on the calibration split and save it.

    Returns the path of the saved file, which records the experiment hash so
    that a threshold cannot be reused with a different setup.
    """
    raise NotImplementedError  # TODO


def run_evaluation(config: Config) -> Path:
    """Run every method on the eval split, write traces and save the metrics.

    For now, scripts/run_pipeline.py runs one method and scripts/evaluate.py prints
    the table.

    Returns the path of the metrics file.
    """
    # TODO: seed, build the pipeline, write one TraceRecord per question, then
    # compute the metrics from the trace file so they can be recomputed later.
    # Skip questions already in the trace, so an interrupted run can resume.
    raise NotImplementedError
