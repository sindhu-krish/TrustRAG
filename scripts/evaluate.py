"""Run the pipeline on the eval split and report the metrics."""

from __future__ import annotations

from grounded_qa.eval.harness import run_evaluation
from grounded_qa.utils.cli import parse_config


def main() -> None:
    """Run the script."""
    config = parse_config(__doc__)
    print(f"Saved metrics to {run_evaluation(config)}")


if __name__ == "__main__":
    main()
