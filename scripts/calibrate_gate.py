"""Fit the abstention threshold on the calibration split."""

from __future__ import annotations

from grounded_qa.eval.harness import calibrate_gate
from grounded_qa.utils.cli import parse_config


def main() -> None:
    """Run the script."""
    config = parse_config(__doc__)
    print(f"Saved threshold to {calibrate_gate(config)}")


if __name__ == "__main__":
    main()
