"""Validate a config and print it fully resolved. Loads no models."""

from __future__ import annotations

from grounded_qa.utils.cli import parse_config


def main() -> None:
    """Run the script."""
    config = parse_config(__doc__)
    print(config.model_dump_json(indent=2))
    print(f"experiment hash: {config.experiment_hash()}")


if __name__ == "__main__":
    main()
