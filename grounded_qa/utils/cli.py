"""Command-line options shared by every script."""

from __future__ import annotations

import argparse

from grounded_qa.config import Config, load_config


def parse_config(description: str) -> Config:
    """Parse `--config PATH` and repeated `--set section.key=value` options."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="YAML file, e.g. configs/tiny.yaml")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="override one config value; may be repeated",
    )
    args = parser.parse_args()
    return load_config(args.config, args.overrides)
