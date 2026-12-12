"""Command-line options shared by every script."""

from __future__ import annotations

import argparse

from grounded_qa.config import Config, load_config


def parse_config(description: str) -> Config:
    """Parse `--config PATH` and repeated `--set section.key=value` options."""
    return config_from(config_parser(description).parse_args())


def config_from(args: argparse.Namespace) -> Config:
    """Load the config named by arguments from `config_parser`."""
    return load_config(args.config, args.overrides)


def config_parser(description: str) -> argparse.ArgumentParser:
    """A parser with `--config` and `--set`, for scripts that add options of their own."""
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
    return parser
