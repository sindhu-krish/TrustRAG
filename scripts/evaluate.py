"""Print a results table from one or more trace files."""

from __future__ import annotations

import argparse
from pathlib import Path

from grounded_qa.eval.report import format_table, summarize
from grounded_qa.types import TraceRecord
from grounded_qa.utils.trace import read_jsonl


def main() -> None:
    """Run the script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path, help="JSONL files from run_pipeline.py")
    args = parser.parse_args()
    records = [TraceRecord.model_validate(row) for path in args.traces for row in read_jsonl(path)]
    experiments = {record.experiment_hash for record in records}
    if len(experiments) > 1:
        print(f"Note: these traces come from {len(experiments)} different configurations.\n")
    if any(record.tiny_mode for record in records):
        print("Note: tiny_mode results only show that the code runs. Do not report them.\n")
    print(format_table(summarize(records)))


if __name__ == "__main__":
    main()
