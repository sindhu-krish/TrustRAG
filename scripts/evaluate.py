"""Print a results table from one or more trace files."""

from __future__ import annotations

import argparse
from pathlib import Path

from grounded_qa.eval.harness import GateCalibration, apply_gate
from grounded_qa.eval.report import format_table, summarize
from grounded_qa.types import TraceRecord
from grounded_qa.utils.trace import read_jsonl


def main() -> None:
    """Run the script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path, help="JSONL files from run_pipeline.py")
    parser.add_argument(
        "--gate",
        type=Path,
        action="append",
        default=[],
        help="thresholds from calibrate_gate.py, applied to matching verified_rag traces",
    )
    args = parser.parse_args()
    records = [TraceRecord.model_validate(row) for path in args.traces for row in read_jsonl(path)]
    for gate_file in args.gate:
        calibration = GateCalibration.model_validate_json(gate_file.read_text(encoding="utf-8"))
        records = [
            apply_gate(record, calibration)
            if record.experiment_hash == calibration.experiment_hash and record.split == "eval"
            else record
            for record in records
        ]
        print(
            f"Applied {calibration.policy} thresholds (target risk {calibration.target_risk}) "
            f"from {gate_file.name}.\n"
        )
    experiments = {record.experiment_hash for record in records}
    if len(experiments) > 1:
        print(f"Note: these traces come from {len(experiments)} different configurations.\n")
    if any(record.split == "calibration" for record in records):
        print("Note: some traces are from the calibration split. Report eval traces only.\n")
    gate_pending = [
        r for r in records if r.result.method == "verified_rag" and r.result.decision is None
    ]
    if gate_pending:
        print(
            f"Note: {len(gate_pending)} verified_rag answers are shown before the gate: its "
            "threshold is calibrated and not applied yet.\n"
        )
    if any(record.tiny_mode for record in records):
        print("Note: tiny_mode results only show that the code runs. Do not report them.\n")
    print(format_table(summarize(records)))


if __name__ == "__main__":
    main()
