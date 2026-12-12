"""Fit the abstention threshold on calibration-split verified_rag traces.

Give the traces of one experiment, made with `run_pipeline.py --split calibration`.
One threshold is fitted per dataset: the lowest whose upper confidence bound on the
error rate of the answered questions is within `gate.target_risk`. Correctness uses
`eval.correctness_metric`. The thresholds are saved to <runtime.results_dir>/gate/;
pass that file to `evaluate.py --gate` to apply them to the eval traces.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from grounded_qa.config import load_config
from grounded_qa.eval.harness import calibrate_gate, save_calibration
from grounded_qa.types import TraceRecord
from grounded_qa.utils.trace import read_jsonl


def main() -> None:
    """Run the script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML file, e.g. configs/kaggle.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("traces", nargs="+", type=Path, help="calibration-split trace files")
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    records = [TraceRecord.model_validate(row) for path in args.traces for row in read_jsonl(path)]
    if any(record.tiny_mode for record in records):
        print("Note: tiny_mode thresholds only show that the code runs. Do not report them.\n")
    try:
        calibration = calibrate_gate(config, records)
    except ValueError as error:  # A finding about the data, not a bug: no traceback.
        raise SystemExit(f"Not calibrated: {error}") from None
    print(
        f"Policy {calibration.policy}, target risk {calibration.target_risk} with "
        f"{calibration.risk_confidence:.0%} confidence ({calibration.correctness_metric}):"
    )
    for dataset, fit in calibration.thresholds.items():
        print(
            f"  {dataset}: threshold {fit.threshold:.3f} answers {fit.answered} of "
            f"{fit.examples} calibration questions with {fit.errors} errors "
            f"(risk upper bound {fit.risk_upper_bound:.3f})"
        )
    print(f"Saved to {save_calibration(config, calibration)}")


if __name__ == "__main__":
    main()
