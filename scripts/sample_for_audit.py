"""Draw the stratified audit sample from verified_rag eval traces.

Strata are (dataset, policy, outcome), with outcomes abstained, repaired,
deleted, rewritten and unchanged (grounded_qa/audit/sample.py). The sample
spreads over the strata as evenly as they allow, with the spec's fixed seed, and
is shuffled so annotators cannot tell the strata apart. Pass --gate with the
calibrated thresholds (from calibrate_gate.py) so that withheld answers form the
abstained stratum, as evaluate.py --gate does.

    python scripts/sample_for_audit.py --spec configs/audit.yaml \\
        traces/verified_rag-*_popqa_*.jsonl --gate data/results/gate/<file>.json
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from grounded_qa.audit.sample import draw_sample, load_audit_spec, read_records
from grounded_qa.eval.harness import GateCalibration, apply_gate
from grounded_qa.eval.report import table
from grounded_qa.utils.files import atomic_path


def main() -> None:
    """Run the script."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("traces", nargs="+", type=Path, help="verified_rag trace files")
    parser.add_argument("--spec", type=Path, default=Path("configs/audit.yaml"))
    parser.add_argument("--gate", type=Path, action="append", default=[])
    parser.add_argument("--n", type=int, help="sample size (default: the spec's)")
    parser.add_argument("--out", type=Path, help="default: the spec's sample_path")
    parser.add_argument("--force", action="store_true", help="replace an existing sample")
    args = parser.parse_args()
    spec = load_audit_spec(args.spec)
    if args.n is not None:
        spec = spec.model_copy(update={"sample_size": args.n})
    out = args.out or spec.sample_path
    if out.exists() and not args.force:
        raise SystemExit(
            f"{out} exists. Labels refer to its item ids: replacing it orphans them. "
            "Pass --force to replace it anyway."
        )
    records = read_records(args.traces)
    if not records:
        raise SystemExit("the trace files hold no verified_rag records")
    if any(record.tiny_mode for _, record in records):
        print("TINY MODE traces: a sample for checking the tools only. Do not report it.")
    if any(record.split != "eval" for _, record in records):
        raise SystemExit("audit eval-split traces only")
    for gate_file in args.gate:
        calibration = GateCalibration.model_validate_json(gate_file.read_text(encoding="utf-8"))
        records = [
            (source, apply_gate(record, calibration))
            if record.experiment_hash == calibration.experiment_hash
            else (source, record)
            for source, record in records
        ]
    items, strata = draw_sample(records, spec)
    rows = [
        [dataset, policy, outcome, str(size), str(taken)]
        for (dataset, policy, outcome), (size, taken) in strata.items()
    ]
    print(table(["dataset", "policy", "outcome", "records", "sampled"], rows))
    outcomes = Counter(item.outcome for item in items)
    empty = [o for o in spec.outcomes if not outcomes[o]]
    if empty:
        print(f"No records with outcome {', '.join(empty)}: those strata are empty.")
    claims = sum(len(item.claims()) for item in items)
    print(f"{len(items)} items, {claims} claims to label (seed {spec.seed}).")
    out.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(out) as temporary:
        temporary.write_text("".join(item.model_dump_json() + "\n" for item in items), "utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
