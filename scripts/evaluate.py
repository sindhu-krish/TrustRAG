"""Compute every headline metric from trace files.

Writes results.md and CSVs (main, transitions, risk_coverage, latency, paired) into
<runtime.results_dir>/main/, or --out. Only the faithfulness re-scoring runs a
model: `eval.faithfulness_verifier`, which must differ from the pipeline's
verifier. Set it to null to report the pipeline's own claim scores instead.
"""

from __future__ import annotations

from pathlib import Path

from grounded_qa.config import Config
from grounded_qa.eval.claims import Rescorer
from grounded_qa.eval.harness import GateCalibration, apply_gate
from grounded_qa.eval.report import write_report
from grounded_qa.eval.scoring import score_records
from grounded_qa.types import TraceRecord
from grounded_qa.utils.cache import DiskCache
from grounded_qa.utils.cli import config_from, config_parser
from grounded_qa.utils.trace import read_jsonl


def rescorer(config: Config, records: list[TraceRecord]) -> tuple[Rescorer | None, str]:
    """The independent claim scorer, and how the report names it."""
    spec = config.eval.faithfulness_verifier
    if spec is None or all(r.result.method == "no_rag" for r in records):
        return None, "the pipeline's own verifier (self-graded; other methods unscored)"
    from grounded_qa.pipeline.verifier import build_verifier  # Loads torch.

    verifier = build_verifier(
        config.with_verifier(spec, config.eval.faithfulness_threshold),
        DiskCache(config.runtime.cache_dir, config.runtime.cache_enabled),
    )
    return Rescorer(verifier), f"{spec.kind}:{spec.model_name} (independent re-scoring)"


def gated(records: list[TraceRecord], gate_files: list[Path]) -> list[TraceRecord]:
    """Apply calibrated thresholds to the eval traces of the experiment they fit."""
    for gate_file in gate_files:
        calibration = GateCalibration.model_validate_json(gate_file.read_text(encoding="utf-8"))
        records = [
            apply_gate(record, calibration)
            if record.experiment_hash == calibration.experiment_hash and record.split == "eval"
            else record
            for record in records
        ]
        print(f"Applied {calibration.policy} thresholds from {gate_file.name}.")
    return records


def notes(records: list[TraceRecord]) -> list[str]:
    """Warnings that belong at the top of the report."""
    found = []
    if any(record.tiny_mode for record in records):
        found.append("TINY MODE: these numbers only show that the code runs. Do not report them.")
    if any(record.split == "calibration" for record in records):
        found.append("Some traces are from the calibration split. Report eval traces only.")
    experiments = {record.experiment_hash for record in records}
    if len(experiments) > 1:
        found.append(f"These traces come from {len(experiments)} different configurations.")
    pending = sum(
        r.result.method == "verified_rag" and r.result.abstained is None for r in records
    )
    if pending:
        found.append(
            f"{pending} verified_rag answers have no gate decision (calibrated threshold not "
            "applied: pass --gate), so gate metrics are undefined for their groups."
        )
    if any(record.result.cache_hits for record in records):
        found.append(
            "Some questions were served from the cache: their latencies are meaningless."
        )
    return found


def main() -> None:
    """Run the script."""
    parser = config_parser(__doc__ or "")
    parser.add_argument("traces", nargs="+", type=Path, help="JSONL trace files")
    parser.add_argument(
        "--gate",
        type=Path,
        action="append",
        default=[],
        help="thresholds from calibrate_gate.py, applied to matching verified_rag traces",
    )
    parser.add_argument("--out", type=Path, help="output folder (default: results_dir/main)")
    args = parser.parse_args()
    config = config_from(args)
    records = [TraceRecord.model_validate(row) for path in args.traces for row in read_jsonl(path)]
    if not records:
        raise SystemExit("the trace files hold no records")
    records = gated(records, args.gate)
    scorer, scorer_name = rescorer(config, records)
    splitter = None
    if scorer is not None:
        from grounded_qa.pipeline.splitter import build_splitter

        splitter = build_splitter(config.verifier.splitter)
    questions = score_records(records, config.eval, scorer, splitter)
    out = args.out or Path(config.runtime.results_dir) / "main"
    text = write_report(
        out, questions, config.eval, config.runtime.seed, scorer_name, notes(records)
    )
    print(text)
    print(f"Wrote results.md and CSVs to {out}")


if __name__ == "__main__":
    main()
