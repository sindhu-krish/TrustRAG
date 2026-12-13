"""Run the ablations of configs/ablations.yaml and write their results.

1. Builds every variant's config (the spec's base config plus the variant's
   overrides) and groups variants that differ only in their correction policy.
2. Prints the estimated GPU time, counting only what is not in a trace file or
   the cache already. --plan-only stops here.
3. Runs each group: one draft per question, corrected by every policy of the
   group. Variants equal to the main experiment write to its trace files.
4. Scores every variant's traces with the same code as scripts/evaluate.py and
   writes one table per ablation, summary.md and CSVs (with bootstrap intervals)
   to <runtime.results_dir>/ablations/, or --out. The gate-signal and threshold
   ablations come from stored signals: no model is rerun for them.

    python scripts/run_ablations.py --spec configs/ablations.yaml \\
        --set runtime.cache_dir=/kaggle/working/cache --plan-only
"""

from __future__ import annotations

import argparse
import gc
import logging
import sys
import time
import uuid
from pathlib import Path

from grounded_qa.ablations.analysis import build_tables, relabel, write_results
from grounded_qa.ablations.study import (
    AblationSpec,
    Group,
    estimate_plan,
    format_plan,
    load_spec,
    measured_seconds,
    plan_groups,
    read_traces,
    stage_owners,
    trace_files,
    variant_configs,
)
from grounded_qa.config import Config
from grounded_qa.eval.claims import Rescorer
from grounded_qa.eval.harness import select_examples
from grounded_qa.eval.scoring import QuestionScore, score_records
from grounded_qa.utils.cache import DiskCache
from grounded_qa.utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--spec", type=Path, default=Path("configs/ablations.yaml"))
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="applied to every variant last, e.g. runtime paths",
    )
    parser.add_argument("--plan-only", action="store_true", help="print the estimate and stop")
    parser.add_argument(
        "--report-only", action="store_true", help="skip running: score the existing traces"
    )
    parser.add_argument("--budget-hours", type=float, help="refuse to run above this estimate")
    parser.add_argument("--out", type=Path, help="default: <runtime.results_dir>/ablations")
    return parser.parse_args()


def question_ids(config: Config, spec: AblationSpec) -> dict[str, list[str]]:
    """Dataset -> the ids of the questions every variant answers."""
    return {
        dataset: [e.id for e in select_examples(config, dataset, spec.n, spec.split)]
        for dataset in spec.datasets
    }


def release_models() -> None:
    """Free GPU memory between groups, which load different models."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_groups(groups: list[Group], spec: AblationSpec, pending: dict[int, bool]) -> None:
    """Run every group with questions left, one pipeline at a time."""
    from grounded_qa.experiment import run_policy_group
    from grounded_qa.pipeline.runner import build_pipeline

    run_id = uuid.uuid4().hex[:12]
    for number, group in enumerate(groups, start=1):
        if not pending[number]:
            print(f"Group {number} ({', '.join(group.members)}): nothing to run")
            continue
        print(f"\nGroup {number}: {', '.join(group.members)}")
        start = time.perf_counter()
        pipeline = build_pipeline(group.head, "verified_rag")
        run_policy_group(pipeline, group.members, spec.datasets, spec.n, spec.split, run_id)
        del pipeline
        release_models()
        print(f"Group {number} done in {(time.perf_counter() - start) / 60:.1f} min")


def rescorer(config: Config) -> tuple[Rescorer | None, str]:
    """The independent faithfulness judge, shared by every variant."""
    spec = config.eval.faithfulness_verifier
    if spec is None:
        return None, (
            "each variant's own verifier (self-graded: unsupported-claim rates are NOT "
            "comparable across verifier variants)"
        )
    from grounded_qa.pipeline.verifier import build_verifier  # Loads torch.

    verifier = build_verifier(
        config.with_verifier(spec, config.eval.faithfulness_threshold),
        DiskCache(config.runtime.cache_dir, config.runtime.cache_enabled),
    )
    return Rescorer(verifier), f"{spec.kind}:{spec.model_name} (independent, the same for all)"


def score_variants(
    configs: dict[str, Config],
    files: dict[str, dict[str, Path]],
    ids: dict[str, list[str]],
    scorer: Rescorer | None,
) -> dict[str, list[QuestionScore]]:
    """Each variant's scored questions, limited to the spec's questions.

    A trace file may hold more questions (the main experiment's); only the
    spec's first n per dataset are scored, so every variant answers the same ones.
    """
    found: dict[str, list[QuestionScore]] = {}
    for name, config in configs.items():
        records = []
        for dataset, path in files[name].items():
            wanted = set(ids[dataset])
            records += [r for r in read_traces(path) if r.result.example_id in wanted]
        if not records:
            print(f"  {name}: no traces yet, left out")
            continue
        missing = sum(len(v) for v in ids.values()) - len(records)
        if missing:
            print(f"  {name}: {missing} questions not run yet, left out")
        found[name] = relabel(score_records(records, config.eval, scorer), name)
    return found


def header(spec: AblationSpec, configs: dict[str, Config], judge: str) -> list[str]:
    """Notes at the top of summary.md."""
    reference = configs[spec.reference]
    lines = []
    if reference.runtime.tiny_mode:
        lines.append(
            "**TINY MODE: these numbers only show that the code runs. Do not report them.**\n"
        )
    lines += [
        f"- Datasets: {', '.join(spec.datasets)}; the first {spec.n} {spec.split} questions "
        f"of each, the same for every variant. Reference: `{spec.reference}`.",
        f"- Intervals: {reference.eval.confidence_level:.0%} percentile bootstrap over "
        f"questions ({reference.eval.num_bootstrap} resamples). Differences with the "
        "reference are paired bootstraps on the shared questions, with two-sided p-values.",
        f"- Correctness: `{reference.eval.correctness_metric}`. Harm and fix compare the draft "
        "with the corrected answer, before the gate.",
        f"- Claims judged by {judge}.",
        "- Latency: mean seconds per question, each stage timed in the variant that computed "
        "it (variants read shared stages from the cache). If the cache already held entries "
        "before the run, those are cache reads: measure latency with "
        "`--set runtime.cache_enabled=false`.",
        "- The variants' gates are undecided (the threshold is calibrated separately), so "
        "gated metrics appear only in the threshold sweep.",
    ]
    return lines


def main() -> None:
    """Run the script."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    logging.getLogger("grounded_qa.utils.device").setLevel(logging.INFO)  # GPU memory.
    args = parse_args()
    spec = load_spec(args.spec)
    configs = variant_configs(args.spec, spec, args.overrides)
    reference = configs[spec.reference]
    unindexed = sorted(set(spec.datasets) - set(reference.data.datasets))
    if unindexed:
        raise SystemExit(f"{', '.join(unindexed)} not in data.datasets, so not in the index")
    seed_everything(reference.runtime.seed, reference.runtime.deterministic)
    if reference.runtime.tiny_mode:
        print("TINY MODE: these results only show that the code runs. Do not report them.")

    ids = question_ids(reference, spec)
    files = trace_files(configs, spec.datasets, spec.split)
    records = {
        name: {dataset: read_traces(path) for dataset, path in by_dataset.items()}
        for name, by_dataset in files.items()
    }
    done = {
        name: {d: {r.result.example_id for r in rows} for d, rows in by_dataset.items()}
        for name, by_dataset in records.items()
    }
    measured = {
        name: measured_seconds([r for rows in by_dataset.values() for r in rows])
        for name, by_dataset in records.items()
    }
    groups = plan_groups(configs)
    estimates = estimate_plan(groups, spec, ids, done, measured)
    plan = format_plan(estimates, args.budget_hours)
    print(plan)
    if args.plan_only:
        return
    total = sum(e.seconds for e in estimates) / 3600
    if not args.report_only:
        if args.budget_hours is not None and total > args.budget_hours:
            raise SystemExit(f"The estimate ({total:.2f} h) is over --budget-hours: not run.")
        pending = {i: any(e.todo.values()) for i, e in enumerate(estimates, start=1)}
        run_groups(groups, spec, pending)

    print("\nScoring")
    scorer, judge = rescorer(reference)
    questions = score_variants(configs, files, ids, scorer)
    if spec.reference not in questions:
        raise SystemExit("the reference variant has no traces: run without --report-only")
    tables, results, latency = build_tables(
        spec, questions, stage_owners(groups), reference.eval, reference.runtime.seed
    )
    out = args.out or Path(reference.runtime.results_dir) / "ablations"
    summary = write_results(out, tables, results, latency, header(spec, configs, judge))
    (out / "plan.txt").write_text(plan + "\n", encoding="utf-8")
    print(summary.read_text(encoding="utf-8"))
    print(f"Wrote {len(tables)} ablation tables, summary.md and CSVs to {out}")


if __name__ == "__main__":
    main()
