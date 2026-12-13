"""Run verified_rag with several correction policies, or an external baseline.

For each question the draft is generated, split and verified ONCE, and every policy
corrects that same draft, so differences between policies come from the policies
alone. Each policy writes its own trace file, named as `run_pipeline.py` names it,
so `calibrate_gate.py` and `evaluate.py` read them unchanged.

Resumable: a question already in a policy's trace file is not run again for that
policy, and a question every policy has is skipped. The first n questions are always
the same for a given seed, so raising --n only adds new ones.

`--method self_rag` or `--method crag` runs that baseline (grounded_qa/baselines)
on the same questions instead, one trace file per dataset; --policies is ignored.

    python scripts/run_experiment.py --config configs/main.yaml \\
        --datasets popqa,hotpotqa,squad_v2 --policies none,rewrite,selective --n 500
"""

from __future__ import annotations

import argparse
import logging
import time
import uuid
from contextlib import ExitStack
from pathlib import Path
from typing import get_args

from tqdm import tqdm

from grounded_qa.config import Config, DatasetName, load_config
from grounded_qa.data.registry import Purpose
from grounded_qa.eval.harness import select_examples, trace_path
from grounded_qa.pipeline.policies import CorrectionPolicy, build_policy
from grounded_qa.pipeline.runner import build_pipeline
from grounded_qa.types import TraceRecord
from grounded_qa.utils.seed import seed_everything
from grounded_qa.utils.trace import TraceWriter, read_jsonl

POLICIES = ("none", "rewrite", "selective")
METHODS = ("verified_rag", "self_rag", "crag")
# Names people use for the datasets, mapped to the names in the config.
ALIASES = {"squad_v2": "squad2", "squad": "squad2", "hotpot_qa": "hotpotqa"}


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--datasets", required=True, help="comma-separated, e.g. popqa,squad_v2")
    parser.add_argument("--method", choices=METHODS, default="verified_rag")
    parser.add_argument("--policies", default=",".join(POLICIES), help="comma-separated")
    parser.add_argument("--n", type=int, required=True, help="questions per dataset")
    parser.add_argument("--split", choices=get_args(Purpose), default="eval")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    return parser.parse_args()


def parse_list(text: str, allowed: tuple[str, ...], what: str) -> list[str]:
    """Split a comma-separated option, map aliases and check every name."""
    names = [ALIASES.get(name.strip(), name.strip()) for name in text.split(",") if name.strip()]
    unknown = sorted(set(names) - set(allowed))
    if unknown or not names:
        raise SystemExit(f"unknown {what}: {', '.join(unknown) or '(none)'}; choose from {allowed}")
    return list(dict.fromkeys(names))


def policy_configs(
    config_path: str, overrides: list[str], policies: list[str]
) -> dict[str, Config]:
    """One config per policy: the given one with `policy.kind` set."""
    return {
        policy: load_config(config_path, [*overrides, f"policy.kind={policy}"])
        for policy in policies
    }


def done_ids(path: Path) -> set[str]:
    """The example ids already in a trace file."""
    return {row["result"]["example_id"] for row in read_jsonl(path)} if path.exists() else set()


def prepare(config: Config, datasets: list[str]) -> None:
    """Check the datasets are indexed, before any model loads, and seed everything."""
    unindexed = [name for name in datasets if name not in config.data.datasets]
    if unindexed:  # Before any model loads, not after the first datasets have run.
        raise SystemExit(
            f"{', '.join(unindexed)} not in data.datasets, so not in the index: add them to "
            "the config and run scripts/build_index.py first."
        )
    seed_everything(config.runtime.seed, config.runtime.deterministic)
    if config.runtime.tiny_mode:
        print("TINY MODE: these results only show that the code runs. Do not report them.")


def run_baseline(args: argparse.Namespace, datasets: list[str]) -> None:
    """Run Self-RAG or CRAG on the same questions as verified_rag, resumably."""
    from grounded_qa.baselines.build import build_baseline  # Never imported by the method.

    config = load_config(args.config, args.overrides)
    prepare(config, datasets)
    baseline = build_baseline(config, args.method)
    run_id, start = uuid.uuid4().hex[:12], time.perf_counter()
    for dataset in datasets:
        examples = select_examples(config, dataset, args.n, args.split)  # type: ignore[arg-type]
        path = trace_path(config, args.method, dataset, args.split)
        done = done_ids(path)
        todo = [e for e in examples if e.id not in done]
        print(f"{dataset}: {len(examples) - len(todo)} of {len(examples)} questions done")
        with TraceWriter(path) as writer:
            for example in tqdm(todo, desc=dataset, unit="question"):
                writer.write(
                    TraceRecord(
                        run_id=run_id,
                        experiment_hash=config.experiment_hash(),
                        tiny_mode=config.runtime.tiny_mode,
                        split=args.split,
                        gold_answers=tuple(example.gold_answers),
                        answerable=example.answerable,
                        result=baseline.run(example.id, example.dataset, example.question),
                    )
                )
        print(f"  {args.method}: {path}")
    print(f"Done in {time.perf_counter() - start:.0f} s")


def main() -> None:
    """Run the script."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    logging.getLogger("grounded_qa.utils.device").setLevel(logging.INFO)  # GPU memory.
    args = parse_args()
    datasets = parse_list(args.datasets, get_args(DatasetName), "datasets")
    if args.method != "verified_rag":
        run_baseline(args, datasets)
        return
    names = parse_list(args.policies, POLICIES, "policies")
    configs = policy_configs(args.config, args.overrides, names)
    base = configs[names[0]]
    prepare(base, datasets)

    pipeline = build_pipeline(base, "verified_rag")
    stages = pipeline.correction
    assert stages is not None  # noqa: S101  build_pipeline made a verified_rag pipeline.
    policies: dict[str, CorrectionPolicy] = {
        name: build_policy(configs[name].policy, stages.splitter) for name in names
    }
    run_id, start = uuid.uuid4().hex[:12], time.perf_counter()
    for dataset in datasets:
        examples = select_examples(base, dataset, args.n, args.split)  # type: ignore[arg-type]
        paths = {
            name: trace_path(configs[name], "verified_rag", dataset, args.split) for name in names
        }
        done = {name: done_ids(path) for name, path in paths.items()}
        todo = [e for e in examples if any(e.id not in done[name] for name in names)]
        print(f"{dataset}: {len(examples) - len(todo)} of {len(examples)} questions done")
        with ExitStack() as stack:
            writers = {name: stack.enter_context(TraceWriter(path)) for name, path in paths.items()}
            for example in tqdm(todo, desc=dataset, unit="question"):
                missing = {name: policies[name] for name in names if example.id not in done[name]}
                results = pipeline.run_policies(
                    example.id, example.dataset, example.question, missing
                )
                for name, result in results.items():
                    writers[name].write(
                        TraceRecord(
                            run_id=run_id,
                            experiment_hash=configs[name].experiment_hash(),
                            tiny_mode=base.runtime.tiny_mode,
                            split=args.split,
                            gold_answers=tuple(example.gold_answers),
                            answerable=example.answerable,
                            result=result,
                        )
                    )
        for name, path in paths.items():
            print(f"  {name}: {path}")
    print(f"Done in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
