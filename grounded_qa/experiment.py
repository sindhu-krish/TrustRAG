"""Run verified_rag with several policies on the same drafts, resumably.

Shared by scripts/run_experiment.py and scripts/run_ablations.py.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path

from tqdm import tqdm

from grounded_qa.config import Config, DatasetName
from grounded_qa.data.registry import Purpose
from grounded_qa.eval.harness import select_examples, trace_path
from grounded_qa.pipeline.policies import CorrectionPolicy, build_policy
from grounded_qa.pipeline.runner import Pipeline
from grounded_qa.types import TraceRecord
from grounded_qa.utils.trace import TraceWriter, read_jsonl


def done_ids(path: Path) -> set[str]:
    """The example ids already in a trace file."""
    return {row["result"]["example_id"] for row in read_jsonl(path)} if path.exists() else set()


def group_policies(
    pipeline: Pipeline, configs: Mapping[str, Config]
) -> dict[str, CorrectionPolicy]:
    """One correction policy per config, all with the pipeline's splitter."""
    stages = pipeline.correction
    if stages is None:
        raise ValueError("policies correct verified_rag drafts only")
    return {name: build_policy(config.policy, stages.splitter) for name, config in configs.items()}


def run_policy_group(
    pipeline: Pipeline,
    configs: Mapping[str, Config],
    datasets: Sequence[DatasetName],
    n: int,
    split: Purpose,
    run_id: str,
) -> dict[tuple[str, str], Path]:
    """Correct each question's draft with every config's policy, writing one trace per config.

    The configs must differ only in `policy`: the pipeline drafts, splits and
    verifies each question once, and every policy corrects that same draft. A
    question already in a config's trace file is not run again for it.

    Returns:
        The trace file of every (config name, dataset).
    """
    if not configs:
        raise ValueError("no configs to run")
    base = next(iter(configs.values()))
    policies = group_policies(pipeline, configs)
    written: dict[tuple[str, str], Path] = {}
    for dataset in datasets:
        examples = select_examples(base, dataset, n, split)
        paths = {
            name: trace_path(config, "verified_rag", dataset, split)
            for name, config in configs.items()
        }
        done = {name: done_ids(path) for name, path in paths.items()}
        todo = [e for e in examples if any(e.id not in done[name] for name in configs)]
        print(f"{dataset}: {len(examples) - len(todo)} of {len(examples)} questions done")
        with ExitStack() as stack:
            writers = {name: stack.enter_context(TraceWriter(path)) for name, path in paths.items()}
            for example in tqdm(todo, desc=dataset, unit="question"):
                missing = {name: policies[name] for name in configs if example.id not in done[name]}
                results = pipeline.run_policies(
                    example.id, example.dataset, example.question, missing
                )
                for name, result in results.items():
                    writers[name].write(
                        TraceRecord(
                            run_id=run_id,
                            experiment_hash=configs[name].experiment_hash(),
                            tiny_mode=base.runtime.tiny_mode,
                            split=split,
                            gold_answers=tuple(example.gold_answers),
                            answerable=example.answerable,
                            result=result,
                        )
                    )
        written |= {(name, dataset): path for name, path in paths.items()}
    return written
