"""Answer questions with one method and write one trace line per question.

Questions come from the eval split, or with `--split calibration` from the
calibration split, whose verified_rag traces are what the gate threshold is fitted on.

Questions already in the trace file are skipped, so an interrupted run can be resumed
with the same command. The first n questions are always the same for a given seed.
"""

from __future__ import annotations

import argparse
import logging
import time
import uuid
from pathlib import Path
from typing import get_args

from tqdm import tqdm

from grounded_qa.config import Config, DatasetName, load_config
from grounded_qa.data import get_loader
from grounded_qa.data.registry import Purpose, split_and_limit
from grounded_qa.pipeline.runner import METHODS, build_pipeline
from grounded_qa.types import QAExample, TraceRecord
from grounded_qa.utils.seed import seed_everything
from grounded_qa.utils.trace import TraceWriter, read_jsonl


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--dataset", required=True, choices=get_args(DatasetName))
    parser.add_argument("--n", type=int, required=True, help="number of questions")
    parser.add_argument("--split", choices=get_args(Purpose), default="eval")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    return parser.parse_args()


def select_examples(
    config: Config, dataset: DatasetName, n: int, purpose: Purpose
) -> list[QAExample]:
    """Return the first n sampled questions of one split of a dataset in the index."""
    if dataset not in config.data.datasets:
        raise SystemExit(
            f"{dataset} is not in data.datasets, so its passages are not in the index. "
            f"Add it to the config and run scripts/build_index.py first."
        )
    loader = get_loader(config.data, dataset)
    split, limit = split_and_limit(config.data, loader.source, purpose)
    if n > limit:
        raise SystemExit(f"--n {n} is above the {purpose} limit ({limit}) in data")
    return loader.load(split, n, config.runtime.seed)


def trace_path(config: Config, method: str, dataset: str, purpose: Purpose = "eval") -> Path:
    """Name traces by method, policy, dataset, split and experiment, so runs never mix."""
    label = f"{method}-{config.policy.kind}" if method == "verified_rag" else method
    split = "" if purpose == "eval" else f"_{purpose}"
    name = f"{label}_{dataset}{split}_{config.experiment_hash()[:10]}.jsonl"
    return config.runtime.trace_dir / name


def main() -> None:
    """Run the script."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    args = parse_args()
    config = load_config(args.config, args.overrides)
    seed_everything(config.runtime.seed, config.runtime.deterministic)
    examples = select_examples(config, args.dataset, args.n, args.split)
    path = trace_path(config, args.method, args.dataset, args.split)
    done = (
        {record["result"]["example_id"] for record in read_jsonl(path)} if path.exists() else set()
    )
    todo = [example for example in examples if example.id not in done]
    print(f"{len(examples) - len(todo)} of {len(examples)} questions already in {path}")
    if not todo:
        return

    pipeline = build_pipeline(config, args.method)
    run_id, start = uuid.uuid4().hex[:12], time.perf_counter()
    with TraceWriter(path) as writer:
        for example in tqdm(todo, desc=args.method, unit="question"):
            result = pipeline.run(example.id, example.dataset, example.question)
            writer.write(
                TraceRecord(
                    run_id=run_id,
                    experiment_hash=config.experiment_hash(),
                    tiny_mode=config.runtime.tiny_mode,
                    split=args.split,
                    gold_answers=tuple(example.gold_answers),
                    answerable=example.answerable,
                    result=result,
                )
            )
    print(f"Answered {len(todo)} questions in {time.perf_counter() - start:.0f} s: {path}")


if __name__ == "__main__":
    main()
