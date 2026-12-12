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
from typing import get_args

from tqdm import tqdm

from grounded_qa.config import DatasetName, load_config
from grounded_qa.data.registry import Purpose
from grounded_qa.eval.harness import select_examples, trace_path
from grounded_qa.pipeline.runner import METHODS, build_pipeline
from grounded_qa.types import TraceRecord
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
