"""Labelled (claim, context) pairs for verifier validation: RAGTruth and LLM-AggreFact.

RAGTruth (Niu et al., ACL 2024) annotates hallucinated spans in LLM responses for
QA, summarization and data-to-text. Responses are split into sentences the way the
pipeline splits drafts, and a sentence is unsupported when it overlaps any annotated
span. All span types count, including `implicit_true` ones: they may be true, but
the context does not support them, and context support is what the verifier checks.
Responses whose quality is not "good" (incorrect refusals, truncations) are dropped.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from grounded_qa.config import AggreFactSource, RAGTruthSource
from grounded_qa.pipeline.splitter import BULLET, WORD
from grounded_qa.utils.files import atomic_path

logger = logging.getLogger(__name__)

Span = tuple[int, int]
RAGTRUTH_FILES = ("response", "source_info")
RAGTRUTH_SPLITS = {"train": "dev", "test": "test"}
RAGTRUTH_TASKS = ("QA", "Summary", "Data2txt")


@dataclass(frozen=True)
class CheckExample:
    """One claim, its context, and whether the context supports it."""

    dataset: str  # "ragtruth" or "aggrefact"
    split: str  # "dev" (threshold choice) or "test" (reporting)
    group: str  # The RAGTruth task, or the LLM-AggreFact source dataset.
    example_id: str
    context_id: str  # Shared by examples with the same context.
    title: str  # Goes in front of every context chunk, as passage titles do.
    context: str
    claim: str
    supported: bool


def download_ragtruth(source: RAGTruthSource, cache_dir: Path) -> dict[str, Path]:
    """Download the pinned RAGTruth files once, and check their hashes."""
    paths = {}
    for name in RAGTRUTH_FILES:
        path = cache_dir / "ragtruth" / source.revision / f"{name}.jsonl"
        if not path.exists():
            url = (
                f"https://raw.githubusercontent.com/{source.repository}/"
                f"{source.revision}/dataset/{name}.jsonl"
            )
            logger.info("Downloading %s", url)
            with urllib.request.urlopen(url, timeout=120) as response:
                payload = response.read()
            with atomic_path(path) as temporary:
                temporary.write_bytes(payload)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != source.sha256[name]:  # type: ignore[index]
            raise ValueError(f"{path} has sha256 {digest}, expected {source.sha256[name]}")  # type: ignore[index]
        paths[name] = path
    return paths


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read one JSON object per line."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def ragtruth_examples(
    responses: Iterable[Mapping[str, Any]],
    sources: Iterable[Mapping[str, Any]],
    split_sentences: Callable[[str], list[Span]],
    min_words: int,
) -> list[CheckExample]:
    """Turn RAGTruth responses into one labelled example per response sentence."""
    by_id = {source["source_id"]: source for source in sources}
    examples = []
    dropped: Counter[str] = Counter()
    for response in responses:
        if response["quality"] != "good":
            dropped[response["quality"]] += 1
            continue
        source = by_id[response["source_id"]]
        task = source["task_type"]
        title, context = render_source(task, source["source_info"])
        text = response["response"]
        labels = [(label["start"], label["end"]) for label in response["labels"]]
        for number, (start, end) in enumerate(response_sentences(text, split_sentences, min_words)):
            examples.append(
                CheckExample(
                    dataset="ragtruth",
                    split=RAGTRUTH_SPLITS[response["split"]],
                    group=task,
                    example_id=f"ragtruth:{response['id']}:{number}",
                    context_id=f"ragtruth:{response['source_id']}",
                    title=title,
                    context=context,
                    claim=" ".join(text[start:end].split()),
                    supported=not any(overlaps((start, end), label) for label in labels),
                )
            )
    if dropped:
        logger.info("Dropped RAGTruth responses by quality: %s", dict(dropped))
    return examples


def render_source(task: str, info: Any) -> tuple[str, str]:
    """Return the title and text of a RAGTruth source, as the response's model saw it."""
    if task == "QA":
        return str(info["question"]), str(info["passages"])
    if task == "Summary":
        return "", str(info)
    if task == "Data2txt":
        return "", json.dumps(info, ensure_ascii=False)
    raise ValueError(f"unknown RAGTruth task {task!r}")


def response_sentences(
    text: str, split_sentences: Callable[[str], list[Span]], min_words: int
) -> list[Span]:
    """Find the sentence spans of a response, line by line, without list markers.

    Sentences under `min_words` words merge into the previous sentence of their line
    (a short first sentence into the next one), as the claim splitter merges them.
    """
    spans: list[Span] = []
    for line in re.finditer(r"[^\n]+", text):
        offset = line.start()
        body = line.group()
        bullet = BULLET.match(body.lstrip())
        if bullet:
            skip = len(body) - len(body.lstrip()) + bullet.end()
            offset, body = offset + skip, body[skip:]
        found = [
            (offset + start, offset + end)
            for start, end in split_sentences(body)
            if WORD.search(body[start:end])
        ]
        spans += merge_short_spans(found, text, min_words)
    return spans


def merge_short_spans(spans: list[Span], text: str, min_words: int) -> list[Span]:
    """Merge spans under `min_words` words into a neighbour, as `merge_short` does."""
    merged: list[Span] = []
    for span in spans:
        if merged and words(text, span) < min_words:
            merged[-1] = (merged[-1][0], span[1])
        else:
            merged.append(span)
    if len(merged) > 1 and words(text, merged[0]) < min_words:
        merged[:2] = [(merged[0][0], merged[1][1])]
    return merged


def words(text: str, span: Span) -> int:
    """Count the words in a span."""
    return len(WORD.findall(text[span[0] : span[1]]))


def overlaps(first: Span, second: Span) -> bool:
    """Whether two half-open character ranges share a character."""
    return first[0] < second[1] and second[0] < first[1]


def aggrefact_examples(source: AggreFactSource) -> list[CheckExample]:
    """Load LLM-AggreFact's dev and test splits. Needs a token with access to it."""
    from datasets import load_dataset

    rows = load_dataset(source.path, revision=source.revision)
    examples = []
    for split in ("dev", "test"):
        for number, row in enumerate(rows[split]):
            examples.append(
                CheckExample(
                    dataset="aggrefact",
                    split=split,
                    group=str(row["dataset"]),
                    example_id=f"aggrefact:{split}:{number}",
                    context_id="aggrefact:" + hashlib.sha256(row["doc"].encode()).hexdigest()[:16],
                    title="",
                    context=row["doc"],
                    claim=row["claim"],
                    supported=int(row["label"]) == 1,
                )
            )
    return examples


def stratified_sample(examples: Sequence[CheckExample], size: int, seed: int) -> list[CheckExample]:
    """Draw `size` examples, keeping the share of every (group, label) cell.

    Cell sizes are rounded by largest remainder. The draw depends only on the
    examples, `size` and `seed`, and the result is ordered by example id.
    """
    if size >= len(examples):
        return sorted(examples, key=lambda example: example.example_id)
    cells: defaultdict[tuple[str, bool], list[CheckExample]] = defaultdict(list)
    for example in examples:
        cells[(example.group, example.supported)].append(example)
    keys = sorted(cells)
    quotas = {key: size * len(cells[key]) / len(examples) for key in keys}
    counts = {key: int(quotas[key]) for key in keys}
    leftover = size - sum(counts.values())
    for key in sorted(keys, key=lambda key: (counts[key] - quotas[key], key))[:leftover]:
        counts[key] += 1
    chosen = []
    for key in keys:
        members = sorted(cells[key], key=lambda example: example.example_id)
        chosen += random.Random(f"{seed}:{key}").sample(members, counts[key])
    return sorted(chosen, key=lambda example: example.example_id)
