"""Annotators' labels: one JSONL file per annotator, appended on every save.

A file is a log: saving an item again appends a new line, and the latest line
for an item is its label. Annotators never write to each other's files, so two
annotators can label at the same time.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

from pydantic import Field, model_validator

from grounded_qa.audit.sample import AnswerLabel, AuditItem, ClaimLabel
from grounded_qa.types import Record
from grounded_qa.utils.trace import read_jsonl

ANNOTATOR = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


class ItemLabel(Record):
    """One annotator's labels for one item."""

    item_id: str
    annotator: str
    saved_at: str  # ISO 8601, UTC.
    claims: dict[str, ClaimLabel]  # Claim key -> label.
    draft_answer: AnswerLabel
    corrected_answer: AnswerLabel | None  # None when there was nothing left to show.
    notes: str = ""
    seconds: float | None = Field(default=None, ge=0)  # Time spent on the item.

    @model_validator(mode="after")
    def _annotator_is_a_file_name(self) -> ItemLabel:
        check_annotator(self.annotator)
        return self


def check_annotator(name: str) -> str:
    """An annotator id, safe as a file name.

    Raises:
        ValueError: for anything but 1-40 letters, digits, '-' or '_'.
    """
    if not ANNOTATOR.match(name):
        raise ValueError("an annotator id is 1-40 letters, digits, '-' or '_'")
    return name


def labels_path(labels_dir: Path, annotator: str) -> Path:
    """The annotator's own label file."""
    return labels_dir / f"{check_annotator(annotator)}.jsonl"


def missing_labels(item: AuditItem, label: ItemLabel) -> list[str]:
    """What a label still lacks for this item: claim keys, and answers."""
    missing = [claim.key for claim in item.claims() if claim.key not in label.claims]
    if item.corrected_answer.strip() and label.corrected_answer is None:
        missing.append("corrected answer")
    unknown = sorted(set(label.claims) - {claim.key for claim in item.claims()})
    if unknown:
        raise ValueError(f"{item.item_id} has no claims {unknown}")
    return missing


def save_label(labels_dir: Path, item: AuditItem, label: ItemLabel) -> Path:
    """Append a complete label to its annotator's file.

    Raises:
        ValueError: if the label is for another item or misses a claim or answer.
    """
    if label.item_id != item.item_id:
        raise ValueError("the label is for another item")
    missing = missing_labels(item, label)
    if missing:
        raise ValueError(f"label every claim and answer first: {', '.join(missing)}")
    path = labels_path(labels_dir, label.annotator)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(label.model_dump_json() + "\n")
    return path


def now() -> str:
    """The current time, for `saved_at`."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_labels(path: Path) -> dict[str, ItemLabel]:
    """An annotator's latest label per item; none if the file does not exist."""
    if not path.exists():
        return {}
    found: dict[str, ItemLabel] = {}
    for row in read_jsonl(path):
        label = ItemLabel.model_validate(row)
        found[label.item_id] = label
    return found


def annotators(labels_dir: Path) -> list[str]:
    """The annotators with a label file."""
    return sorted(path.stem for path in labels_dir.glob("*.jsonl"))


def read_all(labels_dir: Path, names: Sequence[str] = ()) -> dict[str, dict[str, ItemLabel]]:
    """Annotator -> item -> label, for the given annotators or all of them."""
    return {
        name: read_labels(labels_path(labels_dir, name)) for name in names or annotators(labels_dir)
    }


def check_against(items: Mapping[str, AuditItem], labels: Mapping[str, ItemLabel]) -> None:
    """Fail if labels name items or claims the sample does not have.

    Raises:
        ValueError: for labels from another sample.
    """
    for item_id, label in labels.items():
        if item_id not in items:
            raise ValueError(f"{item_id} is not in the sample: labels from another sample?")
        missing_labels(items[item_id], label)
