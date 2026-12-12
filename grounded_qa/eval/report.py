"""Summarizing trace files into a results table."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from statistics import mean

from grounded_qa.eval.metrics import citation_rate, contains_answer, exact_match, token_f1
from grounded_qa.types import TraceRecord

COLUMNS = (
    "method",
    "dataset",
    "n",
    "unans.",
    "answered",
    "EM",
    "F1",
    "contains",
    "cited",
    "seconds",
    "prompt tok",
    "new tok",
    "cached",
)


def summarize(records: Iterable[TraceRecord]) -> list[dict[str, str]]:
    """Return one table row per (method, dataset), verified_rag labelled by its policy.

    Answer metrics are averaged over answerable questions only; `unans.` counts the
    others. `answered` is the share of questions given an answer: below 100 only when
    the gate withholds some or correction deleted every claim. Withheld answers
    score 0. `cited` is the mean share of cited sentences, and `seconds` the mean
    latency, which is only meaningful when `cached` is 0.
    """
    groups: defaultdict[tuple[str, str], list[TraceRecord]] = defaultdict(list)
    for record in records:
        groups[(method_label(record), record.result.dataset)].append(record)
    return [_row(method, dataset, group) for (method, dataset), group in sorted(groups.items())]


def method_label(record: TraceRecord) -> str:
    """The method, with the correction policy for verified_rag."""
    correction = record.result.correction
    return f"{record.result.method}:{correction.policy}" if correction else record.result.method


def format_table(rows: Sequence[dict[str, str]]) -> str:
    """Render rows as a Markdown table."""
    widths = {column: max([len(column), *(len(row[column]) for row in rows)]) for column in COLUMNS}
    lines = [
        "| " + " | ".join(column.ljust(widths[column]) for column in COLUMNS) + " |",
        "|" + "|".join("-" * (widths[column] + 2) for column in COLUMNS) + "|",
    ]
    for row in rows:
        lines.append(
            "| " + " | ".join(row[column].ljust(widths[column]) for column in COLUMNS) + " |"
        )
    return "\n".join(lines)


def _row(method: str, dataset: str, records: Sequence[TraceRecord]) -> dict[str, str]:
    answerable = [record for record in records if record.answerable]

    def score(metric: Callable[[str | None, Sequence[str]], float]) -> str:
        if not answerable:
            return "-"
        values = [metric(r.result.final_answer, r.gold_answers) for r in answerable]
        return f"{100 * mean(values):.1f}"

    rates = [
        rate
        for record in records
        if (rate := citation_rate(record.result.final_answer)) is not None
    ]
    results = [record.result for record in records]
    return {
        "method": method,
        "dataset": dataset,
        "n": str(len(records)),
        "unans.": str(len(records) - len(answerable)),
        "answered": f"{100 * mean(r.result.final_answer is not None for r in records):.0f}",
        "EM": score(exact_match),
        "F1": score(token_f1),
        "contains": score(contains_answer),
        "cited": f"{100 * mean(rates):.1f}" if method != "no_rag" and rates else "-",
        "seconds": f"{mean(sum(r.stage_seconds.values()) for r in results):.2f}",
        "prompt tok": f"{mean(r.prompt_tokens for r in results):.0f}",
        "new tok": f"{mean(r.completion_tokens for r in results):.0f}",
        "cached": str(sum(r.cache_hits > 0 for r in results)),
    }
