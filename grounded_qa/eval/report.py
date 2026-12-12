"""The results report: markdown tables and CSV rows from per-question scores.

Rows are grouped by (method label, dataset). Rates are fractions in the CSVs and
percentages in the markdown. Undefined values are empty in the CSVs and "-" in the
markdown.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from grounded_qa.config import EvalConfig
from grounded_qa.eval import rates
from grounded_qa.eval.rates import Metric
from grounded_qa.eval.scoring import QuestionScore
from grounded_qa.eval.stats import (
    Interval,
    bootstrap_intervals,
    mcnemar,
    pair_up,
    paired_bootstrap,
)

SIGNALS = ("support_fraction", "model_confidence")
Row = dict[str, object]


def metrics(config: EvalConfig) -> dict[str, Metric]:
    """Every headline metric, by its CSV name. All are rates in [0, 1]."""
    found: dict[str, Metric] = {}
    for stage in rates.STAGES:
        found[f"accuracy_{stage}"] = rates.accuracy(stage)
    for stage in ("draft", "final"):
        found[f"em_{stage}"] = rates.mean_answer(stage, "em")
        found[f"f1_{stage}"] = rates.mean_answer(stage, "f1")
    found |= {
        "harm_rate": rates.harm_rate,
        "fix_rate": rates.fix_rate,
        "harm_after_gate": rates.harm_after_gate,
        "fix_after_gate": rates.fix_after_gate,
        "over_abstention": rates.over_abstention_rate,
        "coverage": rates.coverage,
        "selective_accuracy": rates.selective_accuracy,
        "unanswerable_f1": rates.unanswerable_f1,
    }
    for stage in ("draft", "final"):
        found[f"unsupported_{stage}"] = rates.unsupported_claim_rate(stage)
        found[f"citation_recall_{stage}"] = rates.citation_recall(stage)
        found[f"citation_precision_{stage}"] = rates.citation_precision(stage)
        found[f"invalid_citations_{stage}"] = rates.invalid_citation_rate(stage)
    found["cited_sentences"] = rates.cited_sentences
    for signal in SIGNALS:
        found[f"aurc_{signal}"] = rates.aurc(signal)
        found[f"ece_{signal}"] = rates.signal_calibration_error(signal, config.calibration_bins)
    return found


# The metrics that get a bootstrap interval.
INTERVALS = (
    "accuracy_draft",
    "accuracy_corrected",
    "accuracy_final",
    "f1_final",
    "harm_rate",
    "fix_rate",
    "harm_after_gate",
    "coverage",
    "selective_accuracy",
    "unanswerable_f1",
    "unsupported_final",
    "citation_recall_final",
    "citation_precision_final",
    "aurc_support_fraction",
)


@dataclass(frozen=True)
class GroupResult:
    """All results of one (method, dataset) group."""

    group: str
    dataset: str
    questions: tuple[QuestionScore, ...]
    values: dict[str, float | None]
    intervals: dict[str, Interval | None]
    transitions: dict[str, int]
    curves: dict[str, list[rates.CurvePoint] | None]
    latency: dict[str, rates.Spread]
    tokens: rates.Spread | None
    detection: rates.Detection | None


def group_questions(
    questions: Iterable[QuestionScore],
) -> dict[tuple[str, str], list[QuestionScore]]:
    """Questions by (method label, dataset), in sorted order.

    Raises:
        ValueError: if a group has the same question twice.
    """
    groups: defaultdict[tuple[str, str], list[QuestionScore]] = defaultdict(list)
    for question in questions:
        groups[(question.group, question.dataset)].append(question)
    for (group, dataset), members in groups.items():
        ids = [q.example_id for q in members]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{group} on {dataset} has duplicate questions: pass each trace once")
    return dict(sorted(groups.items()))


def evaluate_groups(
    questions: Iterable[QuestionScore], config: EvalConfig, seed: int
) -> list[GroupResult]:
    """Compute every metric, with intervals, for every group."""
    found = metrics(config)
    results = []
    for (group, dataset), members in group_questions(questions).items():
        results.append(
            GroupResult(
                group=group,
                dataset=dataset,
                questions=tuple(members),
                values={name: metric(members) for name, metric in found.items()},
                intervals=bootstrap_intervals(
                    members,
                    {name: found[name] for name in INTERVALS},
                    config.num_bootstrap,
                    config.confidence_level,
                    seed,
                ),
                transitions=rates.transitions(members),
                curves={signal: rates.risk_coverage(members, signal) for signal in SIGNALS},
                latency=rates.stage_latency(members),
                tokens=rates.tokens_per_query(members),
                detection=rates.unanswerable_detection(members),
            )
        )
    return results


# Paired comparisons: (metric name, McNemar outcome stage or None).
PAIRED = (
    ("accuracy_corrected", "corrected"),
    ("accuracy_final", "final"),
    ("harm_rate", None),
    ("selective_accuracy", None),
)


def paired_rows(results: Sequence[GroupResult], config: EvalConfig, seed: int) -> list[Row]:
    """Every pair of groups on one dataset: the difference b - a, with tests.

    The paired bootstrap resamples the shared questions. McNemar tests correctness
    on the shared answerable questions.
    """
    found = metrics(config)
    rows: list[Row] = []
    by_dataset: defaultdict[str, list[GroupResult]] = defaultdict(list)
    for result in results:
        by_dataset[result.dataset].append(result)
    for dataset, members in sorted(by_dataset.items()):
        for a, b in combinations(members, 2):
            left, right = pair_up(a.questions, b.questions)
            if not left:
                continue
            for name, stage in PAIRED:
                test = paired_bootstrap(
                    left, right, found[name], config.num_bootstrap, config.confidence_level, seed
                )
                if test.difference is None:
                    continue
                row: Row = {
                    "dataset": dataset,
                    "a": a.group,
                    "b": b.group,
                    "metric": name,
                    "pairs": test.pairs,
                    "value_a": test.a,
                    "value_b": test.b,
                    "difference": test.difference,
                    "low": test.interval.low if test.interval else None,
                    "high": test.interval.high if test.interval else None,
                    "bootstrap_p": test.p_value,
                    "mcnemar_only_a": None,
                    "mcnemar_only_b": None,
                    "mcnemar_p": None,
                }
                if stage is not None:
                    pairs = [(x, y) for x, y in zip(left, right, strict=True) if x.answerable]
                    exact = mcnemar(
                        [getattr(x, stage).correct for x, _ in pairs],
                        [getattr(y, stage).correct for _, y in pairs],
                    )
                    row |= {
                        "mcnemar_only_a": exact.only_a,
                        "mcnemar_only_b": exact.only_b,
                        "mcnemar_p": exact.p_value,
                    }
                rows.append(row)
    return rows


def count(transitions: Mapping[str, int], draft: str, key: str) -> int:
    """One cell of the transition table."""
    return transitions.get(f"draft_{draft}_{key}", 0)


def main_rows(results: Sequence[GroupResult], claim_scorer: str) -> list[Row]:
    """One CSV row per group: every metric, its interval, and the counts."""
    rows = []
    for result in results:
        t = result.transitions
        harmed = count(t, "c", "corrected_w")
        fixed = count(t, "w", "corrected_c")
        row: Row = {
            "method": result.group,
            "dataset": result.dataset,
            "n": len(result.questions),
            "unanswerable": sum(not q.answerable for q in result.questions),
            "harm_count": harmed,
            "harm_denominator": harmed + count(t, "c", "corrected_c"),
            "fix_count": fixed,
            "fix_denominator": fixed + count(t, "w", "corrected_w"),
        }
        for name, value in result.values.items():
            row[name] = value
            if name in result.intervals:
                interval = result.intervals[name]
                row[f"{name}_low"] = interval.low if interval else None
                row[f"{name}_high"] = interval.high if interval else None
        detection = result.detection
        row["unanswerable_precision"] = detection.precision if detection else None
        row["unanswerable_recall"] = detection.recall if detection else None
        total = result.latency.get("total")
        row["seconds_mean"] = total.mean if total else None
        row["seconds_p95"] = total.p95 if total else None
        row["tokens_mean"] = result.tokens.mean if result.tokens else None
        row["tokens_p95"] = result.tokens.p95 if result.tokens else None
        row["cached_questions"] = sum(q.cache_hits > 0 for q in result.questions)
        row["claim_scorer"] = claim_scorer
        rows.append(row)
    return rows


def transition_rows(results: Sequence[GroupResult]) -> list[Row]:
    """The 2x2 draft-to-corrected table, and draft-to-final, as long rows."""
    rows: list[Row] = []
    for result in results:
        for draft in ("c", "w"):
            row: Row = {
                "method": result.group,
                "dataset": result.dataset,
                "draft": "correct" if draft == "c" else "wrong",
                "corrected_correct": count(result.transitions, draft, "corrected_c"),
                "corrected_wrong": count(result.transitions, draft, "corrected_w"),
            }
            for key in ("c", "w", "withheld"):
                name = f"draft_{draft}_final_{key}"
                label = {"c": "correct", "w": "wrong", "withheld": "withheld"}[key]
                row[f"final_{label}"] = result.transitions.get(name)
            rows.append(row)
    return rows


def curve_rows(results: Sequence[GroupResult]) -> list[Row]:
    """Every point of every risk-coverage curve."""
    return [
        {
            "method": result.group,
            "dataset": result.dataset,
            "signal": signal,
            "threshold": point.threshold,
            "answered": point.answered,
            "coverage": point.coverage,
            "risk": point.risk,
        }
        for result in results
        for signal, points in result.curves.items()
        for point in points or []
    ]


def latency_rows(results: Sequence[GroupResult]) -> list[Row]:
    """Mean and p95 latency per stage."""
    return [
        {
            "method": result.group,
            "dataset": result.dataset,
            "stage": stage,
            "mean_seconds": spread.mean,
            "p95_seconds": spread.p95,
            "n": spread.n,
        }
        for result in results
        for stage, spread in result.latency.items()
    ]


def write_csv(path: Path, rows: Sequence[Row]) -> None:
    """Write rows with the union of their keys as columns, in first-seen order."""
    columns = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row[key] for key in columns})


def percent(value: float | None) -> str:
    """A rate as a percentage with one decimal, or "-"."""
    return "-" if value is None else f"{100 * value:.1f}"


def with_interval(result: GroupResult, name: str) -> str:
    """A rate and its interval, as "12.3 [8.1, 16.0]"."""
    value, interval = result.values[name], result.intervals.get(name)
    if value is None:
        return "-"
    if interval is None:
        return percent(value)
    return f"{percent(value)} [{percent(interval.low)}, {percent(interval.high)}]"


def share(numerator: int, denominator: int) -> str:
    """A count and its percentage, as "3/40 (7.5%)"."""
    if not denominator:
        return "-"
    return f"{numerator}/{denominator} ({100 * numerator / denominator:.1f}%)"


def seconds(spread: rates.Spread | None) -> str:
    """Mean and p95 seconds, as "1.20 / 2.31"."""
    return "-" if spread is None else f"{spread.mean:.2f} / {spread.p95:.2f}"


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """A markdown table."""
    widths = [max([len(h), *(len(row[i]) for row in rows)]) for i, h in enumerate(header)]
    lines = [
        "| " + " | ".join(h.ljust(w) for h, w in zip(header, widths, strict=True)) + " |",
        "|" + "|".join("-" * (w + 2) for w in widths) + "|",
    ]
    lines += [
        "| " + " | ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) + " |"
        for row in rows
    ]
    return "\n".join(lines)


def markdown(
    results: Sequence[GroupResult],
    paired: Sequence[Row],
    config: EvalConfig,
    claim_scorer: str,
    notes: Sequence[str],
) -> str:
    """The whole report as markdown."""
    level = f"{100 * config.confidence_level:.0f}%"
    names = [(r.group, r.dataset, str(len(r.questions))) for r in results]
    parts = ["# Results", ""]
    parts += [f"> {note}" for note in notes]
    parts += [
        "",
        f"Rates are percentages, with {level} bootstrap intervals over questions "
        f"({config.num_bootstrap} resamples) in brackets. Correctness uses "
        f"`{config.correctness_metric}`; accuracy, EM, F1, harm and fix count answerable "
        "questions only. *Corrected* is the answer before the gate, *final* the shown "
        "answer after it (withheld counts as wrong).",
        "",
        "## Correctness",
        "",
        table(
            ["method", "dataset", "n", "unans.", "acc draft", "acc corrected", "acc final",
             "EM draft", "EM final", "F1 draft", "F1 final"],
            [
                (*name, str(sum(not q.answerable for q in r.questions)),
                 with_interval(r, "accuracy_draft"), with_interval(r, "accuracy_corrected"),
                 with_interval(r, "accuracy_final"), percent(r.values["em_draft"]),
                 percent(r.values["em_final"]), percent(r.values["f1_draft"]),
                 with_interval(r, "f1_final"))
                for name, r in zip(names, results, strict=True)
            ],
        ),
        "",
        "## Harm and fix",
        "",
        "Harm: draft correct, corrected answer wrong (before the gate). Fix: draft wrong, "
        "corrected answer correct. *After gate* also counts withheld answers as wrong. "
        "Over-abstention: withheld although the corrected answer was correct.",
        "",
        table(
            ["method", "dataset", "n", "harm", "harm CI", "fix", "fix CI", "harm after gate",
             "fix after gate", "over-abstention"],
            [
                (*name,
                 share(count(r.transitions, "c", "corrected_w"),
                       count(r.transitions, "c", "corrected_w")
                       + count(r.transitions, "c", "corrected_c")),
                 with_interval(r, "harm_rate"),
                 share(count(r.transitions, "w", "corrected_c"),
                       count(r.transitions, "w", "corrected_c")
                       + count(r.transitions, "w", "corrected_w")),
                 with_interval(r, "fix_rate"), with_interval(r, "harm_after_gate"),
                 percent(r.values["fix_after_gate"]), percent(r.values["over_abstention"]))
                for name, r in zip(names, results, strict=True)
            ],
        ),
        "",
        "### Transitions",
        "",
        "Answerable questions, by the draft's outcome (rows) and the corrected and final "
        "outcomes (columns).",
        "",
    ]
    for r in results:
        parts += [
            f"**{r.group}, {r.dataset}**",
            "",
            table(
                ["draft", "corrected correct", "corrected wrong", "final correct",
                 "final wrong", "final withheld"],
                [
                    (label, str(count(r.transitions, d, "corrected_c")),
                     str(count(r.transitions, d, "corrected_w")),
                     *(
                         "-" if (v := r.transitions.get(f"draft_{d}_final_{k}")) is None
                         else str(v)
                         for k in ("c", "w", "withheld")
                     ))
                    for d, label in (("c", "correct"), ("w", "wrong"))
                ],
            ),
            "",
        ]
    parts += [
        "## Faithfulness and citations",
        "",
        f"Claims scored by {claim_scorer}. Unsupported: claims the verifier does not "
        "support against all the answer's passages. Citation recall and precision follow "
        "ALCE; invalid: citation numbers that name no passage. Withheld answers have no "
        "claims. *Cited*: share of the shown answers' sentences that carry a citation, "
        "the one citation figure the baselines without claims have.",
        "",
        table(
            ["method", "dataset", "n", "unsupported draft", "unsupported final",
             "cit. recall draft", "cit. recall final", "cit. precision draft",
             "cit. precision final", "invalid draft", "invalid final", "cited"],
            [
                (*name, percent(r.values["unsupported_draft"]),
                 with_interval(r, "unsupported_final"),
                 percent(r.values["citation_recall_draft"]),
                 with_interval(r, "citation_recall_final"),
                 percent(r.values["citation_precision_draft"]),
                 with_interval(r, "citation_precision_final"),
                 percent(r.values["invalid_citations_draft"]),
                 percent(r.values["invalid_citations_final"]),
                 percent(r.values["cited_sentences"]))
                for name, r in zip(names, results, strict=True)
            ],
        ),
        "",
        "## Abstention",
        "",
        "Coverage and selective accuracy count every question; answering an unanswerable "
        "one is an error. AURC: mean risk of the corrected answers over the "
        "risk-coverage curve from a sweep of the stored signal (lower is better). "
        "Unanswerable detection treats withholding as predicting *unanswerable*.",
        "",
        table(
            ["method", "dataset", "n", "coverage", "selective acc", "AURC support",
             "AURC model conf.", "ECE support", "unans. P", "unans. R", "unans. F1"],
            [
                (*name, with_interval(r, "coverage"), with_interval(r, "selective_accuracy"),
                 with_interval(r, "aurc_support_fraction"),
                 percent(r.values["aurc_model_confidence"]),
                 percent(r.values["ece_support_fraction"]),
                 percent(r.detection.precision if r.detection else None),
                 percent(r.detection.recall if r.detection else None),
                 with_interval(r, "unanswerable_f1"))
                for name, r in zip(names, results, strict=True)
            ],
        ),
        "",
        "## Cost",
        "",
        "Seconds and tokens per question, as mean / p95. Latency means nothing for "
        "questions served from the cache (`cached`).",
        "",
        table(
            ["method", "dataset", "n", "cached", "total s", "tokens",
             *(f"{stage} s" for stage in stages(results))],
            [
                (*name, str(sum(q.cache_hits > 0 for q in r.questions)),
                 seconds(r.latency.get("total")),
                 "-" if r.tokens is None else f"{r.tokens.mean:.0f} / {r.tokens.p95:.0f}",
                 *(seconds(r.latency.get(stage)) for stage in stages(results)))
                for name, r in zip(names, results, strict=True)
            ],
        ),
        "",
        "## Paired comparisons",
        "",
        f"b - a on the questions both answered, with a {level} paired bootstrap interval "
        "and its two-sided p-value; McNemar's exact test on correctness where it applies.",
        "",
        table(
            ["dataset", "a", "b", "metric", "pairs", "a", "b", "b - a", "interval",
             "bootstrap p", "McNemar p"],
            [
                (str(row["dataset"]), str(row["a"]), str(row["b"]), str(row["metric"]),
                 str(row["pairs"]), percent(number(row["value_a"])),
                 percent(number(row["value_b"])), percent(number(row["difference"])),
                 "-" if row["low"] is None
                 else f"[{percent(number(row['low']))}, {percent(number(row['high']))}]",
                 p_value(row["bootstrap_p"]), p_value(row["mcnemar_p"]))
                for row in paired
            ],
        ) if paired else "No two groups share questions.",
        "",
    ]
    return "\n".join(parts)


def stages(results: Sequence[GroupResult]) -> list[str]:
    """The pipeline stages any group timed, in pipeline order."""
    order = ["retrieve", "generate", "split", "verify", "model_confidence", "correct", "gate"]
    found = {stage for r in results for stage in r.latency if stage != "total"}
    return [s for s in order if s in found] + sorted(found - set(order))


def number(value: object) -> float | None:
    """A CSV cell as a float, or None."""
    return None if value is None else float(value)  # type: ignore[arg-type]


def p_value(value: object) -> str:
    """A p-value with three decimals, or "-"."""
    return "-" if value is None else f"{float(value):.3f}"  # type: ignore[arg-type]


def write_report(
    out: Path,
    questions: Sequence[QuestionScore],
    config: EvalConfig,
    seed: int,
    claim_scorer: str,
    notes: Sequence[str],
) -> str:
    """Write results.md and the CSVs into `out`; return the markdown."""
    results = evaluate_groups(questions, config, seed)
    paired = paired_rows(results, config, seed)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "main.csv", main_rows(results, claim_scorer))
    write_csv(out / "transitions.csv", transition_rows(results))
    write_csv(out / "risk_coverage.csv", curve_rows(results))
    write_csv(out / "latency.csv", latency_rows(results))
    write_csv(out / "paired.csv", paired)
    text = markdown(results, paired, config, claim_scorer, notes)
    (out / "results.md").write_text(text, encoding="utf-8")
    return text
