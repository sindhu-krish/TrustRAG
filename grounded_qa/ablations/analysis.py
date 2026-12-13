"""Ablation results from trace files: one table per ablation and a combined summary.

Every number comes from stored traces, through the same scoring and bootstrap code
as scripts/evaluate.py. The gate-signal and threshold ablations re-decide stored
signals at fixed thresholds, so they run no model.

Gate metrics need a gate decision. The variants are run with the calibrated gate
undecided, so their tables report the gate's threshold-free quality (AURC) and the
threshold sweep reports coverage and selective accuracy at fixed thresholds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from grounded_qa.ablations.study import (
    AblationSpec,
    GateSignalAblation,
    ThresholdSweep,
    VariantsAblation,
)
from grounded_qa.config import EvalConfig
from grounded_qa.eval import rates
from grounded_qa.eval.rates import Metric
from grounded_qa.eval.report import (
    GroupResult,
    Row,
    curve_rows,
    evaluate_groups,
    metrics,
    percent,
    table,
    write_csv,
)
from grounded_qa.eval.scoring import AnswerScore, QuestionScore
from grounded_qa.eval.stats import Interval, bootstrap_intervals, paired_bootstrap

WITHHELD = AnswerScore(em=0.0, f1=0.0, correct=False)
# Variant tables: (metric, column title). All get bootstrap intervals.
VARIANT_METRICS = (
    ("accuracy_draft", "acc. draft"),
    ("accuracy_corrected", "acc. corrected"),
    ("harm_rate", "harm"),
    ("fix_rate", "fix"),
    ("unsupported_final", "unsupported"),
    ("citation_recall_final", "cit. recall"),
    ("aurc_support_fraction", "AURC"),
)
# Paired differences with the reference: (metric, column title).
PAIRED_METRICS = (
    ("accuracy_corrected", "Δ acc."),
    ("harm_rate", "Δ harm"),
    ("unsupported_final", "Δ unsupported"),
)


@dataclass(frozen=True)
class Table:
    """One ablation's results: markdown text and CSV rows."""

    name: str
    markdown: str
    rows: list[Row]


def relabel(questions: Sequence[QuestionScore], variant: str) -> list[QuestionScore]:
    """Questions grouped under the variant's name instead of their method label."""
    return [replace(q, group=variant) for q in questions]


def composed_latency(
    results: Mapping[tuple[str, str], GroupResult], owners: Mapping[str, Mapping[str, str]]
) -> dict[tuple[str, str], float | None]:
    """Mean seconds per question, each stage timed in the variant that computed it.

    A variant that read a stage from the cache has no real time for it, so the
    stage's time is taken from the variant that computed it first. None when a
    stage's owner has no times on that dataset.
    """
    found: dict[tuple[str, str], float | None] = {}
    for (variant, dataset), result in results.items():
        total: float | None = 0.0
        for stage in sorted(result.latency):
            if stage == "total":
                continue
            owner = owners.get(variant, {}).get(stage, variant)
            source = results.get((owner, dataset))
            spread = source.latency.get(stage) if source else None
            if spread is None:
                total = None
                break
            total += spread.mean  # type: ignore[operator]
        found[(variant, dataset)] = total
    return found


def interval_text(value: float | None, interval: Interval | None) -> str:
    """A rate with its interval, as "12.3 [8.1, 16.0]", in percent."""
    if value is None:
        return "-"
    if interval is None:
        return percent(value)
    return f"{percent(value)} [{percent(interval.low)}, {percent(interval.high)}]"


def signed(value: float | None, interval: Interval | None, p_value: float | None) -> str:
    """A difference in percentage points with its interval and p-value."""
    if value is None:
        return "-"
    text = f"{100 * value:+.1f}"
    if interval is not None:
        text += f" [{100 * interval.low:+.1f}, {100 * interval.high:+.1f}]"
    if p_value is not None:
        text += f" p={p_value:.3f}"
    return text


def variants_table(
    name: str,
    ablation: VariantsAblation,
    reference: str,
    results: Mapping[tuple[str, str], GroupResult],
    latency: Mapping[tuple[str, str], float | None],
    config: EvalConfig,
    seed: int,
    datasets: Sequence[str],
) -> Table:
    """Rows per (dataset, label): metrics with intervals and paired differences."""
    every = metrics(config)
    found = {metric: every[metric] for metric, _ in PAIRED_METRICS}
    rows: list[Row] = []
    lines: list[list[str]] = []
    for dataset in datasets:
        base = results.get((reference, dataset))
        for label, variant in ablation.variants.items():
            result = results.get((variant, dataset))
            if result is None:
                continue
            row: Row = {
                "ablation": name,
                "label": label,
                "variant": variant,
                "dataset": dataset,
                "n": len(result.questions),
            }
            cells = [dataset, label, str(len(result.questions))]
            for metric, _ in VARIANT_METRICS:
                value, interval = result.values[metric], result.intervals.get(metric)
                row |= interval_columns(metric, value, interval)
                cells.append(interval_text(value, interval))
            for metric, _ in PAIRED_METRICS:
                test = None
                if base is not None and variant != reference:
                    test = paired_bootstrap(
                        base.questions,
                        result.questions,
                        found[metric],
                        config.num_bootstrap,
                        config.confidence_level,
                        seed,
                    )
                difference = test.difference if test else None
                interval = test.interval if test else None
                row |= {
                    f"diff_{metric}": difference,
                    f"diff_{metric}_low": interval.low if interval else None,
                    f"diff_{metric}_high": interval.high if interval else None,
                    f"diff_{metric}_p": test.p_value if test else None,
                }
                cells.append(
                    "ref."
                    if variant == reference
                    else signed(difference, interval, test.p_value if test else None)
                )
            seconds = latency.get((variant, dataset))
            tokens = result.tokens.mean if result.tokens else None
            row |= {"latency_seconds": seconds, "tokens": tokens}
            cells += [
                "-" if seconds is None else f"{seconds:.2f}",
                "-" if tokens is None else f"{tokens:.0f}",
            ]
            rows.append(row)
            lines.append(cells)
    header = [
        "dataset",
        name,
        "n",
        *(title for _, title in VARIANT_METRICS),
        *(f"{title} vs {reference}" for _, title in PAIRED_METRICS),
        "s/question",
        "tokens",
    ]
    text = f"## {name}\n\n{ablation.description}\n\n{table(header, lines)}\n"
    return Table(name, text, rows)


def interval_columns(metric: str, value: float | None, interval: Interval | None) -> Row:
    """A metric, its interval bounds, as CSV columns."""
    return {
        metric: value,
        f"{metric}_low": interval.low if interval else None,
        f"{metric}_high": interval.high if interval else None,
    }


def at_threshold(
    questions: Sequence[QuestionScore], signal: str, threshold: float
) -> list[QuestionScore]:
    """The questions as a fixed-threshold gate on `signal` decides them.

    As `ThresholdGate`: answered when an answer is left and the signal reaches the
    threshold; the shown answer is then the corrected one.

    Raises:
        ValueError: if a question with an answer did not record the signal.
    """
    decided = []
    for q in questions:
        value = q.signals.get(signal)
        if q.has_answer and value is None:
            raise ValueError(f"{q.example_id} did not record {signal}")
        answered = q.has_answer and value is not None and value >= threshold
        decided.append(
            replace(q, abstained=not answered, final=q.corrected if answered else WITHHELD)
        )
    return decided


SWEEP_METRICS: tuple[tuple[str, Metric], ...] = (
    ("coverage", rates.coverage),
    ("selective_accuracy", rates.selective_accuracy),
    ("harm_after_gate", rates.harm_after_gate),
    ("over_abstention", rates.over_abstention_rate),
)


def sweep_table(
    name: str,
    sweep: ThresholdSweep,
    results: Mapping[tuple[str, str], GroupResult],
    config: EvalConfig,
    seed: int,
    datasets: Sequence[str],
) -> Table:
    """Coverage, selective accuracy, harm and over-abstention at each fixed threshold."""
    rows: list[Row] = []
    lines: list[list[str]] = []
    for dataset in datasets:
        result = results.get((sweep.variant, dataset))
        if result is None:
            continue
        for signal in sweep.signals:
            for threshold in sweep.thresholds:
                decided = at_threshold(result.questions, signal, threshold)
                values = {metric: fn(decided) for metric, fn in SWEEP_METRICS}
                intervals = bootstrap_intervals(
                    decided,
                    dict(SWEEP_METRICS),
                    config.num_bootstrap,
                    config.confidence_level,
                    seed,
                )
                answered = sum(not q.abstained for q in decided)
                row: Row = {
                    "ablation": name,
                    "variant": sweep.variant,
                    "dataset": dataset,
                    "signal": signal,
                    "threshold": threshold,
                    "answered": answered,
                    "n": len(decided),
                }
                for metric, _ in SWEEP_METRICS:
                    row |= interval_columns(metric, values[metric], intervals[metric])
                rows.append(row)
                lines.append(
                    [dataset, signal, f"{threshold:.2f}", f"{answered}/{len(decided)}"]
                    + [interval_text(values[m], intervals[m]) for m, _ in SWEEP_METRICS]
                )
    header = [
        "dataset",
        "signal",
        "τ",
        "answered",
        "coverage",
        "sel. accuracy",
        "harm (gated)",
        "over-abstention",
    ]
    text = f"## {name}\n\n{sweep.description}\n\n{table(header, lines)}\n"
    return Table(name, text, rows)


def risk_at_coverage(signal: str, target: float) -> Metric:
    """Risk of the highest threshold whose coverage reaches `target`; None if never."""

    def metric(questions: Sequence[QuestionScore]) -> float | None:
        points = rates.risk_coverage(questions, signal)
        reached = [p for p in points or [] if p.coverage >= target]
        return reached[0].risk if reached else None

    return metric


def signal_table(
    name: str,
    ablation: GateSignalAblation,
    results: Mapping[tuple[str, str], GroupResult],
    config: EvalConfig,
    seed: int,
    datasets: Sequence[str],
) -> Table:
    """AURC, calibration error and risk at fixed coverages, per gate signal."""
    rows: list[Row] = []
    lines: list[list[str]] = []
    for dataset in datasets:
        result = results.get((ablation.variant, dataset))
        if result is None:
            continue
        for signal in ablation.signals:
            found: dict[str, Metric] = {"aurc": rates.aurc(signal)}
            found |= {f"risk_at_{c:g}": risk_at_coverage(signal, c) for c in ablation.coverages}
            questions = list(result.questions)
            values = {metric: fn(questions) for metric, fn in found.items()}
            intervals = bootstrap_intervals(
                questions, found, config.num_bootstrap, config.confidence_level, seed
            )
            ece = rates.signal_calibration_error(signal, config.calibration_bins)(questions)
            row: Row = {
                "ablation": name,
                "variant": ablation.variant,
                "dataset": dataset,
                "signal": signal,
                "n": len(questions),
                "ece": ece,
            }
            for metric in found:
                row |= interval_columns(metric, values[metric], intervals[metric])
            rows.append(row)
            lines.append(
                [dataset, signal, str(len(questions))]
                + [interval_text(values[m], intervals[m]) for m in found]
                + [percent(ece)]
            )
    header = [
        "dataset",
        "signal",
        "n",
        "AURC",
        *(f"risk @ {100 * c:g}% cov." for c in ablation.coverages),
        "ECE",
    ]
    text = f"## {name}\n\n{ablation.description}\n\n{table(header, lines)}\n"
    return Table(name, text, rows)


def build_tables(
    spec: AblationSpec,
    questions: Mapping[str, Sequence[QuestionScore]],
    owners: Mapping[str, Mapping[str, str]],
    config: EvalConfig,
    seed: int,
) -> tuple[list[Table], list[GroupResult], dict[tuple[str, str], float | None]]:
    """Every ablation's table, the per-variant results and their composed latencies.

    Args:
        questions: Variant -> its scored questions (already relabelled).
    """
    flat = [q for members in questions.values() for q in members]
    results = {(r.group, r.dataset): r for r in evaluate_groups(flat, config, seed)}
    latency = composed_latency(results, owners)
    datasets = list(spec.datasets)
    tables = []
    for name, ablation in spec.ablations.items():
        if isinstance(ablation, VariantsAblation):
            tables.append(
                variants_table(
                    name, ablation, spec.reference, results, latency, config, seed, datasets
                )
            )
        elif isinstance(ablation, ThresholdSweep):
            tables.append(sweep_table(name, ablation, results, config, seed, datasets))
        else:
            tables.append(signal_table(name, ablation, results, config, seed, datasets))
    return tables, list(results.values()), latency


def variant_rows(
    results: Sequence[GroupResult], latency: Mapping[tuple[str, str], float | None]
) -> list[Row]:
    """One row per (variant, dataset) with every headline metric and its interval."""
    rows = []
    for result in results:
        row: Row = {"variant": result.group, "dataset": result.dataset, "n": len(result.questions)}
        for metric, value in result.values.items():
            row |= interval_columns(metric, value, result.intervals.get(metric))
        row["latency_seconds"] = latency.get((result.group, result.dataset))
        row["tokens"] = result.tokens.mean if result.tokens else None
        rows.append(row)
    return rows


def write_results(
    out: Path,
    tables: Sequence[Table],
    results: Sequence[GroupResult],
    latency: Mapping[tuple[str, str], float | None],
    header: Sequence[str],
) -> Path:
    """Write <ablation>.md/.csv, summary.md, summary.csv, variants.csv and risk_coverage.csv.

    Returns:
        The summary file.
    """
    out.mkdir(parents=True, exist_ok=True)
    for found in tables:
        (out / f"{found.name}.md").write_text(found.markdown, encoding="utf-8")
        write_csv(out / f"{found.name}.csv", found.rows)
    write_csv(out / "summary.csv", [row for found in tables for row in found.rows])
    write_csv(out / "variants.csv", variant_rows(results, latency))
    write_csv(out / "risk_coverage.csv", curve_rows(results))
    parts = ["# Ablations", "", *header, "", *(found.markdown for found in tables)]
    summary = out / "summary.md"
    summary.write_text("\n".join(parts), encoding="utf-8")
    return summary
