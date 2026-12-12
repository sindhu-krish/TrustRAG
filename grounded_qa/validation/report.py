"""Tables, plots and the plain-English summary of a verifier validation run.

Every number written here comes from the scores of the run: nothing is typed in.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from grounded_qa.utils.files import atomic_path
from grounded_qa.validation.data import CheckExample
from grounded_qa.validation.metrics import (
    METRICS,
    all_metrics,
    bootstrap_intervals,
    calibration,
    expected_calibration_error,
)

# The first three categorical slots of the reference palette: the only three that
# pass every pairwise colour check, as overlapping lines need. Markers and line
# styles repeat the identity for print and colour-blind readers.
COLORS = ("#257de0", "#f47230", "#00b894")
MARKERS = ("o", "s", "^")
LINES = ("-", "--", ":")
INK, SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DATASET_NAMES = {"ragtruth": "RAGTruth", "aggrefact": "LLM-AggreFact"}


@dataclass
class VerifierRun:
    """One verifier's scores on one dataset, and the threshold chosen on dev."""

    dataset: str
    verifier: str
    dev: list[tuple[CheckExample, float]]
    test: list[tuple[CheckExample, float]]
    threshold: float  # Chosen on `dev`.
    default_threshold: float
    objective: str
    rows: list[dict[str, Any]] = field(default_factory=list)


def arrays(scored: Sequence[tuple[CheckExample, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Return (unsupported, scores) arrays."""
    unsupported = np.array([not example.supported for example, _ in scored], dtype=bool)
    scores = np.array([score for _, score in scored], dtype=float)
    return unsupported, scores


def metric_rows(
    run: VerifierRun, rounds: int, level: float, bins: int, seed: int
) -> list[dict[str, Any]]:
    """Rows for the results CSV: test by group at both thresholds, and dev overall."""
    rows = []
    groups = ["all", *sorted({example.group for example, _ in run.test})]
    for split, scored in (("test", run.test), ("dev", run.dev)):
        for group in groups if split == "test" else ["all"]:
            subset = [pair for pair in scored if group == "all" or pair[0].group == group]
            unsupported, scores = arrays(subset)
            for source, threshold in (
                ("dev_tuned", run.threshold),
                ("default", run.default_threshold),
            ):
                metrics = all_metrics(unsupported, scores, threshold)
                intervals = (
                    bootstrap_intervals(unsupported, scores, threshold, rounds, level, seed)
                    if split == "test"
                    else {}
                )
                row: dict[str, Any] = {
                    "dataset": run.dataset,
                    "verifier": run.verifier,
                    "split": split,
                    "group": group,
                    "threshold_source": source,
                    "threshold": threshold,
                    "n": len(subset),
                    "n_unsupported": int(unsupported.sum()),
                    "unsupported_share": float(unsupported.mean()) if len(subset) else None,
                    **metrics,
                    "ece": expected_calibration_error(calibration(~unsupported, scores, bins)),
                }
                for name in METRICS:
                    interval = intervals.get(name)
                    row[f"{name}_low"] = interval[0] if interval else None
                    row[f"{name}_high"] = interval[1] if interval else None
                rows.append(row)
    return rows


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write rows with the union of their keys as columns, in first-seen order."""
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with atomic_path(path) as temporary:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: blank(row.get(key)) for key in columns})


def blank(value: Any) -> Any:
    """Undefined values as empty cells, floats rounded to 6 places."""
    if value is None:
        return ""
    return round(value, 6) if isinstance(value, float) else value


def item_rows(runs: Sequence[VerifierRun]) -> list[dict[str, Any]]:
    """One row per (verifier, example): enough to recompute every metric."""
    return [
        {
            "dataset": run.dataset,
            "verifier": run.verifier,
            "split": example.split,
            "group": example.group,
            "example_id": example.example_id,
            "supported": example.supported,
            "score": score,
            "claim": example.claim,
        }
        for run in runs
        for scored in (run.dev, run.test)
        for example, score in scored
    ]


def legend_below(axes: Any) -> None:
    """A legend under the plot, where it cannot cover data."""
    axes.legend(
        frameon=False,
        fontsize=8,
        labelcolor=SECONDARY,
        loc="upper left",
        bbox_to_anchor=(0, -0.13),
        ncol=2,
    )


def calibration_rows(runs: Sequence[VerifierRun], bins: int) -> list[dict[str, Any]]:
    """The reliability plot's bins, with their counts, for the test samples."""
    rows = []
    for run in runs:
        unsupported, scores = arrays(run.test)
        for found in calibration(~unsupported, scores, bins):
            rows.append(
                {
                    "dataset": run.dataset,
                    "verifier": run.verifier,
                    "low": found.low,
                    "high": found.high,
                    "count": found.count,
                    "mean_score": found.mean_score,
                    "supported_share": found.supported_share,
                }
            )
    return rows


def style(axes: Any) -> None:
    """Recessive grid and axes."""
    axes.grid(True, color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(AXIS)
    axes.tick_params(colors=SECONDARY, labelsize=9)
    axes.xaxis.label.set_color(SECONDARY)
    axes.yaxis.label.set_color(SECONDARY)
    axes.title.set_color(INK)


def plot_reliability(path: Path, runs: Sequence[VerifierRun], bins: int) -> None:
    """Supported share against mean score per score bin, on the test sample."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(6, 5.6), dpi=150)
    axes.plot([0, 1], [0, 1], color=AXIS, linewidth=1, label="perfect calibration")
    for number, run in enumerate(runs):
        unsupported, scores = arrays(run.test)
        found = [
            (b.mean_score, b.supported_share)
            for b in calibration(~unsupported, scores, bins)
            if b.mean_score is not None and b.supported_share is not None
        ]
        axes.plot(
            [score for score, _ in found],
            [share for _, share in found],
            color=COLORS[number],
            linestyle=LINES[number],
            marker=MARKERS[number],
            markersize=6,
            linewidth=2,
            label=run.verifier,
        )
    axes.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.04), xlabel="mean support score in bin")
    axes.set_ylabel("share of sentences that are supported")
    axes.set_title(f"Calibration on the {DATASET_NAMES[runs[0].dataset]} test sample", loc="left")
    axes.text(
        0.0,
        -0.30,
        "Points are score bins with at least one sentence; counts are in calibration.csv.",
        transform=axes.transAxes,
        fontsize=8,
        color=SECONDARY,
    )
    style(axes)
    legend_below(axes)
    save(figure, path)


def plot_precision_recall(path: Path, runs: Sequence[VerifierRun]) -> None:
    """Precision-recall of the unsupported class, with both operating points marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    figure, axes = plt.subplots(figsize=(6, 5.6), dpi=150)
    for number, run in enumerate(runs):
        unsupported, scores = arrays(run.test)
        if not unsupported.any():
            continue
        precision, recall, _ = precision_recall_curve(unsupported, 1 - scores)
        axes.plot(
            recall,
            precision,
            color=COLORS[number],
            linestyle=LINES[number],
            linewidth=2,
            label=run.verifier,
        )
        for threshold, filled in ((run.threshold, True), (run.default_threshold, False)):
            metrics = all_metrics(unsupported, scores, threshold)
            if metrics["precision"] is None or metrics["recall"] is None:
                continue
            axes.plot(
                metrics["recall"],
                metrics["precision"],
                marker=MARKERS[number],
                markersize=8,
                color=COLORS[number],
                markerfacecolor=COLORS[number] if filled else "white",
                markeredgewidth=2,
                linestyle="none",
            )
    share = float(np.mean([not e.supported for e, _ in runs[0].test]))
    axes.axhline(share, color=AXIS, linewidth=1, label=f"flag everything ({share:.0%})")
    axes.set(xlim=(-0.02, 1.03), ylim=(-0.02, 1.04), xlabel="recall (unsupported sentences)")
    axes.set_ylabel("precision (unsupported sentences)")
    axes.set_title(
        f"Detecting unsupported sentences, {DATASET_NAMES[runs[0].dataset]} test",
        loc="left",
    )
    axes.text(
        0.0,
        -0.30,
        "Filled marker: threshold chosen on dev. Hollow marker: default threshold.",
        transform=axes.transAxes,
        fontsize=8,
        color=SECONDARY,
    )
    style(axes)
    legend_below(axes)
    save(figure, path)


def save(figure: Any, path: Path) -> None:
    """Save a figure as PNG, atomically."""
    import matplotlib.pyplot as plt

    figure.tight_layout()
    with atomic_path(path) as temporary:
        figure.savefig(temporary, format="png", facecolor="white")
    plt.close(figure)


def threshold_text(threshold: float) -> str:
    """Two decimals, or three significant digits for thresholds below 0.01."""
    return f"{threshold:.3g}" if 0 < threshold < 0.01 else f"{threshold:.2f}"


def number(value: float | None, digits: int = 2) -> str:
    """Format a metric, or say it is undefined."""
    return "undefined" if value is None else f"{value:.{digits}f}"


def with_interval(row: Mapping[str, Any], name: str, level: float) -> str:
    """A metric and its bootstrap interval, if there is one."""
    low, high = row.get(f"{name}_low"), row.get(f"{name}_high")
    if low is None or high is None:
        return number(row[name])
    return f"{number(row[name])} ({level:.0%} CI {low:.2f}-{high:.2f})"


def find_row(
    rows: Sequence[Mapping[str, Any]], split: str, group: str, source: str
) -> Mapping[str, Any]:
    """The one row of a split, group and threshold source."""
    return next(
        r for r in rows if (r["split"], r["group"], r["threshold_source"]) == (split, group, source)
    )


def summary(runs: Sequence[VerifierRun], rows: Sequence[Mapping[str, Any]], level: float) -> str:
    """One paragraph per dataset and verifier, from the test rows."""
    paragraphs = []
    for run in runs:
        mine = [r for r in rows if r["dataset"] == run.dataset and r["verifier"] == run.verifier]
        test = find_row(mine, "test", "all", "dev_tuned")
        default = find_row(mine, "test", "all", "default")
        dev = find_row(mine, "dev", "all", "dev_tuned")
        name = DATASET_NAMES[run.dataset]
        text = (
            f"{run.verifier} at threshold {threshold_text(run.threshold)}, chosen on "
            f"{dev['n']} {name} dev sentences to maximise {run.objective.replace('_', ' ')}, "
            f"flags unsupported sentences in the held-out test sample (n = {test['n']}, "
            f"{test['unsupported_share']:.0%} unsupported) with precision "
            f"{with_interval(test, 'precision', level)} and recall "
            f"{with_interval(test, 'recall', level)}, F1 {with_interval(test, 'f1', level)}. "
            f"Balanced accuracy is {with_interval(test, 'balanced_accuracy', level)} and "
            f"ROC-AUC {with_interval(test, 'roc_auc', level)}. At the default threshold "
            f"{run.default_threshold:.2f} it has precision {number(default['precision'])} and "
            f"recall {number(default['recall'])}."
        )
        groups = [
            r for r in mine if r["split"] == "test" and r["group"] != "all"
            and r["threshold_source"] == "dev_tuned"
        ]  # fmt: skip
        if groups:
            parts = ", ".join(
                f"{r['group']} {number(r['precision'])} / {number(r['recall'])} (n = {r['n']})"
                for r in groups
            )
            kind = "task" if run.dataset == "ragtruth" else "source"
            text += f" Precision / recall by {kind}: {parts}."
        paragraphs.append(text)
    return "\n\n".join(paragraphs)
