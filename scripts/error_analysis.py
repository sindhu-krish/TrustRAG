"""Error analysis of trace files: failure categories, harm sources and examples.

The rules are in grounded_qa/eval/analysis.py. Writes to <results_dir>/analysis/
(or --out):

- categories.md / categories.csv: counts per category, policy and dataset, each
  over the units the category applies to;
- harm_sources.md / harm_sources.csv: where the harmful corrections come from;
- examples.md: a few example traces per category, readable.

Pass --gate for the gate categories (as evaluate.py --gate) and --audit for the
verifier categories, which need human claim labels from the audit.

    python scripts/error_analysis.py --config configs/main.yaml traces/*.jsonl \\
        --gate data/results/gate/<file>.json --audit configs/audit.yaml
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from grounded_qa.eval.analysis import (
    CATEGORIES,
    HARM_SOURCES,
    NAMES,
    CategoryCount,
    HumanLabels,
    RecordAnalysis,
    analyse_all,
    count_categories,
    examples,
    harm_sources,
    human_claim_labels,
)
from grounded_qa.eval.harness import GateCalibration, apply_gate
from grounded_qa.eval.report import table, write_csv
from grounded_qa.types import ClaimAction, TraceRecord
from grounded_qa.utils.cli import config_from, config_parser
from grounded_qa.utils.trace import read_jsonl


def gated(records: list[TraceRecord], gate_files: Sequence[Path]) -> list[TraceRecord]:
    """Apply calibrated thresholds to the eval traces of the experiment they fit."""
    for gate_file in gate_files:
        calibration = GateCalibration.model_validate_json(gate_file.read_text(encoding="utf-8"))
        records = [
            apply_gate(r, calibration)
            if r.experiment_hash == calibration.experiment_hash and r.split == "eval"
            else r
            for r in records
        ]
    return records


def audit_labels(spec_path: Path) -> HumanLabels:
    """Human claim verdicts from the audit's sample and label files."""
    from grounded_qa.audit.labels import read_all
    from grounded_qa.audit.sample import load_audit_spec, read_sample

    spec = load_audit_spec(spec_path)
    return human_claim_labels(
        read_sample(spec.sample_path), read_all(spec.labels_dir), spec.partial_counts_as
    )


def cell(count: CategoryCount) -> str:
    """ "k/n (p%)", or "-" when nothing is eligible."""
    if not count.eligible:
        return "-"
    return f"{count.count}/{count.eligible} ({100 * count.count / count.eligible:.1f}%)"


def category_table(counts: Sequence[CategoryCount]) -> str:
    """One row per (dataset, group), one column per category."""
    rows: dict[tuple[str, str], dict[str, str]] = {}
    for c in counts:
        rows.setdefault((c.dataset, c.group), {})[c.category] = cell(c)
    return table(
        ["dataset", "method", *NAMES],
        [[d, g, *(row[n] for n in NAMES)] for (d, g), row in rows.items()],
    )


def harm_table(found: dict[tuple[str, str], Counter[str]]) -> str:
    """Harmful corrections by source, per (dataset, group)."""
    rows = []
    for (dataset, group), sources in found.items():
        total = sum(sources.values())
        rows.append(
            [dataset, group, str(total)]
            + [
                f"{sources[s]} ({100 * sources[s] / total:.0f}%)" if sources[s] else "0"
                for s in HARM_SOURCES
            ]
        )
    return table(["dataset", "method", "harmful", *HARM_SOURCES], rows)


def clip(text: str, limit: int) -> str:
    """Text cut to `limit` characters, on one line."""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def quote(text: str | None) -> str:
    """Text as a markdown block quote."""
    if not text or not text.strip():
        return "> *(empty)*"
    return "\n".join(f"> {line}" for line in text.strip().splitlines())


def render(a: RecordAnalysis, category: str, number: int, passage_chars: int) -> str:
    """One example trace, readable."""
    record, result = a.record, a.record.result
    correction = result.correction
    golds = ", ".join(f"`{g}`" for g in record.gold_answers) or "none (unanswerable)"
    drafted = {hit.passage.passage_id for hit in result.passages}
    hits = correction.passages if correction else result.passages
    lines = [
        f"### {category} {number}: {a.dataset} / {a.group} / {result.example_id}",
        "",
        f"**Why:** {a.reasons[category]}",
        "",
        f"**Question:** {result.question}  ",
        f"**Gold answers:** {golds}",
        "",
        "**Passages** (✓ holds a gold answer; + added during correction):",
        "",
    ]
    for n, hit in enumerate(hits, start=1):
        pid = hit.passage.passage_id
        marks = ("✓" if pid in a.gold_passages else "") + ("+" if pid not in drafted else "")
        lines.append(
            f"{n}. {marks} **{hit.passage.title}**: {clip(hit.passage.text, passage_chars)}"
        )
    lines += ["", "**Draft:**", "", quote(result.draft.text), ""]
    if correction is not None:
        logs = {log.claim_id: log for log in correction.actions}
        rows = []
        for claim, check in zip(result.claims, result.verifications, strict=True):
            log = logs.get(claim.claim_id)
            action = log.action.value if log else "-"
            after = "-"
            if log and log.action is ClaimAction.REPAIRED and log.after:
                after = clip(log.after.text, 120)
            if log and log.passages_added:
                action += f" (+{len(log.passages_added)} passages)"
            rows.append(
                [f"d{claim.claim_id}", clip(claim.text, 120),
                 f"{check.label.value} {check.score:.2f}", action, after]
            )  # fmt: skip
        if rows:
            lines += [table(["claim", "text", "verifier", "action", "rewritten as"], rows), ""]
        for lost in a.lost:
            lines.append(
                f"- Lost the answer: d{lost.claim_id} ({lost.action}): {lost.source}, {lost.reason}"
            )
        for error in a.claim_errors:
            lines.append(
                f"- {error.category}: {error.key} (score {error.score:.2f}) {error.text!r}"
            )
        lines += ["", f"**Corrected answer** ({correction.policy}, before the gate):", "",
                  quote(correction.text), ""]  # fmt: skip
    if result.abstained is None:
        shown = "no gate decision"
    elif result.abstained:
        shown = f"withheld (support {result.support_fraction})"
    else:
        shown = f"shown (support {result.support_fraction})"
    lines += [f"**Gate:** {shown}  ", f"**Output:** {clip(result.output or '', 400) or '-'}", ""]
    return "\n".join(lines)


def examples_markdown(
    chosen: dict[str, list[RecordAnalysis]], passage_chars: int, warnings: Sequence[str]
) -> str:
    """examples.md."""
    parts = ["# Error analysis: example traces", "", *(f"> {w}" for w in warnings), ""]
    for category in CATEGORIES:
        parts += [f"## {category.name}", "", f"*{category.description}*", ""]
        if not chosen[category.name]:
            parts += ["No cases.", ""]
        for n, a in enumerate(chosen[category.name], start=1):
            parts.append(render(a, category.name, n, passage_chars))
    return "\n".join(parts)


def main() -> None:
    """Run the script."""
    parser = config_parser(__doc__ or "")
    parser.add_argument("traces", nargs="+", type=Path, help="JSONL trace files")
    parser.add_argument("--gate", type=Path, action="append", default=[])
    parser.add_argument("--audit", type=Path, help="the audit spec, for human claim labels")
    parser.add_argument("--examples", type=int, default=3, help="examples per category")
    parser.add_argument("--passage-chars", type=int, default=500, help="passage text shown")
    parser.add_argument("--out", type=Path, help="default: <results_dir>/analysis")
    args = parser.parse_args()
    config = config_from(args)
    records = [TraceRecord.model_validate(row) for path in args.traces for row in read_jsonl(path)]
    if not records:
        raise SystemExit("the trace files hold no records")
    records = gated(records, args.gate)
    human = audit_labels(args.audit) if args.audit else {}
    analyses = analyse_all(records, config.eval, human)

    warnings = []
    if any(r.tiny_mode for r in records):
        warnings.append(
            "TINY MODE: these numbers only show that the code runs. Do not report them."
        )
    if any(r.split != "eval" for r in records):
        warnings.append("Some traces are not from the eval split.")
    if any(r.result.abstained is None for r in records):
        warnings.append(
            "Some answers have no gate decision (pass --gate): gate categories skip them."
        )
    if not human:
        warnings.append("No human claim labels (pass --audit): the verifier categories are empty.")

    counts = count_categories(analyses)
    sources = harm_sources(analyses)
    out = args.out or Path(config.runtime.results_dir) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    legend = [f"- **{c.name}** ({c.unit}): {c.description}" for c in CATEGORIES]
    categories_md = "\n".join(
        ["# Failure categories", "", *(f"> {w}" for w in warnings), "",
         "Each cell: count / units the category applies to. A question can be in several.", "",
         *legend, "", category_table(counts), ""]
    )  # fmt: skip
    harm_md = "\n".join(
        ["# Where harm comes from", "", *(f"> {w}" for w in warnings), "",
         "Harmful corrections (correct draft, wrong corrected answer), by the first faulty "
         "stage among the claims that lost the gold answer. See grounded_qa/eval/analysis.py.",
         "", harm_table(sources) if sources else "No harmful corrections.", ""]
    )  # fmt: skip
    (out / "categories.md").write_text(categories_md, encoding="utf-8")
    (out / "harm_sources.md").write_text(harm_md, encoding="utf-8")
    write_csv(
        out / "categories.csv",
        [
            {"dataset": c.dataset, "method": c.group, "category": c.category, "unit": c.unit,
             "count": c.count, "eligible": c.eligible, "rate": c.rate}
            for c in counts
        ],
    )  # fmt: skip
    write_csv(
        out / "harm_sources.csv",
        [
            {"dataset": d, "method": g, "source": s, "count": found[s]}
            for (d, g), found in sources.items()
            for s in HARM_SOURCES
        ],
    )
    chosen = examples(analyses, args.examples, config.runtime.seed)
    (out / "examples.md").write_text(
        examples_markdown(chosen, args.passage_chars, warnings), encoding="utf-8"
    )
    print(categories_md)
    print(harm_md)
    print(f"Wrote categories, harm_sources and examples.md to {out}")


if __name__ == "__main__":
    main()
