"""Agreement on the audit sample: annotators, verifier and correctness metric.

Reads the sample and every annotator's labels, and writes agreement.md and
agreement.json to the spec's report_dir (or --out):

- Cohen's kappa between the two annotators (claims and answers);
- the verifier against human claim labels: precision and recall of its
  "unsupported" flags, per annotator and on the claims both annotators agree on;
- the automatic correctness metric (`eval.correctness_metric` of --config)
  against human answer labels;
- how many corrections humans judged to help or hurt, beside the automatic
  metric's count on the same answers.

    python scripts/audit_agreement.py --spec configs/audit.yaml --config configs/main.yaml
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from grounded_qa.audit.agreement import (
    CorrectionEffect,
    Detection,
    Proportion,
    answer_judgements,
    between_annotators,
    claim_units,
    consensus_answers,
    consensus_units,
    correction_effects,
    metric_agreement,
    verifier_agreement,
)
from grounded_qa.audit.labels import check_against, read_all
from grounded_qa.audit.sample import load_audit_spec, read_sample
from grounded_qa.config import load_config
from grounded_qa.eval.report import table

TRANSITIONS = ("helped", "hurt", "stayed correct", "stayed incorrect")


def number(value: float | None, digits: int = 3) -> str:
    """A value, or "-"."""
    return "-" if value is None else f"{value:.{digits}f}"


def share(proportion: Proportion) -> str:
    """ "k/n (p%) [low, high]"."""
    if not proportion.n or proportion.interval is None:
        return "-"
    low, high = proportion.interval
    return (
        f"{proportion.k}/{proportion.n} ({100 * proportion.k / proportion.n:.1f}%) "
        f"[{100 * low:.1f}, {100 * high:.1f}]"
    )


def detection_rows(who: str, found: dict[str, Detection]) -> list[list[str]]:
    """Table rows for the verifier's detection of unsupported claims."""
    return [
        [
            who,
            group,
            str(d.claims),
            share(d.precision),
            share(d.recall),
            number(d.f1),
            share(d.accuracy),
            number(d.kappa),
        ]
        for group, d in found.items()
    ]


def effect_rows(who: str, effects: list[CorrectionEffect]) -> list[list[str]]:
    """Table rows of help and harm per policy, humans and automatic metric side by side."""
    rows = []
    for effect in effects:
        for judge in ("human", "automatic"):
            rows.append(
                [who, effect.policy, judge, str(effect.changed)]
                + [share(effect.share(judge, t)) for t in TRANSITIONS]
            )
    return rows


def jsonable(value: Any) -> Any:
    """Dataclasses, with Proportion as {k, n, value, interval}."""
    if isinstance(value, Proportion):
        return {"k": value.k, "n": value.n, "value": value.value, "interval": value.interval}
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [jsonable(v) for v in value]
    if hasattr(value, "__dataclass_fields__"):
        return {k: jsonable(getattr(value, k)) for k in value.__dataclass_fields__} | (
            {"f1": value.f1} if isinstance(value, Detection) else {}
        )
    return value


def main() -> None:
    """Run the script."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--spec", type=Path, default=Path("configs/audit.yaml"))
    parser.add_argument("--config", required=True, help="for eval.correctness_metric")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--annotators", help="comma-separated (default: every label file)")
    parser.add_argument("--sample", type=Path, help="default: the spec's sample_path")
    parser.add_argument("--labels-dir", type=Path, help="default: the spec's labels_dir")
    parser.add_argument("--out", type=Path, help="default: the spec's report_dir")
    args = parser.parse_args()
    spec = load_audit_spec(args.spec)
    config = load_config(args.config, args.overrides).eval
    items = {item.item_id: item for item in read_sample(args.sample or spec.sample_path)}
    names = [n.strip() for n in args.annotators.split(",")] if args.annotators else []
    labels = read_all(args.labels_dir or spec.labels_dir, names)
    labels = {name: found for name, found in labels.items() if found}
    if not labels:
        raise SystemExit("no labels yet: label items with demo/annotate.py first")
    for found in labels.values():
        check_against(items, found)
    partial = spec.partial_counts_as
    annotators = sorted(labels)
    report: dict[str, Any] = {"annotators": annotators, "partial_counts_as": partial}
    lines = [
        "# Audit agreement",
        "",
        f"Sample: {len(items)} items. Labelled: "
        + ", ".join(f"{name} {len(labels[name])}" for name in annotators)
        + f'. "Partially" counts as {partial} in binary comparisons. Intervals: 95% Wilson. '
        "The sample is stratified, so rates describe the sample, not the population.",
        "",
    ]

    units = {name: claim_units(items, labels[name], partial) for name in annotators}
    judgements = {name: answer_judgements(items, labels[name], config) for name in annotators}
    if len(annotators) >= 2:
        first, second = annotators[:2]
        between = between_annotators(items, labels[first], labels[second], partial)
        report["between_annotators"] = asdict(between)
        lines += [
            f"## Annotators: {first} and {second}",
            "",
            table(
                ["units", "shared", "Cohen's kappa", "binary kappa", "raw agreement"],
                [
                    [
                        "claims",
                        str(between.claims),
                        number(between.claim_kappa),
                        number(between.claim_kappa_binary),
                        number(between.claim_agreement),
                    ],
                    [
                        "answers",
                        str(between.answers),
                        number(between.answer_kappa),
                        "-",
                        number(between.answer_agreement),
                    ],
                ],
            ),
            "",
        ]
        units["consensus"] = consensus_units(units[first], units[second])
        judgements["consensus"] = consensus_answers(judgements[first], judgements[second])
        if len(annotators) > 2:
            lines += [
                f"Kappa uses the first two annotators; {len(annotators) - 2} more ignored.",
                "",
            ]
    else:
        lines += ["Only one annotator: no inter-annotator agreement yet.", ""]

    detections = {who: verifier_agreement(found) for who, found in units.items()}
    report["verifier"] = jsonable(detections)
    lines += [
        "## Verifier against humans",
        "",
        "Positive class: unsupported. Precision: of the claims the verifier flags, the share "
        "humans judge unsupported. Recall: of the claims humans judge unsupported, the share "
        "it flags. Changed final claims are accepted rewrites, all labelled supported by the "
        "verifier: there, accuracy is the share humans also judge supported. *consensus*: "
        "the claims both annotators label alike.",
        "",
        table(
            ["labels", "claims", "n", "precision", "recall", "F1", "accuracy", "kappa"],
            [row for who, found in detections.items() for row in detection_rows(who, found)],
        ),
        "",
    ]

    metric = {who: metric_agreement(found) for who, found in judgements.items()}
    report["correctness_metric"] = {
        who: {"answers": n, "agreement": a, "kappa": k} for who, (n, a, k) in metric.items()
    }
    lines += [
        f"## Correctness metric (`{config.correctness_metric}`) against humans",
        "",
        table(
            ["labels", "answers", "raw agreement", "kappa"],
            [[who, str(n), number(a), number(k)] for who, (n, a, k) in metric.items()],
        ),
        "",
    ]

    effects = {who: correction_effects(found) for who, found in judgements.items()}
    report["corrections"] = jsonable(effects)
    lines += [
        "## Did corrections help or hurt?",
        "",
        "Items whose corrected answer differs from the draft, before the gate. An answer "
        "with nothing left counts as incorrect. *human* uses the annotators' answer labels, "
        "*automatic* the correctness metric on the same answers.",
        "",
        table(
            ["labels", "policy", "judged by", "changed", *TRANSITIONS],
            [row for who, found in effects.items() for row in effect_rows(who, found)],
        ),
        "",
    ]
    out = args.out or spec.report_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "agreement.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "agreement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n".join(lines))
    print(f"Wrote agreement.md and agreement.json to {out}")


if __name__ == "__main__":
    main()
