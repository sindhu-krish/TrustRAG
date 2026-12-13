"""The ablation study: its spec (configs/ablations.yaml), run plan and GPU-time estimate.

Every variant is the base config with a few overrides. Variants are run so that
nothing is computed twice:

- Variants whose configs differ only in `policy` form one group: each question is
  drafted, split and verified once and every policy corrects that same draft
  (`Pipeline.run_policies`).
- Across groups, the disk cache reuses every stage whose inputs a variant leaves
  unchanged, because cache keys cover exactly a stage's config section: a verifier
  variant reuses the retrievals and drafts, a top_k variant reuses nothing after
  retrieval, and so on (`STAGE_SECTIONS` lists what each stage depends on).
- A variant with the base config writes to the main experiment's trace file, so
  questions already run there are not run again.
- The gate-signal and threshold ablations read stored traces and run no model.

The plan only estimates: a stage the plan counts as reused is read from the cache,
which requires the same `runtime.cache_dir` as the run that computed it.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from grounded_qa.config import Config, DatasetName, load_config
from grounded_qa.data.registry import Purpose
from grounded_qa.eval.harness import trace_path
from grounded_qa.types import GateSignal, TraceRecord
from grounded_qa.utils.hashing import stable_hash
from grounded_qa.utils.trace import read_jsonl

Stage = Literal["retrieve", "generate", "split", "verify", "model_confidence", "correct"]
SHARED_STAGES: tuple[Stage, ...] = ("retrieve", "generate", "split", "verify", "model_confidence")
# The config sections each stage's result depends on (with the seed). A stage is
# reused across variants exactly when these sections are equal.
STAGE_SECTIONS: dict[Stage, tuple[str, ...]] = {
    "retrieve": ("data", "index", "retriever"),
    "generate": ("data", "index", "retriever", "generator"),
    "split": ("data", "index", "retriever", "generator", "verifier"),
    "verify": ("data", "index", "retriever", "generator", "verifier"),
    "model_confidence": ("data", "index", "retriever", "generator"),
    "correct": ("data", "index", "retriever", "generator", "verifier", "policy"),
}
# Sections a variant may not change: they would need another index, another
# evaluation or another place to run.
FIXED_SECTIONS = ("data", "index", "eval", "validation", "baselines", "runtime")


class Spec(BaseModel):
    """Strict pydantic model: unknown keys are errors."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class VariantsAblation(Spec):
    """Variants run side by side; every row is compared with the reference variant."""

    kind: Literal["variants"]
    description: str
    variants: dict[str, str]  # Row label -> variant name.


class GateSignalAblation(Spec):
    """Gate signals compared on one variant's stored traces: no rerun."""

    kind: Literal["gate_signal"]
    description: str
    variant: str
    signals: list[GateSignal] = Field(min_length=1)
    coverages: list[float]  # Risk is reported at each of these coverages.

    @model_validator(mode="after")
    def _coverages_are_shares(self) -> GateSignalAblation:
        if not all(0 < c <= 1 for c in self.coverages):
            raise ValueError("coverages must be in (0, 1]")
        return self


class ThresholdSweep(Spec):
    """Fixed gate thresholds applied to one variant's stored signals: no rerun."""

    kind: Literal["tau_sweep"]
    description: str
    variant: str
    signals: list[GateSignal] = Field(min_length=1)
    thresholds: list[float] = Field(min_length=1)

    @model_validator(mode="after")
    def _thresholds_are_shares(self) -> ThresholdSweep:
        if not all(0 <= t <= 1 for t in self.thresholds):
            raise ValueError("thresholds must be in [0, 1]")
        return self


Ablation = Annotated[
    VariantsAblation | GateSignalAblation | ThresholdSweep, Field(discriminator="kind")
]


class Estimate(Spec):
    """Priors for the GPU-time estimate, used where no trace has measured a stage.

    Measured times replace them: the median stage time of a variant's earlier
    trace records that read nothing from the cache.
    """

    seconds_per_question: dict[
        Literal["retrieve", "generate", "split", "verify", "model_confidence"], float
    ]
    correct_seconds: dict[Literal["none", "rewrite", "selective"], float]
    rescore_seconds: float = Field(ge=0)  # Faithfulness re-scoring per answer, at report time.
    load_seconds: float = Field(ge=0)  # Loading a group's models.
    scale: dict[str, dict[str, float]]  # Variant -> stage -> factor on the prior.


class AblationSpec(Spec):
    """configs/ablations.yaml."""

    config: str  # The base config, relative to the spec file.
    overrides: list[str]  # Applied to the base config before every variant's own.
    datasets: list[DatasetName] = Field(min_length=1)
    n: int = Field(gt=0)  # Questions per dataset.
    split: Purpose
    reference: str  # The variant that is the main method.
    variants: dict[str, dict[str, Any]]  # Name -> {"section.key": value}.
    ablations: dict[str, Ablation]
    estimate: Estimate

    @model_validator(mode="after")
    def _names_resolve(self) -> AblationSpec:
        if self.reference not in self.variants:
            raise ValueError(f"the reference variant {self.reference} is not in variants")
        for name, ablation in self.ablations.items():
            if isinstance(ablation, VariantsAblation):
                used = list(ablation.variants.values())
                if self.reference not in used:
                    raise ValueError(f"ablation {name} must include the reference variant")
            else:
                used = [ablation.variant]
            unknown = sorted(set(used) - set(self.variants))
            if unknown:
                raise ValueError(f"ablation {name} names unknown variants {unknown}")
        for name, overrides in self.variants.items():
            fixed = sorted({k.split(".")[0] for k in overrides} & set(FIXED_SECTIONS))
            if fixed:
                raise ValueError(f"variant {name} may not change {fixed}")
        unknown = sorted(set(self.estimate.scale) - set(self.variants))
        if unknown:
            raise ValueError(f"estimate.scale names unknown variants {unknown}")
        return self

    def run_variants(self) -> list[str]:
        """The variants some ablation needs, reference first, in spec order."""
        needed = {self.reference}
        for ablation in self.ablations.values():
            if isinstance(ablation, VariantsAblation):
                needed |= set(ablation.variants.values())
            else:
                needed.add(ablation.variant)
        return [name for name in self.variants if name in needed and name == self.reference] + [
            name for name in self.variants if name in needed and name != self.reference
        ]


def load_spec(path: Path) -> AblationSpec:
    """Read and check an ablation spec."""
    return AblationSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def variant_overrides(overrides: Mapping[str, Any]) -> list[str]:
    """`section.key=value` strings; values as JSON, which YAML reads back unchanged."""
    return [f"{key}={json.dumps(value)}" for key, value in overrides.items()]


def variant_configs(
    spec_path: Path, spec: AblationSpec, extra: Sequence[str] = ()
) -> dict[str, Config]:
    """The config of every variant the ablations need, each checked by `Config`.

    `extra` overrides come last, for runtime settings such as paths.

    Raises:
        ValueError: if variants differ in a section that must stay fixed.
    """
    base = spec_path.parent / spec.config
    configs = {
        name: load_config(base, [*spec.overrides, *variant_overrides(spec.variants[name]), *extra])
        for name in spec.run_variants()
    }
    reference = configs[spec.reference].model_dump(mode="json")
    for name, config in configs.items():
        dumped = config.model_dump(mode="json")
        changed = [s for s in FIXED_SECTIONS if dumped[s] != reference[s]]
        if changed:
            raise ValueError(f"variant {name} changes {changed}, which all variants must share")
    return configs


def sections_hash(config: Config, sections: Sequence[str]) -> str:
    """Identify the given config sections, with the seed."""
    dumped = config.model_dump(mode="json")
    return stable_hash({"sections": {s: dumped[s] for s in sections}, "seed": config.runtime.seed})


def stage_key(config: Config, stage: Stage) -> str:
    """What a stage's results depend on: equal keys mean the stage is reused.

    The stage is part of the key: two stages can depend on the same sections.
    """
    return f"{stage}:{sections_hash(config, STAGE_SECTIONS[stage])}"


def group_key(config: Config) -> str:
    """Everything but the policy (and runtime): variants with equal keys share drafts."""
    dumped = config.model_dump(mode="json", exclude={"runtime", "policy"})
    return stable_hash({"config": dumped, "seed": config.runtime.seed})


@dataclass(frozen=True)
class Group:
    """Variants that share drafts and verifications; `members` maps variant -> config."""

    members: dict[str, Config]
    aliases: dict[str, str]  # Variant -> the member with the same experiment (run once).

    @property
    def head(self) -> Config:
        """The config the group's pipeline is built from."""
        return next(iter(self.members.values()))


def plan_groups(configs: Mapping[str, Config]) -> list[Group]:
    """Group variants by everything but the policy, in the order of `configs`.

    Variants with identical experiments (the same trace file) are run once: the
    later ones become aliases of the first.
    """
    groups: dict[str, Group] = {}
    owners: dict[str, str] = {}
    for name, config in configs.items():
        group = groups.setdefault(group_key(config), Group(members={}, aliases={}))
        experiment = config.experiment_hash()
        if experiment in owners:
            group.aliases[name] = owners[experiment]
        else:
            owners[experiment] = name
            group.members[name] = config
    return list(groups.values())


@dataclass
class StageCost:
    """Questions and estimated seconds one stage costs in one group."""

    questions: int = 0
    reused: int = 0
    seconds: float = 0.0
    measured: bool = False  # From earlier traces, not the prior.


@dataclass
class GroupEstimate:
    """The estimated cost of running one group."""

    variants: list[str]
    todo: dict[str, int]  # Variant -> questions still to run, over all datasets.
    stages: dict[str, StageCost] = field(default_factory=dict)
    load_seconds: float = 0.0
    rescore_seconds: float = 0.0

    @property
    def seconds(self) -> float:
        """Running time, report-time re-scoring included."""
        return (
            self.load_seconds
            + self.rescore_seconds
            + sum(cost.seconds for cost in self.stages.values())
        )


def measured_seconds(records: Sequence[TraceRecord]) -> dict[str, float]:
    """Median stage seconds over the records that read nothing from the cache."""
    fresh = [r.result for r in records if r.result.cache_hits == 0]
    stages = sorted({stage for result in fresh for stage in result.stage_seconds})
    return {
        stage: statistics.median(
            [result.stage_seconds[stage] for result in fresh if stage in result.stage_seconds]
        )
        for stage in stages
    }


def stage_seconds(
    estimate: Estimate,
    variant: str,
    config: Config,
    stage: Stage,
    measured: Mapping[str, float],
) -> tuple[float, bool]:
    """Seconds per question for one stage of one variant, and whether it was measured."""
    if stage in measured:
        return measured[stage], True
    if stage == "correct":
        prior = estimate.correct_seconds[config.policy.kind]
    else:
        prior = estimate.seconds_per_question[stage]
    return prior * estimate.scale.get(variant, {}).get(stage, 1.0), False


def estimate_plan(
    groups: Sequence[Group],
    spec: AblationSpec,
    examples: Mapping[str, Sequence[str]],
    done: Mapping[str, Mapping[str, set[str]]],
    measured: Mapping[str, Mapping[str, float]],
) -> list[GroupEstimate]:
    """Estimate each group's cost, counting a stage once per distinct result.

    Args:
        groups: In run order.
        examples: Dataset -> the ids of the questions to run.
        done: Variant -> dataset -> ids already in its trace file.
        measured: Variant -> stage -> measured seconds per question.
    """
    covered: set[tuple[str, str, str]] = set()  # (stage key, dataset, id) computed already.
    members = {name: config for group in groups for name, config in group.members.items()}
    for name, config in members.items():
        for dataset, seen in done.get(name, {}).items():
            for stage in STAGE_SECTIONS:
                covered |= {(stage_key(config, stage), dataset, i) for i in seen}
    estimates = []
    for group in groups:
        head_name = next(iter(group.members))
        stages: list[Stage] = [
            s
            for s in SHARED_STAGES
            if s != "model_confidence" or group.head.gate.record_model_confidence
        ]
        estimate = GroupEstimate(variants=[*group.members, *group.aliases], todo={})
        for dataset, ids in examples.items():
            todo = {
                name: [i for i in ids if i not in done.get(name, {}).get(dataset, set())]
                for name in group.members
            }
            for name, missing in todo.items():
                estimate.todo[name] = estimate.todo.get(name, 0) + len(missing)
            pending = sorted({i for missing in todo.values() for i in missing})
            for stage in stages:
                charge(
                    estimate,
                    stage,
                    group.head,
                    head_name,
                    dataset,
                    pending,
                    covered,
                    spec.estimate,
                    measured.get(head_name, {}),
                )
            for name, missing in todo.items():
                config = group.members[name]
                charge(
                    estimate,
                    "correct",
                    config,
                    name,
                    dataset,
                    missing,
                    covered,
                    spec.estimate,
                    measured.get(name, {}),
                )
                estimate.rescore_seconds += len(missing) * spec.estimate.rescore_seconds
        if any(estimate.todo.values()):
            estimate.load_seconds = spec.estimate.load_seconds
        estimates.append(estimate)
    return estimates


def charge(
    estimate: GroupEstimate,
    stage: Stage,
    config: Config,
    variant: str,
    dataset: str,
    pending: Sequence[str],
    covered: set[tuple[str, str, str]],
    priors: Estimate,
    measured: Mapping[str, float],
) -> None:
    """Add a stage's cost for the questions whose result it has not computed yet."""
    key = stage_key(config, stage)
    new = [i for i in pending if (key, dataset, i) not in covered]
    per_question, was_measured = stage_seconds(priors, variant, config, stage, measured)
    cost = estimate.stages.setdefault(stage, StageCost())
    cost.questions += len(new)
    cost.reused += len(pending) - len(new)
    cost.seconds += len(new) * per_question
    cost.measured = cost.measured or was_measured
    covered |= {(key, dataset, i) for i in new}


def stage_owners(groups: Sequence[Group]) -> dict[str, dict[str, str]]:
    """Variant -> stage -> the variant that computes that stage's results first.

    Latency is composed from the owners' stage times: a variant that reads a
    stage from the cache has no real time for it.
    """
    first: dict[tuple[str, str], str] = {}
    owners: dict[str, dict[str, str]] = {}
    for group in groups:
        for name, config in group.members.items():
            owners[name] = {}
            for stage in STAGE_SECTIONS:
                owner = first.setdefault((stage, stage_key(config, stage)), name)
                owners[name][stage] = owner
        for alias, target in group.aliases.items():
            owners[alias] = owners[target]
    return owners


def trace_files(
    configs: Mapping[str, Config], datasets: Sequence[str], split: Purpose
) -> dict[str, dict[str, Path]]:
    """Variant -> dataset -> its trace file."""
    return {
        name: {d: trace_path(config, "verified_rag", d, split) for d in datasets}
        for name, config in configs.items()
    }


def read_traces(path: Path) -> list[TraceRecord]:
    """The records of a trace file, or none if it does not exist."""
    if not path.exists():
        return []
    return [TraceRecord.model_validate(row) for row in read_jsonl(path)]


def format_plan(estimates: Sequence[GroupEstimate], hours_budget: float | None = None) -> str:
    """The estimate as a table, with the total in GPU hours."""
    lines = [
        "Estimated GPU time. A stage counts as reused when an existing trace or an earlier",
        "group computes the same result; results already in the cache from other runs make",
        "the real time shorter.",
        "",
    ]
    for number, estimate in enumerate(estimates, start=1):
        todo = ", ".join(f"{name} {count}" for name, count in estimate.todo.items())
        lines.append(f"Group {number}: {', '.join(estimate.variants)}")
        lines.append(f"  questions to run: {todo or 'none'}")
        for stage, cost in estimate.stages.items():
            source = "measured" if cost.measured else "prior"
            lines.append(
                f"  {stage:<16} {cost.questions:>6} computed {cost.reused:>6} reused "
                f"{cost.seconds / 60:>8.1f} min ({source})"
            )
        if estimate.load_seconds:
            lines.append(f"  {'model loading':<16} {estimate.load_seconds / 60:>31.1f} min")
        if estimate.rescore_seconds:
            lines.append(f"  {'re-scoring':<16} {estimate.rescore_seconds / 60:>31.1f} min")
        lines.append(f"  total {estimate.seconds / 3600:.2f} h")
    total = sum(e.seconds for e in estimates) / 3600
    lines += ["", f"Total: {total:.2f} GPU hours"]
    if hours_budget is not None:
        lines.append(
            f"Budget: {hours_budget:.2f} h ({'within' if total <= hours_budget else 'OVER'})"
        )
    return "\n".join(lines)
