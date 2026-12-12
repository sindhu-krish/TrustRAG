"""Running experiments over a whole split, and fitting and applying the gate."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import Field

from grounded_qa.config import Config, DatasetName
from grounded_qa.data import get_loader
from grounded_qa.data.registry import Purpose, split_and_limit
from grounded_qa.eval.metrics import judge
from grounded_qa.pipeline.gate import fit_threshold, signal_value
from grounded_qa.types import GateDecision, GateSignal, QAExample, Record, TraceRecord
from grounded_qa.utils.files import atomic_path
from grounded_qa.utils.hashing import to_json


def select_examples(
    config: Config, dataset: DatasetName, n: int, purpose: Purpose
) -> list[QAExample]:
    """Return the first n sampled questions of one split of a dataset in the index."""
    if dataset not in config.data.datasets:
        raise SystemExit(
            f"{dataset} is not in data.datasets, so its passages are not in the index. "
            f"Add it to the config and run scripts/build_index.py first."
        )
    loader = get_loader(config.data, dataset)
    split, limit = split_and_limit(config.data, loader.source, purpose)
    if n > limit:
        raise SystemExit(f"--n {n} is above the {purpose} limit ({limit}) in data")
    return loader.load(split, n, config.runtime.seed)


def trace_path(config: Config, method: str, dataset: str, purpose: Purpose = "eval") -> Path:
    """Name traces by method, policy, dataset, split and experiment, so runs never mix."""
    label = f"{method}-{config.policy.kind}" if method == "verified_rag" else method
    split = "" if purpose == "eval" else f"_{purpose}"
    name = f"{label}_{dataset}{split}_{config.experiment_hash()[:10]}.jsonl"
    return config.runtime.trace_dir / name


class DatasetThreshold(Record):
    """The gate threshold fitted for one dataset, with its calibration numbers."""

    threshold: float = Field(ge=0, le=1)
    examples: int = Field(ge=0)  # Calibration questions.
    with_text: int = Field(ge=0)  # Of those, answers with text: the ones fitted on.
    answered: int = Field(ge=0)
    errors: int = Field(ge=0)
    risk_upper_bound: float = Field(ge=0, le=1)


class GateCalibration(Record):
    """Fitted gate thresholds, tied to the experiment their traces came from."""

    experiment_hash: str  # Of the calibration traces; eval traces must match it.
    policy: str
    signal: GateSignal
    abstention_message: str
    correctness_metric: str
    target_risk: float = Field(gt=0, lt=1)
    risk_confidence: float = Field(gt=0, lt=1)
    method: Literal["clopper_pearson_fixed_sequence"]
    thresholds: dict[str, DatasetThreshold]


def answer_before_gate(record: TraceRecord) -> str | None:
    """The corrected answer of a verified_rag trace, or None if no text is left."""
    correction = record.result.correction
    if correction is None:
        raise ValueError("only verified_rag traces have a corrected answer")
    return correction.text.strip() or None


def calibrate_gate(config: Config, records: Sequence[TraceRecord]) -> GateCalibration:
    """Fit one gate threshold per dataset on calibration-split verified_rag traces.

    Correctness uses `eval` from `config`; the signal, target risk and confidence
    come from its `gate` section, so both signals can be fitted on the same traces.
    Every trace must come from one experiment.

    Raises:
        ValueError: if a trace is not a calibration verified_rag trace, the traces
            mix experiments, or no threshold meets the target on some dataset.
    """
    if not records:
        raise ValueError("no calibration traces given")
    for record in records:
        if record.split != "calibration" or record.result.method != "verified_rag":
            raise ValueError(
                f"{record.result.example_id}: the gate is fitted on calibration-split "
                "verified_rag traces only"
            )
    hashes = {record.experiment_hash for record in records}
    if len(hashes) > 1:
        raise ValueError(f"the traces come from {len(hashes)} experiments; give one")
    policies = {answer_policy(record) for record in records}
    by_dataset: defaultdict[str, list[TraceRecord]] = defaultdict(list)
    for record in records:
        by_dataset[record.result.dataset].append(record)
    gate, evaluation = config.gate, config.eval
    thresholds = {}
    for dataset, group in sorted(by_dataset.items()):
        texts = [(record, answer_before_gate(record)) for record in group]
        kept = [
            (record, text)
            for record, text in texts
            if text is not None and record.result.abstained is not True
        ]
        fit = fit_threshold(
            [signal_value(record.result, gate.signal) for record, _ in kept],
            [judge(text, r.gold_answers, r.answerable, evaluation) for r, text in kept],
            gate.target_risk,
            gate.risk_confidence,
        )
        if fit is None:
            raise ValueError(
                f"{dataset}: no threshold keeps the {gate.risk_confidence:.0%} upper bound "
                f"on the risk within {gate.target_risk} ({len(kept)} calibration answers). "
                "Raise gate.target_risk or run more calibration questions."
            )
        thresholds[dataset] = DatasetThreshold(
            threshold=fit.threshold,
            examples=len(group),
            with_text=len(kept),
            answered=fit.answered,
            errors=fit.errors,
            risk_upper_bound=fit.risk_upper_bound,
        )
    return GateCalibration(
        experiment_hash=hashes.pop(),
        policy=policies.pop(),
        signal=gate.signal,
        abstention_message=gate.abstention_message,
        correctness_metric=evaluation.correctness_metric,
        target_risk=gate.target_risk,
        risk_confidence=gate.risk_confidence,
        method="clopper_pearson_fixed_sequence",
        thresholds=thresholds,
    )


def answer_policy(record: TraceRecord) -> str:
    """The correction policy of a verified_rag trace."""
    correction = record.result.correction
    if correction is None:
        raise ValueError("only verified_rag traces have a policy")
    return correction.policy


def save_calibration(config: Config, calibration: GateCalibration) -> Path:
    """Write the fitted thresholds to <results_dir>/gate/ and return the path."""
    name = (
        f"{calibration.policy}_{calibration.signal}_{calibration.experiment_hash[:10]}"
        f"_risk{calibration.target_risk}_conf{calibration.risk_confidence}.json"
    )
    path = config.runtime.results_dir / "gate" / name
    with atomic_path(path) as temporary:
        temporary.write_text(to_json(calibration) + "\n", encoding="utf-8")
    return path


def apply_gate(record: TraceRecord, calibration: GateCalibration) -> TraceRecord:
    """Decide a verified_rag eval trace with the fitted threshold of its dataset.

    Traces whose gate already decided (a fixed threshold) are returned unchanged.

    Raises:
        ValueError: if the trace is from the calibration split or another
            experiment, or its dataset has no fitted threshold.
    """
    result = record.result
    if result.method != "verified_rag" or result.decision is not None:
        return record
    if record.split == "calibration":
        raise ValueError("the fitted threshold is never applied to calibration traces")
    if record.experiment_hash != calibration.experiment_hash:
        raise ValueError(
            f"{result.example_id}: the trace is from experiment {record.experiment_hash[:10]}, "
            f"the thresholds from {calibration.experiment_hash[:10]}"
        )
    if result.dataset not in calibration.thresholds:
        raise ValueError(f"no threshold was fitted for {result.dataset}")
    threshold = calibration.thresholds[result.dataset].threshold
    text = answer_before_gate(record)
    confidence = signal_value(result, calibration.signal)
    answer = text is not None and result.abstained is not True and confidence >= threshold
    decision = GateDecision(
        answer=answer, confidence=confidence, threshold=threshold, signal=calibration.signal
    )
    gated = result.model_copy(
        update={
            "decision": decision,
            "final_answer": text if answer else None,
            "abstained": not answer,
            "output": text if answer else calibration.abstention_message,
        }
    )
    return record.model_copy(update={"result": type(result).model_validate(gated.model_dump())})


def run_evaluation(config: Config) -> Path:
    """Run every method on the eval split, write traces and save the metrics.

    For now, scripts/run_pipeline.py runs one method and scripts/evaluate.py prints
    the table.

    Returns the path of the metrics file.
    """
    # TODO: seed, build the pipeline, write one TraceRecord per question, then
    # compute the metrics from the trace file so they can be recomputed later.
    # Skip questions already in the trace, so an interrupted run can resume.
    raise NotImplementedError
