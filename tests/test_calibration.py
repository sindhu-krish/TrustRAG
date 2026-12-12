"""Tests for fitting the gate threshold and applying it to eval traces."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_gate_and_runner import DraftingGenerator, verified_pipeline
from test_policies import CONFIG, DRAFT_TEXT, QUESTION

from grounded_qa.eval.harness import (
    GateCalibration,
    apply_gate,
    calibrate_gate,
    save_calibration,
)
from grounded_qa.pipeline.gate import fit_threshold, risk_upper_bound
from grounded_qa.types import TraceRecord


def test_upper_bound_without_errors_has_a_closed_form() -> None:
    # With no errors in n answers, the bound solves (1 - p)^n = 1 - confidence.
    assert risk_upper_bound(0, 20, 0.9) == pytest.approx(1 - 0.1 ** (1 / 20))


def test_upper_bound_matches_scipy_binomial_test() -> None:
    from scipy.stats import binomtest

    expected = binomtest(3, 40).proportion_ci(0.8, method="exact").high  # Two-sided 80%.
    assert risk_upper_bound(3, 40, 0.9) == pytest.approx(expected)  # = one-sided 90%.


@pytest.mark.parametrize(("errors", "answered"), [(0, 0), (5, 5)])
def test_upper_bound_is_one_without_evidence_or_with_only_errors(
    errors: int, answered: int
) -> None:
    assert risk_upper_bound(errors, answered, 0.9) == 1.0


def test_fit_picks_the_lowest_threshold_that_meets_the_target() -> None:
    # 30 confident correct answers, then 10 half-supported ones, 5 of them wrong.
    confidences = [1.0] * 30 + [0.5] * 10
    correct = [True] * 30 + [True, False] * 5
    fit = fit_threshold(confidences, correct, target_risk=0.2, confidence=0.9)
    assert fit is not None
    assert (fit.threshold, fit.answered, fit.errors) == (1.0, 30, 0)
    assert fit.risk_upper_bound == pytest.approx(risk_upper_bound(0, 30, 0.9))
    loose = fit_threshold(confidences, correct, target_risk=0.4, confidence=0.9)
    assert loose is not None and (loose.threshold, loose.answered) == (0.5, 40)


def test_fit_stops_at_the_first_failing_threshold() -> None:
    # 0.9 fails, so 0.1 is never tested, although its risk alone would pass.
    confidences = [1.0] * 30 + [0.9] * 10 + [0.1] * 200
    correct = [True] * 30 + [False] * 10 + [True] * 200
    fit = fit_threshold(confidences, correct, target_risk=0.2, confidence=0.9)
    assert fit is not None and fit.threshold == 1.0


def test_fit_returns_none_when_no_threshold_meets_the_target() -> None:
    assert fit_threshold([1.0, 1.0, 0.5], [True, False, True], 0.2, 0.9) is None
    assert fit_threshold([], [], 0.2, 0.9) is None


def test_fit_checks_its_inputs() -> None:
    with pytest.raises(ValueError, match="one correctness"):
        fit_threshold([1.0], [], 0.2, 0.9)
    with pytest.raises(ValueError, match="in \\(0, 1\\)"):
        fit_threshold([1.0], [True], 0.0, 0.9)


def trace(
    tmp_path: Path, repair: str, number: int, gold: str, split: str = "calibration"
) -> TraceRecord:
    """A verified_rag trace whose gate decision waits for calibration."""
    generator = DraftingGenerator(DRAFT_TEXT, [repair])
    pipeline, _ = verified_pipeline(tmp_path, generator, threshold=None)
    result = pipeline.run(f"q{number}", "popqa", QUESTION)
    return TraceRecord(
        run_id="r",
        experiment_hash="e" * 64,
        tiny_mode=True,
        split=split,  # type: ignore[arg-type]
        gold_answers=(gold,),
        answerable=True,
        result=result,
    )


@pytest.fixture
def records(tmp_path: Path) -> list[TraceRecord]:
    """24 repaired answers (support 1.0) that are right, 8 half-supported, half wrong."""
    fixed = [trace(tmp_path, "The Seine flows through Paris [2].", n, "Seine") for n in range(24)]
    half = [trace(tmp_path, "NONE", 24 + n, "Paris" if n % 2 else "Rome") for n in range(8)]
    return fixed + half


def test_calibrate_gate_fits_per_dataset(records: list[TraceRecord]) -> None:
    calibration = calibrate_gate(CONFIG, records)
    fit = calibration.thresholds["popqa"]
    assert (fit.threshold, fit.examples, fit.with_text, fit.answered, fit.errors) == (
        1.0,
        32,
        32,
        24,
        0,
    )
    assert calibration.policy == "selective"
    assert calibration.experiment_hash == "e" * 64
    assert (calibration.target_risk, calibration.risk_confidence) == (
        CONFIG.gate.target_risk,
        CONFIG.gate.risk_confidence,
    )


def test_calibrate_gate_rejects_eval_traces(tmp_path: Path, records: list[TraceRecord]) -> None:
    leaked = trace(tmp_path, "NONE", 99, "Paris", split="eval")
    with pytest.raises(ValueError, match="calibration-split"):
        calibrate_gate(CONFIG, [*records, leaked])


def test_calibrate_gate_rejects_mixed_experiments(records: list[TraceRecord]) -> None:
    other = records[0].model_copy(update={"experiment_hash": "f" * 64})
    with pytest.raises(ValueError, match="experiments"):
        calibrate_gate(CONFIG, [*records, other])


def test_calibrate_gate_raises_when_the_target_is_out_of_reach(
    records: list[TraceRecord],
) -> None:
    strict = CONFIG.gate.model_copy(update={"target_risk": 0.01})
    with pytest.raises(ValueError, match="no threshold"):
        calibrate_gate(CONFIG.model_copy(update={"gate": strict}), records)


def test_apply_gate_decides_eval_traces(tmp_path: Path, records: list[TraceRecord]) -> None:
    calibration = calibrate_gate(CONFIG, records)
    confident = apply_gate(
        trace(tmp_path, "The Seine flows through Paris [2].", 0, "x", "eval"), calibration
    )
    unsure = apply_gate(trace(tmp_path, "NONE", 1, "x", "eval"), calibration)
    assert confident.result.decision is not None and confident.result.decision.answer
    assert confident.result.final_answer is not None
    assert unsure.result.decision is not None and not unsure.result.decision.answer
    assert unsure.result.final_answer is None
    # The answer before the gate is kept, for the harm rate.
    assert unsure.result.correction is not None
    assert unsure.result.correction.text == "Paris is the capital of France [1]."


def test_apply_gate_refuses_calibration_and_foreign_traces(
    tmp_path: Path, records: list[TraceRecord]
) -> None:
    calibration = calibrate_gate(CONFIG, records)
    with pytest.raises(ValueError, match="calibration traces"):
        apply_gate(records[0], calibration)
    foreign = trace(tmp_path, "NONE", 1, "x", "eval").model_copy(
        update={"experiment_hash": "f" * 64}
    )
    with pytest.raises(ValueError, match="experiment"):
        apply_gate(foreign, calibration)


def test_saved_calibration_reads_back(tmp_path: Path, records: list[TraceRecord]) -> None:
    runtime = CONFIG.runtime.model_copy(update={"results_dir": tmp_path / "results"})
    config = CONFIG.model_copy(update={"runtime": runtime})
    calibration = calibrate_gate(config, records)
    path = save_calibration(config, calibration)
    assert path.parent == tmp_path / "results" / "gate"
    assert GateCalibration.model_validate_json(path.read_text(encoding="utf-8")) == calibration
