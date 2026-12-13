"""The ablation study: spec, run plan, reuse accounting and offline gate analyses."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from grounded_qa.ablations.analysis import (
    at_threshold,
    build_tables,
    composed_latency,
    risk_at_coverage,
    write_results,
)
from grounded_qa.ablations.study import (
    AblationSpec,
    estimate_plan,
    load_spec,
    plan_groups,
    stage_key,
    stage_owners,
    variant_configs,
)
from grounded_qa.config import load_config
from grounded_qa.eval.claims import ClaimCounts
from grounded_qa.eval.scoring import AnswerScore, QuestionScore

CONFIGS = Path(__file__).parent.parent / "configs"
SPEC = CONFIGS / "ablations.yaml"
TINY_SPEC = CONFIGS / "ablations_tiny.yaml"
RIGHT = AnswerScore(em=1.0, f1=1.0, correct=True)
WRONG = AnswerScore(em=0.0, f1=0.0, correct=False)


def question(
    number: int,
    group: str = "main",
    draft: bool = True,
    corrected: bool = True,
    support: float | None = 1.0,
    confidence: float | None = 0.5,
    has_answer: bool = True,
    seconds: dict[str, float] | None = None,
    unsupported: int = 0,
) -> QuestionScore:
    """A scored question with the given outcomes."""
    return QuestionScore(
        group=group,
        dataset="popqa",
        example_id=f"q{number}",
        answerable=True,
        draft=RIGHT if draft else WRONG,
        corrected=RIGHT if corrected else WRONG,
        final=RIGHT if corrected else WRONG,
        has_answer=has_answer,
        abstained=None,
        signals={"support_fraction": support, "model_confidence": confidence},
        stage_seconds=seconds or {"generate": 1.0, "verify": 0.5},
        tokens=100,
        cache_hits=0,
        draft_claims=ClaimCounts(claims=2, unsupported=unsupported),
        final_claims=ClaimCounts(claims=2, unsupported=unsupported),
        cited_sentences=1.0,
    )


@pytest.mark.parametrize("path", [SPEC, TINY_SPEC], ids=lambda p: p.name)
def test_every_variant_config_is_valid(path: Path) -> None:
    spec = load_spec(path)
    configs = variant_configs(path, spec)
    assert set(configs) == set(spec.variants)
    groups = plan_groups(configs)
    # The policy variants share the reference's drafts: one group, run first.
    assert list(groups[0].members)[0] == spec.reference
    assert {"policy_none", "policy_rewrite", "no_reretrieval", "delete_only"} <= set(
        groups[0].members
    )
    assert len(groups) == len(configs) - 4


def test_the_reference_is_the_main_experiment() -> None:
    """So the ablation reuses the main run's trace files and cache entries."""
    configs = variant_configs(SPEC, load_spec(SPEC))
    main = load_config(CONFIGS / "main.yaml")
    assert configs["main"].experiment_hash() == main.experiment_hash()
    assert configs["small_generator"].generator.load_in_4bit == main.generator.load_in_4bit


def test_verifier_variants_reuse_retrieval_and_drafts_only() -> None:
    configs = variant_configs(SPEC, load_spec(SPEC))
    main, nli, k10 = configs["main"], configs["nli_verifier"], configs["k10"]
    for stage in ("retrieve", "generate", "model_confidence"):
        assert stage_key(main, stage) == stage_key(nli, stage)
    assert stage_key(main, "verify") != stage_key(nli, "verify")
    assert stage_key(main, "retrieve") != stage_key(k10, "retrieve")
    assert stage_key(main, "verify") != stage_key(main, "split")  # Same sections, two stages.


def spec_with(**changes: object) -> dict[str, object]:
    """The tiny spec as a dict, changed."""
    import yaml

    raw = yaml.safe_load(TINY_SPEC.read_text(encoding="utf-8"))
    raw.update(changes)
    return raw


def test_spec_names_must_resolve_and_fixed_sections_stay_fixed() -> None:
    raw = spec_with()
    raw["ablations"]["policy"]["variants"]["none"] = "missing"
    with pytest.raises(ValueError, match="unknown variants"):
        AblationSpec.model_validate(raw)
    raw = spec_with()
    raw["variants"]["moved"] = {"eval.num_bootstrap": 10}
    with pytest.raises(ValueError, match="may not change"):
        AblationSpec.model_validate(raw)
    raw = spec_with()
    raw["ablations"]["policy"]["variants"].pop("selective")
    with pytest.raises(ValueError, match="reference"):
        AblationSpec.model_validate(raw)


def test_estimate_counts_each_result_once_and_skips_done_questions() -> None:
    spec = load_spec(TINY_SPEC)
    configs = variant_configs(TINY_SPEC, spec)
    groups = plan_groups(configs)
    ids = {"popqa": ["a", "b"]}
    fresh = estimate_plan(groups, spec, ids, {}, {})
    head, verifier = fresh[0], fresh[1]
    assert head.stages["generate"].questions == 2
    assert head.stages["correct"].questions == 2 * 5  # Five policies on one draft.
    assert verifier.stages["generate"].questions == 0
    assert verifier.stages["generate"].reused == 2
    assert verifier.stages["verify"].questions == 2
    # Questions in the reference's trace: its stages are covered for every variant.
    done = {"main": {"popqa": {"a", "b"}}}
    later = estimate_plan(groups, spec, ids, done, {})
    assert later[0].todo["main"] == 0 and later[0].stages["generate"].questions == 0
    assert later[0].stages["correct"].questions == 2 * 4
    # A measured time replaces the prior.
    measured = estimate_plan(groups, spec, ids, {}, {"main": {"generate": 10.0}})
    assert measured[0].stages["generate"].seconds == 20.0
    assert measured[0].stages["generate"].measured


def test_identical_variants_run_once() -> None:
    spec = load_spec(TINY_SPEC)
    configs = variant_configs(TINY_SPEC, spec)
    configs["k3"] = configs["main"]
    groups = plan_groups(configs)
    assert groups[0].aliases == {"k3": "main"}
    assert stage_owners(groups)["k3"] == stage_owners(groups)["main"]


def test_threshold_decides_stored_signals_like_the_gate() -> None:
    questions = [
        question(1, support=0.9),
        question(2, support=0.4, corrected=False),
        question(3, support=None, has_answer=False),
    ]
    decided = at_threshold(questions, "support_fraction", 0.5)
    assert [q.abstained for q in decided] == [False, True, True]
    assert [q.final.correct for q in decided] == [True, False, False]
    everything = at_threshold(questions, "support_fraction", 0.0)
    assert [q.abstained for q in everything] == [False, False, True]
    with pytest.raises(ValueError, match="did not record"):
        at_threshold([question(4, confidence=None)], "model_confidence", 0.5)


def test_risk_at_coverage_reads_the_curve() -> None:
    questions = [question(1, support=0.9), question(2, support=0.5, corrected=False)]
    assert risk_at_coverage("support_fraction", 0.5)(questions) == 0.0
    assert risk_at_coverage("support_fraction", 1.0)(questions) == 0.5


def test_latency_comes_from_the_variant_that_computed_each_stage() -> None:
    spec = load_spec(TINY_SPEC)
    configs = variant_configs(TINY_SPEC, spec)
    owners = stage_owners(plan_groups(configs))
    assert owners["minicheck_verifier"]["generate"] == "main"
    assert owners["minicheck_verifier"]["verify"] == "minicheck_verifier"
    tables, results, latency = build_tables(
        spec,
        {
            "main": [question(1, seconds={"generate": 4.0, "verify": 1.0})],
            "minicheck_verifier": [
                question(1, "minicheck_verifier", seconds={"generate": 0.01, "verify": 3.0})
            ],
        },
        owners,
        configs["main"].eval,
        0,
    )
    assert latency[("main", "popqa")] == 5.0
    assert latency[("minicheck_verifier", "popqa")] == 4.0 + 3.0  # Not the 0.01 cache read.
    assert composed_latency({}, owners) == {}


def test_tables_have_intervals_and_paired_differences(tmp_path: Path) -> None:
    spec = load_spec(TINY_SPEC)
    configs = variant_configs(TINY_SPEC, spec)
    main = [question(i, draft=True, corrected=i != 0, support=i / 10) for i in range(10)]
    rewrite = [
        question(i, "policy_rewrite", draft=True, corrected=i > 3, support=i / 10)
        for i in range(10)
    ]
    tables, results, latency = build_tables(
        spec,
        {"main": main, "policy_rewrite": rewrite},
        stage_owners(plan_groups(configs)),
        configs["main"].eval,
        0,
    )
    policy = next(t for t in tables if t.name == "policy")
    rows = {row["label"]: row for row in policy.rows}
    assert set(rows) == {"rewrite", "selective"}  # policy_none has no traces.
    assert rows["selective"]["harm_rate"] == pytest.approx(0.1)
    assert rows["rewrite"]["harm_rate"] == pytest.approx(0.4)
    assert rows["rewrite"]["diff_harm_rate"] == pytest.approx(0.3)  # Variant minus reference.
    assert rows["rewrite"]["harm_rate_low"] is not None
    assert "ref." in policy.markdown
    tau = next(t for t in tables if t.name == "tau")
    first = next(r for r in tau.rows if r["signal"] == "support_fraction" and r["threshold"] == 0.5)
    assert first["answered"] == 5 and first["coverage"] == pytest.approx(0.5)
    summary = write_results(tmp_path, tables, results, latency, ["note"])
    assert summary.exists() and (tmp_path / "variants.csv").exists()
    assert (tmp_path / "risk_coverage.csv").exists() and (tmp_path / "policy.md").exists()


def test_the_main_pipeline_never_imports_the_study() -> None:
    code = (
        "import sys, grounded_qa.pipeline.runner, grounded_qa.experiment\n"
        "print([m for m in sys.modules if m.startswith('grounded_qa.ablations')])"
    )
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert output.returncode == 0, output.stderr
    assert output.stdout.strip() == "[]"
