"""Measure how accurately each verifier flags unsupported sentences.

Scores a stratified sample of RAGTruth (and LLM-AggreFact, when accessible) with
every verifier in `validation`, chooses each verifier's threshold on the dev sample
and reports it on the held-out test sample. Writes to <runtime.results_dir>/verifier/:

    metrics.csv                     every metric, by split, group and threshold
    scores.csv                      every (verifier, sentence) score
    calibration.csv                 the reliability plot's bins, with counts
    reliability_<dataset>.png       calibration of the support scores
    precision_recall_<dataset>.png  precision and recall of the unsupported class
    summary.md                      the plain-English summary, also printed
"""

from __future__ import annotations

import gc
import logging
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from grounded_qa.config import Config, VerifierSpec
from grounded_qa.pipeline.splitter import load_sentence_splitter
from grounded_qa.pipeline.verifier import Verifier, build_verifier
from grounded_qa.types import Claim, Passage
from grounded_qa.utils.cache import DiskCache
from grounded_qa.utils.cli import parse_config
from grounded_qa.utils.files import atomic_path
from grounded_qa.validation.data import (
    CheckExample,
    aggrefact_examples,
    download_ragtruth,
    ragtruth_examples,
    read_jsonl,
    stratified_sample,
)
from grounded_qa.validation.metrics import choose_threshold
from grounded_qa.validation.report import (
    VerifierRun,
    arrays,
    calibration_rows,
    item_rows,
    metric_rows,
    plot_precision_recall,
    plot_reliability,
    summary,
    write_csv,
)

logger = logging.getLogger(__name__)
Samples = dict[str, tuple[list[CheckExample], list[CheckExample]]]


def load_samples(config: Config, notes: list[str]) -> Samples:
    """Return the (dev, test) samples of every available dataset."""
    settings = config.validation
    seed = config.runtime.seed
    splitter = config.verifier.splitter
    backend, split_sentences = load_sentence_splitter(splitter.spacy_model)
    paths = download_ragtruth(settings.ragtruth, config.runtime.cache_dir)
    examples = ragtruth_examples(
        read_jsonl(paths["response"]),
        read_jsonl(paths["source_info"]),
        split_sentences,
        splitter.min_claim_words,
    )
    notes.append(
        f"RAGTruth {settings.ragtruth.revision[:7]}: {len(examples)} response sentences "
        f"(split with {backend}); dev from its train split, test from its test split."
    )
    datasets = {"ragtruth": examples}
    if settings.aggrefact.enabled:
        try:
            datasets["aggrefact"] = aggrefact_examples(settings.aggrefact)
        except Exception as error:  # noqa: BLE001  Re-raised unless it is the gate.
            if not is_access_error(error):
                raise
            notes.append(
                f"LLM-AggreFact skipped: no access ({type(error).__name__}). It is gated: "
                "accept its terms on the Hub and set HF_TOKEN."
            )
    samples: Samples = {}
    for name, found in datasets.items():
        dev = [e for e in found if e.split == "dev"]
        test = [e for e in found if e.split == "test"]
        shared = {e.context_id for e in dev} & {e.context_id for e in test}
        if name == "ragtruth" and shared:
            raise ValueError(f"{len(shared)} RAGTruth sources are in both splits")
        if shared:
            notes.append(f"{name}: {len(shared)} contexts occur in both dev and test.")
        samples[name] = (
            stratified_sample(dev, settings.sample_size, seed),
            stratified_sample(test, settings.sample_size, seed),
        )
        notes.append(
            f"{name}: sampled {len(samples[name][0])} of {len(dev)} dev and "
            f"{len(samples[name][1])} of {len(test)} test sentences, stratified by "
            "group and label."
        )
    return samples


def is_access_error(error: Exception) -> bool:
    """Whether loading failed because the dataset is gated and we lack access."""
    from huggingface_hub.errors import GatedRepoError

    if isinstance(error, GatedRepoError):
        return True
    text = str(error).lower()
    return type(error).__name__ == "DatasetNotFoundError" and (
        "gated" in text or "authenticated" in text
    )


def config_for(config: Config, spec: VerifierSpec) -> Config:
    """The config with one verifier's fields in `verifier`, checked again.

    The scope is `retrieved`: the examples have no citations, only their context.
    """
    raw = config.model_dump(mode="json")
    raw["verifier"] |= {**spec.model_dump(), "scope": "retrieved"}
    return Config.model_validate(raw)


def score(verifier: Verifier, examples: Sequence[CheckExample]) -> list[tuple[CheckExample, float]]:
    """Score every example against its context, batching across contexts."""
    by_context: defaultdict[str, list[CheckExample]] = defaultdict(list)
    for example in examples:
        by_context[example.context_id].append(example)
    groups = [
        (
            [
                Claim(claim_id=number, text=e.claim, cited_passage_ids=(), sentence_index=number)
                for number, e in enumerate(members)
            ],
            [context_passage(members[0])],
        )
        for members in by_context.values()
    ]
    results = verifier.verify_groups(groups)
    scores = {
        example.example_id: result.score
        for members, found in zip(by_context.values(), results, strict=True)
        for example, result in zip(members, found, strict=True)
    }
    return [(example, scores[example.example_id]) for example in examples]


def context_passage(example: CheckExample) -> Passage:
    """An example's context, as the single passage its claim is checked against."""
    return Passage(
        passage_id="context", title=example.title, text=example.context, source=example.dataset
    )


def release(verifier: Verifier) -> None:
    """Free the verifier's GPU memory before the next one loads."""
    del verifier
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def main() -> None:
    """Run the script."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = parse_config(__doc__)
    settings = config.validation
    notes = (
        ["TINY MODE: these numbers only show that the code runs. Do not report them."]
        if config.runtime.tiny_mode
        else []
    )
    samples = load_samples(config, notes)
    specs = [*settings.verifiers, *([settings.llm_judge] if settings.include_llm_judge else [])]
    runs = []
    for spec in specs:
        verifier = build_verifier(
            config_for(config, spec),
            DiskCache(config.runtime.cache_dir, config.runtime.cache_enabled),
        )
        label = spec.model_name.split("/")[-1]
        for name, (dev, test) in samples.items():
            logger.info("Scoring %s with %s", name, label)
            dev_scored, test_scored = score(verifier, dev), score(verifier, test)
            threshold = choose_threshold(
                *arrays(dev_scored), settings.threshold_objective, config.verifier.support_threshold
            )
            runs.append(
                VerifierRun(
                    dataset=name,
                    verifier=label,
                    dev=dev_scored,
                    test=test_scored,
                    threshold=threshold,
                    default_threshold=config.verifier.support_threshold,
                    objective=settings.threshold_objective,
                )
            )
        release(verifier)

    seed, evaluation = config.runtime.seed, config.eval
    rows = [
        row
        for run in runs
        for row in metric_rows(
            run,
            evaluation.num_bootstrap,
            evaluation.confidence_level,
            evaluation.calibration_bins,
            seed,
        )
    ]
    folder = config.runtime.results_dir / "verifier"
    write_csv(folder / "metrics.csv", rows)
    write_csv(folder / "scores.csv", item_rows(runs))
    write_csv(folder / "calibration.csv", calibration_rows(runs, evaluation.calibration_bins))
    for name in samples:
        mine = [run for run in runs if run.dataset == name]
        plot_reliability(folder / f"reliability_{name}.png", mine, evaluation.calibration_bins)
        plot_precision_recall(folder / f"precision_recall_{name}.png", mine)
    text = "\n\n".join(
        [
            "# Verifier validation",
            "\n".join(f"- {note}" for note in notes),
            summary(runs, rows, evaluation.confidence_level),
        ]
    )
    write_text(folder / "summary.md", text + "\n")
    print(text)
    print(f"\nResults: {folder}")


def write_text(path: Path, text: str) -> None:
    """Write a text file atomically."""
    with atomic_path(path) as temporary:
        temporary.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
