"""Typed experiment configuration loaded from YAML.

The YAML files are the single source of truth: fields have no defaults here, so
a missing or misspelled key fails at load time instead of silently changing an
experiment.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from string import Formatter
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from grounded_qa.utils.hashing import stable_hash

Dtype = Literal["float16", "bfloat16", "float32"]
DatasetName = Literal["popqa", "hotpotqa", "squad2", "asqa"]

TINY_MAX_EXAMPLES = 100


class Section(BaseModel):
    """Base for config sections: immutable, and unknown keys are errors."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class DatasetSource(Section):
    """Where one dataset lives on the Hugging Face Hub, and how its splits are used."""

    path: str
    config_name: str | None
    revision: str
    calibration_split: str
    eval_split: str

    @model_validator(mode="after")
    def _splits_are_disjoint(self) -> DatasetSource:
        if self.calibration_split == self.eval_split:
            raise ValueError("calibration_split and eval_split must differ (data leakage)")
        return self


class WikiDumpConfig(Section):
    """A Wikipedia dump on the Hugging Face Hub, stored as parquet."""

    path: str
    config_name: str
    revision: str


class CorpusConfig(Section):
    """Which passages make up the corpus. The `wiki` settings need `wiki_subset`."""

    mode: Literal["dataset_pool", "wiki_subset"]
    wiki: WikiDumpConfig
    popqa_subject_articles: bool
    wiki_passages: int = Field(gt=0)
    wiki_articles_per_block: int = Field(gt=0)

    @model_validator(mode="after")
    def _page_ids_match_the_dump(self) -> CorpusConfig:
        # The stored PopQA page ids are English Wikipedia ids.
        if self.popqa_subject_articles and not self.wiki.config_name.endswith(".en"):
            raise ValueError("popqa_subject_articles needs an English dump (config_name *.en)")
        return self

    @property
    def adds_subject_articles(self) -> bool:
        """Whether the corpus gets the article about each PopQA question's subject."""
        return self.mode == "wiki_subset" and self.popqa_subject_articles


class DataConfig(Section):
    """Which questions and which corpus are used. Example limits are per dataset."""

    datasets: tuple[DatasetName, ...] = Field(min_length=1)
    max_calibration_examples: int = Field(gt=0)
    max_eval_examples: int = Field(gt=0)
    sources: dict[DatasetName, DatasetSource]
    corpus: CorpusConfig

    @model_validator(mode="after")
    def _datasets_are_unique_and_known(self) -> DataConfig:
        if len(set(self.datasets)) != len(self.datasets):
            raise ValueError("datasets must not contain duplicates")
        missing = set(self.datasets) - set(self.sources)
        if missing:
            raise ValueError(f"datasets without an entry in sources: {sorted(missing)}")
        return self


class IndexConfig(Section):
    """Chunking and embedding. The query encoder is always the index encoder."""

    embedder_name: str
    query_prefix: str
    passage_prefix: str
    chunk_words: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)
    ivf_min_passages: int = Field(gt=0)
    ivf_nlist: int | None = Field(gt=0)
    ivf_nprobe: int = Field(gt=0)

    @model_validator(mode="after")
    def _overlap_is_smaller_than_chunk(self) -> IndexConfig:
        if self.chunk_overlap >= self.chunk_words:
            raise ValueError("chunk_overlap must be smaller than chunk_words")
        return self


class RetrieverConfig(Section):
    """Hybrid retrieval: BM25 and dense candidates, fused, then optionally reranked."""

    mode: Literal["hybrid", "dense", "bm25"]
    bm25_k: int = Field(gt=0)
    dense_k: int = Field(gt=0)
    rrf_k: int = Field(gt=0)
    reranker_model: str | None
    reranker_max_tokens: int = Field(gt=0)
    top_k: int = Field(gt=0)

    @model_validator(mode="after")
    def _enough_candidates(self) -> RetrieverConfig:
        candidates = {
            "hybrid": self.bm25_k + self.dense_k,
            "dense": self.dense_k,
            "bm25": self.bm25_k,
        }[self.mode]
        if self.top_k > candidates:
            raise ValueError(
                f"top_k must not exceed the {candidates} candidates of mode {self.mode}"
            )
        return self


class GeneratorConfig(Section):
    """The small open LLM that writes answers and repairs, and its prompts."""

    model_name: str
    load_in_4bit: bool
    dtype: Dtype
    max_input_tokens: int = Field(gt=0)
    max_new_tokens: int = Field(gt=0)
    temperature: float = Field(ge=0)
    top_p: float = Field(gt=0, le=1)
    repetition_penalty: float = Field(gt=0)
    closed_book_prompt: str
    cited_answer_prompt: str
    rewrite_prompt: str  # The self-refine baseline: no verifier signal in it.
    repair_prompt: str

    @field_validator("closed_book_prompt")
    @classmethod
    def _closed_book_fields(cls, prompt: str) -> str:
        return _require_fields(prompt, {"question"})

    @field_validator("cited_answer_prompt")
    @classmethod
    def _cited_answer_fields(cls, prompt: str) -> str:
        return _require_fields(prompt, {"question", "evidence"})

    @field_validator("rewrite_prompt")
    @classmethod
    def _rewrite_fields(cls, prompt: str) -> str:
        return _require_fields(prompt, {"question", "evidence", "draft"})

    @field_validator("repair_prompt")
    @classmethod
    def _repair_fields(cls, prompt: str) -> str:
        return _require_fields(prompt, {"question", "evidence", "claim"})


class SplitterConfig(Section):
    """Claim splitting. Nested in `verifier`, because it defines the verifier's input."""

    granularity: Literal["sentence", "atomic"]
    spacy_model: str | None  # None: the regex splitter.
    min_claim_words: int = Field(ge=1)


class VerifierConfig(Section):
    """The external claim verifier.

    There is deliberately no kind that lets the generator judge itself. `llm_judge`
    is an ablation with an LLM of another family; `Config` enforces the difference.
    """

    kind: Literal["minicheck", "nli", "llm_judge"]
    model_name: str
    dtype: Dtype
    support_threshold: float = Field(ge=0, le=1)
    scope: Literal["cited", "retrieved"]
    batch_size: int = Field(gt=0)
    max_input_tokens: int = Field(gt=0)
    chunk_tokens: int = Field(gt=0)
    judge_prompt: str  # Used only by llm_judge.
    splitter: SplitterConfig

    @field_validator("judge_prompt")
    @classmethod
    def _judge_fields(cls, prompt: str) -> str:
        return _require_fields(prompt, {"passage", "claim"})

    @model_validator(mode="after")
    def _chunks_leave_room_for_the_claim(self) -> VerifierConfig:
        if self.chunk_tokens >= self.max_input_tokens:
            raise ValueError("verifier.chunk_tokens must be below verifier.max_input_tokens")
        return self


class PolicyConfig(Section):
    """What happens to unsupported claims.

    `selective` is the method. With `reretrieval` and `repair` both off it is the
    delete-only baseline; each flag alone is an ablation. `rewrite` is the
    intrinsic self-refine baseline and `none` the uncorrected draft.
    """

    kind: Literal["none", "rewrite", "selective"]
    reretrieval: bool  # Search again with the claim before giving up on it.
    query_with_question: bool  # Put the question in front of the claim in that search.
    repair_top_k: int = Field(gt=0)  # Passages per re-retrieval.
    repair: bool  # Ask the generator to rewrite the claim; off: delete-only.
    repair_requires_citation: bool  # Accept a rewrite only if a passage it cites supports it.
    max_repairs: int = Field(ge=1)  # Rewrite attempts per claim.


class GateConfig(Section):
    """When to answer and when to abstain.

    `support_fraction` is the method's signal. `model_confidence`, the draft's
    geometric-mean token probability, is a baseline: the model's own confidence,
    computed by `grounded_qa.ablations.model_confidence`, which the main method
    never imports.
    """

    enabled: bool
    signal: Literal["support_fraction", "model_confidence"]
    record_model_confidence: bool  # Score every draft, so both gates can be compared.
    threshold_source: Literal["calibrated", "fixed"]
    fixed_threshold: float = Field(ge=0, le=1)  # Used when threshold_source is fixed.
    target_risk: float = Field(gt=0, lt=1)
    risk_confidence: float = Field(gt=0, lt=1)  # Of the upper bound on the risk.
    abstention_message: str = Field(min_length=1)

    @model_validator(mode="after")
    def _signal_is_recorded(self) -> GateConfig:
        if self.signal == "model_confidence" and not self.record_model_confidence:
            raise ValueError("gate.signal model_confidence needs record_model_confidence: true")
        return self


class VerifierSpec(Section):
    """One verifier to validate: these fields replace those of `verifier`."""

    kind: Literal["minicheck", "nli", "llm_judge"]
    model_name: str
    dtype: Dtype
    max_input_tokens: int = Field(gt=0)
    batch_size: int = Field(gt=0)


class EvalConfig(Section):
    """How answers are scored and how uncertainty is reported.

    `faithfulness_verifier` re-scores answers and citations after the run. It must
    differ from the pipeline's verifier, so the method is not graded by the model
    that steered it. None means: report the pipeline's own scores, marked as such.
    """

    correctness_metric: Literal["contains", "exact_match", "token_f1"]
    token_f1_threshold: float = Field(gt=0, le=1)
    num_bootstrap: int = Field(gt=0)
    confidence_level: float = Field(gt=0, lt=1)
    calibration_bins: int = Field(gt=0)
    faithfulness_verifier: VerifierSpec | None
    faithfulness_threshold: float = Field(ge=0, le=1)  # Supported when the score reaches it.


class RAGTruthSource(Section):
    """The RAGTruth release on GitHub, pinned to a commit and checked by hash."""

    repository: str  # owner/name on GitHub
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    sha256: dict[Literal["response", "source_info"], str]


class AggreFactSource(Section):
    """LLM-AggreFact on the Hugging Face Hub. It is gated: it needs a token."""

    enabled: bool
    path: str
    revision: str


class ValidationConfig(Section):
    """How `scripts/validate_verifier.py` measures verifier accuracy.

    The threshold is chosen on the dev sample and reported on the test sample.
    RAGTruth: dev from its train split, test from its test split, which share no
    source documents. LLM-AggreFact: its own dev and test splits.
    """

    ragtruth: RAGTruthSource
    aggrefact: AggreFactSource
    sample_size: int = Field(gt=0)  # Per dataset and split, stratified by task and label.
    threshold_objective: Literal["balanced_accuracy", "f1_unsupported"]
    verifiers: tuple[VerifierSpec, ...] = Field(min_length=1)
    include_llm_judge: bool
    llm_judge: VerifierSpec

    @model_validator(mode="after")
    def _judge_is_a_judge(self) -> ValidationConfig:
        if self.llm_judge.kind != "llm_judge":
            raise ValueError("validation.llm_judge.kind must be llm_judge")
        return self


class SelfRagConfig(Section):
    """Self-RAG (Asai et al., 2024) short-form inference, as in its run_short_form.py.

    The released code compares the LOG-probabilities of [Retrieval] and
    [No Retrieval] with `threshold`; `retrieval_score: probability` uses the
    probabilities, as the paper describes. See grounded_qa/baselines/README.md.
    """

    model_name: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    load_in_4bit: bool
    dtype: Dtype
    mode: Literal["adaptive_retrieval", "always_retrieve", "no_retrieval"]
    threshold: float = Field(ge=0, le=1)
    retrieval_score: Literal["released", "probability"]
    ndocs: int = Field(gt=0)  # Passages retrieved, each scored as one candidate.
    max_new_tokens: int = Field(gt=0)
    use_seqscore: bool
    use_groundness: bool
    use_utility: bool
    w_rel: float = Field(ge=0)
    w_sup: float = Field(ge=0)
    w_use: float = Field(ge=0)
    batch_size: int = Field(gt=0)
    # Stand-in models only (tiny mode): add the reflection tokens a model lacks, with
    # untrained embeddings. The released checkpoint has them; it must stay false.
    add_reflection_tokens: bool


class CragConfig(Section):
    """CRAG (Yan et al., 2024): retrieval evaluator, three actions, refinement.

    `evaluator_kind: t5` loads the authors' fine-tuned T5-large from
    `evaluator_path`; `cross_encoder` is a stand-in for tiny mode only, and its
    scores are not on the scale the thresholds were tuned for.
    """

    evaluator_kind: Literal["t5", "cross_encoder"]
    evaluator_path: str  # A local folder (the released weights) or a Hub id.
    evaluator_max_tokens: int = Field(gt=0)
    evaluator_batch_size: int = Field(gt=0)
    upper_threshold: float  # Some passage scores at least this: Correct.
    lower_threshold: float  # Else some passage scores at least this: Ambiguous.
    ndocs: int = Field(gt=0)
    decompose_mode: Literal["selection", "excerption", "fixed_num"]
    internal_top_n: int = Field(gt=0)  # Strips kept for internal knowledge.
    external_source: Literal["corpus", "none"]  # What replaces web search.
    external_top_k: int = Field(gt=0)  # New passages fetched for external knowledge.
    external_top_n: int = Field(gt=0)  # Strips kept for external knowledge.
    keyword_prompt: str  # Rewrites the question into a search query.
    answer_prompt: str
    max_new_tokens: int = Field(gt=0)

    @field_validator("keyword_prompt")
    @classmethod
    def _keyword_fields(cls, prompt: str) -> str:
        return _require_fields(prompt, {"question"})

    @field_validator("answer_prompt")
    @classmethod
    def _answer_fields(cls, prompt: str) -> str:
        return _require_fields(prompt, {"question", "knowledge"})

    @model_validator(mode="after")
    def _thresholds_are_ordered(self) -> CragConfig:
        if self.lower_threshold > self.upper_threshold:
            raise ValueError("crag.lower_threshold must not exceed crag.upper_threshold")
        return self


class BaselinesConfig(Section):
    """External baselines. The main method never imports them."""

    self_rag: SelfRagConfig
    crag: CragConfig


class RuntimeConfig(Section):
    """Where and how the run executes. Never part of a cache key."""

    device: str = Field(pattern=r"^(auto|cpu|cuda(:\d+)?)$")
    generator_device: str | None = Field(pattern=r"^(auto|cpu|cuda(:\d+)?)$")
    verifier_device: str | None = Field(pattern=r"^(auto|cpu|cuda(:\d+)?)$")
    seed: int = Field(ge=0, lt=2**32)
    deterministic: bool
    tiny_mode: bool
    cache_enabled: bool
    embed_batch_size: int = Field(gt=0)
    rerank_batch_size: int = Field(gt=0)
    embed_shard_size: int = Field(gt=0)
    cache_dir: Path
    index_dir: Path
    trace_dir: Path
    results_dir: Path


class Config(Section):
    """Complete configuration of one experiment."""

    data: DataConfig
    index: IndexConfig
    retriever: RetrieverConfig
    generator: GeneratorConfig
    verifier: VerifierConfig
    policy: PolicyConfig
    gate: GateConfig
    eval: EvalConfig
    validation: ValidationConfig
    baselines: BaselinesConfig
    runtime: RuntimeConfig

    @model_validator(mode="after")
    def _verifier_is_external(self) -> Config:
        if self.generator.model_name.lower() == self.verifier.model_name.lower():
            raise ValueError("the generator LLM must not be its own verifier")
        if self.verifier.kind == "llm_judge":
            generator, judge = self.generator.model_name, self.verifier.model_name
            if model_family(generator) == model_family(judge) or model_owner(
                generator
            ) == model_owner(judge):
                raise ValueError(
                    f"the llm_judge verifier {judge} must come from another model family "
                    f"and publisher than the generator {generator}"
                )
        return self

    @model_validator(mode="after")
    def _faithfulness_verifier_is_independent(self) -> Config:
        spec = self.eval.faithfulness_verifier
        if spec is None:
            return self
        if spec.kind == "llm_judge":
            raise ValueError("eval.faithfulness_verifier must be a minicheck or nli model")
        name = spec.model_name.lower()
        if name in {self.verifier.model_name.lower(), self.generator.model_name.lower()}:
            raise ValueError(
                "eval.faithfulness_verifier must differ from the pipeline's verifier and "
                "generator, or the method would grade itself"
            )
        return self

    def with_verifier(self, spec: VerifierSpec, threshold: float) -> Config:
        """This config with another verifier in `verifier`, checked again.

        The scope is `retrieved`: the verifier checks every passage it is given. Use
        the result only to build that verifier: its `eval.faithfulness_verifier` is
        cleared, since the two would now be the same model.
        """
        raw = self.model_dump(mode="json")
        raw["verifier"] |= {**spec.model_dump(), "scope": "retrieved"}
        raw["verifier"]["support_threshold"] = threshold
        raw["eval"]["faithfulness_verifier"] = None
        return Config.model_validate(raw)

    @model_validator(mode="after")
    def _quantization_has_a_gpu(self) -> Config:
        device = self.runtime.generator_device or self.runtime.device
        if self.generator.load_in_4bit and device == "cpu":
            raise ValueError("generator.load_in_4bit needs a CUDA device")
        if self.baselines.self_rag.load_in_4bit and device == "cpu":
            raise ValueError("baselines.self_rag.load_in_4bit needs a CUDA device")
        return self

    @model_validator(mode="after")
    def _stand_ins_only_in_tiny_mode(self) -> Config:
        if self.runtime.tiny_mode:
            return self
        if self.baselines.self_rag.add_reflection_tokens:
            raise ValueError("baselines.self_rag.add_reflection_tokens is for tiny mode only")
        if self.baselines.crag.evaluator_kind != "t5":
            raise ValueError("the cross_encoder CRAG evaluator is a tiny-mode stand-in only")
        return self

    @model_validator(mode="after")
    def _tiny_mode_is_tiny(self) -> Config:
        largest = max(self.data.max_calibration_examples, self.data.max_eval_examples)
        largest = max(largest, self.validation.sample_size)
        if self.runtime.tiny_mode and largest > TINY_MAX_EXAMPLES:
            raise ValueError(f"tiny_mode allows at most {TINY_MAX_EXAMPLES} examples per split")
        return self

    def experiment_hash(self) -> str:
        """Identify the experiment: every section but `runtime`, plus the seed."""
        experiment = self.model_dump(mode="json", exclude={"runtime"})
        return stable_hash({"experiment": experiment, "seed": self.runtime.seed})


def load_config(path: str | Path, overrides: Sequence[str] = ()) -> Config:
    """Load a YAML config.

    Args:
        path: YAML file. Its optional top-level `extends` key names a parent
            file, relative to this one, that it is merged on top of.
        overrides: `section.key=value` strings applied last. Values are parsed
            as YAML, so `policy.kind=delete` and `gate.enabled=false` both work.
    """
    raw = _load_raw(Path(path), seen=())
    for override in overrides:
        raw = deep_merge(raw, _parse_override(override))
    return Config.model_validate(raw)


def deep_merge(base: Mapping[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    """Return `base` with `update` merged in. Nested mappings merge, others replace."""
    merged = dict(base)
    for key, value in update.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def _load_raw(path: Path, seen: tuple[Path, ...]) -> dict[str, Any]:
    """Read one YAML file and resolve its `extends` chain."""
    path = path.resolve()
    if path in seen:
        raise ValueError(f"circular `extends` in config: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"config must be a YAML mapping: {path}")
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    return deep_merge(_load_raw(path.parent / parent, (*seen, path)), raw)


def _parse_override(override: str) -> dict[str, Any]:
    """Turn `a.b=value` into `{"a": {"b": value}}`."""
    dotted, separator, value = override.partition("=")
    if not separator or not dotted.strip():
        raise ValueError(f"override must look like section.key=value, got {override!r}")
    nested: Any = yaml.safe_load(value)
    for key in reversed(dotted.strip().split(".")):
        nested = {key: nested}
    return nested


def model_owner(name: str) -> str:
    """Return the publisher of a Hugging Face model id: "Qwen" for "Qwen/Qwen2.5-7B"."""
    return name.split("/")[0].lower() if "/" in name else ""


def model_family(name: str) -> str:
    """Return the leading word of a model's name: "qwen" for "Qwen/Qwen2.5-7B-Instruct".

    A cheap check on names only. The verifier also compares the architectures
    (`model_type`) of both models when it loads.
    """
    match = re.match(r"[a-z]+", name.split("/")[-1].lower())
    return match.group() if match else name.lower()


def _require_fields(prompt: str, expected: set[str]) -> str:
    """Check that a prompt template has exactly the expected placeholders."""
    found = {name for _, name, _, _ in Formatter().parse(prompt) if name is not None}
    if found != expected:
        raise ValueError(f"prompt needs the placeholders {sorted(expected)}, found {sorted(found)}")
    return prompt
