# grounded_qa

Research code for "Verify Before You Fix: Claim-Level Selective Correction and
Calibrated Abstention for Retrieval-Augmented QA with Small Open LLMs".

## Goal

Show that a small open LLM gives more reliable RAG answers when an external
verifier checks each claim, only the unsupported claims are repaired, and the
system abstains when too few claims are supported.

The key metric beyond accuracy is **harm rate**: of the questions whose draft was
correct, the share whose corrected answer is wrong. It is measured before the
gate. Abstaining on a correct answer is reported separately, as over-abstention.

## The rule that must never be broken

**The LLM must NEVER be used as its own correctness judge in the main method.**

- The generator only writes text. It does not score, verify, rank or rate its
  confidence in answers or claims.
- Support scores come only from the external verifier (MiniCheck or NLI).
- Every repaired claim goes back through that verifier before it is accepted.
- `Config` rejects a verifier that is the same model as the generator. Do not
  weaken that check.
- If a paper baseline needs LLM self-judging, build it as a separate, clearly
  named baseline that the main method never imports.
- `gate.signal: model_confidence` (`grounded_qa/ablations/model_confidence.py`, the
  draft's mean token log-probability) is a baseline gate for comparison, never the
  method's gate. The runner imports it lazily, only when `gate.record_model_confidence`
  is on.
- The external baselines in `grounded_qa/baselines/` (Self-RAG, CRAG) judge their own
  retrieval or generation. The main pipeline never imports them (a test checks it);
  `run_experiment.py --method self_rag|crag` runs them. Their README says what is
  reproduced and what is approximated: keep it true when changing them. Their
  tiny-mode stand-ins (`add_reflection_tokens`, `evaluator_kind: cross_encoder`) are
  refused outside tiny mode.
- `verifier.kind: llm_judge` (`grounded_qa/ablations/llm_judge.py`) is an ablation,
  never the main method. Its judge must come from another family than the
  generator: `Config` checks the names and the class checks `model_type`. A test
  fails if the main pipeline imports `grounded_qa.ablations`.

## Architecture

```
offline:  datasets (data/) -> corpus -> chunks -> index (indexing/, FAISS + BM25)

online:   question
            -> hybrid retriever    pipeline/retriever.py
            -> generator           pipeline/generator.py   cited draft
            -> claim splitter      pipeline/splitter.py    one claim per sentence
            -> verifier            pipeline/verifier.py    external model
            -> correction policy   pipeline/policies.py    keep / repair / delete
            -> answer gate         pipeline/gate.py        answer or abstain
            -> output

around it: trace logger (utils/trace.py), eval harness (eval/)
```

- `types.py` holds the data passed between stages. `pipeline/runner.py` wires
  the stages together.
- Stages depend on abstract base classes, so tests can pass in fakes.
- The correction policies are the experimental variable. `selective` is the
  method; `none` (the draft) and `rewrite` (intrinsic self-refine) are baselines.
  `selective` with `reretrieval` and `repair` both off is the delete-only baseline,
  and each flag alone is an ablation.

## Research invariants

- Fit the gate threshold on the calibration split only, never on the eval split.
  Traces record their split (`TraceRecord.split`); run calibration traces with
  `run_pipeline.py --split calibration`.
- The calibrated threshold is fitted per dataset: the lowest whose Clopper-Pearson
  upper bound (at `gate.risk_confidence`) on the error rate of answered questions is
  within `gate.target_risk`. Thresholds are tested from the highest down and the
  search stops at the first failure (fixed-sequence testing), so no multiple-testing
  correction is needed. Answering an unanswerable question counts as an error. If no
  threshold meets the target, calibration fails; it never falls back to a default.
- All policies of an experiment correct the SAME draft: `run_experiment.py` drafts,
  splits and verifies each question once (`Pipeline.run_policies`). Every trace keeps
  `draft_answer` and `final_answer`; `output` is what the user sees, the answer or
  `gate.abstention_message`.
- `configs/main.yaml` must keep the experiment hash of `kaggle.yaml`: only `runtime`
  may differ. A test checks it.
- A fitted threshold applies only to eval traces of the experiment it was fitted on
  (same experiment hash), never to calibration traces.
- The pipeline never receives gold answers.
- PopQA's calibration and eval halves are split by question text. Do not make the
  split depend on the seed.
- Dataset and Wikipedia revisions are pinned in the config. Index builds use the
  stored table `data/popqa_pages.json` inside the package, never the live Wikipedia API.
- The corpus contains the article about every selected PopQA question's subject. This
  makes PopQA retrieval easier than searching all of Wikipedia: say so in the paper.
- The gate divides supported claims by the number of claims in the **draft**.
  Deleted claims count as unsupported. Otherwise deletion makes every answer look
  fully supported and the gate never abstains.
- Supported claims keep their exact wording in the selective policy, and it never
  re-verifies, re-retrieves for or repairs them. A claim re-retrieval supports keeps
  its wording too; only its citations change.
- A repair is accepted only when the external verifier supports the rewrite and,
  with `policy.repair_requires_citation` (on in base.yaml), a passage the rewrite cites
  supports it. Each attempt logs its `outcome`. At most
  `policy.max_repairs` rewrites per claim; a NONE reply ends the attempts.
- The `rewrite` baseline's prompt holds the question, passages and draft only, never
  a verifier score or label. Its answer is verified afterwards, for reporting only.
- Re-retrieved passages go after the draft's, so draft citation numbers stay valid.
  Every policy action is logged in `CorrectionResult.actions` for auditing.
- MiniCheck is reimplemented from the official code (commit b58b9fa) rather than
  installed, and a test checks it against the official README's probabilities. Keep
  its input format: "predict: " + premise + EOS + claim for Flan-T5.
- Verifier validation (`scripts/validate_verifier.py`) chooses each threshold on the
  dev sample and reports only on the test sample. RAGTruth dev comes from its train
  split and test from its test split; they share no source documents, and the script
  fails if they ever do. The RAGTruth files are pinned to a commit and checked by
  sha256.
- Verifier scores are cached per (premise chunk, claim, scoring settings). The
  threshold and scope are not in the key: changing them reuses every score.
- Claims keep citation numbers that name no retrieved passage, in `invalid_citations`,
  for citation precision. Only valid ones become `cited_passage_ids`.
- Generation is greedy unless `generator.temperature` > 0. Every decoding option is
  passed explicitly, because Qwen2.5's own generation config samples.
- Answer metrics strip citation markers like [1] before comparing with gold answers.
- Every headline metric comes from trace files only (`eval/scoring.py`, `eval/rates.py`).
  Harm and fix rates compare the draft with the corrected answer before the gate;
  `harm_after_gate` also counts withheld answers. The risk-coverage curve sweeps the
  stored gate signal, so no model is rerun.
- Faithfulness and citation metrics are re-scored by `eval.faithfulness_verifier`, which
  `Config` requires to differ from the pipeline's verifier and generator. With it null
  the report uses the pipeline's own scores and says they are self-graded.
- Cached calls make latencies meaningless. Measure latency with
  `--set runtime.cache_enabled=false`.
- Results from `tiny.yaml` only show that the code runs. Never report them.

- Ablations (`configs/ablations.yaml`, `scripts/run_ablations.py`,
  `grounded_qa/ablations/study.py` and `analysis.py`) are overrides of main.yaml.
  Variants may not change data, index, eval, validation, baselines or runtime, so they
  share one index and one faithfulness judge. Variants that differ only in `policy`
  share drafts; the others reuse cache entries through the stage sections in
  `STAGE_SECTIONS`: keep that table in step with what each stage's cache key covers.
  The reference variant must keep main.yaml's experiment hash (a test checks it), so
  the main run's traces are reused. Gate-signal and τ ablations use stored signals only.

- The human audit (`configs/audit.yaml`, `grounded_qa/audit/`, docs/annotation_guide.md)
  has its own spec file so it changes no experiment hash. It samples eval-split
  verified_rag traces by (dataset, policy, outcome), with the spec's seed; an answer's
  outcome is the first in `outcomes` that applies. The annotation app (`demo/annotate.py`)
  is blind: it never shows verifier labels or scores, the policy or the outcome. Each
  annotator writes only to `<labels_dir>/<id>.jsonl`, and the latest line per item wins.
  Item ids belong to one sample: `sample_for_audit.py` refuses to overwrite a sample
  without `--force`. Audit rates describe the stratified sample, not the population.

- Error analysis (`grounded_qa/eval/analysis.py`, `scripts/error_analysis.py`) uses
  trace fields and audit labels only, never a model. Categories are tags with their own
  eligible units, so a question can be in several. `harmful_correction` must stay the
  harm rate's numerator (a test checks it). Harm sources follow the claims that lost the
  gold answer, earliest faulty stage first; without human labels "verifier_error" is a
  proxy (a checked passage holds the gold answer): say so when reporting it.

- Index folders are named by a hash of the settings that produced them
  (`indexing/layout.py`). Bump `BUILD_VERSION` when a code change makes old indexes
  wrong.

## Coding conventions

- Python 3.10+. Type hints on every function, docstrings on every public one.
- Small pure functions. Keep I/O and model loading at the edges.
- No hard-coded paths, model names, thresholds or prompts: everything comes from
  the YAML config. Fields have no defaults in `config.py`, so add each new key to
  `configs/base.yaml` too.
- Settings that change results go in their own section. Paths, devices and other
  execution details go in `runtime`, which is never part of a cache key.
- Cache model calls with `DiskCache`. The key must cover every input: include the
  index fingerprint for retrieval and the seed for sampled generation. Bump
  `CACHE_VERSION` when a code change makes old entries wrong.
- Raise errors instead of silently falling back. Metrics return None, not 0, when
  they are undefined.
- Unit tests run offline on CPU and download nothing.

## Commands

```
python -m pytest
python scripts/check_config.py --config configs/tiny.yaml
python scripts/build_index.py --config configs/tiny.yaml
python scripts/run_pipeline.py --config configs/tiny.yaml --method vanilla_rag --dataset popqa --n 20
python scripts/run_pipeline.py --config configs/tiny.yaml --method verified_rag --dataset popqa --n 20
python scripts/run_experiment.py --config configs/tiny.yaml --datasets popqa,squad_v2 --policies none,rewrite,selective --n 10
python scripts/run_experiment.py --config configs/tiny.yaml --method self_rag --datasets popqa,squad_v2 --n 5
python scripts/run_experiment.py --config configs/tiny.yaml --method crag --datasets popqa,squad_v2 --n 5
python scripts/calibrate_gate.py --config configs/tiny.yaml traces/tiny/verified_rag-*_calibration_*.jsonl
python scripts/evaluate.py --config configs/tiny.yaml traces/tiny/*.jsonl
python scripts/validate_verifier.py --config configs/tiny.yaml
python scripts/run_ablations.py --spec configs/ablations_tiny.yaml --plan-only
python scripts/run_ablations.py --spec configs/ablations_tiny.yaml
python scripts/sample_for_audit.py --spec configs/audit.yaml traces/verified_rag-*.jsonl --gate <gate.json>
python demo/annotate.py --spec configs/audit.yaml
python scripts/audit_agreement.py --spec configs/audit.yaml --config configs/main.yaml
python scripts/error_analysis.py --config configs/main.yaml traces/*.jsonl --gate <gate.json> --audit configs/audit.yaml
```

## Status

Working: config, utils, dataset loaders, offline indexing, the hybrid retriever with
reranking, the generator, the `no_rag` and `vanilla_rag` baselines and the external Self-RAG and CRAG baselines
(`grounded_qa/baselines/`, tested in tiny mode with stand-ins only) with traces and
answer metrics (EM, token F1, contains), sentence-level claim splitting, and claim
verification (MiniCheck, NLI, and the LLM judge ablation), verifier validation, and the
correction policies (`none`, `rewrite`, `selective` with its ablation flags), the
support-fraction gate (and the model-confidence baseline gate), `verified_rag`,
which wires them together, `run_experiment.py`, and fitting the gate threshold. With a calibrated threshold, runs record `support_fraction` and leave
`decision` None; `calibrate_gate.py` fits the thresholds on calibration traces and
`evaluate.py --gate` applies them. Still interfaces that raise `NotImplementedError`:
atomic claim splitting (on purpose: see `AtomicClaimSplitter`), `run_evaluation`, and
the demo (`demo/app.py`). The human audit works: `sample_for_audit.py` draws the
stratified sample, `demo/annotate.py` collects claim and answer labels from two
annotators, and `audit_agreement.py` reports Cohen's kappa, the verifier's precision and
recall against humans, the correctness metric's agreement, and corrections humans
judged to help or hurt. `error_analysis.py` tags failures by rule (retrieval miss,
generation error, verifier false positive/negative, harmful correction, unnecessary
abstention, should have abstained), traces harmful corrections to their source and writes
example traces to `<results_dir>/analysis/`. `evaluate.py` computes every headline metric (correctness, harm and fix,
faithfulness, ALCE citations, abstention and risk-coverage, cost, bootstrap intervals
and paired tests) and writes `results.md` and CSVs to `<results_dir>/main/`. `run_ablations.py` estimates
the GPU time, runs the ablation variants with maximal reuse and writes one table per
ablation and a summary to `<results_dir>/ablations/`; `notebooks/ablations.ipynb` plots them. Search for `TODO`.
