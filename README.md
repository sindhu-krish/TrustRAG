# Verify Before You Fix

Claim-level selective correction and calibrated abstention for retrieval-augmented
QA with small open LLMs.

A small open LLM writes a cited draft answer. An external verifier (MiniCheck or an
NLI model) checks each sentence against the retrieved evidence. Only unsupported
claims are retrieved for again and repaired, or deleted. If too few claims are
supported, the system abstains. The LLM never judges its own output.

Besides accuracy, the project measures **harm rate**: how often correction turns a
correct answer into a wrong one.

> **Status:** the `no_rag` and `vanilla_rag` baselines and `verified_rag` (verify,
> correct, gate) run end to end, and the gate threshold can be calibrated. The harm and
> calibration metrics and the demo are still interfaces that raise `NotImplementedError`.

## Layout

| Path | Contents |
|---|---|
| `configs/` | `base.yaml` (main experiment), `tiny.yaml` (CPU smoke test), `kaggle.yaml` (2x T4) |
| `grounded_qa/data/` | Loaders for PopQA, HotpotQA, SQuAD 2.0 and ASQA |
| `grounded_qa/indexing/` | Corpus, chunking, FAISS and BM25 index |
| `grounded_qa/pipeline/` | Retriever, generator, splitter, verifier, policies, gate |
| `grounded_qa/eval/` | Metrics, experiment harness |
| `grounded_qa/utils/` | Seeding, disk cache, JSONL traces, stage timer |
| `scripts/` | Command-line entry points |
| `traces/` | One JSON line per question, with every intermediate result |
| `data/` | Datasets, indexes, caches and results (not in git) |
| `tests/`, `demo/`, `notebooks/` | Unit tests, Gradio app, Kaggle notebook |

## Setup: local CPU

You need Python 3.10 or newer; 3.11 is what the project is tested on.

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
```

Linux or macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Check the installation:

```
python -m pytest
python scripts/check_config.py --config configs/tiny.yaml
```

`tiny.yaml` uses a 0.5B generator, small embedding, reranking and NLI models, and 24
examples per dataset and split. Building its index reads about 100 MB of Wikipedia for
the PopQA subject articles. Then run both baselines and print the table:

```
python scripts/build_index.py --config configs/tiny.yaml
python scripts/run_pipeline.py --config configs/tiny.yaml --method no_rag --dataset popqa --n 20
python scripts/run_pipeline.py --config configs/tiny.yaml --method vanilla_rag --dataset popqa --n 20
python scripts/evaluate.py traces/tiny/no_rag_popqa_*.jsonl traces/tiny/vanilla_rag_popqa_*.jsonl
```

`verified_rag` adds claim splitting, verification, a correction policy and the answer
gate. The policy comes from `policy.kind` (`selective`, `rewrite` or `none`);
`selective` with `policy.reretrieval=false` and `policy.repair=false` deletes
unsupported claims only. Each variant writes its own trace file:

```
python scripts/run_pipeline.py --config configs/tiny.yaml --method verified_rag --dataset popqa --n 20
python scripts/run_pipeline.py --config configs/tiny.yaml --method verified_rag --dataset popqa --n 20 --set policy.kind=rewrite
```

`run_experiment.py` runs several policies on several datasets, drafting each question
once so that every policy corrects the same draft, and resumes where it stopped:

```
python scripts/run_experiment.py --config configs/main.yaml --datasets popqa,hotpotqa,squad_v2 --policies none,rewrite,selective --n 500
```

`configs/main.yaml` is the Kaggle setup (Qwen2.5-7B-Instruct in 4-bit on cuda:0;
MiniCheck, the bge reranker and the bge embedder on cuda:1). Each model load prints
the GPU memory in use. The gate's signal is `gate.signal`: `support_fraction` (the
method) or `model_confidence` (the draft's geometric-mean token probability, a
baseline). Both are recorded in every trace, so both gates can be calibrated on the
same runs.

With `gate.threshold_source: calibrated` (the full configs), the gate threshold is
fitted later on calibration-split traces (`--split calibration`), so these runs record
each answer's support fraction and leave the decision for then:

```
python scripts/run_pipeline.py --config configs/kaggle.yaml --method verified_rag --dataset popqa --n 200 --split calibration
python scripts/calibrate_gate.py --config configs/kaggle.yaml /kaggle/working/traces/verified_rag-selective_popqa_calibration_*.jsonl
python scripts/evaluate.py /kaggle/working/traces/verified_rag-selective_popqa_<hash>.jsonl --gate /kaggle/working/results/gate/<file>.json
```

Each dataset gets the lowest threshold whose upper confidence bound on the error rate
of answered calibration questions is within `gate.target_risk`. If none is, the script
says so instead of saving a threshold.

Before the verifier drives corrections, measure its accuracy on RAGTruth (and
LLM-AggreFact, which is gated: it needs an `HF_TOKEN` with access):

```
python scripts/validate_verifier.py --config configs/tiny.yaml
```

It writes metrics, scores, calibration bins, a reliability plot, a precision-recall
plot and a plain-English summary to `<runtime.results_dir>/verifier/`.

`run_pipeline.py` writes one JSON line per question to `runtime.trace_dir` and skips
questions already there, so the same command resumes an interrupted run.

If the project is in a synced folder such as OneDrive, keep the environment and the
caches outside it. Create the environment elsewhere, and move the caches with
`--set runtime.cache_dir=C:/grounded_qa/cache --set runtime.index_dir=C:/grounded_qa/index`.

## Setup: Kaggle (2x T4, 4-bit)

1. Push your latest changes to GitHub: the notebook clones the repository from there.
2. Create a notebook. In its settings choose **GPU T4 x2** and turn **Internet** on.
   Kaggle asks for a verified phone number for both.
3. Import `notebooks/kaggle_run.ipynb`, which builds the index and runs both baselines.
   `notebooks/kaggle_quickstart.ipynb` only installs and checks the setup. Its cells:

```
!git clone https://github.com/sindhu-krish/TrustRAG.git /kaggle/working/grounded_qa
%cd /kaggle/working/grounded_qa
!pip install -q -e .
!python -m spacy download en_core_web_sm
```

4. Restart the session if pip replaced a package that was already imported, then run
   `%cd /kaggle/working/grounded_qa` again.
5. Check the GPUs and the config:

```
!nvidia-smi -L
!python scripts/check_config.py --config configs/kaggle.yaml
```

`kaggle.yaml` puts the 4-bit generator on one T4 and the verifier on the other, and
writes everything to `/kaggle/working`. Save a notebook version to keep those files
after the session ends.

```
!python scripts/build_index.py --config configs/kaggle.yaml
```

If the build is interrupted, run it again: it continues from the last finished step. Then
run the baselines, for example 200 PopQA questions:

```
!python scripts/run_pipeline.py --config configs/kaggle.yaml --method vanilla_rag --dataset popqa --n 200
!python scripts/evaluate.py /kaggle/working/traces/*.jsonl
```

## Configuration

Every setting comes from YAML. `extends` merges a file on top of a parent, and any
script can override single values:

```
python scripts/run_pipeline.py --config configs/tiny.yaml --method vanilla_rag --dataset popqa --n 20 --set retriever.reranker_model=null
```

Unknown keys, missing keys and invalid combinations fail when the config loads. The
`runtime` section holds paths, devices and the seed. It is left out of cache keys, so
results cached on one machine stay valid on another.

## Corpus

`data.corpus.mode` chooses the passages:

- `dataset_pool`: the context passages of the selected questions.
- `wiki_subset`: the same, plus the Wikipedia article about each PopQA question's subject
  (`popqa_subject_articles`), plus `wiki_passages` passages from random articles.

The first `wiki_subset` build with PopQA downloads about 2.5 GB, because finding one
article means reading a block of 1000. Finished blocks are kept in `runtime.cache_dir`, so an
interrupted build continues where it stopped. Setting `HF_TOKEN` raises Hugging Face's
rate limit.

[data/README.md](data/README.md) lists sources, licences and what to know about each
dataset.

## Default models and datasets

| | `base.yaml` | `tiny.yaml` |
|---|---|---|
| Generator | Qwen2.5-7B-Instruct, 4-bit | Qwen2.5-0.5B-Instruct |
| Embedder | bge-small-en-v1.5 | all-MiniLM-L6-v2 |
| Verifier | MiniCheck-Flan-T5-Large | nli-deberta-v3-xsmall |
| Datasets | PopQA, HotpotQA, SQuAD 2.0, ASQA | PopQA, SQuAD 2.0, ASQA |
| Reranker | bge-reranker-base | ms-marco-MiniLM-L6-v2 |
| Corpus | dataset pool + PopQA subject articles + 200k Wikipedia passages | the same, with 500 Wikipedia passages |
