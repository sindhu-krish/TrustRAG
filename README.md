# Verify Before You Fix

Claim-level selective correction and calibrated abstention for retrieval-augmented
QA with small open LLMs.

A small open LLM writes a cited draft answer. An external verifier (MiniCheck or an
NLI model) checks each sentence against the retrieved evidence. Only unsupported
claims are retrieved for again and repaired, or deleted. If too few claims are
supported, the system abstains. The LLM never judges its own output.

Besides accuracy, the project measures **harm rate**: how often correction turns a
correct answer into a wrong one.

> **Status:** data loading and offline indexing work. The pipeline, evaluation and demo
> are still interfaces that raise `NotImplementedError`.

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

`tiny.yaml` uses a 0.5B generator, a small embedder and a small NLI verifier, with 24
examples per dataset and split. Build its index with:

```
python scripts/build_index.py --config configs/tiny.yaml
```

Once the pipeline is implemented, `python scripts/evaluate.py --config configs/tiny.yaml`
runs the rest.

If the project is in a synced folder such as OneDrive, keep the environment and the
caches outside it. Create the environment elsewhere, and move the caches with
`--set runtime.cache_dir=C:/grounded_qa/cache --set runtime.index_dir=C:/grounded_qa/index`.

## Setup: Kaggle (2x T4, 4-bit)

1. Push your latest changes to GitHub: the notebook clones the repository from there.
2. Create a notebook. In its settings choose **GPU T4 x2** and turn **Internet** on.
   Kaggle asks for a verified phone number for both.
3. Import `notebooks/kaggle_quickstart.ipynb`, or run these cells:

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

If the build is interrupted, run it again: it continues from the last finished step. Once
the pipeline is implemented:

```
!python scripts/calibrate_gate.py --config configs/kaggle.yaml
!python scripts/evaluate.py --config configs/kaggle.yaml
```

## Configuration

Every setting comes from YAML. `extends` merges a file on top of a parent, and any
script can override single values:

```
python scripts/evaluate.py --config configs/base.yaml --set policy.kind=delete --set "data.datasets=[squad2]"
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
| Datasets | PopQA, HotpotQA, SQuAD 2.0, ASQA | SQuAD 2.0, ASQA |
| Corpus | dataset pool + 200k Wikipedia passages | dataset pool |
