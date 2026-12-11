# Verify Before You Fix

Claim-level selective correction and calibrated abstention for retrieval-augmented
QA with small open LLMs.

A small open LLM writes a cited draft answer. An external verifier (MiniCheck or an
NLI model) checks each sentence against the retrieved evidence. Only unsupported
claims are retrieved for again and repaired, or deleted. If too few claims are
supported, the system abstains. The LLM never judges its own output.

Besides accuracy, the project measures **harm rate**: how often correction turns a
correct answer into a wrong one.

> **Status:** scaffold. The config system, utilities and data types work. The
> pipeline, indexing, evaluation and demo are interfaces that raise
> `NotImplementedError`.

## Layout

| Path | Contents |
|---|---|
| `configs/` | `base.yaml` (main experiment), `tiny.yaml` (CPU smoke test), `kaggle.yaml` (2x T4) |
| `grounded_qa/indexing/` | Corpus loading, chunking, FAISS and BM25 index |
| `grounded_qa/pipeline/` | Retriever, generator, splitter, verifier, policies, gate |
| `grounded_qa/eval/` | Example loading, metrics, experiment harness |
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
examples per split. Once the pipeline is implemented, these run it end to end:

```
python scripts/build_index.py --config configs/tiny.yaml
python scripts/evaluate.py --config configs/tiny.yaml
```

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
after the session ends. Once the pipeline is implemented:

```
!python scripts/build_index.py --config configs/kaggle.yaml
!python scripts/calibrate_gate.py --config configs/kaggle.yaml
!python scripts/evaluate.py --config configs/kaggle.yaml
```

## Configuration

Every setting comes from YAML. `extends` merges a file on top of a parent, and any
script can override single values:

```
python scripts/evaluate.py --config configs/base.yaml --set policy.kind=delete --set gate.enabled=false
```

Unknown keys, missing keys and invalid combinations fail when the config loads. The
`runtime` section holds paths, devices and the seed. It is left out of cache keys, so
results cached on one machine stay valid on another.

## Default models and datasets

| | `base.yaml` | `tiny.yaml` |
|---|---|---|
| Generator | Qwen2.5-7B-Instruct, 4-bit | Qwen2.5-0.5B-Instruct |
| Embedder | bge-small-en-v1.5 | all-MiniLM-L6-v2 |
| Verifier | MiniCheck-Flan-T5-Large | nli-deberta-v3-xsmall |
| Dataset | HotpotQA (distractor) | SQuAD 2.0 |
