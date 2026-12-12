# Data

Nothing in this folder except this file is in git. `scripts/build_index.py` downloads
the datasets, and Hugging Face caches them in its own folder (`HF_HOME`). The exact
revisions are pinned in `configs/base.yaml`.

## Sources and licences

Licences were read from the pages linked here in December 2026. **Check** marks what
you need to settle yourself before publishing or redistributing anything.

| Dataset | Source | Stated licence | Check |
|---|---|---|---|
| PopQA | [akariasai/PopQA](https://huggingface.co/datasets/akariasai/PopQA), [code](https://github.com/AlexTMallen/adaptive-retrieval) | **None on the dataset page.** The code repository is MIT. | **Yes** |
| HotpotQA | [hotpotqa/hotpot_qa](https://huggingface.co/datasets/hotpotqa/hotpot_qa), [site](https://hotpotqa.github.io/) | CC BY-SA 4.0 | No |
| SQuAD 2.0 | [rajpurkar/squad_v2](https://huggingface.co/datasets/rajpurkar/squad_v2), [site](https://rajpurkar.github.io/SQuAD-explorer/) | CC BY-SA 4.0 | No |
| ASQA | [din0s/asqa](https://huggingface.co/datasets/din0s/asqa), [original](https://github.com/google-research/language/tree/master/language/asqa) | Apache 2.0 | **Yes** |
| Wikipedia | [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), dump of 2023-11-01 | CC BY-SA 3.0 and GFDL | **Yes** |

To check manually:

- **PopQA:** nothing says that the MIT licence of the code also covers the data. Ask the
  authors before redistributing the questions.
- **ASQA:** the Hugging Face copy was uploaded by a third party. Its passages are
  Wikipedia text, and its questions come from AmbigQA and Natural Questions, which are
  listed as CC BY-SA 3.0. Apache 2.0 may not cover those parts.
- **Wikipedia:** Wikipedia moved its text to CC BY-SA 4.0 in June 2023, before this dump,
  but the dataset page still says 3.0. Confirm which version to cite.
- **Anything you release:** CC BY-SA requires attribution and the same licence on adapted
  material. This can apply to a published `passages.parquet`, an index, or trace files in
  `traces/`, because they contain the passage text.

## What the loaders return

| Dataset | Calibration split | Eval split | Passages | Gold passages |
|---|---|---|---|---|
| `popqa` | half of `test` | other half of `test` | none; subject articles in `wiki_subset` | unknown |
| `hotpotqa` | `train` | `validation` | 10 per question, mostly distractors | yes |
| `squad2` | `train` | `validation` | the question's paragraph | yes, none if unanswerable |
| `asqa` | `train` | `dev` | the annotators' passages | all of them |

Keep these in mind when reading results:

- **PopQA has no passages of its own.** In `wiki_subset` mode with
  `popqa_subject_articles`, the corpus gets the Wikipedia article about the subject of
  every selected question. That makes PopQA retrieval easier than searching all of
  Wikipedia, so say so when reporting results. With `dataset_pool` PopQA has almost no
  evidence: without subject articles, random Wikipedia passages covered the subject of
  only 39 of 1000 eval questions.
- **Subject articles come from a stored table.** `grounded_qa/data/popqa_pages.json` maps
  12,201 of PopQA's 12,244 subject titles to Wikipedia page ids. It was made once with
  `scripts/resolve_popqa_pages.py`, from the live Wikipedia API, which also follows
  redirects. Index builds only read the table, and changing it rebuilds the corpus. Pages
  created after the 2023-11 dump are reported as missing during the build.
- **SQuAD 2.0 "unanswerable" means unanswerable from one paragraph.** Another passage in
  the shared corpus may contain an answer.
- **ASQA answers are merged** over all readings of a question. Matching any one of them
  is easier than ASQA's own STR-EM metric.
- **The corpus depends on the example limits**, because it pools the passages of the
  selected questions. Retrieval gets harder as the limits grow, so compare methods on the
  same index.

## Files created here

```
data/index/corpus-<hash>/
    passages.parquet        passage_id, title, text, source
    stats.json
    bm25.pkl
    dense-<hash>/index.faiss
```

The hashes cover every setting that affects the content, so changing the config builds a
new index beside the old one. Delete folders you no longer need. `passage_id` is
`<document hash>:<chunk number>`. Only open `bm25.pkl` files you built yourself: loading a
pickle can run code.
