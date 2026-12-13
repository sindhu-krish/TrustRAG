# External baselines: Self-RAG and CRAG

This folder holds two published methods, adapted so that they use **our retriever
and corpus** and write **our trace format** (`PipelineResult`). Their traces then
go through exactly the same evaluation code as our method (`scripts/evaluate.py`):
the same correctness metric, the same independent faithfulness verifier and claim
splitter, and the same bootstrap and paired tests.

Both methods judge their own retrieval or generation: Self-RAG through reflection
tokens, CRAG through its retrieval evaluator. That is why they live here, apart
from our method. Nothing in `grounded_qa.pipeline` imports this package, and
`tests/test_baselines.py` checks that.

| | Self-RAG | CRAG |
|---|---|---|
| Paper | Asai et al., *Self-RAG*, ICLR 2024 ([arXiv 2310.11511](https://arxiv.org/abs/2310.11511)) | Yan et al., *Corrective Retrieval Augmented Generation*, 2024 ([arXiv 2401.15884](https://arxiv.org/abs/2401.15884)) |
| Code ported | [AkariAsai/self-rag](https://github.com/AkariAsai/self-rag) `retrieval_lm/run_short_form.py`, `retrieval_lm/utils.py` (main branch, read 2026-12-12) | [HuskyInSalt/CRAG](https://github.com/HuskyInSalt/CRAG) `scripts/CRAG_Inference.py`, `internal_/external_/combined_knowledge_preparation.py`, `utils.py`, at commit `de7c2961ae624a1483a138c5798e1f6d0c4fb0e0` (2024-10-08, the head when read) |
| Weights | `selfrag/selfrag_llama2_7b` at revision `190261383b0779ff66d2f95a73c7ad267d94b820` (MIT license) | The authors' fine-tuned T5-large retrieval evaluator, from the Google Drive folder linked in the CRAG README (not on the Hugging Face Hub) |
| Status | **Reproduced**: the released checkpoint and inference algorithm, with the deviations listed below | **Reproduced, except the web search**: the released evaluator, thresholds, actions and knowledge refinement. Web search is replaced by search over our corpus |
| Code | `self_rag.py` | `crag.py` |
| Run | `run_experiment.py --method self_rag` | `run_experiment.py --method crag` |

Every setting is in `configs/base.yaml` under `baselines:`.

---

## Self-RAG

### What is reproduced

This is the short-form inference of `call_model_rerank_w_scores_batch` in
`run_short_form.py`, with the settings of the released PopQA command:

```
--mode adaptive_retrieval --threshold 0.2 --ndocs 10 --max_new_tokens 100
--use_groundness --use_utility --use_seqscore     (w_rel = w_sup = w_use = 1.0)
```

1. **Prompt.** The prompt is `### Instruction:\n{question}\n\n### Response:\n` (`PROMPT_DICT["prompt_no_input"]`).
   PopQA has no task instruction, so the question is the instruction.
2. **Retrieval decision** (adaptive mode). The decision reads the log-probabilities of
   `[Retrieval]` and `[No Retrieval]` at the first generated position, and compares a
   ratio of them with the threshold. See deviation 3.
3. **No retrieval.** The answer is generated after `[No Retrieval]`.
4. **Retrieval.** One candidate is generated per passage, each after
   `[Retrieval]<paragraph>{title}\n{text}</paragraph>`. Each candidate's score is:
   - `exp(mean token log-prob)`, plus
   - `w_rel · P([Relevant])` at position 0, normalized over {Irrelevant, Relevant}, plus
   - `w_sup · (P(Fully) + 0.5·P(Partially))` at the first grounding token, normalized over the three grounding tokens (0 if no grounding token was generated), plus
   - `w_use · Σ uᵢ·P([Utility:i])` with u = (−1, −0.5, 0, 0.5, 1), at the first utility token (0 if no utility token was generated).

   The candidate with the highest score is the answer. Ties go to the first
   passage, as in the released `sorted(..., reverse=True)[0]`.
5. **Postprocessing.** The answer has the reflection tokens, `</s>` and newlines removed, and a
   leading `#` or `:` dropped.

`test_baselines.py` checks the scoring formula against probabilities computed by hand.

### Deviations

1. **Retriever and corpus.** The paper used Contriever-MSMARCO over Wikipedia,
   with 100-word DPR passages (or the authors' pre-retrieved files). Here Self-RAG
   gets the top 10 passages from our hybrid retriever (BM25 + dense + reranker)
   over our corpus, so every method sees the same evidence. Our passages are our
   chunks, not 100-word passages.
2. **Inference engine and precision.** The released code uses vLLM in float16. Here the
   checkpoint runs with Hugging Face transformers and, on a T4, in **4-bit NF4**
   (bitsandbytes, `load_in_4bit: true`). Quantization can shift the scores and
   answers a little.
   - Log-probabilities come from the full softmax of the raw logits. vLLM returned
     the top 5,000 tokens, and the released code gives tokens outside them
     log-prob −100. The difference only matters for tokens with probability so
     small that either way they contribute about 0.
3. **The retrieval threshold, as released versus as described.** The released code
   divides **log**-probabilities:
   `log p(Retrieval) / (log p(Retrieval) + log p(No Retrieval)) > 0.2`.
   - Both log-probs are negative, so this ratio *grows* as `[Retrieval]` gets *less* likely.
   - The paper describes a threshold on the normalized probability of `[Retrieval]`.
   - `retrieval_score: released` (the default) reproduces the code, and `probability`
     follows the paper's description. State which one you report.
4. **The decision call generates one token instead of 100.** The released code
   reads only position 0 of that generation and then discards it, so the decision
   is identical. Self-RAG's reported latency is lower than the released code's would be.
5. **Retrieval always runs.** `run()` retrieves 10 passages before the decision.
   The passages are used only if Self-RAG decides to retrieve, but the retrieval
   time is always in the latency. The released code also took pre-retrieved
   passages for every question.
6. **The answer is always cleaned.** In the released code, an answer chosen from
   the retrieval candidates is returned with its reflection tokens. Its `match`
   metric (substring) is unaffected by them, but our EM and F1 would be, so
   reflection tokens are always removed.
7. **Citation.** A retrieval answer gets ` [1]`, citing the passage it was generated
   from. This is the convention of Self-RAG's own ALCE postprocessing
   (`postprocess_output` for ASQA), and it makes citation metrics computable. All
   answer metrics strip citation markers before comparing with gold answers.
8. **One prompt for every dataset.** Every dataset uses the PopQA prompt
   (question = instruction), including SQuAD 2.0 and ASQA. Self-RAG has no way
   to abstain, so it answers every unanswerable SQuAD 2.0 question, and that
   counts as an error.
9. **A gap in the released script.** As read, `run_short_form.py`'s
   `generate()` passes `max_depth=` to `call_model_rerank_w_scores_batch`, whose
   signature has no such parameter (and no `**kwargs`). The port follows that
   function's logic, which is unambiguous.
10. **`w_use`.** The function's own default is 0.5, but the script's argparse default (1.0)
    is passed explicitly, and the PopQA command does not set it, so 1.0 is what that
    command ran with. It is `w_use: 1.0` here.

### Running it

- The checkpoint is about **27 GB** of PyTorch `.bin` shards (float32). Loading
  `.bin` files with a recent transformers needs torch ≥ 2.6.
- Quantized to 4-bit, the 7B weights should take roughly 4–5 GB of GPU memory.
  This is an estimate, not measured yet: `run_experiment.py` prints GPU memory
  after loading.
- Settings: `baselines.self_rag.*`. The generations are cached per prompt, like every model call.

---

## CRAG

### Is the evaluator available?

Yes. The CRAG README links *"the fine-tuned weights of the retrieval evaluator
used in our experiments"* on Google Drive. It is not on the Hugging Face Hub.

1. Download that folder and unzip it.
2. Point `baselines.crag.evaluator_path` at it (default: `data/crag_evaluator`). On Kaggle,
   upload it as a dataset and set the path to `/kaggle/input/...`.
3. The weights are not pinned by a hash, because Google Drive has no revisions.
   Record the sha256 of the weight file you used in your results.

The released weights have not been tried in this repository yet. Only the stand-in
has run (see *Tiny mode*).

### What is reproduced

- **Evaluator.**
  - The model is a `T5ForSequenceClassification` with one label, loaded from the released weights.
  - Its input is `"{question} [SEP] {passage}"`, and the score is the logit.
- **Action** (`process_flag`, with the PopQA thresholds from `run_crag_inference.sh`):
  - **Correct** if some passage scores ≥ 0.592.
  - Else **Ambiguous** if some passage scores ≥ −0.995. The script passes 0.995 and negates it.
  - Else **Incorrect**.
- **Internal knowledge** (Correct; `internal_knowledge_preparation.py`):
  1. The passages are decomposed into strips (`extract_strips_from_psg`, ported unchanged).
  2. Every strip is scored by the evaluator; strips under four words score −1.
  3. The top strips are joined with `"; "` (`select_relevants`).
  - The released `run_knowledge_preparation.sh` uses `--decompose_mode selection`, where a passage is one strip and the top 3 are kept. That is the default here.
  - `excerption` and `fixed_num` are ported too.
- **Ambiguous knowledge.** It is `"Knowledge1: {internal} [sep] Knowledge2: {external}"`
  (`combined_knowledge_preparation.py`).
- **Query rewriting** for the Incorrect action uses the released few-shot PopQA
  keyword-extraction prompt.
- **Answer prompt.** The PopQA prompt of `format_prompt` (revised 2024-10-08):
  `Refer to the following documents, follow the instruction and answer the
  question.\n\nDocuments: {knowledge}\n\nInstruction: Answer the question: {question}`.
  The answer has newlines and control tokens removed, as `postprocess_answer_option_conditioned` does.
- `test_baselines.py` checks the actions, the strip decomposition, the ranking and
  the knowledge of each action against hand-worked examples.

### Approximated: the web search (the Incorrect action)

The paper's Incorrect action does three things:
1. It rewrites the question into keywords with `gpt-3.5-turbo`.
2. It searches Google through serper.dev, preferring Wikipedia pages (`"Wikipedia, "` prefix).
3. It scrapes the top pages and keeps their 5 most relevant paragraphs.

That needs paid API keys and the live web, which would make the experiment
neither reproducible nor comparable. Here it is replaced:

| Step | Paper | Here (`external_source: corpus`) |
|---|---|---|
| Query rewrite | gpt-3.5-turbo, few-shot prompt | **our generator**, same few-shot prompt; the reply's first line, without a repeated `query:` label (the question itself if that is empty) |
| Search | Google (serper.dev), Wikipedia preferred | **our hybrid retriever over our corpus**, only passages the first retrieval did not return (`external_top_k: 10`) |
| Refinement | top 5 scraped paragraphs by evaluator | top 5 passages by evaluator (`external_top_n: 5`) |

Our corpus is a fixed Wikipedia snapshot that already holds every PopQA subject's
article. So "external" knowledge can only be other passages of the same corpus,
never fresh web pages. This removes the part of CRAG that brings in knowledge
from outside the corpus. In tables, call it **CRAG (corpus search)**.
`external_source: none` gives the Incorrect action empty knowledge, if you want
a variant with no replacement at all.

### Other deviations

1. **Generator.** The paper pairs CRAG with LLaMA-2 7B generators, and the README's
   download list names the Self-RAG LLaMA-2 7B. Here CRAG uses **our generator**,
   with its chat template, so CRAG and our method differ only in how they correct,
   not in the model. The answer budget is CRAG's 100 new tokens.
2. **Thresholds.** The authors published thresholds for PopQA and PubHealth only.
   The PopQA ones are used for every dataset.
3. **Truncation.** The evaluator's input is truncated to 512 tokens. Released
   inference pads to 512 without truncation, and refinement truncates.
4. **Passage text.** A passage is rendered `"{title}: {text}"`, the form the
   released code gives web paragraphs.
5. **Only the needed knowledge.** Only the knowledge the action needs is computed.
   The released code prepares all three for every question offline. The answers are the same.
6. **No citations.** CRAG's answers carry no citations, so citation recall and precision are
   undefined ("-") for CRAG. Faithfulness (the unsupported-claim rate) is still measured.
7. **Gaps in the released scripts**, as read at `de7c296`. These are implemented as
   their evident intent:
   - The keyword prompt contains `{{question}}` and is filled with `.format(question=...)`.
     That inserts the literal text `{question}`, so the question never reaches the
     prompt. Here the question is inserted.
   - `external_knowledge_preparation.py` calls `select_relevants(..., mode="cross_encode")`,
     but `select_relevants` has no `mode` parameter.
   - The same script reads only the first 10 questions (`[:10]`).
   - `combined_knowledge_preparation.py` lacks its imports and unpacks
     `enumerate(zip(...))` into the wrong names.

---

## How the baselines are evaluated

- Self-RAG and CRAG never abstain. Coverage is 100%, and unanswerable questions
  count as errors, as they do for every method.
- Harm and fix rates compare draft with corrected answer. These baselines have
  no separate draft, so both rates are 0 by construction. Their accuracy,
  faithfulness, citations and cost are the comparable numbers.
- Faithfulness:
  - With `eval.faithfulness_verifier` set, the answers of methods without a
    correction step (vanilla_rag, self_rag, crag) are split with our claim
    splitter and scored by the independent verifier, against the passages the
    method was given.
  - For CRAG, those passages are the first-round and the externally searched passages.
  - Without the independent verifier, these methods have no claim scores.
- Each baseline logs its internals in the trace's `result.baseline`:
  - Self-RAG: the retrieval ratio, every candidate's scores, and the selected passage.
  - CRAG: the action, the passage scores, the kept strips, the external query, and the final knowledge.

## Tiny mode

The adapters run on CPU with stand-ins (`configs/tiny.yaml`). The stand-ins only
show that the code paths run. **Never report tiny-mode results.**

- **Self-RAG stand-in:** `Qwen/Qwen2.5-0.5B-Instruct`.
  - The reflection and `<paragraph>` tokens are added with untrained embeddings (`add_reflection_tokens: true`, refused outside tiny mode).
  - Its reflection probabilities are meaningless.
- **CRAG stand-in:** the MS MARCO cross-encoder `cross-encoder/ms-marco-MiniLM-L6-v2` as the evaluator (`evaluator_kind: cross_encoder`, refused outside tiny mode).
  - Its logits are on another scale, so the tiny config uses thresholds 5 / −5.
