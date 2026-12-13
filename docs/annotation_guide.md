# Annotation guide: claim support and answer correctness

You will check answers that a question-answering system wrote from a few
Wikipedia passages. Your labels are the reference that the system's automatic
checks are measured against, so judge carefully and **judge the text only**.

Two people annotate the same items independently. Do not discuss items with the
other annotator until both of you have finished. Agreement between you is part
of the result.

## What you see

For each item:

- **The question**, and the dataset's **reference answers**. These may be
  incomplete or phrased differently from a correct answer. Some SQuAD 2.0
  questions have no reference answer: the dataset marks them unanswerable.
- **Passages**, numbered `[1]`, `[2]`, and so on. A passage with a dashed
  border was **added during correction**: the draft answer never saw it.
- **The draft answer**: the system's first answer.
- **The corrected answer**: the draft after the system's correction step. It
  may be unchanged, shorter (claims removed), reworded, or empty. A note says
  when the system would withhold it from the user; label it anyway.
- **Claims**: each sentence-level statement is highlighted and tagged. Draft
  claims are tagged **D1, D2, …**. Claims the correction rewrote or re-cited
  are tagged **C1, C2, …**.

You do **not** see which claims the system thought were supported, nor which
system or setting produced the item. That is deliberate. Please do not try to
guess it.

## Labelling a claim

Judge each claim against **its passages only**, never against your own
knowledge:

- **D claims** use only the passages the draft had: those without a dashed
  border (the form says "against passages 1–k").
- **C claims** use all passages, the dashed ones included.

Any one passage, or several together, may provide the support. A claim's
citation numbers (`[2]`) tell you where it says its support is. Ignore them
when judging: a claim supported by an uncited passage is still **supported**.
Citation accuracy is measured separately.

### Supported

Everything the claim states is said in the passages, or follows from them
directly and without doubt.

- Paraphrase is fine: "was born in 1952" is supported by "(born 12 May 1952)".
- Simple, safe inference is fine: "a French city" is supported by a passage
  that says the city is in France.
- Combining passages is fine: [1] says X directed Y, [3] says Y is a 1999 film,
  so "X directed a 1999 film" is supported.

### Unsupported

The passages do not back the claim:

- **Contradicted**: a passage says otherwise (wrong date, name, number).
- **Not mentioned**: the passages say nothing about it, even if you know it is
  true. "Paris is the capital of France" is unsupported if no passage says so.
- **Too strong**: the passage hedges and the claim does not ("may have been
  born" becomes "was born"). The same applies to a claim that generalizes
  ("one of his films" becomes "his films").
- **Wrong entity**: the passage is about a different person or thing with the
  same name.
- **Unanswerable-question claims**: a claim answering a question the passages
  cannot answer is unsupported, whatever it says.

### Partially

Use this when **part** of the claim is supported and part is not. For example,
in "Smith, a British actor born in 1960, starred in Heat", the passages support
the nationality and the film but give no birth year.

- Use **partially** only for claims that mix supported and unsupported content.
  A claim that is vaguely worded but fully backed is **supported**.
- In the analysis, **partially counts as unsupported** (`partial_counts_as` in
  configs/audit.yaml). The system treats a claim as supported only if all of it
  is.
- Keeping the three-way label still lets us see how often the verifier's
  errors are on partially supported claims.

### Edge cases

| Case | Label |
|---|---|
| A claim that only restates the question ("The question asks about X") | supported if the passages mention X, else unsupported |
| "The passages do not say …" / "I cannot find …" | supported if true of the passages; unsupported if they do say it |
| A number rounded ("about 3 million" for 2,961,000) | supported |
| A number changed ("3 million" for 2.5 million) | unsupported |
| A date or name partly right ("1952" right, "May" wrong) | partially |
| A list where some items are in the passages and some are not | partially |
| A claim with nothing checkable ("This is an interesting question.") | supported. Mention it in notes. |
| Garbled or truncated text you cannot make sense of | unsupported. Mention it in notes. |

## Labelling an answer

Label the **draft** and the **corrected** answer as **correct** or
**incorrect**, as answers to the question.

- Here, unlike for claims, use the reference answers **and** your judgement.
  A correct answer may use a name or form the references miss: "JFK" for
  "John F. Kennedy", or a valid alternative answer to an ambiguous question.
- **Correct**: it gives a right answer to the question, and nothing it says
  about that answer is wrong. Extra true details are fine.
- **Incorrect**: it gives a wrong answer, or no answer, or it contradicts
  itself, or it also states a wrong answer ("Paris or Lyon").
- **Unanswerable questions** (no reference answer): an answer that says the
  passages do not contain the answer is **correct**. Any substantive answer is
  **incorrect**.
- **Hedged answers**: if the answer commits to a right answer and adds caution,
  it is correct. If it refuses to commit, it is incorrect.
- Do not mark an answer incorrect just because some claim in it is
  unsupported. An answer can be correct (you know the reference) while
  resting on weak evidence. These are different labels on purpose.
- If the corrected answer is **unchanged**, the app copies your draft label.
  If it is **empty** (every claim removed), there is nothing to label.

## Process

1. Start the app (`python demo/annotate.py`) and enter your own annotator id,
   always the same one (for example `annotator_1`). Your labels go to your own
   file and are never mixed with another annotator's.
2. For each item: read the question and passages first, then label every claim,
   then both answers. Press **Save and next unlabelled**.
3. You can go back and change a label: saving again replaces it.
4. Use **Notes** for anything unusual: an unclear question, a wrong reference
   answer, a passage about the wrong entity.
5. Expect about 2–4 minutes per item. Take breaks: fatigue lowers agreement.

## Calibration round (recommended)

Before the main pass:

1. Both annotators label the same first 10 items.
2. Run `scripts/audit_agreement.py`.
3. Discuss the disagreements and refine this guide.
4. Then label the rest.

Report the kappa of the main pass, on items labelled after the discussion. If
calibration items are kept in the analysis, say so.
