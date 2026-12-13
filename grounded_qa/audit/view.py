"""What the annotation app shows and collects, without Gradio (demo/annotate.py).

The view is blind: it never shows the verifier's labels or scores, the policy,
the outcome type or the stratum, so annotators judge the text alone.
"""

from __future__ import annotations

import html
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from grounded_qa.audit.labels import ItemLabel, now
from grounded_qa.audit.sample import AuditClaim, AuditItem, ClaimLabel

CLAIM_CHOICES = ("supported", "partially", "unsupported")
ANSWER_CHOICES = ("correct", "incorrect")
STYLE = """
<style>
.audit mark { padding: 1px 3px; border-radius: 4px; color: inherit; }
.audit mark.c0 { background: rgba(37, 125, 224, 0.16); }
.audit mark.c1 { background: rgba(244, 114, 48, 0.18); }
.audit .tag { font-size: 0.75em; font-weight: 600; margin-left: 2px; vertical-align: super; }
.audit .passage { border: 1px solid rgba(128, 128, 128, 0.35); border-radius: 6px;
  padding: 6px 10px; margin: 6px 0; }
.audit .added { border-style: dashed; }
.audit .badge { font-size: 0.8em; padding: 1px 6px; border-radius: 8px;
  border: 1px solid rgba(128, 128, 128, 0.5); margin-left: 6px; }
.audit .answer { line-height: 1.8; }
.audit .unplaced { margin-top: 6px; font-size: 0.95em; }
</style>
"""


def claim_tag(claim: AuditClaim) -> str:
    """The tag annotators see: D1, D2... for draft claims, C1... for changed ones."""
    prefix = "D" if claim.evidence == "draft" else "C"
    return f"{prefix}{int(claim.key[1:]) + 1}"


def claim_title(claim: AuditClaim, item: AuditItem) -> str:
    """The label of a claim's radio buttons, saying which passages to judge it by."""
    drafted = sum(not p.added for p in item.passages)
    passages = "all passages" if claim.evidence == "all" else f"passages 1-{drafted}"
    citations = "".join(f"[{n}]" for n in claim.citations)
    return f"{claim_tag(claim)} (against {passages}): {claim.text} {citations}".strip()


def highlight(text: str, claims: Sequence[AuditClaim]) -> str:
    """The answer as HTML, each claim marked where its text appears, in order.

    A claim whose text cannot be found (the splitter normalized it) is listed
    under the answer instead, so every claim is shown.
    """
    parts, cursor, unplaced = [], 0, []
    for number, claim in enumerate(claims):
        needle = claim.text.strip()
        found = text.find(needle, cursor) if needle else -1
        if found < 0 and needle.endswith("."):
            needle = needle[:-1]
            found = text.find(needle, cursor)
        if found < 0:
            unplaced.append((number, claim))
            continue
        end = found + len(needle)
        parts.append(html.escape(text[cursor:found]))
        parts.append(
            f'<mark class="c{number % 2}">{html.escape(text[found:end])}'
            f'<span class="tag">{claim_tag(claim)}</span></mark>'
        )
        cursor = end
    parts.append(html.escape(text[cursor:]))
    body = "".join(parts).replace("\n", "<br>")
    if unplaced:
        listed = "".join(
            f'<div><mark class="c{n % 2}">{html.escape(c.text)}'
            f'<span class="tag">{claim_tag(c)}</span></mark></div>'
            for n, c in unplaced
        )
        body += f'<div class="unplaced">Claims not found verbatim in the answer:{listed}</div>'
    return f'<div class="answer">{body}</div>'


def passages_html(item: AuditItem) -> str:
    """The numbered passages; those added during correction are marked."""
    cards = []
    for passage in item.passages:
        badge = '<span class="badge">added during correction</span>' if passage.added else ""
        cards.append(
            f'<div class="passage{" added" if passage.added else ""}">'
            f"<b>[{passage.number}] {html.escape(passage.title)}</b>{badge}"
            f"<div>{html.escape(passage.text)}</div></div>"
        )
    return STYLE + f'<div class="audit">{"".join(cards)}</div>'


def answers_html(item: AuditItem) -> tuple[str, str]:
    """The draft and the corrected answer as HTML, claims highlighted."""
    draft = STYLE + f'<div class="audit">{highlight(item.draft_answer, item.draft_claims)}</div>'
    if not item.corrected_answer.strip():
        corrected = "<i>Nothing was left: every claim was deleted.</i>"
    elif not item.answer_changed:
        corrected = "<i>Unchanged: the same text as the draft.</i>"
    else:
        changed = highlight(item.corrected_answer, item.final_claims)
        corrected = STYLE + f'<div class="audit">{changed}</div>'
    if item.withheld:
        corrected += "<p><i>(The system would withhold this answer from the user.)</i></p>"
    return draft, corrected


def question_markdown(item: AuditItem, position: int, total: int) -> str:
    """The question with the dataset's reference answers."""
    references = ", ".join(f"`{answer}`" for answer in item.gold_answers) or (
        "none: the dataset marks this question unanswerable from its passages"
    )
    return (
        f"**Item {position + 1} of {total}** ({item.item_id})\n\n"
        f"### {item.question}\n\nReference answers (may be incomplete): {references}"
    )


@dataclass(frozen=True)
class FormState:
    """What the form shows for one item: radio titles and any saved values."""

    claim_titles: list[str]
    claim_values: list[str | None]
    draft: str | None
    corrected: str | None
    ask_corrected: bool  # False when the answer is unchanged or empty.
    notes: str


def form_state(item: AuditItem, saved: ItemLabel | None) -> FormState:
    """The form for one item, filled with the annotator's saved label if any."""
    claims = item.claims()
    return FormState(
        claim_titles=[claim_title(claim, item) for claim in claims],
        claim_values=[saved.claims.get(claim.key) if saved else None for claim in claims],
        draft=saved.draft_answer if saved else None,
        corrected=saved.corrected_answer if saved and item.answer_changed else None,
        ask_corrected=item.answer_changed and bool(item.corrected_answer.strip()),
        notes=saved.notes if saved else "",
    )


def collect_label(
    item: AuditItem,
    annotator: str,
    claim_values: Sequence[str | None],
    draft: str | None,
    corrected: str | None,
    notes: str,
    seconds: float | None,
) -> ItemLabel:
    """The label the form holds.

    An unchanged answer takes the draft's label; an empty one has none.

    Raises:
        ValueError: if a claim or answer is unlabelled.
    """
    claims = item.claims()
    missing = [claim_tag(c) for c, v in zip(claims, claim_values, strict=False) if v is None]
    if draft is None:
        missing.append("draft answer")
    if not item.corrected_answer.strip():
        corrected = None
    elif not item.answer_changed:
        corrected = draft
    elif corrected is None:
        missing.append("corrected answer")
    if missing:
        raise ValueError(f"Label every claim and answer first: {', '.join(missing)}")
    return ItemLabel(
        item_id=item.item_id,
        annotator=annotator,
        saved_at=now(),
        claims=cast(  # ItemLabel checks every value against ClaimLabel.
            dict[str, ClaimLabel],
            {c.key: v for c, v in zip(claims, claim_values, strict=False) if v is not None},
        ),
        draft_answer=draft,  # type: ignore[arg-type]
        corrected_answer=corrected,  # type: ignore[arg-type]
        notes=notes.strip(),
        seconds=seconds,
    )


def next_unlabelled(items: Sequence[AuditItem], labels: Mapping[str, ItemLabel], start: int) -> int:
    """The first item after `start` (wrapping) the annotator has not labelled, or `start`."""
    for step in range(1, len(items) + 1):
        index = (start + step) % len(items)
        if items[index].item_id not in labels:
            return index
    return start


def progress(items: Sequence[AuditItem], labels: Mapping[str, ItemLabel], annotator: str) -> str:
    """How many items the annotator has labelled."""
    done = sum(item.item_id in labels for item in items)
    return f"**{annotator}**: {done} of {len(items)} items labelled"
