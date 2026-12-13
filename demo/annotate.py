"""Gradio app for labelling the audit sample (docs/annotation_guide.md).

Each annotator enters their own id and saves to <labels_dir>/<id>.jsonl, so two
annotators can work at the same time, even on one running app, without seeing
each other's labels. Saving an item again replaces its label (the latest line
wins). The app shows no verifier output, policy or outcome type.

    python demo/annotate.py --spec configs/audit.yaml
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # Send nothing to Gradio.

import gradio as gr  # noqa: E402  After the analytics switch.

from grounded_qa.audit.labels import check_annotator, labels_path, read_labels, save_label  # noqa: E402
from grounded_qa.audit.sample import AuditItem, load_audit_spec, read_sample  # noqa: E402
from grounded_qa.audit.view import (  # noqa: E402
    ANSWER_CHOICES,
    CLAIM_CHOICES,
    answers_html,
    collect_label,
    form_state,
    next_unlabelled,
    passages_html,
    progress,
    question_markdown,
)

INSTRUCTIONS = """Label every highlighted claim, then both answers, and press **Save**.
Judge **D** claims (the draft's) only against the passages the draft had; judge
**C** claims (changed by the correction) against all passages, dashed ones included.
See docs/annotation_guide.md."""


def build_app(items: list[AuditItem], labels_dir: Path) -> gr.Blocks:
    """The annotation interface over a loaded sample."""
    most = max((len(item.claims()) for item in items), default=0)
    size = 7 + most + 4  # The outputs: see `outputs` below.

    def refuse(reason: str) -> list[Any]:
        """Leave the form as it is and say why, under the buttons."""
        return [gr.update() for _ in range(size - 1)] + [f"**Not saved.** {reason}"]

    def view(annotator: str, index: int) -> list[Any]:
        item = items[index]
        labels = read_labels(labels_path(labels_dir, annotator)) if annotator else {}
        state = form_state(item, labels.get(item.item_id))
        draft_html, corrected_html = answers_html(item)
        updates: list[Any] = [
            index,
            time.monotonic(),
            progress(items, labels, annotator) if annotator else "Enter your annotator id.",
            question_markdown(item, index, len(items)),
            passages_html(item),
            draft_html,
            corrected_html,
        ]
        for slot in range(most):
            shown = slot < len(state.claim_titles)
            updates.append(
                gr.update(
                    visible=shown,
                    label=state.claim_titles[slot] if shown else "",
                    value=state.claim_values[slot] if shown else None,
                )
            )
        updates += [
            gr.update(value=state.draft),
            gr.update(value=state.corrected, visible=state.ask_corrected),
            state.notes,
            "",
        ]
        return updates

    def load(annotator: str, index: int) -> list[Any]:
        try:
            name = check_annotator(annotator.strip())
        except ValueError as error:
            return [gr.update() for _ in range(2)] + [f"**{error}**"] + [
                gr.update() for _ in range(size - 3)
            ]
        labels = read_labels(labels_path(labels_dir, name))
        start = (
            index if items[index].item_id not in labels else next_unlabelled(items, labels, index)
        )
        return view(name, start)

    def move(annotator: str, index: int, step: int) -> list[Any]:
        return view(annotator.strip(), (index + step) % len(items))

    def save(annotator: str, index: int, started: float, *values: Any) -> list[Any]:
        name = annotator.strip()
        try:
            check_annotator(name)
        except ValueError as error:
            return refuse(f"Enter your annotator id first ({error}).")
        claim_values = list(values[:most])
        draft, corrected, notes, advance = values[most:]
        item = items[index]
        try:
            label = collect_label(
                item,
                name,
                claim_values[: len(item.claims())],
                draft,
                corrected,
                notes or "",
                round(time.monotonic() - started, 1),
            )
            save_label(labels_dir, item, label)
        except ValueError as error:
            return refuse(str(error))
        labels = read_labels(labels_path(labels_dir, name))
        target = next_unlabelled(items, labels, index) if advance else index
        updates = view(name, target)
        updates[-1] = f"Saved {item.item_id} for {name}."
        return updates

    with gr.Blocks(title="Claim audit", analytics_enabled=False) as app:
        index = gr.State(0)
        started = gr.State(time.monotonic())
        with gr.Row():
            annotator = gr.Textbox(label="Annotator id", placeholder="e.g. annotator_1", scale=2)
            start = gr.Button("Start / resume", variant="primary", scale=1)
        status = gr.Markdown("Enter your annotator id.")
        gr.Markdown(INSTRUCTIONS)
        question = gr.Markdown()
        with gr.Accordion("Passages", open=True):
            passages = gr.HTML()
        with gr.Row():
            with gr.Column():
                gr.Markdown("#### Draft answer")
                draft_html = gr.HTML()
            with gr.Column():
                gr.Markdown("#### Corrected answer")
                corrected_html = gr.HTML()
        gr.Markdown("#### Claims")
        claim_radios = [
            gr.Radio(choices=list(CLAIM_CHOICES), visible=False, label="") for _ in range(most)
        ]
        gr.Markdown("#### Answers")
        with gr.Row():
            draft_radio = gr.Radio(choices=list(ANSWER_CHOICES), label="Draft answer is")
            corrected_radio = gr.Radio(choices=list(ANSWER_CHOICES), label="Corrected answer is")
        notes = gr.Textbox(label="Notes (optional)", lines=2)
        with gr.Row():
            previous = gr.Button("Previous")
            save_button = gr.Button("Save")
            save_next = gr.Button("Save and next unlabelled", variant="primary")
            following = gr.Button("Next")
        message = gr.Markdown()

        outputs = [  # `size` counts these.
            index,
            started,
            status,
            question,
            passages,
            draft_html,
            corrected_html,
            *claim_radios,
            draft_radio,
            corrected_radio,
            notes,
            message,
        ]
        form = [*claim_radios, draft_radio, corrected_radio, notes]
        start.click(load, [annotator, index], outputs)
        annotator.submit(load, [annotator, index], outputs)
        previous.click(lambda a, i: move(a, i, -1), [annotator, index], outputs)
        following.click(lambda a, i: move(a, i, 1), [annotator, index], outputs)
        save_button.click(
            lambda a, i, s, *v: save(a, i, s, *v, False),
            [annotator, index, started, *form],
            outputs,
        )
        save_next.click(
            lambda a, i, s, *v: save(a, i, s, *v, True), [annotator, index, started, *form], outputs
        )
    return app


def main() -> None:
    """Load the sample and serve the app on this machine."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=Path("configs/audit.yaml"))
    parser.add_argument("--sample", type=Path, help="default: the spec's sample_path")
    parser.add_argument("--labels-dir", type=Path, help="default: the spec's labels_dir")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    spec = load_audit_spec(args.spec)
    items = read_sample(args.sample or spec.sample_path)
    if not items:
        raise SystemExit("the sample is empty: run scripts/sample_for_audit.py first")
    build_app(items, args.labels_dir or spec.labels_dir).launch(
        server_name="127.0.0.1", server_port=args.port, share=False
    )


if __name__ == "__main__":
    main()
