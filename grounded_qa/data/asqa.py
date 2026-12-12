"""ASQA: ambiguous questions that need a long answer covering several readings."""

from __future__ import annotations

from grounded_qa.data.base import DatasetLoader, Row, unique
from grounded_qa.types import Document, QAExample

NO_CONTEXT = "No context provided"


class ASQALoader(DatasetLoader):
    """Loads ASQA. Its passages are those the annotators used, so all are gold.

    `gold_answers` merges the short answers of every reading of the question.
    Matching any of them is easier than ASQA's own STR-EM metric, which needs the
    answers grouped by reading.
    """

    name = "asqa"

    def to_example(self, row: Row) -> QAExample:
        answers = unique([answer for pair in row["qa_pairs"] for answer in pair["short_answers"]])
        return QAExample(
            id=str(row["sample_id"]),
            question=row["ambiguous_question"],
            gold_answers=answers,
            answerable=bool(answers),
            dataset=self.name,
            # A few questions come without passages: nothing is known about their gold.
            gold_passages=self.to_documents(row) or None,
        )

    def to_documents(self, row: Row) -> list[Document]:
        passages = [(pair["wikipage"], pair["context"]) for pair in row["qa_pairs"]]
        for annotation in row["annotations"]:
            passages += [(item["wikipage"], item["content"]) for item in annotation["knowledge"]]
        documents = [
            Document.create(title or "", text, self.name)
            for title, text in passages
            if text and text.strip() and text != NO_CONTEXT
        ]
        return list({document.doc_id: document for document in documents}.values())
