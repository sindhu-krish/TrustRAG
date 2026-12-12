"""SQuAD 2.0: reading comprehension, including unanswerable questions."""

from __future__ import annotations

from grounded_qa.data.base import DatasetLoader, Row, unique
from grounded_qa.types import Document, QAExample


class Squad2Loader(DatasetLoader):
    """Loads SQuAD 2.0.

    `answerable=False` is a label about the question's own paragraph. In a pooled
    corpus another passage may still contain an answer.
    """

    name = "squad2"

    def to_example(self, row: Row) -> QAExample:
        answers = unique(row["answers"]["text"])
        return QAExample(
            id=row["id"],
            question=row["question"].strip(),
            gold_answers=answers,
            answerable=bool(answers),
            dataset=self.name,
            gold_passages=self.to_documents(row) if answers else [],
        )

    def to_documents(self, row: Row) -> list[Document]:
        return [Document.create(row["title"].replace("_", " "), row["context"], self.name)]
