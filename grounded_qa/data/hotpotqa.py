"""HotpotQA, distractor setting: multi-hop questions with ten paragraphs each."""

from __future__ import annotations

from grounded_qa.data.base import DatasetLoader, Row, unique
from grounded_qa.types import Document, QAExample


class HotpotQALoader(DatasetLoader):
    """Loads HotpotQA. The gold passages are the paragraphs with supporting facts."""

    name = "hotpotqa"

    def to_example(self, row: Row) -> QAExample:
        gold_titles = {" ".join(title.split()) for title in row["supporting_facts"]["title"]}
        return QAExample(
            id=row["id"],
            question=row["question"],
            gold_answers=unique([row["answer"]]),
            answerable=True,
            dataset=self.name,
            gold_passages=[doc for doc in self.to_documents(row) if doc.title in gold_titles],
        )

    def to_documents(self, row: Row) -> list[Document]:
        context = row["context"]
        return [
            Document.create(title, " ".join(sentences), self.name)
            for title, sentences in zip(context["title"], context["sentences"], strict=True)
        ]
