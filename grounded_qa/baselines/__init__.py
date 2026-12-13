"""External baselines: Self-RAG and CRAG, adapted to our retriever and traces.

Both judge their own retrieval or generations (Self-RAG with reflection tokens,
CRAG with its retrieval evaluator), so they live here, apart from the method:
nothing in `grounded_qa.pipeline` imports this package, and a test checks it.
Each returns a `PipelineResult`, so its traces go through the same eval code.

What was reproduced and what was approximated is in README.md, next to this file.
"""
