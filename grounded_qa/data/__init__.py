"""Question loaders. Every dataset is converted to `QAExample`."""

from grounded_qa.data.base import DatasetLoader
from grounded_qa.data.registry import get_loader, load_examples

__all__ = ["DatasetLoader", "get_loader", "load_examples"]
