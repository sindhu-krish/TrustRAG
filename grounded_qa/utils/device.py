"""Device selection and GPU memory reports."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def resolve_device(device: str) -> str:
    """Turn `auto` into `cuda` or `cpu`, and fail early if CUDA is missing."""
    if device == "cpu":
        return device
    import torch  # Imported here so that loading a config stays fast.

    if torch.cuda.is_available():
        return "cuda" if device == "auto" else device
    if device == "auto":
        return "cpu"
    raise RuntimeError(f"runtime.device is {device!r}, but PyTorch finds no CUDA device")


def gpu_memory_report(label: str) -> str | None:
    """Log and return the memory in use on every CUDA device, or None without CUDA.

    Call it right after loading a model, so the log shows what each one costs.
    """
    import torch

    if not torch.cuda.is_available():
        return None
    parts = []
    for index in range(torch.cuda.device_count()):
        allocated = torch.cuda.memory_allocated(index) / 2**30
        reserved = torch.cuda.memory_reserved(index) / 2**30
        total = torch.cuda.get_device_properties(index).total_memory / 2**30
        parts.append(
            f"cuda:{index} {allocated:.1f} GiB allocated, {reserved:.1f} reserved of {total:.1f}"
        )
    report = f"GPU memory after loading {label}: " + "; ".join(parts)
    logger.info(report)
    return report
