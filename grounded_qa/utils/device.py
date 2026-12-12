"""Device selection."""

from __future__ import annotations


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
