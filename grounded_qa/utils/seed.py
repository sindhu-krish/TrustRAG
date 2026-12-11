"""Reproducible random state."""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch (CPU and all GPUs).

    Args:
        seed: Seed shared by all libraries.
        deterministic: Also ask CUDA for deterministic kernels, which is slower.
            Operations without a deterministic version warn instead of failing.

    Call this before any CUDA work. PYTHONHASHSEED only reaches subprocesses:
    the running interpreter has already fixed its own string hashing.
    """
    import torch  # Imported here so that loading a config stays fast.

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # Also seeds every CUDA device.
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
