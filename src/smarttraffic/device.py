"""Compute-device selection (Apple MPS -> CUDA -> CPU)."""

from __future__ import annotations

import torch


def get_device(preferred: str | None = None) -> str:
    """Return the torch device string to use.

    Args:
        preferred: "mps", "cuda", "cpu", or None/"auto" for automatic choice.
            An unavailable preferred device silently falls back to auto.
    """
    if preferred and preferred != "auto":
        if preferred == "mps" and torch.backends.mps.is_available():
            return "mps"
        if preferred.startswith("cuda") and torch.cuda.is_available():
            return preferred
        if preferred == "cpu":
            return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
