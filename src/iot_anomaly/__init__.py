"""IoT anomaly-detection package (CPU-only, real TON_IoT network traffic)."""

from __future__ import annotations

import os
import random

import numpy as np

__version__ = "1.0.0"


def set_global_seeds(seed: int) -> None:
    """Fix RNG seeds for Python, NumPy and (if installed) PyTorch.

    Args:
        seed: Master random seed applied across all libraries.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch is optional at import time (only needed for the autoencoder)
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:  # pragma: no cover - torch not installed
        pass
