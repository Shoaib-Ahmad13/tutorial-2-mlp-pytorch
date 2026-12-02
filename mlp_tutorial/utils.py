"""Small helpers: reproducibility and output paths."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch so runs are reproducible.

    This plays the same role as ``random_state=42`` in scikit-learn's
    ``MLPClassifier``: the same seed gives the same initial weights and
    therefore the same results every time.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def ensure_dirs() -> None:
    """Create the results/ and results/figures/ folders if needed."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
