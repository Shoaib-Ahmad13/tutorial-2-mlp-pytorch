"""Make the ``mlp_tutorial`` package importable when running scripts directly."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Scripts save figures to disk; use a non-interactive backend so they also run on servers.
import matplotlib  # noqa: E402

matplotlib.use("Agg")
