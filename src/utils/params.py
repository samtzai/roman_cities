"""Access to ``params.yaml``, the single source of parameters of the pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PARAMS_FILE = Path("params.yaml")


def load_params(path: str | Path = PARAMS_FILE) -> dict[str, Any]:
    """Return the parsed ``params.yaml``."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
