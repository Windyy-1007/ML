"""Shared configuration and reproducibility helpers."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = ROOT / "config" / "config.json"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load JSON config and resolve all project-relative paths from repo root."""
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    config["_root"] = str(ROOT)
    for section in ("data", "eda"):
        for key, value in config.get(section, {}).items():
            if key.endswith("path") or key.endswith("_dir"):
                config[section][key] = str(resolve_path(value))
    return config


def resolve_path(path: str | Path) -> Path:
    """Resolve a project-relative path without changing absolute paths."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def ensure_project_dirs(config: dict[str, Any]) -> None:
    """Create the directories used by the pipeline."""
    paths = [
        ROOT / "data" / "raw",
        ROOT / "data" / "processed",
        ROOT / "features",
        ROOT / "figures",
        ROOT / "reports",
        ROOT / "notebooks",
    ]
    paths.extend(
        Path(value).parent if key.endswith("path") else Path(value)
        for section in ("data", "eda")
        for key, value in config.get(section, {}).items()
        if key.endswith("path") or key.endswith("_dir")
    )
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int) -> None:
    """Set seeds for Python and NumPy; return deterministic hash behavior."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

