"""Shared helpers: project paths, config loading, RNG seeding, logging.

Importing this module never triggers heavy ML imports (torch/tf), so it is
cheap to use from every other module and from the tests.
"""
from __future__ import annotations

import logging
import os
import random
from pathlib import Path

import numpy as np
import yaml

# ---- Project paths ---------------------------------------------------------
# .../ai-redblue/src/redblue/common.py  -> parents[2] == ai-redblue/
ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config.yaml"

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
MODELS_DIR = OUTPUTS / "models"
FIGURES_DIR = OUTPUTS / "figures"
LOGS_DIR = OUTPUTS / "logs"
REPORTS_DIR = OUTPUTS / "reports"

_ALL_DIRS = [DATA_RAW, DATA_PROCESSED, OUTPUTS, MODELS_DIR, FIGURES_DIR, LOGS_DIR, REPORTS_DIR]


def ensure_dirs() -> None:
    """Create every output directory if missing (idempotent)."""
    for d in _ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Load config.yaml into a plain dict."""
    with open(path or CONFIG_PATH, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def set_seed(seed: int) -> None:
    """Seed all RNGs we rely on, for reproducible runs (deliverables §12)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch is optional for the light modules/tests
        import torch

        torch.manual_seed(seed)
    except Exception:
        pass


def get_logger(name: str = "redblue") -> logging.Logger:
    """A console logger with a consistent, timestamped format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                              datefmt="%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
