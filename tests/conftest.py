"""Shared pytest fixtures. Adds src/ to the path and gives a small, fast config."""
import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from redblue.common import load_config  # noqa: E402


@pytest.fixture(scope="session")
def small_config():
    """A reduced config so tests run in a few seconds, not minutes."""
    cfg = copy.deepcopy(load_config())
    cfg["data"]["n_benign"] = 1200
    cfg["data"]["attack_mix"] = {"recon": 120, "bruteforce": 120, "dos": 80, "web_attack": 60}
    cfg["detection"]["rf_estimators"] = 60
    cfg["detection"]["mlp"]["epochs"] = 5
    cfg["adversarial"]["max_iter"] = 5
    cfg["rl"]["episodes"] = 1500
    return cfg


@pytest.fixture(scope="session")
def dataset(small_config):
    from redblue.common import set_seed
    from redblue.module_b_data import prepare
    from redblue import datagen as dg
    set_seed(small_config["seed"])
    df = dg.generate_dataset(small_config)
    return prepare(small_config, df=df, save=False)
