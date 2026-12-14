"""Shared pytest fixtures. Adds src/ to the path and gives a small, fast config."""
import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from redblue.common import load_config  # noqa: E402

# Every path constant a module may write to. Modules import these *by name*
# (``from .common import REPORTS_DIR``), so patching ``common`` alone is not
# enough: each module's own binding must be redirected too.
_PATH_ATTRS = ("OUTPUTS", "MODELS_DIR", "FIGURES_DIR", "LOGS_DIR", "REPORTS_DIR",
               "DATA_RAW", "DATA_PROCESSED")


@pytest.fixture(scope="session", autouse=True)
def isolated_outputs(tmp_path_factory):
    """Redirect every output path into a temp dir so pytest never touches outputs/.

    Without this, running the tests after ``run_demo.py`` overwrote production
    artifacts (reports, audit log, models, figures) with reduced-config results.
    Yields the temp base directory.
    """
    import importlib
    import pkgutil

    import redblue
    from redblue import common

    base = tmp_path_factory.mktemp("redblue_outputs")
    out = base / "outputs"
    new = {
        "OUTPUTS": out,
        "MODELS_DIR": out / "models",
        "FIGURES_DIR": out / "figures",
        "LOGS_DIR": out / "logs",
        "REPORTS_DIR": out / "reports",
        "DATA_RAW": base / "data" / "raw",
        "DATA_PROCESSED": base / "data" / "processed",
    }
    for p in new.values():
        p.mkdir(parents=True, exist_ok=True)

    mp = pytest.MonkeyPatch()
    for info in pkgutil.iter_modules(redblue.__path__):
        mod = importlib.import_module(f"redblue.{info.name}")
        for attr in _PATH_ATTRS:
            if hasattr(mod, attr):
                mp.setattr(mod, attr, new[attr])
    mp.setattr(common, "_ALL_DIRS", list(new.values()))  # used by ensure_dirs()
    yield base
    mp.undo()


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
