"""Guard: the test suite must never write into the real outputs/ or data/ folders."""
import importlib
import pkgutil

import numpy as np

import redblue
from redblue import common

_WRITE_ATTRS = ("OUTPUTS", "MODELS_DIR", "FIGURES_DIR", "LOGS_DIR", "REPORTS_DIR",
                "DATA_RAW", "DATA_PROCESSED")


def test_every_module_path_points_into_tmp(isolated_outputs):
    real_root = common.ROOT.resolve()
    for info in pkgutil.iter_modules(redblue.__path__):
        mod = importlib.import_module(f"redblue.{info.name}")
        for attr in _WRITE_ATTRS:
            if hasattr(mod, attr):
                path = getattr(mod, attr).resolve()
                assert isolated_outputs.resolve() in path.parents, \
                    f"{info.name}.{attr} still points to {path}"
                assert real_root not in path.parents, f"{info.name}.{attr} escapes isolation"


def test_soar_run_writes_only_to_tmp(isolated_outputs, dataset, small_config):
    from redblue import module_d_soar

    module_d_soar.run(dataset.raw_test, np.ones(len(dataset.raw_test)), small_config)
    assert (isolated_outputs / "outputs" / "logs" / "soar_audit_log.jsonl").exists()
