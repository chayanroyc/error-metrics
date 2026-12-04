"""One loader for the dev scripts and experiments that tests import by file path.

Each file is executed once and cached. Paths are relative to the repo root, so
they do not depend on the working directory.
"""
import importlib.util
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=None)
def _load(relative_path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def audit_script():
    """scripts/audit_metrics.py."""
    return _load("scripts/audit_metrics.py", "audit_metrics")


def docs_sync_script():
    """scripts/docs_sync.py."""
    return _load("scripts/docs_sync.py", "docs_sync")


def load_experiment(name, module="generate"):
    """experiments/<name>/<module>.py."""
    return _load(f"experiments/{name}/{module}.py", f"{name}_{module}")
