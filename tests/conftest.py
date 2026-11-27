"""Test configuration.

Set ERROR_METRICS_BLOCK_BOTTLENECK=1 to make ``import bottleneck`` fail, so the
whole suite exercises the NumPy path even where bottleneck is installed. The
blocker is installed at conftest import time, before error_metrics is imported.
"""
import importlib.abc
import os
import sys


class _BlockBottleneck(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "bottleneck" or fullname.startswith("bottleneck."):
            raise ModuleNotFoundError(
                "bottleneck blocked by ERROR_METRICS_BLOCK_BOTTLENECK", name="bottleneck"
            )
        return None


if os.environ.get("ERROR_METRICS_BLOCK_BOTTLENECK") == "1":
    for _name in [m for m in sys.modules if m == "bottleneck" or m.startswith("bottleneck.")]:
        del sys.modules[_name]
    sys.meta_path.insert(0, _BlockBottleneck())
