import subprocess
import sys

import error_metrics
from error_metrics.core import ErrorMetrics as CoreErrorMetrics


def test_package_exports_supported_api():
    assert error_metrics.ErrorMetrics is CoreErrorMetrics
    assert error_metrics.MetricRegistry is not None
    assert error_metrics.MetricInfo is not None
    assert issubclass(error_metrics.MetricWarning, RuntimeWarning)
    assert set(error_metrics.__all__) == {
        "CORE_SET",
        "ErrorMetrics",
        "ErrorSourcesResult",
        "GroupedResult",
        "MetricInfo",
        "MetricRegistry",
        "MetricResult",
        "MetricWarning",
        "RankGrid",
        "RankResult",
        "error_sources",
        "grouped_metrics",
        "plot_error_sources",
        "plot_ranks",
        "rank",
        "rank_table",
    }


def test_imports_and_calculates_without_bottleneck():
    code = r'''\
import importlib.abc
import sys

class BlockBottleneck(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "bottleneck":
            raise ModuleNotFoundError("blocked for fallback test")
        return None

sys.meta_path.insert(0, BlockBottleneck())
from error_metrics import ErrorMetrics
from error_metrics.core import bn, _HAS_BOTTLENECK
import numpy as np
assert _HAS_BOTTLENECK is False
assert "bottleneck" not in sys.modules
value = bn.nanmean(np.array([1.0, 2.0]))
assert type(value) is np.float64
assert type(bn.nansum(np.array([1.0, 2.0]))) is np.float64
assert ErrorMetrics([1, 2], [1, 1]).mean_absolute_error() == 0.5
'''
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
