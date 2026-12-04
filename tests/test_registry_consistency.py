"""Consistency between the metric tables in core.py, ranking.py and audit/metrics.yaml."""
import inspect
import json
import re
from pathlib import Path

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry, ranking
from error_metrics import core
from error_metrics.core import _BEST_VALUES, _BEST_ZEROS_PER_BIN
from error_metrics.ranking import _NO_OVERALL, _OVERALL_FIRST, _RATIO_COMPONENTS, _RATIO_SCALARS

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = json.loads((ROOT / "audit" / "metrics.yaml").read_text())["metrics"]
EXEMPT = {"IQR", "STD", "MEAN", "MEDIAN", "Gini"}
TUPLE_METRICS = sorted(k for k, v in _BEST_VALUES.items() if isinstance(v, tuple))


def _ideal_tuple(text):
    match = re.match(r"\(([^)]*)\)", text)
    return tuple(float(x) for x in match.group(1).split(",")) if match else None


def test_every_tuple_metric_is_overall_first_or_no_overall_exactly_once():
    for abbr in TUPLE_METRICS:
        assert (abbr in _OVERALL_FIRST) != (abbr in _NO_OVERALL), abbr
    assert not _OVERALL_FIRST & _NO_OVERALL
    assert (_OVERALL_FIRST | _NO_OVERALL) == set(TUPLE_METRICS)


@pytest.mark.parametrize("abbr", sorted(_NO_OVERALL))
def test_no_overall_metrics_cannot_be_ranked_without_an_index(abbr):
    with pytest.raises(ValueError, match="none is an overall score"):
        ranking._resolve_metric(abbr, None)


@pytest.mark.parametrize("abbr", sorted(_OVERALL_FIRST))
def test_overall_first_metrics_resolve_without_an_index(abbr):
    assert ranking._resolve_metric(abbr, None).index is None


def test_ratio_components_are_inside_the_tuple_with_ideal_exactly_one():
    for abbr, indices in _RATIO_COMPONENTS.items():
        best = _BEST_VALUES[abbr]
        assert isinstance(best, tuple), abbr
        for i in indices:
            assert 0 <= i < len(best), (abbr, i)
            assert best[i] == 1.0, (abbr, i)


def test_ratio_scalars_are_scalar_with_ideal_exactly_one():
    for abbr in _RATIO_SCALARS:
        assert abbr in _BEST_VALUES, abbr
        assert not isinstance(_BEST_VALUES[abbr], tuple), abbr
        assert _BEST_VALUES[abbr] == 1.0, abbr


_RNG = np.random.default_rng(11)
_OBS = _RNG.uniform(2, 10, 60)
_PRED = _OBS * _RNG.uniform(0.8, 1.2, 60) + _RNG.normal(0, 0.4, 60)
# Pairs the docstrings state: NSEdecomposition "SS equals nash_sutcliffe_efficiency()";
# "(MAE, ...)" for MAEdecomposition; "(MSE, ...)" or "MSD = mean((pred - obs)^2)" for the
# others, whose standalone is RMSE (so element 0 is RMSE squared).
_TOTAL_PAIRS = [
    ("NSEdecomposition", "NSE", False),
    ("MAEdecomposition", "MAE", False),
    ("BVdecomposition", "RMSE", True),
    ("BDSdecomposition", "RMSE", True),
    ("QuantileDecomposition", "RMSE", True),
    ("MSEsystematic", "RMSE", True),
    ("MSDdecomposition", "RMSE", True),
    ("KSdecomposition", "RMSE", True),
]


@pytest.mark.parametrize("abbr, standalone, squared", _TOTAL_PAIRS)
def test_total_first_decomposition_element_zero_equals_standalone_metric(abbr, standalone, squared):
    em = ErrorMetrics(_PRED, _OBS)
    total = MetricRegistry.get_metric(abbr).function(em)[0]
    other = MetricRegistry.get_metric(standalone).function(em)
    assert total == pytest.approx(other ** 2 if squared else other, rel=1e-9)


def test_total_pairs_are_all_overall_first_metrics():
    assert {a for a, _, _ in _TOTAL_PAIRS} <= _OVERALL_FIRST


def test_best_values_equal_the_full_audit_ideal_tuples():
    for abbr in TUPLE_METRICS:
        parsed = _ideal_tuple(INVENTORY[abbr]["output"]["ideal_value"])
        assert parsed is not None, abbr
        assert parsed == _BEST_VALUES[abbr], abbr


def test_scalar_best_values_equal_the_audit_ideals():
    for abbr, best in _BEST_VALUES.items():
        if not isinstance(best, tuple):
            ideal = INVENTORY[abbr]["output"]["ideal_value"]
            assert float(re.match(r"-?\d+(\.\d+)?", ideal).group()) == best, abbr


@pytest.mark.parametrize("abbr", sorted(EXEMPT))
def test_exempt_metrics_have_no_fixed_ideal_in_the_audit(abbr):
    assert abbr not in _BEST_VALUES
    ideal = INVENTORY[abbr]["output"]["ideal_value"]
    assert not re.match(r"\s*\(?\s*-?\d", ideal), ideal
    assert re.search(r"context-dependent|equal components|maximum attainable", ideal), ideal


@pytest.mark.parametrize("abbr, default", sorted(_BEST_ZEROS_PER_BIN.items()))
def test_per_bin_default_equals_the_n_bins_default_of_the_method(abbr, default):
    function = MetricRegistry.get_metric(abbr).function
    assert inspect.signature(function).parameters["n_bins"].default == default
    assert len(_BEST_VALUES[abbr]) == default + 1
    assert core._best_value_for(abbr, (), {}) == _BEST_VALUES[abbr]
