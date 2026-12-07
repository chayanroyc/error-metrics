"""Shuffling the rows of the data changes no component of a metric beyond rounding.

Every registered metric that does not need time order (taxonomy label requires_time_order is False)
gets heavily tied data: values rounded to whole numbers, and many zeros where the metric allows them.
The pairs, and the per-point arguments of INE, are shuffled together with several orders:
random, reversed, sorted by observation, sorted by prediction and sorted by descending prediction.
"""
import warnings

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry
from tests._metric_probe_kwargs import required_kwargs

UNORDERED = sorted(a for a in MetricRegistry.get_all_metrics()
                   if not MetricRegistry.taxonomy(a)["properties"]["requires_time_order"])
SIZES = (200, 12)
PER_POINT = ("weights", "climatology")
RTOL = 1e-9  # a relative difference of rounding size is about 1e-15 on these data


def _tied_data(kind, n, seed):
    """Pairs of whole-number values with many equal observations and many equal predictions."""
    rng = np.random.default_rng(seed)
    if kind == "positive":
        obs = np.round(rng.gamma(4, 1.5, n)).clip(1)
        pred = np.round(obs * rng.uniform(0.6, 1.4, n) + rng.normal(0, 1, n)).clip(1)
    elif kind == "zeros":
        obs = np.round(rng.gamma(2, 1.5, n)) * (rng.random(n) > 0.4)
        pred = np.round(np.abs(obs * rng.uniform(0.6, 1.4, n) + rng.normal(0, 1, n))) * (rng.random(n) > 0.3)
        obs[:2], pred[0] = (3, 5), 2
    elif kind == "zero_predictions":
        pred, obs = _tied_data("zeros", n, seed)
        obs = np.where(obs == 0, 1, obs)
    else:
        obs = np.round(rng.normal(1, 3, n))
        pred = np.round(obs * 0.8 + rng.normal(0, 2, n))
        obs[:2] = (4, -2)
    return pred, obs


def _kinds(abbr):
    """The kinds of data the metric accepts, by its taxonomy labels."""
    props = MetricRegistry.taxonomy(abbr)["properties"]
    if props["requires_positive"]:
        return ["positive"]
    if props["requires_nonzero_obs"]:
        return ["positive", "zero_predictions"]
    if props["requires_nonnegative"]:
        return ["positive", "zeros"]
    return ["positive", "zeros", "signed"]


def _orders(pred, obs, rng):
    n = len(pred)
    return [rng.permutation(n) for _ in range(3)] + [
        np.arange(n)[::-1],
        np.argsort(obs, kind="stable"),
        np.argsort(pred, kind="stable"),
        np.argsort(-pred, kind="stable"),
    ]


def _components(abbr, pred, obs, arguments, order):
    shuffled = {k: (v[order] if k in PER_POINT else v) for k, v in arguments.items()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = ErrorMetrics(pred[order], obs[order]).get_metrics([abbr], params={abbr: shuffled} if shuffled else None)[abbr]
    return np.array(value if isinstance(value, (tuple, list)) else [value], dtype=float)


def _argument_sets(abbr, n):
    """Keyword arguments to try. INE also gets per-point weights and a climatology, shuffled with the rows."""
    base = required_kwargs(abbr)
    if abbr != "INE":
        return [base]
    rng = np.random.default_rng(5)
    weights = np.round(rng.uniform(0, 3, n))
    weights[0] = 2
    return [base, {**base, "weights": weights, "climatology": np.round(rng.normal(0, 1, n))}]


def test_the_registry_has_metrics_that_need_no_time_order():
    assert len(UNORDERED) >= 100
    assert {"Gini", "QuantileDecomposition"} <= set(UNORDERED)


@pytest.mark.parametrize("abbr", UNORDERED)
def test_shuffling_rows_changes_no_component(abbr):
    finite_cases = 0
    for n in SIZES:
        for kind in _kinds(abbr):
            pred, obs = _tied_data(kind, n, 11 + n)
            for arguments in _argument_sets(abbr, n):
                base = _components(abbr, pred, obs, arguments, np.arange(n))
                finite = np.isfinite(base)
                finite_cases += bool(finite.any())
                scale = np.max(np.abs(base[finite])) if finite.any() else 0.0
                for order in _orders(pred, obs, np.random.default_rng(3)):
                    got = _components(abbr, pred, obs, arguments, order)
                    assert (np.isnan(got) == np.isnan(base)).all(), (abbr, kind, n, base, got)
                    np.testing.assert_allclose(got[finite], base[finite], rtol=RTOL, atol=RTOL * scale,
                                               err_msg=f"{abbr} on {kind} data, n = {n}")
    assert finite_cases, f"{abbr} gave no finite component on any of the tied data sets, so the check proved nothing"
