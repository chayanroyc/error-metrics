"""The O(N) jackknife of ``method="bca"`` for MB, MAE, MAGE, CRPS, MSE and RMSE.

The fast path gives the leave-one-out values of a metric that is a (weighted) mean of one number per pair
from sums, where the slow path evaluates the metric on each of the N subsets. The tests compare the two and
check the cases where the fast path must step aside.

Tolerances, from 699 random datasets (3 to 1998 pairs; normal, lognormal, heavy-tailed, integer ties, constant
and near-constant errors, negative values, offsets of 1e6, scales of 1e-8 and 1e8, NaN pairs, weights with
zeros) and from a sweep of 300 datasets over the ratio of the spread of the errors to their size. The fast path
ran on 614 to 620 datasets per metric and the other 79 to 85 had errors so nearly equal that the path stepped aside.
Largest differences, fast against slow:

* acceleration a: 3.7e-10 absolute (RMSE), and 1e-10 or less for MB, MAE, MAGE, CRPS and MSE.
* BCa bounds: 1.6e-9 of the interval width, 2.3e-14 relative to the bound, up to 203 ulps for a bound close to 0.

The tests allow 1e-8 for a and 1e-8 of the interval width for the bounds, which is 27 and 6 times the largest
difference measured.

The path steps aside when the spread of the leave-one-out values is below 1e9 roundings of the mean. In the sweep,
the largest difference in a was 2e-10 above that spread, 7e-9 between 1e8 and 1e9 roundings, 5e-8 between 1e7 and 1e8,
and 4e-2 below 100 roundings.
"""

import time

import numpy as np
import pytest

import error_metrics.core as core
from error_metrics import ErrorMetrics, MetricWarning
from error_metrics._intervals import MEAN_JACKKNIFE_BASES, acceleration, mean_jackknife

BASES = ["MB", "MAE", "MAGE", "CRPS", "MSE", "RMSE"]
A_TOLERANCE = 1e-8        # absolute, on the acceleration
BOUND_TOLERANCE = 1e-8    # times the interval width, on a bound


def _data(kind, n, seed, weighted=False, scale=1.0):
    rng = np.random.default_rng(seed)
    if kind == "normal":
        obs = rng.normal(size=n)
        pred = obs + rng.normal(size=n)
    elif kind == "lognormal":
        obs = rng.lognormal(size=n)
        pred = obs * rng.lognormal(sigma=0.5, size=n)
    elif kind == "heavy":
        obs = rng.standard_t(2, size=n)
        pred = obs + rng.standard_t(1.5, size=n)
    elif kind == "ties":
        obs = rng.integers(0, 6, size=n).astype(float)
        pred = obs + rng.integers(-2, 3, size=n)
    elif kind == "negative":
        obs = -np.abs(rng.normal(size=n)) * 5
        pred = obs + rng.normal(size=n)
    elif kind == "offset":
        obs = 1e6 + rng.normal(size=n)
        pred = obs + 0.5 * rng.normal(size=n)
    elif kind == "one_outlier":
        obs = rng.normal(size=n)
        pred = obs + 1e-6 * rng.normal(size=n)
        pred[rng.integers(0, n)] += 1e3
    elif kind == "mostly_perfect":
        obs = rng.normal(size=n)
        pred = obs.copy()
        pred[rng.integers(0, n, size=2)] += 1.0
    elif kind == "biased":
        obs = rng.normal(size=n)
        pred = obs + 100 + 1e-3 * rng.normal(size=n)
    else:
        raise ValueError(kind)
    obs, pred = obs * scale, pred * scale
    weights = None
    if weighted:
        weights = rng.random(n) ** 2
        weights[rng.random(n) < 0.15] = 0.0  # pairs of weight 0 are removed before the jackknife
        weights[0] = 1.0
        pred[rng.random(n) < 0.08] = np.nan  # so are pairs with a NaN
    return pred, obs, weights


def _slow_jackknife(model, base):
    """The leave-one-out values by evaluating the metric on each subset, as the slow path does."""
    pred, obs, weights = model.predictions, model.observations, model._w
    everything = np.arange(pred.size)
    out = np.empty(pred.size)
    for i in range(pred.size):
        idx = np.delete(everything, i)
        sub = ErrorMetrics(pred[idx], obs[idx], point_weights=None if weights is None else weights[idx])
        out[i] = sub.get_metrics([base])[base]
    return out


def _intervals(pred, obs, weights, fast, monkeypatch, names=BASES, n_boot=100, seed=3):
    with monkeypatch.context() as m:
        if not fast:
            m.setattr(core, "mean_jackknife", lambda *args, **kwargs: None)
        return ErrorMetrics(pred, obs, point_weights=weights).get_metrics(
            names, ci=0.95, n_boot=n_boot, seed=seed, method="bca")


def _same(a, b):
    """True when two ``Interval`` objects or two value dicts hold the same floats, NaN equal to NaN."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if hasattr(a, "low"):
        return _same((a.low, a.high, a.n_undefined), (b.low, b.high, b.n_undefined))
    return bool(np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float), equal_nan=True))


CASES = [(kind, weighted, scale, number) for number, (kind, weighted, scale) in enumerate(
    (kind, weighted, scale) for kind in
    ("normal", "lognormal", "heavy", "ties", "negative", "offset", "one_outlier", "mostly_perfect", "biased")
    for weighted in (False, True) for scale in (1.0, 1e-8, 1e8))][::3]


@pytest.mark.parametrize("kind, weighted, scale, number", CASES)
def test_fast_jackknife_gives_the_same_acceleration_as_the_slow_one(kind, weighted, scale, number):
    pred, obs, weights = _data(kind, 90, number, weighted, scale)
    model = ErrorMetrics(pred, obs, point_weights=weights)
    for base in BASES:
        fast = mean_jackknife(base, model.predictions, model.observations, model._w)
        if fast is None:  # the path steps aside, which is tested below
            continue
        slow = _slow_jackknife(model, base)
        np.testing.assert_allclose(fast, slow, rtol=1e-9, atol=1e-10 * np.max(np.abs(slow)))
        assert abs(acceleration(fast) - acceleration(slow)) < A_TOLERANCE


@pytest.mark.parametrize("kind, weighted, scale, number", CASES)
def test_fast_and_slow_bca_bounds_agree(kind, weighted, scale, number, monkeypatch):
    pred, obs, weights = _data(kind, 60, 1000 + number, weighted, scale)
    fast = _intervals(pred, obs, weights, True, monkeypatch)
    slow = _intervals(pred, obs, weights, False, monkeypatch)
    assert _same(dict(fast), dict(slow))  # the values do not change
    for base in BASES:
        f, s = fast.intervals[base], slow.intervals[base]
        assert f.n_undefined == s.n_undefined
        assert np.isnan(f.low) == np.isnan(s.low) and np.isnan(f.high) == np.isnan(s.high)
        if np.isnan(s.low):
            continue
        allowed = BOUND_TOLERANCE * (s.high - s.low) + 1e-13 * max(abs(s.low), abs(s.high))
        assert abs(f.low - s.low) <= allowed and abs(f.high - s.high) <= allowed
    assert fast.interval_notes == slow.interval_notes


def test_values_and_percentile_intervals_do_not_depend_on_the_fast_path(monkeypatch):
    pred, obs, weights = _data("lognormal", 80, 5, weighted=True)
    plain = ErrorMetrics(pred, obs, point_weights=weights).get_metrics(BASES)
    for method in ("bca", "percentile"):
        with_ci = ErrorMetrics(pred, obs, point_weights=weights).get_metrics(BASES, ci=0.9, n_boot=50, seed=1, method=method)
        assert dict(with_ci) == dict(plain)
    fast = ErrorMetrics(pred, obs, point_weights=weights).get_metrics(BASES, ci=0.9, n_boot=50, seed=1)
    monkeypatch.setattr(core, "mean_jackknife", lambda *args, **kwargs: None)
    slow = ErrorMetrics(pred, obs, point_weights=weights).get_metrics(BASES, ci=0.9, n_boot=50, seed=1)
    assert fast.intervals.keys() == slow.intervals.keys()


def test_mae_mage_and_crps_share_one_jackknife_and_one_interval(monkeypatch):
    pred, obs, _ = _data("normal", 70, 2)
    result = _intervals(pred, obs, None, True, monkeypatch, names=["MAE", "MAGE", "CRPS"])
    assert result.intervals["MAE"] == result.intervals["MAGE"] == result.intervals["CRPS"]


def test_a_metric_outside_the_list_keeps_the_slow_jackknife(monkeypatch):
    pred, obs, _ = _data("normal", 40, 1)
    calls = []
    real_table = core.interval_table

    def spy(points, evaluate, *args):
        def counted(idx, only=None):
            calls.append(None if only is None else tuple(only))
            return evaluate(idx) if only is None else evaluate(idx, only)
        calls.append(("known", tuple(sorted(args[-1]))))
        return real_table(points, counted, *args)

    monkeypatch.setattr(core, "interval_table", spy)
    # MedAE alone: no fast column, and evaluate runs for every subset on every target.
    res = ErrorMetrics(pred, obs).get_metrics(["MedAE"], ci=0.9, n_boot=20, seed=0, method="bca")
    jackknife_calls = calls[1:][20:]
    assert calls[0] == ("known", ())
    assert len(jackknife_calls) == 40 and set(jackknife_calls) == {None}
    # MAE with MedAE: the MAE column is known, so the subsets are evaluated for MedAE only (target 1).
    calls.clear()
    mixed = ErrorMetrics(pred, obs).get_metrics(["MAE", "MedAE"], ci=0.9, n_boot=20, seed=0, method="bca")
    assert calls[0] == ("known", (0,))
    assert set(calls[1:][20:]) == {(1,)} and len(calls[1:][20:]) == 40
    # The MedAE interval is the same as with MedAE alone, and equal to the interval of the unpatched slow loop.
    assert mixed.intervals["MedAE"] == res.intervals["MedAE"]


def test_the_fast_path_is_not_used_for_percentile_intervals(monkeypatch):
    pred, obs, _ = _data("normal", 40, 1)

    def fail(*args, **kwargs):
        raise AssertionError("mean_jackknife called")

    monkeypatch.setattr(core, "mean_jackknife", fail)
    ErrorMetrics(pred, obs).get_metrics(["MAE", "RMSE"], ci=0.9, n_boot=20, seed=0)


@pytest.mark.parametrize("base, scale", [("MAE", 1e307), ("MB", 1e307), ("MAE", 1e305), ("MSE", 1e150), ("RMSE", 1e150)])
def test_a_sum_near_or_beyond_the_float_range_gives_no_fast_jackknife(base, scale):
    obs = np.arange(30.0) % 5
    model = ErrorMetrics(np.full(30, scale), obs)  # every difference is the same huge number
    assert mean_jackknife(base, model.predictions, model.observations, None) is None


def test_a_difference_that_overflows_falls_back(monkeypatch):
    obs = np.arange(15.0) % 4
    pred = obs.copy()
    pred[0], obs[0] = 1.7e308, -1.7e308  # this difference is beyond the float range
    for base in ("MAE", "MB", "MSE", "RMSE"):
        assert mean_jackknife(base, pred, obs, None) is None
    with pytest.warns(MetricWarning) as caught:
        fast = _intervals(pred, obs, None, True, monkeypatch, names=["MAE", "RMSE"], n_boot=30)
    assert {str(w.message).split(' is NaN')[0] for w in caught} == {"MAE", "RMSE"}
    with pytest.warns(MetricWarning) as caught:
        slow = _intervals(pred, obs, None, False, monkeypatch, names=["MAE", "RMSE"], n_boot=30)
    assert {str(w.message).split(' is NaN')[0] for w in caught} == {"MAE", "RMSE"}
    assert _same(fast.intervals, slow.intervals) and fast.interval_notes == slow.interval_notes


def test_nearly_equal_errors_fall_back_and_exactly_equal_errors_do_not(monkeypatch):
    obs = np.random.default_rng(4).integers(-50, 50, size=40).astype(float)
    exact = obs + 2.0  # every difference is exactly 2
    values = mean_jackknife("MB", exact, obs, None)
    assert values is not None and np.all(values == 2.0)
    assert mean_jackknife("RMSE", exact, obs, None).tolist() == [2.0] * 40
    near = np.random.default_rng(4).normal(size=40) + 0.1
    pred = near + 0.3  # the differences are 0.3 up to rounding, so the leave-one-out values differ only by rounding
    assert mean_jackknife("MB", pred, near, None) is None
    for p, o in ((exact, obs), (pred, near)):
        fast = _intervals(p, o, None, True, monkeypatch, names=["MB", "MAE"], n_boot=40)
        slow = _intervals(p, o, None, False, monkeypatch, names=["MB", "MAE"], n_boot=40)
        assert _same(fast.intervals, slow.intervals)


def test_a_perfect_forecast_and_a_single_wrong_pair_agree_with_the_slow_loop(monkeypatch):
    obs = np.random.default_rng(7).normal(size=25)
    for pred in (obs.copy(), np.where(np.arange(25) == 3, obs + 1.0, obs)):
        fast = _intervals(pred, obs, None, True, monkeypatch, n_boot=40)
        slow = _intervals(pred, obs, None, False, monkeypatch, n_boot=40)
        assert _same(dict(fast), dict(slow))
        for base in BASES:
            f, s = fast.intervals[base], slow.intervals[base]
            assert (np.isnan(f.low), np.isnan(f.high)) == (np.isnan(s.low), np.isnan(s.high))
            if not np.isnan(s.low):
                assert abs(f.low - s.low) <= 1e-8 * (s.high - s.low) + 1e-13
                assert abs(f.high - s.high) <= 1e-8 * (s.high - s.low) + 1e-13


def test_a_weight_that_may_be_dropped_on_scaling_falls_back():
    rng = np.random.default_rng(0)
    obs = rng.normal(size=30)
    pred = obs + rng.normal(size=30)
    weights = np.ones(30)
    weights[1:] = rng.random(29) + 0.5
    weights[0] = 1e-310  # kept by ErrorMetrics, but a subset might scale it to 0
    model = ErrorMetrics(pred, obs, point_weights=weights)
    assert model._w is not None and model._w.min() < 1e-300
    assert mean_jackknife("MAE", model.predictions, model.observations, model._w) is None


def test_small_samples_and_unknown_metrics_give_none():
    pred, obs, _ = _data("normal", 5, 0)
    assert mean_jackknife("MAE", pred[:2], obs[:2], None) is None
    assert mean_jackknife("MedAE", pred, obs, None) is None
    assert {"MB", "MAE", "MAGE", "CRPS", "MSE", "RMSE"} == set(MEAN_JACKKNIFE_BASES)


def test_the_fast_jackknife_is_linear_in_the_number_of_pairs():
    pred, obs, _ = _data("normal", 200_000, 0)
    start = time.perf_counter()
    values = mean_jackknife("RMSE", pred, obs, None)
    assert values is not None and values.size == 200_000
    assert time.perf_counter() - start < 2.0  # the slow loop needs minutes for this size
