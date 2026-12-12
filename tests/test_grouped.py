"""grouped_metrics: per-group scores, group weights, the summaries across groups, the printout.

The summaries are checked against references written apart from the library code: numpy's
inverted-CDF quantile, scipy.stats.trim_mean, np.std, exact Fraction arithmetic and hand-built cases.
"""
import copy
import dataclasses
import math
import pickle
import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats

import _weights_helpers as H
from _metric_probe_kwargs import required_kwargs
from error_metrics import ErrorMetrics, GroupedResult, MetricRegistry, MetricWarning, grouped_metrics
from error_metrics.core import _spec

ALL = list(MetricRegistry.get_all_metrics())
UNORDERED = sorted(a for a in ALL if not MetricRegistry.taxonomy(a)["properties"]["requires_time_order"])
REFUSED = H.refused_metrics()
NUMPY_2 = int(np.__version__.split(".")[0]) >= 2
NUMPY_VERSION = tuple(int(part) for part in np.__version__.split(".")[:2])
needs_method_keyword = pytest.mark.skipif(NUMPY_VERSION < (1, 22), reason="np.quantile(method=...) needs numpy 1.22")


def _curves(n_groups=7, width=12, seed=0):
    rng = np.random.default_rng(seed)
    obs = rng.gamma(4.0, 2.0, (n_groups, width)) + 1
    pred = obs * rng.uniform(0.7, 1.3, (n_groups, 1)) + rng.normal(0, 0.8, (n_groups, width))
    return pred, obs


def _quiet(func, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return func(*args, **kwargs)


def _params(names):
    return {a: required_kwargs(a) for a in {n.split("[")[0] for n in names} if _spec(a).requires} or None


def _same(a, b):
    np.testing.assert_array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float))


# ---- the first use: one score per row ------------------------------------------------------------

def test_rows_rmse_per_group_is_the_wasserstein_2_distance_of_the_rows():
    pred, obs = _curves(9, 99, seed=1)
    result = grouped_metrics(pred, obs, ["RMSE"], "rows", summary=("quantile", 0.9))
    expected = np.sqrt(((pred - obs) ** 2).mean(axis=1))
    np.testing.assert_allclose(result.per_group["RMSE"], expected, rtol=1e-13)
    assert result["RMSE"] == np.sort(result.per_group["RMSE"])[math.ceil(0.9 * 9) - 1]
    np.testing.assert_array_equal(result.group_labels, np.arange(9))
    np.testing.assert_array_equal(result.group_weights, np.ones(9))
    assert result.summary == ("quantile", 0.9)
    assert isinstance(result, GroupedResult) and isinstance(result, dict)


def test_rms_of_rmse_is_the_pooled_rmse_for_equal_group_sizes():
    pred, obs = _curves(8, 15, seed=2)
    result = grouped_metrics(pred, obs, ["RMSE"], "rows", "rms")
    assert result["RMSE"] == pytest.approx(np.sqrt(((pred - obs) ** 2).mean()), rel=1e-13)


def test_rows_needs_2d_input():
    pred, obs = _curves(3, 4)
    with pytest.raises(ValueError, match="2-D"):
        grouped_metrics(pred.ravel(), obs.ravel(), ["RMSE"], "rows")
    with pytest.raises(ValueError, match="2-D"):
        grouped_metrics(pred.reshape(3, 2, 2), obs.reshape(3, 2, 2), ["RMSE"], "rows")


@pytest.mark.parametrize("kind", ["array", "list", "pandas", "series", "xarray", "masked"])
def test_every_input_type_gives_the_same_groups(kind):
    pred, obs = _curves(5, 8, seed=3)
    labels = np.repeat(np.arange(5), 8)
    if kind == "list":
        args = (pred.ravel().tolist(), obs.ravel().tolist(), labels.tolist())
    elif kind == "pandas":
        pd = pytest.importorskip("pandas")
        args = (pd.DataFrame(pred), pd.DataFrame(obs), pd.DataFrame(labels.reshape(5, 8)))
    elif kind == "series":
        pd = pytest.importorskip("pandas")
        args = (pd.Series(pred.ravel()), pd.Series(obs.ravel()), pd.Series(labels))
    elif kind == "xarray":
        xr = pytest.importorskip("xarray")
        args = (xr.DataArray(pred, dims=("g", "t")), xr.DataArray(obs, dims=("g", "t")), labels.reshape(5, 8))
    elif kind == "masked":
        args = (np.ma.array(pred), np.ma.array(obs), labels)
    else:
        args = (pred, obs, labels)
    expected = grouped_metrics(pred, obs, ["MAE", "KGE"], "rows", "mean")
    got = grouped_metrics(args[0], args[1], ["MAE", "KGE"], args[2], "mean")
    for name in ("MAE", "KGE"):
        _same(got.per_group[name], expected.per_group[name])
        assert got[name] == expected[name]
    if kind in ("pandas", "xarray"):  # 2-D labelled input also works with groups="rows"
        rows = grouped_metrics(args[0], args[1], ["MAE"], "rows", "mean")
        _same(rows.per_group["MAE"], expected.per_group["MAE"])


# ---- one group holding everything equals ErrorMetrics --------------------------------------------

def _messy(seed=5, n=40):
    rng = np.random.default_rng(seed)
    obs = rng.gamma(4.0, 2.0, n) + 1
    pred = obs * 1.1 + rng.normal(0, 0.8, n)
    pred[[3, 17]] = np.nan
    weights = rng.uniform(0.5, 2.0, n)
    weights[5] = 0.0
    return pred, obs, weights


@pytest.mark.parametrize("abbr", ALL)
def test_one_group_with_everything_equals_get_metrics(abbr):
    pred, obs, _ = _messy()
    params = _params([abbr])
    expected = _quiet(ErrorMetrics(pred, obs).get_metrics, [abbr], params=params)
    result = _quiet(grouped_metrics, pred, obs, [abbr], np.zeros(pred.size, dtype=int), "mean", params=params)
    _same(result[abbr], expected[abbr])
    _same(result.per_group[abbr][0], expected[abbr])
    np.testing.assert_array_equal(result.group_labels, [0])


@pytest.mark.parametrize("abbr", [a for a in ALL if a not in REFUSED])
def test_one_group_with_everything_equals_get_metrics_with_point_weights(abbr):
    pred, obs, weights = _messy()
    params = _params([abbr])
    expected = _quiet(ErrorMetrics(pred, obs, weights).get_metrics, [abbr], params=params)
    result = _quiet(grouped_metrics, pred, obs, [abbr], np.zeros(pred.size, dtype=int), "mean",
                    point_weights=weights, params=params)
    _same(result[abbr], expected[abbr])
    assert result.group_weights.tolist() == [1.0]


@pytest.mark.parametrize("abbr", REFUSED)
def test_a_metric_without_a_weighted_form_is_refused_for_unequal_weights(abbr):
    pred, obs, weights = _messy()
    with pytest.raises(ValueError, match="no weighted form"):
        grouped_metrics(pred, obs, [abbr], np.zeros(pred.size, dtype=int), point_weights=weights,
                        params=_params([abbr]))


def test_the_weight_refusal_looks_at_all_weights_not_at_each_group():
    pred, obs = _curves(2, 6)
    weights = np.repeat([1.0, 3.0], 6).reshape(2, 6)  # equal inside each row, unequal across rows
    with pytest.raises(ValueError, match="no weighted form"):
        grouped_metrics(pred, obs, ["MedAE"], "rows", point_weights=weights)
    equal = np.full((2, 6), 2.0)
    result = grouped_metrics(pred, obs, ["MedAE"], "rows", point_weights=equal)  # all equal: unweighted
    _same(result.per_group["MedAE"], grouped_metrics(pred, obs, ["MedAE"], "rows").per_group["MedAE"])


# ---- group weights ---------------------------------------------------------------------------------

def test_group_weight_is_the_mean_point_weight_and_the_mean_uses_it():
    pred = np.array([[1.0, 2.0, 4.0], [10.0, 12.0, 11.0]])
    obs = np.array([[1.5, 2.0, 3.0], [9.0, 12.0, 13.0]])
    weights = np.array([[1.0, 3.0, 2.0], [6.0, 6.0, 6.0]])
    result = grouped_metrics(pred, obs, ["MAE"], "rows", "mean", point_weights=weights)
    first = ErrorMetrics(pred[0], obs[0], weights[0]).get_metrics(["MAE"])["MAE"]
    second = ErrorMetrics(pred[1], obs[1], weights[1]).get_metrics(["MAE"])["MAE"]
    np.testing.assert_allclose(result.per_group["MAE"], [first, second])
    np.testing.assert_allclose(result.group_weights, [2.0 / 6.0, 1.0])  # mean weights 2 and 6, divided by the largest
    assert result["MAE"] == pytest.approx((2 * first + 6 * second) / 8, rel=1e-14)


def test_equal_point_weights_equal_no_weights_bit_for_bit():
    rng = np.random.default_rng(8)
    n = 120
    obs = rng.gamma(3, 2, n)
    pred = obs + rng.normal(0, 1, n)
    labels = rng.integers(0, 9, n)
    names = ["RMSE", "KGE", "MB", "MAE"]
    for spec in ["mean", "median", "min", "max", "worst", "best", ("quantile", 0.3), ("trimmed_mean", 0.2),
                 "std", "iqr", ("share_within", 1.5), "rms"]:
        plain = grouped_metrics(pred, obs, names, labels, spec)
        equal = grouped_metrics(pred, obs, names, labels, spec, point_weights=np.full(n, 0.37))
        assert dict(plain) == dict(equal)
        np.testing.assert_array_equal(plain.group_weights, equal.group_weights)
        for name in names:
            np.testing.assert_array_equal(plain.per_group[name], equal.per_group[name])


def test_zero_weight_pairs_are_removed_and_a_group_with_only_zero_weights_is_dropped():
    pred, obs = _curves(3, 5)
    weights = np.ones((3, 5))
    weights[1] = 0.0
    weights[0, 0] = 0.0
    weights[2, 2] = 4.0
    with pytest.warns(MetricWarning, match="1 of 3 groups have no pair"):
        result = grouped_metrics(pred, obs, ["MAE"], "rows", point_weights=weights)
    np.testing.assert_array_equal(result.group_labels, [0, 2])
    expected = [ErrorMetrics(pred[g], obs[g], weights[g]).get_metrics(["MAE"])["MAE"] for g in (0, 2)]
    np.testing.assert_allclose(result.per_group["MAE"], expected)
    np.testing.assert_allclose(result.group_weights, [1.0 / 1.6, 1.0])  # mean weights 1 and 1.6


# ---- labels, order, invariance -----------------------------------------------------------------------

def _flat(seed=11, n=150, k=8):
    rng = np.random.default_rng(seed)
    obs = rng.gamma(3, 2, n) + 1
    pred = obs * rng.uniform(0.8, 1.2, n) + rng.normal(0, 1, n)
    return pred, obs, rng.integers(0, k, n)


def test_permuting_or_relabelling_groups_changes_no_summary():
    pred, obs, labels = _flat()
    names = ["RMSE", "KGE", "MB", "MAPE"]
    perm = np.random.default_rng(1).permutation(8)
    specs = ["mean", "median", ("quantile", 0.7), "min", "max", "std", "iqr", "rms", ("trimmed_mean", 0.25),
             ("share_within", 1.0), "worst", "best"]
    base = {s if isinstance(s, str) else s[0]: grouped_metrics(pred, obs, names, labels, s) for s in specs}
    variants = {
        "permuted": perm[labels],
        "strings": np.array([f"site{v:02d}" for v in labels]),
        "reversed strings": np.array([f"site{99 - v:02d}" for v in labels]),
        "floats": labels * 0.5 - 3.0,
    }
    for label, relabelled in variants.items():
        for spec in specs:
            key = spec if isinstance(spec, str) else spec[0]
            got = grouped_metrics(pred, obs, names, relabelled, spec)
            for name in names:
                assert got[name] == pytest.approx(base[key][name], rel=1e-12), (label, spec, name)
    got = grouped_metrics(pred, obs, names, np.array([f"site{v:02d}" for v in labels]), "mean")
    assert list(got.group_labels) == [f"site{v:02d}" for v in range(8)]
    _same(got.per_group["RMSE"], base["mean"].per_group["RMSE"])


def test_shuffling_rows_inside_groups_changes_only_time_order_metrics():
    pred, obs, labels = _flat(seed=12, n=160)
    rng = np.random.default_rng(3)
    shuffle = rng.permutation(labels.size)
    ordered_names = ["MASE", "PCD", "U2"]
    unordered = [a for a in UNORDERED if a in ("RMSE", "MAE", "MB", "KGE", "R", "NSE", "MAPE", "SBF")]
    before = _quiet(grouped_metrics, pred, obs, unordered + ordered_names, labels)
    after = _quiet(grouped_metrics, pred[shuffle], obs[shuffle], unordered + ordered_names, labels[shuffle])
    for name in unordered:
        np.testing.assert_allclose(before.per_group[name], after.per_group[name], rtol=1e-12)
    assert any(not np.allclose(before.per_group[n], after.per_group[n], equal_nan=True) for n in ordered_names)


def test_time_order_metrics_see_each_groups_values_in_input_order():
    pred, obs, labels = _flat(seed=13, n=90, k=3)
    names = ["MASE", "PCD", "U2", "PeakTiming"]
    result = _quiet(grouped_metrics, pred, obs, names, labels)
    for i, g in enumerate(result.group_labels):
        inside = labels == g
        expected = _quiet(ErrorMetrics(pred[inside], obs[inside]).get_metrics, names)
        for name in names:
            _same(result.per_group[name][i], expected[name])


# ---- summaries against independent references ------------------------------------------------------

def _per_group_summary(values, spec, weights=None, name="MB"):
    """Summarise given per-group scores by building groups whose MB equals those scores (one point each, obs 0)."""
    values = np.asarray(values, dtype=float)
    labels = np.arange(values.size)
    result = grouped_metrics(values, np.zeros(values.size), [name], labels, spec,
                             point_weights=weights)
    return result[name]


def _frac_type1(values, weights, q):
    """Type-1 quantile with exact arithmetic: the first value whose cumulative weight is at least q."""
    pairs = sorted(zip(values, [Fraction(float(w)) for w in weights]), key=lambda t: t[0])
    total = sum(w for _, w in pairs)
    cumulative = Fraction(0)
    for value, w in pairs:
        cumulative += w
        if cumulative / total >= Fraction(q):
            return value
    return pairs[-1][0]


@needs_method_keyword
@pytest.mark.parametrize("n", [1, 2, 3, 7, 10, 25, 100])
def test_equal_weight_quantiles_match_numpy_inverted_cdf_away_from_boundaries(n):
    rng = np.random.default_rng(n)
    values = rng.normal(size=n)
    for q in np.concatenate([[0.0, 1.0], rng.uniform(0, 1, 12)]):
        scaled = q * n
        if abs(scaled - round(scaled)) < 1e-6 and 0 < q < 1:
            continue  # exactly on a boundary, where numpy has no tolerance
        expected = np.quantile(values, q, method="inverted_cdf")
        assert _per_group_summary(values, ("quantile", float(q))) == expected


@pytest.mark.parametrize("n", [2, 4, 5, 10, 20])
def test_equal_weight_quantile_on_an_exact_boundary_takes_the_lower_value(n):
    values = np.arange(1, n + 1, dtype=float) * 3.0
    for k in range(1, n):
        q = k / n
        assert _per_group_summary(values, ("quantile", q)) == values[k - 1], (n, k)
    assert _per_group_summary([1.0, 3.0], "median") == 1.0  # the lower middle score, not 2


def test_quantile_edges_q0_q1_and_the_tolerance_on_summed_weights():
    values = np.array([5.0, -2.0, 9.0, 0.5])
    assert _per_group_summary(values, ("quantile", 0)) == -2.0
    assert _per_group_summary(values, ("quantile", 1)) == 9.0
    # weights 0.1 and 0.2 sum to 0.30000000000000004, and q = 0.3 must still pick the second value
    got = _per_group_summary([1.0, 2.0, 3.0], ("quantile", 0.3), weights=[0.1, 0.2, 0.7])
    assert got == 2.0
    assert _per_group_summary([1.0, 2.0, 3.0], ("quantile", 0.3000001), weights=[0.1, 0.2, 0.7]) == 3.0
    assert _per_group_summary([4.0, 8.0], ("quantile", 0)) == 4.0
    assert _per_group_summary([7.0], ("quantile", 0.5)) == 7.0


@pytest.mark.parametrize("seed", range(6))
def test_weighted_quantiles_match_exact_fraction_arithmetic(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 15))
    values = np.round(rng.normal(size=n), 3)
    weights = rng.integers(1, 9, n).astype(float) / 8.0  # exact binary fractions
    for q in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] + list(rng.uniform(0, 1, 5)):
        expected = _frac_type1(values, weights, float(q))
        assert _per_group_summary(values, ("quantile", float(q)), weights=weights) == expected, (seed, q)


@pytest.mark.skipif(not NUMPY_2, reason="np.quantile(weights=...) needs numpy 2")
@pytest.mark.parametrize("seed", range(4))
def test_weighted_quantiles_match_numpy_2(seed):  # pragma: no cover - numpy 1 here
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 20))
    values = rng.normal(size=n)
    weights = rng.uniform(0.1, 3.0, n)
    for q in rng.uniform(0.01, 0.99, 8):
        expected = np.quantile(values, q, method="inverted_cdf", weights=weights)
        assert _per_group_summary(values, ("quantile", float(q)), weights=weights) == expected


@needs_method_keyword
def test_iqr_and_quantile_range_are_differences_of_quantiles():
    rng = np.random.default_rng(4)
    values = rng.normal(size=13)
    q = lambda p: np.quantile(values, p, method="inverted_cdf")  # noqa: E731
    assert _per_group_summary(values, "iqr") == pytest.approx(q(0.75) - q(0.25), rel=1e-15)
    assert _per_group_summary(values, ("quantile_range", 0.1, 0.9)) == pytest.approx(q(0.9) - q(0.1), rel=1e-15)
    assert _per_group_summary(values, ("quantile_range", 0, 1)) == values.max() - values.min()


@pytest.mark.parametrize("n", [1, 2, 3, 9, 10, 11, 40])
@pytest.mark.parametrize("share", [0, 0.05, 0.1, 0.25, 0.4, 0.49])
def test_equal_weight_trimmed_mean_equals_scipy_trim_mean(n, share):
    values = np.random.default_rng(n).normal(size=n)
    assert _per_group_summary(values, ("trimmed_mean", share)) == pytest.approx(stats.trim_mean(values, share), rel=1e-13, abs=1e-15)


def test_weighted_trimmed_mean_drops_whole_groups_by_cumulative_weight():
    values = [1.0, 2.0, 3.0, 4.0, 100.0]
    weights = [0.25, 0.25, 0.25, 0.125, 0.125]  # sorted by value: cumulative 0.25 0.5 0.75 0.875 1
    # share 0.25 drops groups whose cumulative weight is within the lowest 0.25 (the first) and the highest 0.25
    # (the group of 100 starts at 0.875, the group of 4 starts at 0.75 = 1 - 0.25 and goes too)
    assert _per_group_summary(values, ("trimmed_mean", 0.25), weights=weights) == pytest.approx(2.5)
    assert _per_group_summary(values, ("trimmed_mean", 0), weights=weights) == pytest.approx(
        np.sum(np.array(values) * np.array(weights) / sum(weights)))
    # a group of tiny weight is not dropped by share 0
    tiny = _per_group_summary([1.0, 2.0, 3.0], ("trimmed_mean", 0), weights=[1e-14, 1.0, 1.0])
    assert tiny == pytest.approx((1e-14 + 2.0 + 3.0) / (2 + 1e-14), rel=1e-12)


def test_mean_std_rms_min_max_and_their_weighted_forms():
    rng = np.random.default_rng(6)
    values = rng.normal(2, 3, 17)
    assert _per_group_summary(values, "mean") == pytest.approx(values.mean(), rel=1e-14)
    assert _per_group_summary(values, "std") == pytest.approx(np.std(values), rel=1e-13)
    assert _per_group_summary(values, "rms") == pytest.approx(np.sqrt(np.mean(values ** 2)), rel=1e-14)
    assert _per_group_summary(values, "min") == values.min()
    assert _per_group_summary(values, "max") == values.max()
    # hand-built weighted case: values 0 and 2 with weights 3/4 and 1/4
    assert _per_group_summary([0.0, 2.0], "mean", weights=[3.0, 1.0]) == pytest.approx(0.5)
    assert _per_group_summary([0.0, 2.0], "std", weights=[3.0, 1.0]) == pytest.approx(math.sqrt(0.75))
    assert _per_group_summary([0.0, 2.0], "rms", weights=[3.0, 1.0]) == pytest.approx(1.0)
    assert _per_group_summary([3.0, 3.0, 3.0], "std") == 0.0


def test_worst_best_and_ties_follow_label_order():
    obs = np.zeros(6)
    pred = np.array([-1.0, 1.0, 0.5, -0.25, 1.0, 0.5])
    labels = np.array(["a", "b", "c", "d", "e", "f"])
    assert grouped_metrics(pred, obs, ["MB"], labels, "worst")["MB"] == -1.0  # |-1| ties |1|: a comes first
    assert grouped_metrics(pred, obs, ["MB"], labels[::-1], "worst")["MB"] == 1.0  # now b holds 1.0 and f holds -1.0
    assert grouped_metrics(pred, obs, ["MB"], labels, "best")["MB"] == -0.25
    assert grouped_metrics(pred, obs, ["MB"], labels, ("share_within", 0.5))["MB"] == pytest.approx(3 / 6)
    one = grouped_metrics(np.array([2.0, -2.0]), np.zeros(2), ["MB"], np.array([0, 1]), "best")["MB"]
    assert one == 2.0  # tie of |2| and |-2|: the first group


def test_ratio_metric_summaries_use_the_log_distance_and_the_factor():
    # MBF = mean(pred) / mean(obs) = c for these groups (obs is the constant 4, so the means are exact)
    c = np.array([0.3, 0.5, 1.0, 2.0, 2.5, 1.2])
    obs = np.full((6, 3), 4.0)
    pred = obs * c[:, None]
    labels = "rows"
    # distances |ln c|: 1.204, 0.693, 0, 0.693, 0.916, 0.182
    worst = grouped_metrics(pred, obs, ["MBF"], labels, "worst")["MBF"]
    assert worst == pytest.approx(0.3)  # 0.3 is farther from 1 in ln than 2.5 is
    assert grouped_metrics(pred, obs, ["MBF"], labels, "best")["MBF"] == 1.0
    assert grouped_metrics(pred, obs, ["MBF"], labels, ("share_within", 2))["MBF"] == pytest.approx(4 / 6)
    assert grouped_metrics(pred, obs, ["MBF"], labels, ("share_within", 1))["MBF"] == pytest.approx(1 / 6)
    assert grouped_metrics(pred, obs, ["MBF"], labels, ("share_within", 1.25))["MBF"] == pytest.approx(2 / 6)
    with pytest.raises(ValueError, match="ratio"):
        grouped_metrics(pred, obs, ["MBF"], labels, ("share_within", 0.5))


def test_share_within_for_a_difference_metric_counts_the_distance_to_the_perfect_value():
    pred = np.array([0.1, -0.3, 0.5, 0.0, 2.0])
    result = grouped_metrics(pred, np.zeros(5), ["MB"], np.arange(5), ("share_within", 0.35))
    assert result["MB"] == pytest.approx(3 / 5)
    weighted = grouped_metrics(pred, np.zeros(5), ["MB"], np.arange(5), ("share_within", 0.35),
                               point_weights=[1.0, 1.0, 1.0, 1.0, 4.0])
    assert weighted["MB"] == pytest.approx(3 / 8)
    assert grouped_metrics(pred, np.zeros(5), ["MB"], np.arange(5), ("share_within", 0))["MB"] == pytest.approx(1 / 5)


def test_a_function_summary_gets_values_without_nan_and_weights_that_sum_to_1():
    seen = []

    def f(values, weights):
        seen.append((values.copy(), weights.copy()))
        return float(np.sum(values * weights))

    result = _quiet(grouped_metrics, np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]]), np.zeros((3, 2)), ["MAE"],
                    "rows", f)
    values, weights = seen[-1]
    np.testing.assert_allclose(values, [1.5, 3.0, 4.5])
    np.testing.assert_allclose(weights, [1 / 3] * 3)
    assert result["MAE"] == pytest.approx(3.0)
    seen.clear()
    pred = np.array([1.0, 2.0, np.nan, 4.0])
    labels = np.array([0, 1, 2, 2])
    _quiet(grouped_metrics, pred, np.zeros(4), ["MB"], labels, f)  # group 2 keeps one finite pair
    assert seen[-1][0].tolist() == [1.0, 2.0, 4.0]
    with pytest.raises(ValueError, match="one number"):
        grouped_metrics(pred, np.zeros(4), ["MB"], labels, lambda v, w: "text")


def test_tuple_metrics_are_summarised_per_component_with_their_own_perfect_value():
    pred, obs = _curves(6, 20, seed=9)
    result = grouped_metrics(pred, obs, ["KGE", "KGE[2]"], "rows", "worst")
    table = result.per_group["KGE"]
    assert table.shape == (6, 4)
    best = (1.0, 1.0, 1.0, 1.0)
    for j in range(4):
        distance = np.abs(np.log(table[:, j])) if j in (2, 3) else np.abs(table[:, j] - best[j])
        assert result["KGE"][j] == table[int(np.argmax(distance)), j]
    assert result["KGE[2]"] == result["KGE"][2]
    assert isinstance(result["KGE"], tuple) and len(result["KGE"]) == 4


@pytest.mark.parametrize("summary, text", [
    ("average", "Unknown summary"),
    (3, "Unknown summary"),
    (("quantile",), "Unknown summary"),
    (("quantile", 1.5), "q must be between 0 and 1"),
    (("quantile", float("nan")), "must be a number"),
    (("quantile", True), "must be a number"),
    (("trimmed_mean", 0.5), "below 0.5"),
    (("trimmed_mean", -0.1), "below 0.5"),
    (("quantile_range", 0.8, 0.2), "lo < hi"),
    (("share_within", -1), "0 or more"),
    (("median", 0.5), "Unknown summary"),
])
def test_a_bad_summary_raises_before_anything_is_computed(summary, text, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("a metric was computed")

    monkeypatch.setattr(ErrorMetrics, "get_metrics", boom)
    pred, obs = _curves(3, 4)
    with pytest.raises(ValueError, match=text) as info:
        grouped_metrics(pred, obs, ["MAE"], "rows", summary)
    assert "quantile" in str(info.value) or "must" in str(info.value)


@pytest.mark.parametrize("summary", ["worst", "best", ("share_within", 1.0)])
@pytest.mark.parametrize("metrics", [["STD"], ["MAE", "IQR"], ["PeakTiming[1]"]])
def test_summaries_that_need_a_perfect_value_refuse_a_metric_without_one(summary, metrics, monkeypatch):
    monkeypatch.setattr(ErrorMetrics, "get_metrics", lambda *a, **k: (_ for _ in ()).throw(AssertionError("computed")))
    pred, obs = _curves(3, 4)
    with pytest.raises(ValueError, match="needs a perfect value"):
        grouped_metrics(pred, obs, metrics, "rows", summary)


@pytest.mark.parametrize("summary", ["worst", "best", ("share_within", 0.5)])
def test_a_bare_tuple_name_with_a_trailing_count_skips_the_count(summary):
    pred, obs = _curves(12, 12, seed=11)
    result = _quiet(grouped_metrics, pred, obs, ["PeakTiming", "RMSE"], "rows", summary, ci=0.9, n_boot=20, seed=1)
    timing = _quiet(grouped_metrics, pred, obs, ["PeakTiming[0]"], "rows", summary)["PeakTiming[0]"]
    assert result["PeakTiming"][0] == timing or (np.isnan(timing) and np.isnan(result["PeakTiming"][0]))
    assert np.isnan(result["PeakTiming"][1])                      # the count has no perfect value to measure from
    assert "PeakTiming[1]" not in result.intervals
    assert np.isfinite(result["RMSE"])
    again = _quiet(result.summarize, "mean")                              # summarize checks the same way, and the count gets a mean
    assert np.isfinite(again["PeakTiming"][1])


def test_an_explicit_count_component_is_refused_by_the_name_the_user_gave():
    pred, obs = _curves(3, 4)
    with pytest.raises(ValueError, match=r"PeakTiming\[1\] has none"):
        grouped_metrics(pred, obs, ["PeakTiming[1]"], "rows", "worst")


def test_a_scored_component_without_a_perfect_value_names_the_name_passed_and_suggests_a_component(monkeypatch):
    import error_metrics.grouped as grouped_module
    real = grouped_module._ideal_at
    monkeypatch.setattr(grouped_module, "_ideal_at",
                        lambda base, at: None if (base, at) == ("KGE", 2) else real(base, at))
    pred, obs = _curves(3, 6)
    with pytest.raises(ValueError, match=r"component 2 of KGE has none.*for example KGE\[0\]"):
        grouped_metrics(pred, obs, ["KGE"], "rows", "worst")


def test_the_perfect_value_of_a_summary_has_one_rule():
    from error_metrics.grouped import _summary_perfect
    assert [_summary_perfect(k, 3.0) for k in ("mean", "median", "quantile", "worst", "best", "min", "max",
                                               "trimmed_mean")] == [3.0] * 8
    assert _summary_perfect("std", 3.0) == 0.0 and _summary_perfect("quantile_range", None) == 0.0
    assert _summary_perfect("share_within", None) == 1.0
    assert _summary_perfect("rms", 0.0) == 0.0 and _summary_perfect("rms", 1.0) is None and _summary_perfect("rms", None) is None
    assert _summary_perfect("callable", 0.0) is None and _summary_perfect("mean", None) is None


def test_a_component_with_a_perfect_value_is_accepted_for_worst():
    pred, obs = _curves(4, 12, seed=10)
    result = _quiet(grouped_metrics, pred, obs, ["PeakTiming[0]"], "rows", "worst")
    assert np.isfinite(result["PeakTiming[0]"]) or np.isnan(result["PeakTiming[0]"])


# ---- argument errors, all before computing -----------------------------------------------------------

@pytest.mark.parametrize("kwargs, text", [
    (dict(groups=np.arange(5)), "groups must be"),
    (dict(groups=None), "groups must be"),
    (dict(groups=3), "groups must be"),
    (dict(groups="columns"), "groups must be"),
    (dict(groups=np.array([0, 1, np.nan] * 4)), "groups labels must not contain"),
    (dict(groups=np.array([None] * 12, dtype=object)), "groups labels must not contain"),
    (dict(groups=np.array([1, "a", 2.5, (1,)] * 3, dtype=object)), "comparable type"),
    (dict(groups=np.ones(12, dtype=bool)), "groups labels must not be True/False"),
    (dict(groups="rows", metrics=["NOPE"]), "Unknown metric"),
    (dict(groups="rows", metrics="MAE"), "not a single string"),
    (dict(groups="rows", metrics=["MAE"], params={"RMSE": {}}), "not in metric_names"),
    (dict(groups="rows", metrics=["MAE"], params={"MAE": {"q": 1}}), "does not accept"),
    (dict(groups="rows", point_weights=np.ones(5)), "point_weights has shape"),
    (dict(groups="rows", point_weights=-np.ones((3, 4))), "negative"),
])
def test_bad_arguments_raise_value_error_before_computing(kwargs, text, monkeypatch):
    monkeypatch.setattr(ErrorMetrics, "get_metrics", lambda *a, **k: (_ for _ in ()).throw(AssertionError("computed")))
    pred, obs = _curves(3, 4)
    call = dict(metrics=["MAE"], groups="rows")
    call.update(kwargs)
    with pytest.raises(ValueError, match=text):
        grouped_metrics(pred, obs, **call)


def test_mismatched_inputs_raise():
    pred, obs = _curves(3, 4)
    with pytest.raises(ValueError, match="same shape"):
        grouped_metrics(pred, obs[:2], ["MAE"], "rows")
    pd = pytest.importorskip("pandas")
    a, b = pd.DataFrame(pred), pd.DataFrame(obs, index=[5, 6, 7])
    with pytest.raises(ValueError, match="indexes"):
        grouped_metrics(a, b, ["MAE"], "rows")


# ---- NaN, one-point groups, dropped groups --------------------------------------------------------------

def test_a_group_with_no_finite_pair_is_dropped_with_one_warning():
    pred, obs = _curves(4, 6, seed=14)
    pred[2] = np.nan
    with pytest.warns(MetricWarning, match="1 of 4 groups have no pair") as record:
        result = grouped_metrics(pred, obs, ["MAE"], "rows")
    assert len([w for w in record if issubclass(w.category, MetricWarning)]) == 1
    np.testing.assert_array_equal(result.group_labels, [0, 1, 3])
    assert result.per_group["MAE"].shape == (3,)
    assert len(result.group_weights) == 3
    assert "across 3 groups" in repr(result)


def test_one_point_groups_and_nan_scores_are_merged_counted_and_left_out():
    rng = np.random.default_rng(15)
    pred, obs = rng.normal(size=10) + 5, rng.normal(size=10) + 5
    labels = np.array([0, 1, 2, 3, 4, 5, 6, 6, 6, 6])
    with pytest.warns(MetricWarning) as record:
        result = grouped_metrics(pred, obs, ["RMSE", "R"], labels, ("quantile", 0.5))
    np.testing.assert_allclose(result.per_group["RMSE"][:6], np.abs(pred[:6] - obs[:6]))
    assert np.isnan(result.per_group["R"][:6]).all() and np.isfinite(result.per_group["R"][6])
    messages = [str(w.message) for w in record if issubclass(w.category, MetricWarning)]
    assert any("fewer than 2 points" in m and "6 of 7 groups" in m for m in messages)
    assert any(m.startswith("R: 6 of 7 groups gave NaN and are left out of the summary") for m in messages)
    assert result["R"] == result.per_group["R"][6]  # the only group with a score


def test_all_groups_nan_gives_nan_and_a_warning():
    pred, obs = np.array([1.0, 2.0, 3.0, 4.0]), np.array([2.0, 1.0, 5.0, 3.0])
    with pytest.warns(MetricWarning, match="all groups gave NaN, so the summary is NaN"), \
            pytest.warns(MetricWarning, match="fewer than 2 points"):
        result = grouped_metrics(pred, obs, ["R"], np.arange(4), "mean")
    assert np.isnan(result["R"]) and "nan means the metric is undefined" in repr(result)
    for spec in ("median", "worst", "std", ("share_within", 1), lambda v, w: 1.0):
        again = _quiet(result.summarize, spec)
        assert np.isnan(again["R"])


def test_nan_pairs_are_removed_like_error_metrics_does():
    pred, obs = _curves(3, 8, seed=16)
    pred[0, 1] = np.nan
    obs[1, 4] = np.inf
    result = grouped_metrics(pred, obs, ["RMSE"], "rows")
    for g in range(3):
        _same(result.per_group["RMSE"][g], ErrorMetrics(pred[g], obs[g]).get_metrics(["RMSE"])["RMSE"])


# ---- per-point params -------------------------------------------------------------------------------------

@pytest.mark.parametrize("shape_of_climatology", ["flat", "grid"])
def test_ine_climatology_is_cut_into_the_groups_with_the_data(shape_of_climatology):
    rng = np.random.default_rng(17)
    pred, obs = _curves(4, 15, seed=17)
    pred[1, 2] = np.nan
    clim = rng.normal(5, 1, pred.shape)
    given = clim.ravel() if shape_of_climatology == "flat" else clim
    result = grouped_metrics(pred, obs, ["INE"], "rows", "mean", params={"INE": {"climatology": given}})
    for g in range(4):
        expected = ErrorMetrics(pred[g], obs[g]).get_metrics(["INE"], params={"INE": {"climatology": clim[g]}})["INE"]
        np.testing.assert_allclose(result.per_group["INE"][g], expected, rtol=1e-13)
    shuffled = np.random.default_rng(1).permutation(60)
    # shuffled data, labels and climatology together give the same groups
    again = grouped_metrics(pred.ravel()[shuffled], obs.ravel()[shuffled], ["INE"], np.repeat(np.arange(4), 15)[shuffled],
                            params={"INE": {"climatology": clim.ravel()[shuffled]}})
    np.testing.assert_allclose(again.per_group["INE"], result.per_group["INE"], rtol=1e-9)


def test_a_per_point_param_of_the_wrong_size_raises():
    pred, obs = _curves(3, 4)
    with pytest.raises(ValueError, match="INE climatology"):
        grouped_metrics(pred, obs, ["INE"], "rows", params={"INE": {"climatology": np.ones((4, 3))}})
    with pytest.raises(ValueError, match="INE climatology"):
        grouped_metrics(pred, obs, ["INE"], "rows", params={"INE": {"climatology": np.ones(5)}})


def test_metric_params_reach_every_group():
    pred, obs = _curves(3, 20, seed=18)
    result = grouped_metrics(pred, obs, ["PinballLoss"], "rows", params={"PinballLoss": {"alpha": 0.9}})
    for g in range(3):
        expected = ErrorMetrics(pred[g], obs[g]).get_metrics(["PinballLoss"], params={"PinballLoss": {"alpha": 0.9}})
        assert result.per_group["PinballLoss"][g] == expected["PinballLoss"]


# ---- the result object ---------------------------------------------------------------------------------------

def test_summarize_equals_a_fresh_call_and_recomputes_no_metric(monkeypatch):
    pred, obs, labels = _flat(seed=19)
    names = ["RMSE", "KGE"]
    first = grouped_metrics(pred, obs, names, labels, "mean")
    monkeypatch.setattr(ErrorMetrics, "get_metrics", lambda *a, **k: (_ for _ in ()).throw(AssertionError("computed")))
    for spec in ["median", ("quantile", 0.9), "worst", ("trimmed_mean", 0.1), "iqr", "rms", ("share_within", 2.0)]:
        again = first.summarize(spec)
        monkeypatch.undo()
        fresh = grouped_metrics(pred, obs, names, labels, spec)
        monkeypatch.setattr(ErrorMetrics, "get_metrics", lambda *a, **k: (_ for _ in ()).throw(AssertionError("computed")))
        assert dict(again) == dict(fresh) and again.summary == spec
        assert repr(again) == repr(fresh)
        np.testing.assert_array_equal(again.group_labels, first.group_labels)
        assert again.per_group["RMSE"] is first.per_group["RMSE"]
    assert first.summary == "mean"
    with pytest.raises(ValueError, match="Unknown summary"):
        first.summarize("nope")
    monkeypatch.undo()
    with pytest.raises(ValueError, match="needs a perfect value"):
        grouped_metrics(pred, obs, ["MAE", "STD"], labels, "mean").summarize("worst")


def test_per_group_arrays_are_read_only_and_aligned_with_the_labels():
    pred, obs, labels = _flat(seed=20)
    result = grouped_metrics(pred, obs, ["RMSE", "KGE", "KGE[0]"], labels)
    assert result.per_group["RMSE"].shape == result.group_labels.shape == result.group_weights.shape
    assert result.per_group["KGE"].shape == (result.group_labels.size, 4)
    assert not result.per_group["RMSE"].flags.writeable
    for i, g in enumerate(result.group_labels):
        inside = labels == g
        assert result.per_group["RMSE"][i] == ErrorMetrics(pred[inside], obs[inside]).get_metrics(["RMSE"])["RMSE"]


def test_dict_behaviour_copy_and_pickle():
    pred, obs, labels = _flat(seed=21)
    result = grouped_metrics(pred, obs, ["RMSE", "KGE"], labels, ("quantile", 0.5))
    assert list(result) == ["RMSE", "KGE"]
    for clone in (copy.copy(result), pickle.loads(pickle.dumps(result))):
        assert dict(clone) == dict(result) and repr(clone) == repr(result)
        assert clone.summary == result.summary
        np.testing.assert_array_equal(clone.per_group["KGE"], result.per_group["KGE"])
    assert not grouped_metrics(pred, obs, [], labels)
    assert repr(grouped_metrics(pred, obs, [], labels)) == "{}"


# ---- the printout --------------------------------------------------------------------------------------------

def _perfect_column(result):
    lines = repr(result).splitlines()
    start = lines[0].index("perfect")
    return {line.split()[0]: line[start:start + 7].strip() for line in lines[1:] if line.strip() and not line.startswith(("summary", "nan"))}


@pytest.mark.parametrize("summary, expected", [
    ("mean", {"RMSE": "0", "KGE": "1", "STD": ""}),
    ("median", {"RMSE": "0", "KGE": "1", "STD": ""}),
    (("quantile", 0.9), {"RMSE": "0", "KGE": "1", "STD": ""}),
    ("min", {"RMSE": "0", "KGE": "1", "STD": ""}),
    ("worst", {"RMSE": "0", "KGE": "1"}),
    (("trimmed_mean", 0.1), {"RMSE": "0", "KGE": "1", "STD": ""}),
    ("std", {"RMSE": "0", "KGE": "0", "STD": "0"}),
    ("iqr", {"RMSE": "0", "KGE": "0", "STD": "0"}),
    (("quantile_range", 0.1, 0.9), {"RMSE": "0", "KGE": "0", "STD": "0"}),
    (("share_within", 1.0), {"RMSE": "1", "KGE": "1"}),
    ("rms", {"RMSE": "0", "KGE": "", "STD": ""}),
    (lambda v, w: float(np.mean(v)), {"RMSE": "", "KGE": "", "STD": ""}),
])
def test_the_perfect_column_shows_the_perfect_value_of_the_summary(summary, expected):
    pred, obs, labels = _flat(seed=22)
    names = [n for n in ("RMSE", "KGE", "STD") if n in expected]
    result = grouped_metrics(pred, obs, names, labels, summary)
    column = _perfect_column(result)
    for name, perfect in expected.items():
        assert column[name] == perfect, (summary, name, column)
    assert "perfect" in repr(result)


def test_the_printout_has_the_summary_line_and_a_html_version():
    pred, obs, labels = _flat(seed=23)
    result = grouped_metrics(pred, obs, ["RMSE", "MB"], labels, ("quantile", 0.9))
    text = repr(result)
    assert text.splitlines()[0].split() == ["metric", "value", "perfect", "meaning"]
    assert 'summary: ("quantile", 0.9) across 8 groups' in text
    assert "interval" not in text
    assert 'summary: (&quot;quantile&quot;, 0.9) across 8 groups' in result._repr_html_()
    one = grouped_metrics(pred, obs, ["MB"], np.zeros(pred.size, dtype=int), "max")
    assert 'summary: "max" across 1 group' in repr(one)
    named = grouped_metrics(pred, obs, ["MB"], labels, lambda v, w: float(np.mean(v)))
    assert "summary: <lambda> across 8 groups" in repr(named)


def test_a_plain_metric_result_prints_as_before():
    pred, obs, _ = _flat(seed=24)
    text = repr(ErrorMetrics(pred, obs).get_metrics(["RMSE", "KGE", "STD"]))
    assert "summary" not in text and text.splitlines()[0].split() == ["metric", "value", "perfect", "meaning"]
    assert text.splitlines()[3].split()[:1] == ["r"] or "STD" in text
    assert "STD" in text and "none" in text


# ---- regressions from the review of stage 1 ------------------------------------------------------------------

def test_a_tiny_weight_is_never_skipped_by_the_quantile_tolerance():
    values, weights = [1.0, 2.0, 3.0], [1.0, 1.0, 1e-13]
    assert _per_group_summary(values, ("quantile", 1.0), weights=weights) == 3.0
    assert _per_group_summary(values, ("quantile_range", 0, 1), weights=weights) == 2.0
    # a tiny weight on the smallest score: q = 0 still returns it, and a q just above its weight moves on
    assert _per_group_summary([1.0, 2.0, 3.0], ("quantile", 0.0), weights=[1e-13, 1.0, 1.0]) == 1.0
    assert _per_group_summary([1.0, 2.0, 3.0], ("quantile", 1e-12), weights=[1e-13, 1.0, 1.0]) == 2.0
    assert _per_group_summary([1.0, 2.0, 3.0], ("quantile", 1e-14), weights=[1e-13, 1.0, 1.0]) == 1.0
    # the trimmed mean does not drop it either
    got = _per_group_summary(values, ("trimmed_mean", 0.2), weights=weights)
    assert got == pytest.approx(1.5, rel=1e-9)
    # ordinary weights keep the exact boundary rule
    assert _per_group_summary([1.0, 2.0, 3.0], ("quantile", 0.3), weights=[0.1, 0.2, 0.7]) == 2.0


def test_each_distinct_warning_is_given_once():
    pred, obs = np.array([1.0, 2.0, 3.0, 4.0]), np.array([2.0, 1.0, 5.0, 3.0])
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        grouped_metrics(pred, obs, ["KGE", "KGE[2]"], np.arange(4), "mean")
    texts = [str(w.message) for w in record if issubclass(w.category, MetricWarning)]
    assert len(texts) == len(set(texts))
    assert sum(t.startswith("KGE[2]: all groups gave NaN") for t in texts) == 1


def test_a_bad_per_point_param_raises_before_any_group_is_scored(monkeypatch):
    pred, obs = _curves(4, 10, seed=30)
    clim = np.full(pred.shape, 5.0)
    clim[3, 4] = np.nan  # a finite pair in the last group
    expected = None
    try:
        ErrorMetrics(pred, obs).get_metrics(["INE"], params={"INE": {"climatology": clim}})
    except ValueError as exc:
        expected = str(exc)
    assert expected and "climatology is not finite" in expected
    with pytest.raises(ValueError) as info:
        grouped_metrics(pred, obs, ["INE"], "rows", params={"INE": {"climatology": clim}})
    assert str(info.value) == expected
    calls = []
    original = ErrorMetrics.get_metrics

    def counting(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ErrorMetrics, "get_metrics", counting)
    with pytest.raises(ValueError, match="climatology is not finite"):
        grouped_metrics(pred, obs, ["INE"], "rows", params={"INE": {"climatology": clim}})
    assert calls == []
    clim[3, 4] = 5.0
    bad_weights = np.ones(pred.shape)
    bad_weights[2, 1] = -1.0
    with pytest.raises(ValueError, match="weights"):
        grouped_metrics(pred, obs, ["INE"], "rows", params={"INE": {"weights": bad_weights}})
    assert calls == []
    # a NaN climatology at a pair that is dropped anyway is fine
    pred2 = pred.copy()
    pred2[3, 4] = np.nan
    clim[3, 4] = np.nan
    assert grouped_metrics(pred2, obs, ["INE"], "rows", params={"INE": {"climatology": clim}}).per_group["INE"].shape == (4, 6)


def test_warnings_point_at_the_callers_line():
    here = __file__
    pred, obs = np.array([1.0, 2.0, 3.0, 4.0]), np.array([2.0, 1.0, 5.0, 3.0])
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = grouped_metrics(pred, obs, ["R"], np.arange(4), "mean")  # NaN summary, merged cause
        result.summarize("median")  # NaN summary again
        grouped_metrics(np.where(np.arange(4) == 1, np.nan, pred), obs, ["MB"], np.arange(4))  # dropped group
    assert len(record) == 4
    assert {w.filename for w in record} == {here}


# ---- the fast path: scores of all groups at once, equal to ErrorMetrics bit for bit ----------------

from error_metrics import grouped as grouped_module  # noqa: E402

FAST_BASES = list(grouped_module._FAST_BASES)


def _bits(a):
    return np.asarray(a, dtype=float).tobytes()


def _scored(monkeypatch, fast, *args, **kwargs):
    """(result, warnings as (category, text) in order, ErrorMetrics constructed, groups scored by the fast path)."""
    real = grouped_module.ErrorMetrics
    trusted_seen = []
    built = []

    class Counting(real):
        def __init__(self, *a, **k):
            built.append(1)
            super().__init__(*a, **k)

    real_values, real_plan = grouped_module._fast_values, grouped_module._fast_plan
    planning = []

    def spy(*a, **k):
        values, trusted = real_values(*a, **k)
        if not planning:  # the calls of the plan (its probe data) do not count
            trusted_seen.append(int(trusted.sum()))
        return values, trusted

    def plan(*a, **k):
        planning.append(1)
        try:
            return real_plan(*a, **k)
        finally:
            planning.pop()

    monkeypatch.setattr(grouped_module, "_FAST", fast)
    monkeypatch.setattr(grouped_module, "ErrorMetrics", Counting)
    monkeypatch.setattr(grouped_module, "_fast_values", spy)
    monkeypatch.setattr(grouped_module, "_fast_plan", plan)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = grouped_metrics(*args, **kwargs)
    return result, [(w.category, str(w.message)) for w in caught], len(built), sum(trusted_seen)


def _same_result(a, b):
    assert list(a) == list(b)
    for name in a.per_group:
        assert _bits(a.per_group[name]) == _bits(b.per_group[name]), name
    assert _bits(a.group_weights) == _bits(b.group_weights)
    np.testing.assert_array_equal(a.group_labels, b.group_labels)
    for name in a:
        assert _bits(a[name]) == _bits(b[name]), name


def _messy_flat(seed, n_groups, max_size, weighted):
    """Flat predictions, observations, weights and group labels in random order: ties, NaN, inf, one-point groups."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, max_size + 1, n_groups)
    sizes[:3] = 1
    labels = np.repeat(rng.permutation(n_groups) * 3 - 5, sizes)
    n = labels.size
    obs = np.round(rng.lognormal(1.0, 1.0, n), 1)  # one decimal: many ties and equal values
    pred = np.round(obs + rng.normal(0.0, 1.0, n), 1)
    pred[rng.random(n) < 0.03] = np.nan
    obs[rng.random(n) < 0.02] = np.inf
    if n_groups > 5:
        pred[labels == labels[sizes[:4].sum()]] = np.nan  # one group with no usable pair
    weights = None
    if weighted:
        weights = rng.lognormal(0.0, 1.0, n)
        weights[rng.random(n) < 0.03] = 0.0
        if n_groups > 8:
            weights[labels == labels[sizes[:6].sum()]] = 2.5  # a group whose weights are all equal
    shuffle = rng.permutation(n)
    return pred[shuffle], obs[shuffle], (None if weights is None else weights[shuffle]), labels[shuffle]


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("n_groups, max_size", [(3, 5), (40, 12), (300, 30), (50, 140)])
def test_fast_path_equals_the_reference_path_bit_for_bit_on_messy_labelled_data(monkeypatch, n_groups, max_size, weighted):
    monkeypatch.setattr(grouped_module, "_FAST_MIN_GROUPS", 1)
    pred, obs, weights, labels = _messy_flat(n_groups * 7 + max_size, n_groups, max_size, weighted)
    kwargs = dict(point_weights=weights, summary=("quantile", 0.9))
    fast, fast_warnings, fast_built, fast_scored = _scored(monkeypatch, True, pred, obs, FAST_BASES, labels, **kwargs)
    ref, ref_warnings, ref_built, ref_scored = _scored(monkeypatch, False, pred, obs, FAST_BASES, labels, **kwargs)
    _same_result(fast, ref)
    assert fast_warnings == ref_warnings
    assert ref_scored == 0 and fast_scored >= 1  # the fast path ran, and the reference run did not use it
    if n_groups >= 300:
        assert fast_built < ref_built // 2  # most groups were not given an ErrorMetrics


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("width", [1, 2, 7, 8, 9, 16, 99, 130, 257])
def test_fast_path_equals_the_reference_path_for_rows_of_every_width(monkeypatch, width, weighted):
    monkeypatch.setattr(grouped_module, "_FAST_MIN_GROUPS", 1)
    rng = np.random.default_rng(width)
    obs = rng.gamma(3.0, 2.0, (60, width))
    pred = obs * rng.uniform(0.6, 1.4, (60, 1)) + rng.normal(0, 1, (60, width))
    pred[::9, 0] = np.nan
    weights = rng.lognormal(0, 1, (60, width)) if weighted else None
    if weighted:
        weights[4] = 7.0
    names = FAST_BASES + ["KGE", "KGE[2]", "R"]  # fast names, and names the reference path scores
    fast, fast_warnings, _, scored = _scored(monkeypatch, True, pred, obs, names, "rows", point_weights=weights)
    ref, ref_warnings, _, _ = _scored(monkeypatch, False, pred, obs, names, "rows", point_weights=weights)
    _same_result(fast, ref)
    assert fast_warnings == ref_warnings
    assert scored >= 1


def test_fast_path_is_used_at_the_default_threshold_and_equals_the_reference_path(monkeypatch):
    rng = np.random.default_rng(5)
    obs = rng.normal(size=(grouped_module._FAST_MIN_GROUPS + 20, 11))
    pred = obs + rng.normal(size=obs.shape)
    fast, _, fast_built, scored = _scored(monkeypatch, True, pred, obs, FAST_BASES, "rows")
    ref, _, ref_built, _ = _scored(monkeypatch, False, pred, obs, FAST_BASES, "rows")
    _same_result(fast, ref)
    assert scored == obs.shape[0] and fast_built < 200 < ref_built


def test_below_the_threshold_the_fast_path_is_not_used(monkeypatch):
    pred, obs = _curves(20, 9)
    _, _, _, scored = _scored(monkeypatch, True, pred, obs, ["RMSE"], "rows")
    assert scored == 0


def test_fast_path_falls_back_per_group_for_values_near_1e300(monkeypatch):
    monkeypatch.setattr(grouped_module, "_FAST_MIN_GROUPS", 1)
    rng = np.random.default_rng(11)
    obs = rng.normal(size=(40, 9))
    pred = obs + rng.normal(size=obs.shape)
    obs[3], pred[3] = 1e300, -1e300          # the difference overflows
    obs[7], pred[7] = 1.1e300, 1.0e300       # squares overflow, sums of absolute values stay below 2 ** 511 * 1e0
    obs[8], pred[8] = rng.normal(size=9) * 1e300, rng.normal(size=9) * 1e300
    obs[9, :3], pred[9, :3] = 1e200, 2e200   # the squares overflow in one group
    obs[11], pred[11] = 5e-324, 1e-323       # subnormal values
    for weights in (None, rng.lognormal(0, 1, obs.shape)):
        fast, fast_warnings, _, scored = _scored(monkeypatch, True, pred, obs, FAST_BASES, "rows", point_weights=weights)
        ref, ref_warnings, _, _ = _scored(monkeypatch, False, pred, obs, FAST_BASES, "rows", point_weights=weights)
        _same_result(fast, ref)
        assert fast_warnings == ref_warnings
        assert 20 <= scored < 40                 # fast groups and fallback groups both exist
        assert np.isnan(ref.per_group["MSE"][3]) and np.isfinite(ref.per_group["MAE"][11])


def test_fast_path_keeps_the_warnings_of_the_groups_it_leaves_to_the_reference_path(monkeypatch):
    monkeypatch.setattr(grouped_module, "_FAST_MIN_GROUPS", 1)
    rng = np.random.default_rng(12)
    obs = rng.normal(size=(30, 6))
    pred = obs + rng.normal(size=obs.shape)
    obs[2], pred[2] = 1e308, -1e308
    obs[5], pred[5] = 1e308, -1.5e308
    pred[8] = np.nan
    fast, fast_warnings, _, _ = _scored(monkeypatch, True, pred, obs, FAST_BASES, "rows")
    ref, ref_warnings, _, _ = _scored(monkeypatch, False, pred, obs, FAST_BASES, "rows")
    _same_result(fast, ref)
    assert fast_warnings == ref_warnings and len(fast_warnings) >= 3
    assert any("2 of 29 groups" in text for _, text in fast_warnings)


def test_fast_path_gives_equal_weights_the_same_bits_as_no_weights(monkeypatch):
    monkeypatch.setattr(grouped_module, "_FAST_MIN_GROUPS", 1)
    pred, obs = _curves(80, 13, seed=4)
    plain, _, _, scored = _scored(monkeypatch, True, pred, obs, FAST_BASES, "rows")
    equal, _, _, scored_equal = _scored(monkeypatch, True, pred, obs, FAST_BASES, "rows", point_weights=np.full(obs.shape, 3.7))
    for name in FAST_BASES:
        assert _bits(plain.per_group[name]) == _bits(equal.per_group[name])
    assert scored == scored_equal == 80


def test_fast_path_handles_a_mixed_request_and_components(monkeypatch):
    monkeypatch.setattr(grouped_module, "_FAST_MIN_GROUPS", 1)
    pred, obs = _curves(50, 17, seed=6)
    names = ["RMSE", "KGE", "MB", "KGE[2]", "MAE", "R"]
    fast, _, _, scored = _scored(monkeypatch, True, pred, obs, names, "rows")
    ref, _, _, _ = _scored(monkeypatch, False, pred, obs, names, "rows")
    _same_result(fast, ref)
    assert scored == 50


def test_forcing_the_reference_path_never_calls_the_fast_path(monkeypatch):
    pred, obs = _curves(700, 5, seed=7)
    ref, _, built, scored = _scored(monkeypatch, False, pred, obs, FAST_BASES, "rows")
    assert scored == 0 and built == 701
    expected = np.sqrt(((pred - obs) ** 2).mean(axis=1))
    np.testing.assert_allclose(ref.per_group["RMSE"], expected, rtol=1e-13)


def test_the_plan_claims_all_six_metrics_and_no_others():
    assert grouped_module._fast_plan(FAST_BASES + ["KGE", "R", "MedAE", "MAPE"]) == FAST_BASES
    assert set(FAST_BASES) == {"MAE", "MAGE", "CRPS", "MSE", "RMSE", "MB"}


def test_a_changed_formula_is_declined_by_the_plan_and_scored_by_the_reference_path(monkeypatch):
    monkeypatch.setattr(grouped_module, "_FAST_MIN_GROUPS", 1)
    real = ErrorMetrics._mean_absolute_error_value
    monkeypatch.setattr(ErrorMetrics, "_mean_absolute_error_value", lambda self: real(self) * (1 + 1e-9))
    assert grouped_module._fast_plan(FAST_BASES) == ["MSE", "RMSE", "MB"]
    pred, obs = _curves(40, 9, seed=8)
    result, _, _, scored = _scored(monkeypatch, True, pred, obs, ["MAE", "RMSE"], "rows")
    assert scored == 40  # RMSE is still scored by the fast path
    for g in range(40):
        assert result.per_group["MAE"][g] == ErrorMetrics(pred[g], obs[g]).get_metrics(["MAE"])["MAE"]
        assert result.per_group["RMSE"][g] == ErrorMetrics(pred[g], obs[g]).get_metrics(["RMSE"])["RMSE"]


def test_a_changed_mean_bias_is_declined_for_weights_only(monkeypatch):
    monkeypatch.setattr(grouped_module, "_FAST_MIN_GROUPS", 1)
    real = ErrorMetrics._data_mean

    def skewed(self, values):
        out = real(self, values)
        return out * (1 + 1e-12) if self._w is not None else out

    monkeypatch.setattr(ErrorMetrics, "_data_mean", skewed)
    assert "MB" not in grouped_module._fast_plan(FAST_BASES)


def test_a_metric_that_gained_a_domain_note_is_declined(monkeypatch):
    facts = MetricRegistry._facts
    monkeypatch.setitem(facts, "MSE", dataclasses.replace(facts["MSE"], domain_note=lambda *a: None))
    assert "MSE" not in grouped_module._fast_plan(FAST_BASES)


def test_fast_values_equal_error_metrics_for_every_bucket_size_and_weights():
    rng = np.random.default_rng(13)
    sizes = np.array([1, 1, 2, 3, 3, 7, 8, 8, 9, 15, 16, 17, 100, 100, 129, 1000, 5])
    pred = np.concatenate([rng.normal(0, 1, s) * 10.0 ** rng.integers(-5, 5) for s in sizes])
    obs = pred + rng.normal(0, 1, pred.size)
    cut = np.cumsum(sizes) - sizes
    pred[cut[3]:cut[3] + 3] = 1.5                  # constant predictions
    obs[cut[4]:cut[4] + 3] = pred[cut[4]:cut[4] + 3]  # perfect group
    raw = rng.lognormal(0, 2, pred.size)
    raw[cut[5]:cut[5] + 7] = 0.25                  # equal weights in a weighted call
    for weights in (None, raw):
        values, trusted = grouped_module._fast_values(FAST_BASES, pred, obs, weights, sizes)
        assert trusted.all()
        for i, (a, n) in enumerate(zip(cut, sizes)):
            slow = ErrorMetrics(pred[a:a + n], obs[a:a + n], None if weights is None else weights[a:a + n]).get_metrics(FAST_BASES)
            for base in FAST_BASES:
                assert _bits(values[base][i]) == _bits(slow[base]), (base, i, n)


def test_a_group_with_a_tiny_weight_is_left_to_the_reference_path():
    sizes = np.array([4, 4])
    pred = np.arange(8.0)
    obs = pred + 1.0
    weights = np.array([1.0, 2.0, 1e-310, 3.0, 1.0, 2.0, 3.0, 4.0])
    values, trusted = grouped_module._fast_values(["MAE", "MSE"], pred, obs, weights, sizes)
    assert list(trusted) == [False, True]


def test_fast_path_keeps_the_sign_of_a_zero_exactly_as_error_metrics_does(monkeypatch):
    monkeypatch.setattr(grouped_module, "_FAST_MIN_GROUPS", 1)
    rng = np.random.default_rng(21)
    obs = rng.normal(size=(1000, 10))
    pred = obs + rng.normal(size=obs.shape)
    pred[500] = -0.0                      # the differences are +1 and -1, so the mean is +0.0, and the fit is not perfect
    obs[500] = [-1.0] * 5 + [1.0] * 5
    pred[501], obs[501] = -0.0, 0.0       # a perfect fit: ErrorMetrics returns +0.0
    pred[502], obs[502] = obs[502], obs[502].copy()
    for weights in (None, rng.lognormal(0, 1, obs.shape)):
        fast, _, _, scored = _scored(monkeypatch, True, pred, obs, FAST_BASES, "rows", point_weights=weights)
        ref, _, _, _ = _scored(monkeypatch, False, pred, obs, FAST_BASES, "rows", point_weights=weights)
        _same_result(fast, ref)
        assert scored >= 990
    plain, _, _, _ = _scored(monkeypatch, True, pred, obs, ["MB"], "rows")
    assert not np.signbit(plain.per_group["MB"][500]) and not np.signbit(plain.per_group["MB"][501])


# ---- intervals: ci, n_boot, blocks, seed, method ------------------------------------------------------------------

from error_metrics import grouped as _grouped  # noqa: E402

_CI = dict(ci=0.9, n_boot=60, seed=3)


def _rows_data(n_groups=24, width=10, seed=31):
    pred, obs = _curves(n_groups, width, seed=seed)
    return pred, obs


def _draws(result):
    """The draws of a result, as arrays of group numbers (the result stores only the state of the generator)."""
    return list(_grouped._replay_draws(result._interval_options, result.group_weights.size))


def _interval_tuples(result):
    return {k: (iv.low, iv.high, iv.n_undefined) for k, iv in result.intervals.items()}


def _same_intervals(a, b):
    assert _interval_tuples(a).keys() == _interval_tuples(b).keys()
    for key, (low, high, n) in _interval_tuples(a).items():
        other = _interval_tuples(b)[key]
        assert (_bits(low) == _bits(other[0]) and _bits(high) == _bits(other[1])) and n == other[2], key
    assert a.interval_notes == b.interval_notes
    assert dict(a.interval_settings) == dict(b.interval_settings)
    assert repr(a) == repr(b)


def test_a_seed_gives_the_same_draws_and_intervals_and_another_seed_gives_others():
    pred, obs = _rows_data()
    first = grouped_metrics(pred, obs, ["RMSE", "KGE"], "rows", "mean", **_CI)
    again = grouped_metrics(pred, obs, ["RMSE", "KGE"], "rows", "mean", **_CI)
    other = grouped_metrics(pred, obs, ["RMSE", "KGE"], "rows", "mean", ci=0.9, n_boot=60, seed=4)
    _same_intervals(first, again)
    assert all(np.array_equal(a, b) for a, b in zip(_draws(first), _draws(again)))
    assert _interval_tuples(first) != _interval_tuples(other)
    gen = grouped_metrics(pred, obs, ["RMSE"], "rows", ci=0.9, n_boot=60, seed=np.random.default_rng(5))
    gen2 = grouped_metrics(pred, obs, ["RMSE"], "rows", ci=0.9, n_boot=60, seed=np.random.default_rng(5))
    _same_intervals(gen, gen2)
    assert dict(first) == dict(grouped_metrics(pred, obs, ["RMSE", "KGE"], "rows", "mean"))  # values do not change


def test_the_draws_use_the_resampling_stream_of_the_library():
    pred, obs = _rows_data(24)
    result = grouped_metrics(pred, obs, ["RMSE"], "rows", "mean", ci=0.9, n_boot=5, seed=7)
    rng = np.random.default_rng(np.random.SeedSequence(7, spawn_key=(1,)))
    draws = _draws(result)
    assert len(draws) == 5
    for draw in draws:
        np.testing.assert_array_equal(draw, rng.integers(0, 24, size=24))


@pytest.mark.parametrize("weighted", [False, True])
def test_summarize_gives_the_intervals_of_a_fresh_call_with_the_same_seed(weighted, monkeypatch):
    pred, obs, labels = _flat(seed=41, n=400, k=30)
    weights = np.random.default_rng(2).uniform(0.5, 2.0, 400) if weighted else None
    names = ["RMSE", "KGE", "KGE[2]", "MB"]
    first = grouped_metrics(pred, obs, names, labels, "mean", point_weights=weights, **_CI)
    specs = ["median", ("quantile", 0.9), "worst", ("trimmed_mean", 0.1), "iqr", "rms", "std", "min", "max",
             ("share_within", 2.0), lambda v, w: float(np.sum(w * v ** 2))]
    for spec in specs:
        again = first.summarize(spec)
        fresh = grouped_metrics(pred, obs, names, labels, spec, point_weights=weights, **_CI)
        if callable(spec):  # two different lambdas print the same, so compare the numbers
            assert _interval_tuples(again) == _interval_tuples(fresh) and dict(again) == dict(fresh)
        else:
            _same_intervals(again, fresh)
        assert all(np.array_equal(a, b) for a, b in zip(_draws(again), _draws(first)))


def test_summarize_with_a_generator_seed_uses_the_stored_draws():
    pred, obs = _rows_data()
    first = grouped_metrics(pred, obs, ["MAE"], "rows", ci=0.9, n_boot=40, seed=np.random.default_rng(9))
    again = first.summarize("median")
    fresh = grouped_metrics(pred, obs, ["MAE"], "rows", "median", ci=0.9, n_boot=40, seed=np.random.default_rng(9))
    _same_intervals(again, fresh)


def test_a_result_without_ci_has_no_intervals_and_summarize_adds_none():
    pred, obs = _rows_data()
    result = grouped_metrics(pred, obs, ["MAE"], "rows")
    assert not result.intervals and not result.interval_settings and result._interval_options is None
    assert not result.summarize("median").intervals
    assert "interval" not in repr(result)


def test_every_draw_takes_whole_groups_with_their_scores_and_group_weights():
    pred, obs, labels = _flat(seed=43, n=300, k=25)
    weights = np.random.default_rng(3).uniform(0.5, 2.0, 300)
    seen = []

    def record(values, group_weights):
        seen.append((values.copy(), group_weights.copy()))
        return float(np.sum(values * group_weights))

    result = grouped_metrics(pred, obs, ["MB"], labels, record, point_weights=weights, ci=0.9, n_boot=30, seed=1)
    scores, gw = result.per_group["MB"], result.group_weights
    draws = _draws(result)
    assert len(seen) == 1 + 30 and len(draws) == 30
    for (values, weights_seen), idx in zip(seen[1:], draws):
        assert idx.size == scores.size and idx.min() >= 0 and idx.max() < scores.size
        np.testing.assert_array_equal(values, scores[idx])  # each value is the score of one whole group
        np.testing.assert_allclose(weights_seen, gw[idx] / gw[idx].sum(), rtol=1e-14)  # and comes with its group weight
        # the group weight of a drawn group is the mean point weight of that whole group, never of part of it
    assert not np.array_equal(draws[0], np.arange(scores.size))


def test_a_group_drawn_twice_counts_twice():
    pred, obs = _rows_data(12, 6)
    result = grouped_metrics(pred, obs, ["MAE"], "rows", "mean", ci=0.9, n_boot=200, seed=5)
    scores = result.per_group["MAE"]
    draws = _draws(result)
    assert any(np.unique(idx).size < idx.size for idx in draws)  # duplicates occur
    means = np.array([scores[idx].mean() for idx in draws])  # a duplicate adds its score twice
    expected = (np.quantile(means, 0.05), np.quantile(means, 0.95))
    iv = result.intervals["MAE"]
    np.testing.assert_allclose((iv.low, iv.high), expected, rtol=1e-12)
    weighted = np.random.default_rng(1).uniform(0.5, 2.0, (12, 6))
    weighted[:, :] = weighted[:, :1] * np.linspace(1, 3, 12)[:, None]
    res_w = grouped_metrics(pred, obs, ["MAE"], "rows", "mean", point_weights=weighted, ci=0.9, n_boot=200, seed=5)
    gw, v = res_w.group_weights, res_w.per_group["MAE"]
    means = np.array([np.sum(gw[i] * v[i]) / gw[i].sum() for i in _draws(res_w)])
    iv = res_w.intervals["MAE"]
    np.testing.assert_allclose((iv.low, iv.high), (np.quantile(means, 0.05), np.quantile(means, 0.95)), rtol=1e-12)


def _profiles_in_days(n_days=14, per_day=3, width=8, seed=51):
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    obs = rng.gamma(4.0, 2.0, (n, width)) + 1
    pred = obs * rng.uniform(0.7, 1.3, (n, 1)) + rng.normal(0, 0.8, (n, width))
    profile = np.repeat(np.arange(n), width)
    day = np.repeat(np.arange(n) // per_day, width)
    return pred.ravel(), obs.ravel(), profile, day


def test_block_labels_draw_whole_blocks_with_all_their_groups():
    pred, obs, profile, day = _profiles_in_days()
    result = grouped_metrics(pred, obs, ["RMSE"], profile, "mean", blocks=day, ci=0.9, n_boot=50, seed=2)
    draws = _draws(result)
    assert len(draws) == 50
    block_of_group = np.arange(42) // 3
    for idx in draws:
        assert idx.size % 3 == 0
        counts = np.bincount(idx, minlength=42).reshape(14, 3)
        assert (counts == counts[:, :1]).all()  # every group of a drawn block comes the same number of times
        assert counts.sum() == idx.size
    assert any(np.bincount(block_of_group[idx], minlength=14).max() > 3 for idx in draws)  # a block twice
    assert "14 whole blocks of groups" in result.interval_settings["resampling"]
    assert "Intervals: 90% percentile, 50 resamples of 14 whole blocks of groups." in repr(result)
    plain = grouped_metrics(pred, obs, ["RMSE"], profile, "mean", ci=0.9, n_boot=50, seed=2)
    assert "42 whole groups" in plain.interval_settings["resampling"]
    assert _interval_tuples(plain) != _interval_tuples(result)
    fresh = grouped_metrics(pred, obs, ["RMSE"], profile, "median", blocks=day, ci=0.9, n_boot=50, seed=2)
    _same_intervals(result.summarize("median"), fresh)


def test_blocks_none_with_ci_is_the_default_and_a_coarser_block_than_a_group_is_checked_on_kept_pairs():
    pred, obs, profile, day = _profiles_in_days()
    a = grouped_metrics(pred, obs, ["RMSE"], profile, **_CI)
    b = grouped_metrics(pred, obs, ["RMSE"], profile, blocks=None, **_CI)
    _same_intervals(a, b)
    day = day.copy()
    day[profile == 5] = 99
    day[(profile == 5) & (np.arange(day.size) % 8 == 0)] = 98
    pred2 = pred.copy()
    pred2[(profile == 5) & (np.arange(day.size) % 8 == 0)] = np.nan  # the odd label sits on a removed pair
    grouped_metrics(pred2, obs, ["RMSE"], profile, blocks=day, **_CI)  # accepted: only kept pairs count
    with pytest.raises(ValueError, match="inside one block"):
        grouped_metrics(pred, obs, ["RMSE"], profile, blocks=day, **_CI)


@pytest.mark.parametrize("blocks,text", [
    (4, "block length"),
    (np.int64(1), "block length"),
    (np.arange(10), "one block label per observation"),
    (np.array([0.0, np.nan] * 168), "must not contain"),
    (np.ones(336, dtype=bool), "must not be True/False values"),
    (np.zeros(336), "fewer than 2 distinct"),
    (np.tile(np.arange(2), 168), "inside one block"),
    ("day", "one block label per observation"),
])
def test_bad_blocks_are_refused_with_a_plain_message(blocks, text, monkeypatch):
    pred, obs, profile, _ = _profiles_in_days()
    monkeypatch.setattr(ErrorMetrics, "get_metrics", lambda *a, **k: (_ for _ in ()).throw(AssertionError("computed")))
    with pytest.raises(ValueError, match=text):
        grouped_metrics(pred, obs, ["RMSE"], profile, blocks=blocks, **_CI)


def test_blocks_that_split_a_group_name_the_group_and_the_fix():
    pred, obs, profile, day = _profiles_in_days()
    day = day.copy()
    day[(profile == 7) & (np.arange(day.size) % 2 == 0)] = 500
    with pytest.raises(ValueError, match=r"group 7 has values in more than one block.*leave blocks out"):
        grouped_metrics(pred, obs, ["RMSE"], profile, blocks=day, **_CI)


def test_bca_is_refused_for_groups_with_the_reason(monkeypatch):
    pred, obs = _rows_data()
    monkeypatch.setattr(ErrorMetrics, "get_metrics", lambda *a, **k: (_ for _ in ()).throw(AssertionError("computed")))
    with pytest.raises(ValueError, match=r"method='bca' is not available with groups.*jackknife"):
        grouped_metrics(pred, obs, ["RMSE"], "rows", method="bca", **_CI)
    monkeypatch.undo()
    assert grouped_metrics(pred, obs, ["RMSE"], "rows", method="percentile", **_CI).interval_settings["method"] == "percentile"


@pytest.mark.parametrize("extra,text", [
    (dict(n_boot=50), "n_boot needs ci"),
    (dict(blocks=None), "blocks needs ci"),
    (dict(seed=1), "seed needs ci"),
    (dict(method="percentile"), "method needs ci"),
    (dict(n_boot=5, seed=1), "n_boot and seed need ci"),
    (dict(ci=None, seed=1), "seed needs ci"),
])
def test_interval_arguments_without_ci_are_refused_as_get_metrics_does(extra, text, monkeypatch):
    pred, obs = _rows_data(12, 5)
    monkeypatch.setattr(ErrorMetrics, "get_metrics", lambda *a, **k: (_ for _ in ()).throw(AssertionError("computed")))
    with pytest.raises(ValueError, match=text):
        grouped_metrics(pred, obs, ["MAE"], "rows", **extra)
    monkeypatch.undo()
    with pytest.raises(ValueError, match=text):  # the same words as ErrorMetrics.get_metrics
        ErrorMetrics(pred.ravel(), obs.ravel()).get_metrics(["MAE"], **extra)


@pytest.mark.parametrize("kwargs,text", [
    (dict(ci=1.5), "ci must be"),
    (dict(ci=0), "ci must be"),
    (dict(ci="0.9"), "ci must be"),
    (dict(ci=0.9, n_boot=0), "n_boot must be"),
    (dict(ci=0.9, n_boot=2.5), "n_boot must be"),
    (dict(ci=0.9, seed=-1), "seed must be"),
    (dict(ci=0.9, seed=1.5), "seed must be"),
    (dict(ci=0.9, method="boot"), "method must be"),
])
def test_bad_interval_arguments_raise_the_get_metrics_errors(kwargs, text, monkeypatch):
    pred, obs = _rows_data(12, 5)
    monkeypatch.setattr(ErrorMetrics, "get_metrics", lambda *a, **k: (_ for _ in ()).throw(AssertionError("computed")))
    with pytest.raises(ValueError, match=text):
        grouped_metrics(pred, obs, ["MAE"], "rows", **kwargs)


def test_the_intervals_are_keyed_like_get_metrics():
    pred, obs = _rows_data(20, 40)
    names = ["RMSE", "KGE", "KGE[2]", "PeakTiming", "MB"]
    grouped = _quiet(grouped_metrics, pred, obs, names, "rows", "mean", ci=0.9, n_boot=20, seed=0)
    plain = _quiet(ErrorMetrics(pred.ravel(), obs.ravel()).get_metrics, names, ci=0.9, n_boot=20, seed=0)
    assert set(grouped.intervals) == set(plain.intervals)
    assert "PeakTiming[1]" not in grouped.intervals  # the count of peaks gets none
    assert {"KGE[0]", "KGE[1]", "KGE[2]", "KGE[3]", "RMSE", "MB"} <= set(grouped.intervals)
    assert all(isinstance(iv, type(plain.intervals["RMSE"])) for iv in grouped.intervals.values())


def test_the_printout_has_the_interval_column_and_the_footer_of_get_metrics():
    pred, obs = _rows_data(20, 40)
    names = ["RMSE", "KGE", "PeakTiming"]
    grouped = _quiet(grouped_metrics, pred, obs, names, "rows", ("quantile", 0.9), ci=0.95, n_boot=30, seed=0)
    text = repr(grouped)
    lines = text.split("\n")
    assert lines[0].split()[:3] == ["metric", "value", "interval"]
    rmse = next(line for line in lines if line.startswith("RMSE"))
    iv = grouped.intervals["RMSE"]
    assert f"[{iv.low:.2f}, {iv.high:.2f}]" in rmse
    assert "summary: (\"quantile\", 0.9) across 20 groups" in lines
    assert ("Intervals: 95% percentile, 30 resamples of 20 whole groups. Bootstrap intervals show sampling spread "
            "only, not model or data error.") in lines
    assert text.index("summary:") < text.index("Intervals:")
    count_row = next(line for line in lines if line.strip().startswith("peaks used"))
    assert "[" not in count_row  # a count has no interval, as in get_metrics
    plain = _quiet(ErrorMetrics(pred.ravel(), obs.ravel()).get_metrics, names, ci=0.95, n_boot=30, seed=0)
    assert lines[0].split() == repr(plain).split("\n")[0].split()  # the same header
    assert repr(plain).split("\n")[-1].startswith("Intervals: 95% percentile, 30 resamples of single pairs.")
    html = grouped._repr_html_()
    assert "<th style='text-align:right'>interval</th>" in html and "Intervals: 95% percentile" in html
    assert "[" + f"{iv.low:.2f}" in html


def test_fewer_than_10_groups_give_nan_intervals_and_a_note():
    pred, obs = _rows_data(9, 6)
    result = grouped_metrics(pred, obs, ["MAE", "KGE"], "rows", **_CI)
    assert result._interval_options["rng_state"] is None  # nothing was drawn
    assert all(np.isnan(iv.low) and np.isnan(iv.high) and iv.n_undefined == 0 for iv in result.intervals.values())
    assert set(result.intervals) == {"MAE", "KGE[0]", "KGE[1]", "KGE[2]", "KGE[3]"}
    assert result.interval_notes == ("Resampling needs at least 10 groups and there are 9. No interval is given.",)
    assert "Intervals: none. The resampling check needs at least 10 groups." in repr(result)
    assert np.isnan(result.summarize("median").intervals["MAE"].low)
    ten = grouped_metrics(*_rows_data(10, 6), ["MAE"], "rows", **_CI)
    assert ten._interval_options["rng_state"] is not None and np.isfinite(ten.intervals["MAE"].low)


def test_groups_left_out_are_named_in_a_note():
    pred, obs = _rows_data(14, 6)
    pred[3, :] = np.nan
    with pytest.warns(MetricWarning, match="1 of 14 groups have no pair"):
        result = grouped_metrics(pred, obs, ["MAE"], "rows", **_CI)
    assert any("1 of 14 groups had no pair with finite values and were left out. The intervals use the 13 groups"
               in note for note in result.interval_notes)
    assert "resamples of 13 whole groups" in repr(result)


def _one_finite_group(n_groups=12):
    """Group 0 has 6 points, every other group one point, so R is finite in group 0 only."""
    rng = np.random.default_rng(81)
    labels = np.concatenate([np.zeros(6, dtype=int), np.arange(1, n_groups)])
    obs = rng.gamma(4.0, 2.0, labels.size) + 1
    return obs + rng.normal(0, 1, labels.size), obs, labels


def test_nan_group_scores_are_left_out_in_every_draw_and_a_draw_without_a_finite_group_is_undefined():
    pred, obs, labels = _one_finite_group()
    result = _quiet(grouped_metrics, pred, obs, ["R"], labels, "mean", ci=0.9, n_boot=300, seed=8)
    scores = result.per_group["R"]
    assert np.isfinite(scores[0]) and np.isnan(scores[1:]).all()
    missing = sum(1 for idx in _draws(result) if 0 not in idx)
    assert 0 < missing < 300
    assert result.intervals["R"].n_undefined == missing
    assert f"Undefined in {missing} of 300 resamples: R." in " ".join(result.interval_notes)
    iv = result.intervals["R"]
    assert iv.low == iv.high == scores[0]  # every defined draw is the one finite group
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result.summarize("median")
    assert any("More than 10% of the resamples are undefined for R" in str(w.message) for w in record)


def test_a_mix_of_nan_and_finite_groups_matches_a_hand_computation():
    pred, obs, labels = _flat(seed=61, n=400, k=20)
    pred = pred.copy()
    pred[np.isin(labels, [2, 5, 11])] = np.nan  # three groups have no pair left
    keep7 = np.flatnonzero(labels == 7)
    pred[keep7[1:]] = np.nan  # one pair left in group 7: R is NaN there
    result = _quiet(grouped_metrics, pred, obs, ["R"], labels, "mean", ci=0.9, n_boot=120, seed=4)
    scores = result.per_group["R"]
    assert np.isnan(scores).sum() == 1 and scores.size == 17
    means = np.array([np.nanmean(scores[idx]) if np.isfinite(scores[idx]).any() else np.nan for idx in _draws(result)])
    iv = result.intervals["R"]
    assert iv.n_undefined == int(np.isnan(means).sum()) == 0
    np.testing.assert_allclose((iv.low, iv.high), (np.quantile(means, 0.05), np.quantile(means, 0.95)), rtol=1e-12)


def test_all_groups_nan_gives_nan_intervals_with_the_get_metrics_note():
    pred, obs = _rows_data(12, 5)
    result = _quiet(grouped_metrics, pred[:, :1], obs[:, :1], ["R"], "rows", **_CI)  # one point per group: R is NaN
    iv = result.intervals["R"]
    assert np.isnan(result["R"]) and np.isnan(iv.low) and np.isnan(iv.high)
    assert "R is undefined for the full data, so it has no interval." in result.interval_notes


def test_equal_point_weights_give_the_intervals_of_no_weights_bit_for_bit():
    pred, obs, labels = _flat(seed=71, n=300, k=20)
    names = ["RMSE", "KGE", "MB"]
    plain = grouped_metrics(pred, obs, names, labels, "median", **_CI)
    for value in (1.0, 3.7):
        equal = grouped_metrics(pred, obs, names, labels, "median", point_weights=np.full(300, value), **_CI)
        _same_intervals(plain, equal)
        assert all(np.array_equal(a, b) for a, b in zip(_draws(plain), _draws(equal)))


def test_a_different_weight_per_group_changes_the_intervals():
    pred, obs, labels = _flat(seed=72, n=300, k=20)
    weights = (1.0 + labels).astype(float)
    plain = grouped_metrics(pred, obs, ["MAE"], labels, "mean", **_CI)
    weighted = grouped_metrics(pred, obs, ["MAE"], labels, "mean", point_weights=weights, **_CI)
    assert _interval_tuples(plain) != _interval_tuples(weighted)


def test_the_too_many_undefined_warning_points_at_the_callers_line():
    pred, obs, labels = _one_finite_group()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = grouped_metrics(pred, obs, ["R"], labels, "mean", ci=0.9, n_boot=100, seed=8)
        result.summarize("median")
    texts = [w for w in record if "More than 10%" in str(w.message)]
    assert len(texts) == 2 and {w.filename for w in texts} == {__file__}


def test_a_result_with_intervals_survives_copy_and_pickle():
    pred, obs = _rows_data()
    result = grouped_metrics(pred, obs, ["RMSE", "KGE"], "rows", **_CI)
    for clone in (copy.copy(result), copy.deepcopy(result), pickle.loads(pickle.dumps(result))):
        assert dict(clone) == dict(result) and repr(clone) == repr(result)
        assert _interval_tuples(clone) == _interval_tuples(result)
        _same_intervals(clone.summarize("median"), result.summarize("median"))


@pytest.mark.parametrize("kind", ["array", "pandas", "xarray"])
def test_intervals_are_the_same_for_every_input_type(kind):
    pred, obs = _rows_data(16, 6)
    labels = np.repeat(np.arange(16), 6)
    reference = grouped_metrics(pred, obs, ["RMSE", "KGE"], "rows", **_CI)
    if kind == "pandas":
        pd = pytest.importorskip("pandas")
        got = grouped_metrics(pd.DataFrame(pred), pd.DataFrame(obs), ["RMSE", "KGE"], "rows", **_CI)
    elif kind == "xarray":
        xr = pytest.importorskip("xarray")
        got = grouped_metrics(xr.DataArray(pred, dims=("g", "t")), xr.DataArray(obs, dims=("g", "t")),
                              ["RMSE", "KGE"], labels.reshape(16, 6), **_CI)
    else:
        got = grouped_metrics(pred.ravel(), obs.ravel(), ["RMSE", "KGE"], labels, **_CI)
    _same_intervals(reference, got)


@pytest.mark.parametrize("summary,truth", [("mean", 0.0), ("median", 0.0), (("quantile", 0.9), 1.2816 * math.sqrt(1.2))])
def test_the_intervals_cover_a_known_population_value_about_as_often_as_asked(summary, truth):
    """Group scores are N(0, 1.2): MB of 5 points with obs 0, a group mean N(0, 1) and noise N(0, 1)."""
    rng = np.random.default_rng(20261211)
    hits, runs, n_groups = 0, 120, 60
    for _ in range(runs):
        centre = rng.normal(0.0, 1.0, (n_groups, 1))
        pred = centre + rng.normal(0.0, 1.0, (n_groups, 5))
        result = grouped_metrics(pred, np.zeros_like(pred), ["MB"], "rows", summary, ci=0.9, n_boot=200,
                                 seed=int(rng.integers(0, 2 ** 31)))
        iv = result.intervals["MB"]
        hits += iv.low <= truth <= iv.high
    assert 0.74 <= hits / runs <= 0.99, hits / runs


def test_the_result_stores_no_draws_so_its_size_does_not_grow_with_n_boot():
    pred, obs = _rows_data(40, 6)
    small = grouped_metrics(pred, obs, ["RMSE", "KGE"], "rows", ci=0.9, n_boot=200, seed=1)
    large = grouped_metrics(pred, obs, ["RMSE", "KGE"], "rows", ci=0.9, n_boot=2000, seed=1)
    assert not hasattr(large, "draw_indices")
    sizes = [len(pickle.dumps(r)) for r in (small, large)]
    assert abs(sizes[1] - sizes[0]) < 200, sizes
    assert all(not isinstance(v, np.ndarray) or v.size <= 40 * 4 for v in vars(large).values())


def test_summarize_makes_the_draws_again_without_touching_a_generator_seed():
    pred, obs = _rows_data(30, 6)
    gen = np.random.default_rng(12)
    first = grouped_metrics(pred, obs, ["RMSE", "KGE"], "rows", ci=0.9, n_boot=80, seed=gen)
    after_call = copy.deepcopy(gen.bit_generator.state)
    assert after_call != np.random.default_rng(12).bit_generator.state  # the call advanced it, as get_metrics does
    again = first.summarize("median")
    assert gen.bit_generator.state == after_call  # summarize leaves it alone
    first.summarize("mean")
    assert gen.bit_generator.state == after_call
    fresh = grouped_metrics(pred, obs, ["RMSE", "KGE"], "rows", "median", ci=0.9, n_boot=80, seed=np.random.default_rng(12))
    _same_intervals(again, fresh)
    same = first.summarize("mean")
    _same_intervals(same, first)  # the same summary again gives the same intervals
    assert first._interval_options["seed"] is None  # no reference to the user's Generator is kept


def test_a_result_made_without_a_seed_summarizes_with_its_own_draws():
    pred, obs = _rows_data(30, 6)
    first = grouped_metrics(pred, obs, ["RMSE"], "rows", "mean", ci=0.9, n_boot=50)
    _same_intervals(first.summarize("mean"), first)
    assert _interval_tuples(first.summarize("mean")) != _interval_tuples(
        grouped_metrics(pred, obs, ["RMSE"], "rows", "mean", ci=0.9, n_boot=50))


@pytest.mark.parametrize("bit_generator", ["PCG64", "MT19937", "Philox", "SFC64"])
def test_any_generator_type_is_replayed_exactly(bit_generator):
    pred, obs = _rows_data(30, 6)
    make = lambda: np.random.Generator(getattr(np.random, bit_generator)(3))  # noqa: E731
    first = grouped_metrics(pred, obs, ["RMSE"], "rows", "mean", ci=0.9, n_boot=40, seed=make())
    fresh = grouped_metrics(pred, obs, ["RMSE"], "rows", "median", ci=0.9, n_boot=40, seed=make())
    _same_intervals(first.summarize("median"), fresh)


class _SubclassedPCG64(np.random.PCG64):
    """A bit generator that differs from PCG64 by its class only."""


def test_a_bit_generator_subclass_is_replayed_exactly():
    pred, obs = _rows_data(30, 6)
    make = lambda: np.random.Generator(_SubclassedPCG64(3))  # noqa: E731
    gen = make()
    first = grouped_metrics(pred, obs, ["RMSE"], "rows", "mean", ci=0.9, n_boot=40, seed=gen)
    fresh = grouped_metrics(pred, obs, ["RMSE"], "rows", "median", ci=0.9, n_boot=40, seed=make())
    again = first.summarize("median")
    _same_intervals(again, fresh)
    assert first._interval_options["rng_state"][1] is _SubclassedPCG64
    assert len(pickle.dumps(first._interval_options["rng_state"])) < 1000
    assert first._interval_options["seed"] is None
    assert gen.bit_generator.state != _SubclassedPCG64(3).state  # the user's Generator was advanced by the call only
    after = copy.deepcopy(gen.bit_generator.state)
    first.summarize("mean")
    assert gen.bit_generator.state == after
    _same_intervals(pickle.loads(pickle.dumps(first)).summarize("median"), fresh)


class _NeedsAnArgument(np.random.PCG64):
    def __init__(self, seed):
        super().__init__(seed)


def test_a_bit_generator_that_cannot_be_copied_works_once_and_summarize_says_why():
    pred, obs = _rows_data(30, 6)
    first = grouped_metrics(pred, obs, ["RMSE"], "rows", "mean", ci=0.9, n_boot=40,
                            seed=np.random.Generator(_NeedsAnArgument(3)))
    assert np.isfinite(first.intervals["RMSE"].low)
    with pytest.raises(ValueError, match="cannot be made again"):
        first.summarize("median")
    assert not grouped_metrics(pred, obs, ["RMSE"], "rows", "mean").summarize("median").intervals  # without ci: fine


def test_true_false_labels_are_refused_with_a_message_that_names_them():
    obs = np.arange(12.0)
    with pytest.raises(ValueError, match="blocks labels must not be True/False values"):
        ErrorMetrics(obs + 1, obs).get_metrics(["MAE"], ci=0.9, blocks=np.array([True, False] * 6))


@pytest.mark.filterwarnings("ignore::error_metrics.MetricWarning")
@pytest.mark.parametrize("summary", ["mean", "worst", "best", ("share_within", 1.5), "std", "rms"])
def test_the_count_of_a_tuple_metric_has_no_perfect_value_in_the_printout(summary):
    rng = np.random.default_rng(1)
    obs = rng.gamma(2, 1, (12, 48))
    pred = obs + rng.normal(0, 0.2, obs.shape)
    result = grouped_metrics(pred, obs, ["PeakTiming"], groups="rows", summary=summary)
    assert result._perfect_cell_at("PeakTiming", 1) == ""


# ---- blocks labels must have the index of the observations --------------------------------------------

def _labelled_block_data():
    pd = pytest.importorskip("pandas")
    pred, obs = _curves(20, 6, seed=31)
    index = pd.date_range("2024-01-01", periods=obs.size, freq="h")
    groups = np.repeat(np.arange(20), 6)
    blocks = np.repeat(np.arange(10), 12)  # two groups in every block
    return pd, pd.Series(pred.ravel(), index=index), pd.Series(obs.ravel(), index=index), groups, blocks


def _block_call(pred, obs, groups, blocks):
    result = _quiet(grouped_metrics, pred, obs, ["MAE", "RMSE"], groups, "mean", ci=0.9, n_boot=60, seed=3, blocks=blocks)
    return {k: (iv.low, iv.high, iv.n_undefined) for k, iv in result.intervals.items()}


def test_grouped_blocks_series_with_the_index_of_the_observations_is_accepted():
    pd, pred, obs, groups, blocks = _labelled_block_data()
    same = _block_call(pred, obs, groups, pd.Series(blocks, index=obs.index))
    assert same == _block_call(pred.to_numpy(), obs.to_numpy(), groups, blocks)


def test_grouped_blocks_series_in_another_order_is_refused():
    pd, pred, obs, groups, blocks = _labelled_block_data()
    with pytest.raises(ValueError, match="indexes of the observations and blocks differ"):
        _block_call(pred, obs, groups, pd.Series(blocks, index=obs.index).iloc[::-1])


def test_grouped_blocks_series_with_another_index_is_refused_and_the_message_names_to_numpy():
    pd, pred, obs, groups, blocks = _labelled_block_data()
    with pytest.raises(ValueError, match=r"blocks\.reindex\(obs\.index\), or, to pair by position, pass blocks\.to_numpy\(\)"):
        _block_call(pred, obs, groups, pd.Series(blocks))
    assert (_block_call(pred, obs, groups, pd.Series(blocks).to_numpy())
            == _block_call(pred.to_numpy(), obs.to_numpy(), groups, blocks))


@pytest.mark.parametrize("make", [list, np.asarray, lambda labels: None], ids=["list", "ndarray", "None"])
def test_grouped_blocks_without_an_index_are_unchanged_for_labelled_observations(make):
    pd, pred, obs, groups, blocks = _labelled_block_data()
    labels = make(blocks)
    assert (_block_call(pred, obs, groups, labels)
            == _block_call(pred.to_numpy(), obs.to_numpy(), groups, labels))


def test_grouped_integer_blocks_still_raise_for_labelled_observations():
    pd, pred, obs, groups, blocks = _labelled_block_data()
    with pytest.raises(ValueError, match="block length for single points"):
        _block_call(pred, obs, groups, 5)


def test_groups_message_names_to_numpy_too():
    pd, pred, obs, groups, blocks = _labelled_block_data()
    with pytest.raises(ValueError, match=r"groups\.reindex\(obs\.index\), or, to pair by position, pass groups\.to_numpy\(\)"):
        grouped_metrics(pred, obs, ["MAE"], pd.Series(groups))
