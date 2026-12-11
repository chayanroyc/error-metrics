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
@pytest.mark.parametrize("metrics", [["STD"], ["MAE", "IQR"], ["PeakTiming"]])
def test_summaries_that_need_a_perfect_value_refuse_a_metric_without_one(summary, metrics, monkeypatch):
    monkeypatch.setattr(ErrorMetrics, "get_metrics", lambda *a, **k: (_ for _ in ()).throw(AssertionError("computed")))
    pred, obs = _curves(3, 4)
    with pytest.raises(ValueError, match="needs a perfect value"):
        grouped_metrics(pred, obs, metrics, "rows", summary)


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
    (dict(groups=np.ones(12, dtype=bool)), "groups must be"),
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
    pred[500] = -0.0                      # mean bias -0.0 - 0.0 = -0.0, and the fit is not perfect
    obs[500] = [-1.0] * 5 + [1.0] * 5
    pred[501], obs[501] = -0.0, 0.0       # a perfect fit: ErrorMetrics returns +0.0
    pred[502], obs[502] = obs[502], obs[502].copy()
    for weights in (None, rng.lognormal(0, 1, obs.shape)):
        fast, _, _, scored = _scored(monkeypatch, True, pred, obs, FAST_BASES, "rows", point_weights=weights)
        ref, _, _, _ = _scored(monkeypatch, False, pred, obs, FAST_BASES, "rows", point_weights=weights)
        _same_result(fast, ref)
        assert scored >= 990
    plain, _, _, _ = _scored(monkeypatch, True, pred, obs, ["MB"], "rows")
    assert np.signbit(plain.per_group["MB"][500]) and not np.signbit(plain.per_group["MB"][501])
