"""The shared weighted helpers of ErrorMetrics, checked on their own.

Metrics that use a helper are switched to weighted=True in later steps; until then the registry-driven
checks do not reach the helper. Each helper is checked here against the repeated-rows definition: integer
weights give the value that the unweighted helper gives on every pair repeated that many times. A second
group checks the weighted zero-mean and undefined-cause tests, the constant-data rule, and the overflow
guards with weights, against exact Fraction values.
"""
import math
import warnings
from decimal import Decimal, getcontext
from fractions import Fraction

import numpy as np
import pytest

from error_metrics import ErrorMetrics
from error_metrics._helpers import _Undefined, _signed_sum_is_zero, _sum_is_zero, _sum_overflows


def _data(kind, n=30, seed=3):
    """(pred, obs, counts): continuous data of one kind and integer weights 0..4 (at least one positive)."""
    rng = np.random.default_rng(seed)
    obs = rng.gamma(4, 1.5, n) + 0.5
    pred = obs * np.exp(rng.normal(0, 0.3, n)) + rng.normal(0, 0.2, n)
    if kind == "nonnegative":
        pred = np.abs(pred)
    elif kind == "zeros":
        obs[[2, 9, 11]] = 0.0
        pred[[4, 9]] = 0.0
        pred = np.abs(pred)
    elif kind == "signed":
        obs = obs - obs.mean() * 0.8
        pred = pred - pred.mean() * 0.8
    counts = (np.arange(n) * 7 + 2) % 5
    counts[0] = 2
    return pred, obs, counts


KINDS = ("positive", "nonnegative", "zeros", "signed")

HELPERS = {
    "_obs_var": lambda em: em._obs_var,
    "_pred_var": lambda em: em._pred_var,
    "_obs_std": lambda em: em._obs_std,
    "_pred_std": lambda em: em._pred_std,
    "_residual_mean": lambda em: em._residual_mean,
    "_residual_std": lambda em: em._residual_std,
    "_pearson_r": lambda em: em._pearson_r,
    "_linreg": lambda em: em._linreg,
    "_skill_vs_mean_baseline": lambda em: em._skill_vs_mean_baseline(),
    "_squared_error_ratio": lambda em: em._squared_error_ratio(),
    "_concordance(False)": lambda em: em._concordance(False),
    "_concordance(True)": lambda em: em._concordance(True),
    "_explained_variance_ratio": lambda em: em._explained_variance_ratio(),
    "_kge_distance": lambda em: em._kge_distance(),
    "_origin_regression_scores": lambda em: em._origin_regression_scores()[0],
    "_mean_absolute_error_value": lambda em: em._mean_absolute_error_value(),
    "_mean_percentage_error": lambda em: em._mean_percentage_error(100),
    "_mean_absolute_percentage_error": lambda em: em._mean_absolute_percentage_error(100),
    "_mean_fractional_absolute_error(reject, as_zero)": lambda em: em._mean_fractional_absolute_error("reject", "as_zero"),
    "_mean_fractional_absolute_error(allow, skip)": lambda em: em._mean_fractional_absolute_error("allow", "skip"),
    "_geometric_mean_absolute_error": lambda em: em._geometric_mean_absolute_error(),
    "_over_obs_mean": lambda em: em._over_obs_mean(1.5),
    "_bias_over_obs_mean(CRM)": lambda em: em._bias_over_obs_mean(1, True),
    "_bias_over_obs_mean(MBD)": lambda em: em._bias_over_obs_mean(100, False),
    "_mean_bias_factor_value": lambda em: em._mean_bias_factor_value(),
    "_nmbf_value": lambda em: em._nmbf_value(),
    "_ratio_share(0.5, 2)": lambda em: em._ratio_share(0.5, 2.0),
    "_ols_fit_of_pred_on_obs": lambda em: em._ols_fit_of_pred_on_obs(),
}


def _evaluate(function, pred, obs, w=None, repeat=None):
    """The helper's value as a flat float array, or the text of the _Undefined it raises."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with np.errstate(all="ignore"):
            try:
                value = function(ErrorMetrics(pred, obs, point_weights=w))
            except _Undefined as exc:
                return str(exc)
    if repeat is not None and isinstance(value, np.ndarray):
        value = np.repeat(value, repeat)  # a per-pair result is repeated like the pairs
    flat = []

    def walk(x):
        if isinstance(x, (tuple, list)):
            for item in x:
                walk(item)
        else:
            flat.extend(np.asarray(x, dtype=float).ravel())
    walk(value)
    return np.array(flat)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", sorted(HELPERS))
def test_helper_with_integer_weights_equals_repeated_rows(name, kind):
    pred, obs, counts = _data(kind)
    function = HELPERS[name]
    weighted = _evaluate(function, pred, obs, counts, repeat=counts[counts > 0])  # zero-weight pairs are dropped
    repeated = _evaluate(function, np.repeat(pred, counts), np.repeat(obs, counts))
    if isinstance(repeated, str) or isinstance(weighted, str):
        assert isinstance(repeated, str) and isinstance(weighted, str), (name, kind, weighted, repeated)
        assert weighted == repeated
        return
    assert weighted.shape == repeated.shape
    assert (np.isnan(weighted) == np.isnan(repeated)).all(), (name, kind, weighted, repeated)
    finite = np.isfinite(repeated)
    assert np.allclose(weighted[finite], repeated[finite], rtol=1e-9, atol=1e-12), (name, kind, weighted, repeated)


def test_the_helper_check_covers_defined_values():
    """Guard: most helper and kind combinations give numbers, so the comparison above is not all NaN or all errors."""
    defined = 0
    for kind in KINDS:
        pred, obs, counts = _data(kind)
        for function in HELPERS.values():
            value = _evaluate(function, np.repeat(pred, counts), np.repeat(obs, counts))
            defined += (not isinstance(value, str)) and bool(np.isfinite(value).any())
    assert defined >= 0.8 * len(HELPERS) * len(KINDS)


# ---- exact values ----

def _fraction_mean(values, weights):
    total = sum(weights, Fraction(0))
    return sum((Fraction(w) * Fraction(v) for w, v in zip(weights, values)), Fraction(0)) / total


def test_weights_unequal_but_data_constant_give_exact_zero_variance():
    obs = np.array([2.0, 2.0, 2.0, 2.0, 2.0])
    pred = np.array([2.5, 2.5, 2.5, 2.5, 2.5])
    em = ErrorMetrics(pred, obs, point_weights=[1, 3, 5, 7, 11])
    assert em.obs_mean == 2.0 and em.pred_mean == 2.5
    assert em._obs_var == 0.0 and em._pred_var == 0.0
    assert em._residual_mean == 0.5 and em._residual_std == 0.0


def test_zero_mean_test_uses_the_weighted_sums():
    """A mean that is 0 only with the weights, and a mean that is 0 only without them."""
    obs = np.array([1.0, -1.0, 3.0])
    pred = np.array([1.5, 1.0, 2.0])
    em = ErrorMetrics(pred, obs, point_weights=[2, 5, 1])  # 2 - 5 + 3 = 0
    assert em._obs_mean_is_zero and not em._pred_mean_is_zero
    assert not ErrorMetrics(pred, obs)._obs_mean_is_zero
    assert "the observation mean is 0" in em._undefined_causes()
    assert "the observation mean is 0" not in ErrorMetrics(pred, obs)._undefined_causes()
    other = ErrorMetrics([1.0, 2.0, 3.0], [1.0, -1.0, 0.0], point_weights=[1, 2, 1])
    assert not other._obs_mean_is_zero
    assert ErrorMetrics([1.0, 2.0, 3.0], [1.0, -1.0, 0.0])._obs_mean_is_zero
    for abbr in ("MBD", "CRM", "RMSD", "MAD", "SD"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            value = em.get_metrics([abbr])[abbr]
        assert np.isnan(value), abbr
        assert any("mean is 0" in str(w.message) for w in caught), abbr
        assert np.isfinite(ErrorMetrics(pred, obs).get_metrics([abbr])[abbr]), abbr


def test_zero_mean_helpers_take_weights_and_default_to_the_plain_test():
    values = np.array([1.0, -1.0, 3.0])
    w = np.array([2.0, 5.0, 1.0]) / 8
    assert _signed_sum_is_zero(values, w) and not _signed_sum_is_zero(values)
    assert _sum_is_zero(values, w) and not _sum_is_zero(values)
    assert not _sum_overflows([1e308, 1e308], [0.5, 0.5])
    assert _sum_overflows([1e308, 1e308])


def test_a_weighted_mean_does_not_overflow_where_the_plain_sum_does():
    pred = np.array([1e308, 1e308, 1.0, 2.0])
    obs = np.array([1.0, 2.0, 3.0, 1e308])
    counts = [3, 1, 2, 2]
    em = ErrorMetrics(pred, obs, point_weights=counts)
    expected = float(_fraction_mean([Fraction(p) - Fraction(o) for p, o in zip(pred, obs)], counts))
    assert em.get_metrics(["MB"])["MB"] == pytest.approx(expected, rel=1e-15)
    assert em.get_metrics(["MBF"])["MBF"] == pytest.approx(
        float(_fraction_mean(pred, counts) / _fraction_mean(obs, counts)), rel=1e-15)


def _exact_root_of_weighted_mean_square(diffs, counts):
    getcontext().prec = 60
    mean = sum(Fraction(c) * Fraction(d) ** 2 for c, d in zip(counts, diffs)) / sum(counts)
    return float(Decimal(mean.numerator).sqrt() / Decimal(mean.denominator).sqrt())


def test_the_overflow_retry_gives_the_exact_weighted_value():
    """Squares of 1e200 overflow; the retry on data divided by a power of two must give the weighted RMSE."""
    pred = np.array([1e200, 3e200, 2e200, 5e199, 4e200])
    obs = np.array([0.0, 1e200, 1e200, 2e199, 0.0])
    counts = [3, 1, 2, 2, 1]
    em = ErrorMetrics(pred, obs, point_weights=counts)
    expected = _exact_root_of_weighted_mean_square([Fraction(p) - Fraction(o) for p, o in zip(pred, obs)], counts)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        value = em.get_metrics(["RMSE"])["RMSE"]
    assert math.isfinite(value) and value == pytest.approx(expected, rel=1e-13)
    repeated = ErrorMetrics(np.repeat(pred, counts), np.repeat(obs, counts)).get_metrics(["RMSE"])["RMSE"]
    assert value == pytest.approx(repeated, rel=1e-12)


def test_weighted_values_near_the_float_range_are_the_true_finite_values():
    """With weights a sum is a weighted mean and cannot overflow, so these are finite and equal to the exact value.

    The sums of the same pairs repeated as rows do overflow (the unweighted value is NaN for several of these
    metrics), so this is the one place where weighted and repeated-rows values differ by design.
    """
    pred = np.array([1.5e308, 1.5e308, 1e-300, 1.0])
    obs = np.array([1.4e308, 1.6e308, 2e-300, 1.0])
    counts = [1, 1, 2, 1]
    em = ErrorMetrics(pred, obs, point_weights=counts)
    p, o = [Fraction(float(x)) for x in pred], [Fraction(float(x)) for x in obs]
    mean = lambda values: _fraction_mean(values, counts)  # noqa: E731
    scale = float(max(np.abs(pred).max(), np.abs(obs).max()))
    eps = np.finfo(float).eps
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = em.get_metrics(["MB", "MAE", "MBF", "MAD", "CRM", "NMBF", "FBCH", "MBD", "NMAEp"])
    d = [x - y for x, y in zip(p, o)]
    # Ratios of the two means (or a mean over a mean): relative error of a few eps. A difference of two means
    # of size 1e308 is exact only to the rounding of those means, so it is compared to a few eps of the scale.
    assert got["MAE"] == pytest.approx(float(mean([abs(x) for x in d])), rel=1e-14)
    assert got["MBF"] == pytest.approx(float(mean(p) / mean(o)), rel=1e-14)
    assert got["MAD"] == pytest.approx(float(100 * mean([abs(x) for x in d]) / mean(o)), rel=1e-14)
    # NMAEp tests the sum of the observations for overflow; with weights that sum is a mean, and the retry is refused
    # here (the value 1e-300 would underflow when the data are divided), so a test with the plain sum would give NaN.
    assert got["NMAEp"] == pytest.approx(float(mean([abs(x) for x in d]) / abs(mean(o))), rel=1e-14)
    assert abs(got["MB"] - float(mean(d))) <= 8 * eps * scale
    assert abs(got["CRM"] - float((mean(p) - mean(o)) / mean(o))) <= 8 * eps
    assert abs(got["MBD"] - float(100 * mean(d) / mean(o))) <= 800 * eps
    assert abs(got["FBCH"] + got["CRM"]) <= 8 * eps  # FBCH is the same difference over half the sum of the means
    assert abs(got["NMBF"]) <= 8 * eps
    assert all(np.isfinite(v) for v in got.values())


def test_the_weighted_mean_of_ratios_does_not_overflow_where_the_plain_one_does():
    """MNB: each ratio is about 1.5e308, so the unweighted sum of two overflows; the weighted mean does not."""
    pred = np.array([1.5e8, 1.5e8, 1.0])
    obs = np.array([1e-300, 1e-300, 1.0])
    counts = [9, 9, 2]
    value = ErrorMetrics(pred, obs, point_weights=counts).get_metrics(["MNB"])["MNB"]
    ratios = [(Fraction(float(x)) - Fraction(float(y))) / Fraction(float(y)) for x, y in zip(pred, obs)]
    assert np.isfinite(value)
    assert value == pytest.approx(float(_fraction_mean(ratios, counts)), rel=1e-14)


def test_weighted_pearson_r_with_standard_deviations_near_1e_162():
    """Weighted r stays defined down to the smallest standard deviation a float variance can give.

    A variance below about 5e-324 underflows to 0, so the smallest nonzero standard deviation is about 2.2e-162
    and the product of two of them is about 4.9e-324, still above 0. The weighted r divides the covariance by
    each standard deviation in turn, so it never forms that product. Because the product cannot reach 0, this
    test also passes for the earlier form (pred_std * obs_std > 0); it records the range, it does not fail on
    a regression of that form. From a standard deviation of 1e-150 up, where the squares keep their digits,
    the value is the scale-free one. At the smallest standard deviations it is defined (finite) whenever both
    standard deviations are above 0, and NaN otherwise.
    """
    rng = np.random.default_rng(1)
    base_obs = rng.normal(0, 1, 30)
    base_pred = 0.8 * base_obs + rng.normal(0, 0.5, 30)
    counts = np.array([1, 2, 3, 4, 5, 6] * 5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        true_r = ErrorMetrics(base_pred, base_obs, point_weights=counts)._pearson_r
        for scale in (1e-150, 1e-155):
            em = ErrorMetrics(base_pred * scale, base_obs * scale, point_weights=counts)
            assert em._pearson_r == pytest.approx(true_r, rel=1e-6), scale
        smallest = np.inf
        for scale in (1e-158, 1e-160, 5e-161, 1e-161, 5e-162, 3e-162, 2.5e-162, 2e-162, 1e-162):
            em = ErrorMetrics(base_pred * scale, base_obs * scale, point_weights=counts)
            value = em._pearson_r
            if em._pred_std > 0 and em._obs_std > 0:
                assert np.isfinite(value), (scale, value)
                smallest = min(smallest, em._pred_std, em._obs_std)
            else:
                assert np.isnan(value), (scale, value)
        assert smallest < 1e-160, "no scale reached a standard deviation near 1e-162"
