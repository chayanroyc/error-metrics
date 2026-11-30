"""Tests for the edge-case rule applied to every registered metric.

1. A perfect forecast returns the metric's best value (with a MetricWarning when
   the formula itself does not give it).
2. A non-perfect forecast with a nonzero divisor returns the formula's number.
3. Otherwise the result is NaN with exactly one MetricWarning; infinities and
   ZeroDivisionError/OverflowError never escape.
"""
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

import error_metrics.core as core
from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning
from error_metrics.core import _BEST_VALUES, _sum_is_zero

ROOT = Path(__file__).resolve().parents[1]
EXEMPT = {"IQR", "STD", "MEAN", "MEDIAN", "Gini"}
# Metrics whose formula is itself undefined for a perfect varying forecast.
UNDEFINED_ON_PERFECT_VARYING = {"TS", "nESkew", "nEKurt"}

_RNG = np.random.default_rng(0)
VARYING = _RNG.uniform(1, 10, 20)
PERFECT_CASES = {
    "varying": (VARYING, VARYING.copy()),
    "constant": (np.full(20, 5.0), np.full(20, 5.0)),
    "zeros": (np.zeros(20), np.zeros(20)),
}
DEGENERATE_CASES = {
    "constant_obs": (5 + _RNG.normal(0, 1, 20), np.full(20, 5.0)),
    "constant_offset": (VARYING + 1, VARYING.copy()),
    "zero_mean_obs": (np.linspace(-2, 2, 21) + _RNG.normal(0, 0.3, 21), np.linspace(-2, 2, 21)),
    "zero_obs": (_RNG.uniform(1, 2, 20), np.zeros(20)),
    "constant_pred": (np.full(20, 5.0), VARYING.copy()),
    "negative": (-VARYING, VARYING.copy()),
    "single_point": ([1.0], [2.0]),
    "two_points": ([1.0, 2.0], [2.0, 1.0]),
    "overflow": (np.array([1e300, 2e300, 3e300]), np.array([1.5e300, 1e300, 2e300])),
    "huge_299": (np.full(5, 1e299) * np.arange(1, 6), np.full(5, 1e299) * np.arange(2, 7)),
    "tiny": (VARYING[:10] * 1e-300, VARYING[10:] * 1e-300),
    "denormal_obs": (VARYING[:5], np.full(5, 5e-324)),
}


_SKIP = "{} skipped 1 point where the observation is 0."
# Defined results that carry exactly one domain warning (see _DOMAIN_NOTES in core.py).
DOMAIN_WARNINGS = {
    ("FAC2", "zero_mean_obs"): "FAC2 got negative values. FAC2 is meant for values of 0 or more.",
    ("FAC2", "negative"): "FAC2 got negative values. FAC2 is meant for values of 0 or more.",
    ("FAE", "zero_mean_obs"): "FAE got negative values. FAE is meant for values of 0 or more, where it lies in [0, 2].",
    ("FB", "zero_mean_obs"): "FB got negative values. FB is meant for values of 0 or more, where it lies in [-2, 2].",
    ("FoM", "zero_mean_obs"): "FoM got negative values. FoM is meant for values of 0 or more, where it lies in [0, 100].",
    ("FoM", "negative"): "FoM got negative values. FoM is meant for values of 0 or more, where it lies in [0, 100].",
    ("KLD", "zero_mean_obs"): "KLD got negative values. KLD uses their absolute values, so the signs are lost.",
    ("KLD", "negative"): "KLD got negative values. KLD uses their absolute values, so the signs are lost.",
    ("NMSE", "negative"): "NMSE is negative because the prediction and observation means have opposite signs.",
    **{(a, "zero_mean_obs"): _SKIP.format(a) for a in ("MAPE", "RE", "MNAE", "MPE", "MNB")},
    ("PHI", "single_point"): "PHI has 1 point but 10 bins, so at least 9 bins are empty.",
    ("PHI", "two_points"): "PHI has 2 points but 10 bins, so at least 8 bins are empty.",
    ("PHI", "overflow"): "PHI has 3 points but 10 bins, so at least 7 bins are empty.",
    ("PHI", "huge_299"): "PHI has 5 points but 10 bins, so at least 5 bins are empty.",
    ("PHI", "denormal_obs"): "PHI has 5 points but 10 bins, so at least 5 bins are empty.",
    ("SUSE", "single_point"): "SUSE has 1 point but 10 bins, so at least 9 bins are empty.",
    ("SUSE", "two_points"): "SUSE has 2 points but 10 bins, so at least 8 bins are empty.",
    ("SUSE", "overflow"): "SUSE has 3 points but 10 bins, so at least 7 bins are empty.",
    ("SUSE", "huge_299"): "SUSE has 5 points but 10 bins, so at least 5 bins are empty.",
    ("SUSE", "denormal_obs"): "SUSE has 5 points but 10 bins, so at least 5 bins are empty.",
}


def _call(abbr, em):
    return MetricRegistry.get_metric(abbr).function(em)


def _values(result):
    return list(result) if isinstance(result, tuple) else [result]


def _records(abbr, em):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _call(abbr, em)
    return result, caught


def test_best_value_table_covers_every_registered_metric_except_exempt():
    registered = set(MetricRegistry.get_all_metrics())
    assert set(_BEST_VALUES) == registered - EXEMPT
    assert EXEMPT <= registered


def test_best_values_match_the_audit_inventory_ideals():
    inventory = json.loads((ROOT / "audit" / "metrics.yaml").read_text())["metrics"]
    for abbr, best in _BEST_VALUES.items():
        ideal = inventory[abbr]["output"]["ideal_value"]
        tuple_match = re.match(r"\(([^)]*)\)", ideal)
        if isinstance(best, tuple) and tuple_match:
            assert tuple(float(x) for x in tuple_match.group(1).split(",")) == best, abbr
        else:
            first = float(re.match(r"-?\d+(\.\d+)?", ideal).group())
            assert first == (best[0] if isinstance(best, tuple) else best), abbr


@pytest.mark.parametrize("abbr", sorted(_BEST_VALUES))
def test_perfect_varying_forecast_gives_best_value_without_warning(abbr):
    em = ErrorMetrics(*PERFECT_CASES["varying"])
    result, caught = _records(abbr, em)
    best = _BEST_VALUES[abbr]
    assert tuple(_values(result)) == (tuple(float(b) for b in best) if isinstance(best, tuple) else (float(best),))
    if abbr in UNDEFINED_ON_PERFECT_VARYING:
        assert [w.category for w in caught] == [MetricWarning]
        assert "predictions equal the observations" in str(caught[0].message)
    else:
        assert caught == []


@pytest.mark.parametrize("case", ["constant", "zeros"])
@pytest.mark.parametrize("abbr", sorted(_BEST_VALUES))
def test_perfect_constant_and_zero_forecasts_give_best_value(abbr, case):
    em = ErrorMetrics(*PERFECT_CASES[case])
    result, caught = _records(abbr, em)
    best = _BEST_VALUES[abbr]
    assert tuple(_values(result)) == (tuple(float(b) for b in best) if isinstance(best, tuple) else (float(best),))
    assert all(w.category is MetricWarning for w in caught)
    assert len(caught) <= 1


@pytest.mark.parametrize("abbr", sorted(EXEMPT))
def test_exempt_metrics_return_their_natural_value_for_perfect_forecasts(abbr):
    em = ErrorMetrics(*PERFECT_CASES["varying"])
    result, caught = _records(abbr, em)
    assert caught == []
    assert all(np.isfinite(v) for v in _values(result))


@pytest.mark.parametrize("case", sorted(DEGENERATE_CASES))
@pytest.mark.parametrize("abbr", sorted(MetricRegistry.get_all_metrics()))
def test_degenerate_inputs_never_raise_or_return_infinity(abbr, case):
    em = ErrorMetrics(*DEGENERATE_CASES[case])
    result, caught = _records(abbr, em)  # ZeroDivisionError/OverflowError must not escape
    values = _values(result)
    assert not any(np.isinf(v) for v in values)
    assert not [w for w in caught if w.category is RuntimeWarning
                or (issubclass(w.category, RuntimeWarning) and w.category is not MetricWarning)]
    metric_warnings = [w for w in caught if w.category is MetricWarning]
    if any(np.isnan(v) for v in values):
        assert len(metric_warnings) == 1, [str(w.message) for w in caught]
        assert abbr in str(metric_warnings[0].message)
    elif abbr == "GMB":
        assert len(metric_warnings) <= 1  # nonpositive pairs dropped from a defined result
    else:
        expected = DOMAIN_WARNINGS.get((abbr, case))
        assert [str(w.message) for w in metric_warnings] == ([expected] if expected else [])


def test_degenerate_warnings_name_the_metric_and_detected_cause():
    em = ErrorMetrics(5 + np.arange(20) * 0.1, np.full(20, 5.0))
    with pytest.warns(MetricWarning) as record:
        result = em.modified_kling_gupta_efficiency()
    assert np.isnan(result[0])
    assert len(record) == 1
    assert str(record[0].message) == (
        "KGE2012 is NaN. Possible cause: all observations are equal."
    )


def test_zero_mean_observations_give_nan_not_huge_numbers():
    obs = np.linspace(-2, 2, 21)
    em = ErrorMetrics(obs + 0.5, obs)
    for method in ("mean_bias_difference", "root_mean_square_difference",
                   "mean_absolute_difference", "standard_deviation_of_residual",
                   "uncertainty_95", "t_statistic", "nmse", "coefficient_of_residual_mass",
                   "nmbf", "mean_bias_factor", "relative_mean_bias_factor", "nmaep", "red"):
        with pytest.warns(MetricWarning, match="observation mean is 0|mean is 0 or negative"):
            assert np.isnan(getattr(em, method)()), method
    for method in ("kling_gupta_efficiency", "modified_kling_gupta_efficiency",
                   "liu_model_efficiency", "least_squares_combined_efficiency", "rnp"):
        with pytest.warns(MetricWarning, match="observation mean is 0"):
            assert np.isnan(getattr(em, method)()[0]), method


def test_rounding_level_zero_helper_scales_with_data_size_and_magnitude():
    assert _sum_is_zero(np.linspace(-2, 2, 21))
    assert _sum_is_zero(np.zeros(5))
    assert not _sum_is_zero(np.array([1.0, 2.0]))
    assert not _sum_is_zero(np.array([1e-12, 2e-12]))
    assert not _sum_is_zero(np.array([-1.0, 1.0 + 1e-9]))


def test_sd_of_constant_offset_forecast_is_zero_not_nan():
    obs = VARYING
    em = ErrorMetrics(obs + 1, obs)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sd = em.standard_deviation_of_residual()
        u95 = em.uncertainty_95()
    assert abs(sd) < 1e-9
    assert u95 == pytest.approx(1.96 * em.root_mean_square_difference(), rel=1e-9)


def test_t_statistic_of_constant_offset_is_nan_with_warning_and_perfect_is_zero():
    em = ErrorMetrics(VARYING + 1, VARYING)
    with pytest.warns(MetricWarning, match="all prediction errors are equal"):
        assert np.isnan(em.t_statistic())
    with pytest.warns(MetricWarning, match="predictions equal the observations"):
        assert ErrorMetrics(VARYING, VARYING).t_statistic() == 0.0
    # Ordinary data keeps the documented formula.
    ordinary = ErrorMetrics([2.0, 4.0, 3.0], [1.0, 2.0, 4.0])
    mbd = ordinary.mean_bias_difference()
    rmsd = ordinary.root_mean_square_difference()
    assert ordinary.t_statistic() == pytest.approx(np.sqrt(2 * mbd ** 2 / (rmsd ** 2 - mbd ** 2)))


def test_normalized_error_shape_metrics_work_in_units_of_1e_minus_12():
    rng = np.random.default_rng(1)
    pred = rng.uniform(1, 10, 50)
    obs = pred + rng.normal(0, 1, 50)
    unit = ErrorMetrics(pred, obs)
    small = ErrorMetrics(pred * 1e-12, obs * 1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert small.normalized_error_skewness() == pytest.approx(unit.normalized_error_skewness(), rel=1e-6)
        assert small.normalized_error_kurtosis() == pytest.approx(unit.normalized_error_kurtosis(), rel=1e-6)
    assert np.isfinite(small.normalized_error_skewness())


def test_constant_normalized_errors_are_nan_with_warning():
    em = ErrorMetrics(VARYING + 1, VARYING)
    for method, abbr in (("normalized_error_skewness", "nESkew"), ("normalized_error_kurtosis", "nEKurt")):
        with pytest.warns(MetricWarning, match=rf"^{abbr} is NaN"):
            assert np.isnan(getattr(em, method)())


def test_lccc_of_flat_observations_that_miss_is_zero():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ErrorMetrics(np.full(10, 6.0), np.full(10, 5.0)).lccc() == pytest.approx(0.0)
        assert ErrorMetrics(5 + np.arange(10) * 0.3, np.full(10, 5.0)).lccc() == pytest.approx(0.0)
    # Ordinary data: 2*cov / (var_p + var_o + bias^2) with population moments.
    pred, obs = np.array([1.0, 2.0, 4.0]), np.array([1.0, 3.0, 3.0])
    expected = 2 * np.mean((pred - pred.mean()) * (obs - obs.mean())) / (
        pred.var() + obs.var() + (pred.mean() - obs.mean()) ** 2)
    assert ErrorMetrics(pred, obs).lccc() == pytest.approx(expected)


def test_msle_rejects_any_value_below_zero_with_warning():
    em = ErrorMetrics([1, 2, -3], [1, 2, 5])
    with pytest.warns(MetricWarning, match="some values are negative"):
        assert np.isnan(em.mean_squared_logarithmic_error())
    assert ErrorMetrics([0, 1], [0, 3]).mean_squared_logarithmic_error() == pytest.approx(
        (np.log(2) - np.log(4)) ** 2 / 2)


def test_data_problems_do_not_raise_but_argument_errors_do():
    zero_mean = ErrorMetrics([1.0, 2.0], [-1.0, 1.0])
    for method in ("mean_bias_factor", "relative_mean_bias_factor", "nmaep"):
        with pytest.warns(MetricWarning):
            assert np.isnan(getattr(zero_mean, method)())
    mixed = ErrorMetrics([-0.5, 2.0], [1.0, 1.0])
    for method in ("mean_fractional_bias", "mean_fractional_error"):
        with pytest.warns(MetricWarning, match="some values are negative"):
            assert np.isnan(getattr(mixed, method)())
    em = ErrorMetrics([2.0, 4.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="p must be a positive number"):
        em.nmaep(None)
    for bad in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            em.nmaep(bad)
    for method in ("phi", "suse"):
        with pytest.raises(ValueError, match="n_bins"):
            getattr(em, method)(n_bins=0)
    # A raised argument error leaves the nesting depth reset: later calls still apply the rule.
    assert getattr(core._state, "depth", 0) == 0
    with pytest.warns(MetricWarning, match="predictions equal the observations"):
        assert ErrorMetrics([3.0, 3.0], [3.0, 3.0]).correlation_coefficient() == 1.0


def test_construction_errors():
    with pytest.raises(ValueError, match="inputs contain no numeric values"):
        ErrorMetrics(None, None)
    with pytest.raises(ValueError, match="inputs contain no numeric values"):
        ErrorMetrics([None, None], [None, None])
    with pytest.raises(ValueError, match="No valid data points after preprocessing"):
        ErrorMetrics([np.nan], [1.0])
    with pytest.raises(ValueError, match="same shape"):
        ErrorMetrics([1.0, 2.0], [1.0])


def test_trend_accuracy_short_flat_and_perfect_series():
    with pytest.warns(MetricWarning, match="fewer than 2 points"):
        assert np.isnan(ErrorMetrics([1.0], [2.0]).trend_accuracy())
    with pytest.warns(MetricWarning, match="predictions equal the observations"):
        assert ErrorMetrics([1.0], [1.0]).trend_accuracy() == 1.0
    with pytest.warns(MetricWarning, match="flat trend"):
        assert np.isnan(ErrorMetrics([1.0, 2.0, 3.0], [4.0, 4.0, 4.0]).trend_accuracy())
    with pytest.warns(MetricWarning, match="predictions equal the observations"):
        assert ErrorMetrics([4.0, 4.0, 4.0], [4.0, 4.0, 4.0]).trend_accuracy() == 1.0
    # No stabilizer: the exact ratio is returned.
    assert ErrorMetrics([2.0, 4.0, 6.0], [1.0, 2.0, 3.0]).trend_accuracy() == pytest.approx(0.0, abs=1e-15)
    assert ErrorMetrics([1.5, 3.0, 4.5], [1.0, 2.0, 3.0]).trend_accuracy() == pytest.approx(0.5)


def test_pcd_warns_when_nan_pairs_were_dropped():
    em = ErrorMetrics([0, np.nan, 2, 1], [0, 10, 1, 3])
    with pytest.warns(MetricWarning, match="PCD skipped 1 point with NaN or infinite values"):
        assert em.prediction_of_change_in_direction() == pytest.approx(0.5)


@pytest.mark.parametrize("case", ["overflow", "huge_299"])
def test_overflowing_values_give_nan_with_warning_not_errors_or_infinity(case):
    em = ErrorMetrics(*DEGENERATE_CASES[case])
    for method in ("root_mean_squared_error", "standard_deviation_of_residual", "nmse", "theils_u2"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            value = getattr(em, method)()
        assert not np.isinf(value)
        if np.isnan(value):
            assert len([w for w in caught if w.category is MetricWarning]) == 1
    with pytest.warns(MetricWarning, match="some values are above 1e150"):
        assert np.isnan(ErrorMetrics([1e300, 3e300], [2e300, 1e300]).root_mean_squared_error())


def _de_reference():
    rng = np.random.default_rng(2)
    obs = rng.uniform(1, 10, 30)
    return ErrorMetrics(obs * rng.uniform(0.8, 1.2, 30), obs)


def test_diagnostic_efficiency_works_without_np_trapz(monkeypatch):
    if not hasattr(np, "trapezoid"):
        pytest.skip("this NumPy has no trapezoid")
    expected = _de_reference().diagnostic_efficiency()
    monkeypatch.delattr(np, "trapz", raising=False)
    assert not hasattr(np, "trapz")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _de_reference().diagnostic_efficiency() == pytest.approx(expected)


def test_diagnostic_efficiency_falls_back_to_np_trapz_when_trapezoid_is_missing(monkeypatch):
    if not hasattr(np, "trapz"):
        pytest.skip("this NumPy has no trapz")
    expected = _de_reference().diagnostic_efficiency()
    monkeypatch.delattr(np, "trapezoid", raising=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        assert _de_reference().diagnostic_efficiency() == pytest.approx(expected)


def test_nested_metric_calls_emit_a_single_warning():
    zero_mean = ErrorMetrics(np.linspace(-2, 2, 21) + 0.5, np.linspace(-2, 2, 21))
    for abbr in ("U95", "TS", "RMBF", "CI", "TSS", "LME", "LCEf", "NNSE", "MSDdec"):
        result, caught = _records(abbr, zero_mean)
        assert len([w for w in caught if w.category is MetricWarning]) <= 1, abbr
    result, caught = _records("U95", zero_mean)
    assert np.isnan(result)
    assert [w.category for w in caught] == [MetricWarning]

    constant_obs = ErrorMetrics(VARYING, np.full(20, 5.0))
    result, caught = _records("CI", constant_obs)
    assert np.isnan(result)
    assert [w.category for w in caught] == [MetricWarning]
    assert str(caught[0].message).startswith("CI is NaN")


def test_get_metrics_applies_the_rule_and_returns_no_infinities():
    em = ErrorMetrics(np.zeros(5), np.zeros(5))
    with pytest.warns(MetricWarning):
        results = em.get_metrics(["R", "MAE", "KGE"])
    assert results["R"] == 1.0
    assert results["MAE"] == 0.0
    assert results["KGE"] == (1.0, 1.0, 1.0, 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for case, (p, o) in DEGENERATE_CASES.items():
            for abbr, value in ErrorMetrics(p, o).all_metrics().items():
                assert not any(np.isinf(v) for v in _values(value)), (case, abbr)


def test_numpy_runtime_warnings_are_not_leaked_to_users():
    em = ErrorMetrics(np.full(5, 5.0), np.full(5, 5.0) + np.arange(5))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for abbr in MetricRegistry.get_all_metrics():
            _call(abbr, em)
    assert [w for w in caught if w.category is RuntimeWarning] == []


def test_invalid_arguments_raise_value_error():
    em = ErrorMetrics([2.0, 4.0, 3.0, 5.0], [1.0, 2.0, 4.0, 3.0])
    for method in ("ksi", "over_metric"):
        for normed in (1, "yes", None):
            with pytest.raises(ValueError, match="normed must be a bool"):
                getattr(em, method)(normed=normed)
    for p in (-1, 1.5, True, None):
        with pytest.raises(ValueError, match="p must be an integer >= 0"):
            em.residual_standard_error(p=p)
    for m in (0, -1, 1.5, True, None):
        with pytest.raises(ValueError, match="m must be an integer >= 1"):
            em.mean_absolute_scaled_error(m=m)
    with pytest.warns(MetricWarning, match="4 points are too few for p = 3"):
        assert np.isnan(em.residual_standard_error(p=3))


def test_small_real_mean_is_not_treated_as_zero():
    rng = np.random.default_rng(3)
    obs = rng.normal(0, 1, 10**5)
    obs += 1e-6 - obs.mean()
    assert abs(obs.mean() - 1e-6) < 1e-12
    assert not _sum_is_zero(obs)
    assert _sum_is_zero(np.linspace(-2, 2, 21))


def test_value_errors_from_programming_mistakes_are_not_swallowed(monkeypatch):
    def broken(self):
        raise ValueError("programming error")

    monkeypatch.setattr(ErrorMetrics, "_pearson_r", property(broken))
    with pytest.raises(ValueError, match="programming error"):
        ErrorMetrics([1.0, 2.0], [2.0, 1.0]).correlation_coefficient()
    assert getattr(core._state, "depth", 0) == 0


def test_cause_text_prefers_specific_reason_and_gmb_has_one_warning():
    with pytest.warns(MetricWarning, match="sum to 0") as record:
        assert np.isnan(ErrorMetrics([3.0, 2.0, 1.0], [0.0, 0.0, 0.0]).gini_coefficient())
    assert len(record) == 1
    assert "all predictions are equal" not in str(record[0].message)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert np.isnan(ErrorMetrics([-1.0, -2.0], [1.0, 2.0]).geometric_mean_bias())
    assert [w.category for w in caught] == [MetricWarning]
    with pytest.warns(MetricWarning, match="ZeroDivisionError: boom"):
        class Stub(ErrorMetrics):
            pass
        MetricRegistry.register("Boom", "__boom__")(lambda self: 1 / 0 if False else (_ for _ in ()).throw(ZeroDivisionError("boom")))
        try:
            assert np.isnan(MetricRegistry.get_metric("__boom__").function(ErrorMetrics([1.0, 2.0], [2.0, 1.0])))
        finally:
            MetricRegistry._metrics.pop("__boom__", None)


@pytest.mark.parametrize("method", ["ksi", "over_metric"])
def test_normalized_distribution_integral_is_nan_when_value_range_overflows(method):
    metrics = ErrorMetrics(np.array([1e308, -1e308, 0.0]), np.array([0.0, 1.0, 2.0]))
    with pytest.warns(MetricWarning, match="value range overflows") as caught:
        value = getattr(metrics, method)(normed=True)
    assert np.isnan(value)
    assert len(caught) == 1
