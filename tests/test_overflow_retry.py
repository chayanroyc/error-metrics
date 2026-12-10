"""A metric whose sum overflows is computed again on data divided by a power of two.

Metrics with a registered scale_degree give the true finite value when only a sum, a sum of squares
or a sum of products of the data overflows. The value on the original data is
``2 ** (degree * shift)`` times the value on the divided data, so the retry loses no digits.
"""
import math
import warnings
from decimal import Decimal, getcontext
from fractions import Fraction

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricWarning
from error_metrics._registry import MetricRegistry as Registry, _MetricFacts, _spec, _validate_facts

SHIFTS = (512, 600, 800, 1000, 1020)

# The 44 metrics that gave NaN on data whose true value is a finite float, before the retry existed.
AFFECTED = (
    "CI", "CPI", "CRM", "CRMSE", "CRPS", "EV", "FBCH", "FoM", "Gini", "KLD", "LCCC", "LCE", "MAD", "MAE",
    "MAGE", "MB", "MBD", "MBF", "MRAE", "MSE", "MSPE", "NMAEp", "NMBF", "NMSE", "R", "R2", "RAE", "RD", "RED",
    "RMSD", "RMSE", "RMSPE", "RSE", "SBF", "SD", "STD", "TS", "TSS", "U95", "VAF", "WIA", "WIAr", "iqRMSE",
    "lambda",
)
# An affected metric that has no scale_degree, with the reason. None: every affected metric is homogeneous.
EXCLUDED = {}

# Metrics with an argument in data units (a threshold, a prominence, a climatology). A rescaled retry would
# need the argument divided by the same power of two, so they declare no scale_degree and keep the NaN.
DATA_UNIT_ARGUMENTS = ("PeakTiming", "INE", "EventScores", "ClassScores", "DiagRatios")

# Metrics that need an argument. The threshold is in data units, so these metrics have no scale_degree.
PARAMS = {
    "EventScores": {"threshold": 1.3}, "ClassScores": {"threshold": 1.3}, "DiagRatios": {"threshold": 1.3},
    "PinballLoss": {"alpha": 0.9},
}


def _flat(abbr, em):
    """{key: float} of the numbers a metric returns: abbr for a scalar, abbr[i] for a tuple component."""
    value = Registry.get_metric(abbr).function(em, **PARAMS.get(abbr, {}))
    if isinstance(value, tuple):
        return {f"{abbr}[{i}]": float(v) for i, v in enumerate(value) if isinstance(v, (float, np.floating))}
    return {abbr: float(value)}


def _cases():
    rng = np.random.default_rng(2)
    cases = {}
    obs = rng.uniform(1, 2, 30)
    pred = obs * rng.uniform(0.7, 1.3, 30)
    for shift in SHIFTS:
        cases[f"positive*2^{shift}"] = (pred * 2.0 ** shift, obs * 2.0 ** shift)
        cases[f"signed*2^{shift}"] = ((pred - 1.5) * 2.0 ** shift, (obs - 1.5) * 2.0 ** shift)
    few = rng.uniform(1, 2, 30)
    few[:3] *= 2.0 ** 600
    cases["a few points 2^600 larger"] = (few * rng.uniform(0.7, 1.3, 30), few)
    few = rng.uniform(1, 2, 30)
    few[:3] *= 2.0 ** 1020
    cases["a few points 2^1020 larger"] = (few * rng.uniform(0.9, 1.1, 30), few)
    cases["pred 1e308 and 1"] = (np.array([1e308, 1e308, 1.0]), np.array([1.0, 2.0, 3.0]))
    cases["obs 1e308 and 1"] = (np.array([1.0, 2.0, 3.0]), np.array([1e308, 1e308, 1.0]))
    return cases


CASES = _cases()


def _ordinary_datasets():
    rng = np.random.default_rng(7)
    out = []
    obs = rng.uniform(1, 2, 30)
    out.append((obs * rng.uniform(0.7, 1.3, 30), obs))
    obs = rng.normal(0, 1, 30)
    out.append((obs + rng.normal(0, 0.5, 30), obs))
    obs = rng.uniform(0.5, 3, 40)
    out.append((obs * rng.uniform(0.5, 1.5, 40) + 0.2, obs))
    obs = np.round(rng.normal(5, 2, 30), 0)
    out.append((obs + rng.normal(0, 1, 30), obs))
    return out


ORDINARY = _ordinary_datasets()


def _measured_degrees(abbr):
    """{key: k} with k an int, from the value at scale 2**10 against scale 1 on four ordinary datasets.

    A dataset where either value is NaN or 0 is not used for that key; a key needs at least two datasets.
    A key is left out when its value is not a plain power of 2 ** 10 on every dataset used (it has a
    threshold, a logarithm, an added constant or a parameter in data units) or is not a number.
    """
    seen = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for pred, obs in ORDINARY:
            try:
                low = _flat(abbr, ErrorMetrics(pred, obs))
                high = _flat(abbr, ErrorMetrics(pred * 1024.0, obs * 1024.0))
            except Exception:
                return {}
            for key, v1 in low.items():
                v2 = high.get(key)
                if v2 is None or not (np.isfinite(v1) and np.isfinite(v2)):
                    continue
                if v1 == v2:
                    seen.setdefault(key, []).append(0)
                elif v1 == 0 or v2 == 0 or (v1 > 0) != (v2 > 0):
                    seen.setdefault(key, []).append(None)
                else:
                    k = math.log2(abs(v2 / v1)) / 10
                    seen.setdefault(key, []).append(round(k) if abs(k - round(k)) < 1e-6 else None)
    return {key: ks[0] for key, ks in seen.items() if len(ks) >= 2 and len(set(ks)) == 1 and ks[0] is not None}


MEASURED = {abbr: _measured_degrees(abbr) for abbr in Registry.get_all_metrics()}


def _declared(abbr, key):
    degree = _spec(abbr).scale_degree
    if isinstance(degree, tuple):
        index = int(key[key.index("[") + 1:-1])
        return degree[index]
    return degree


def _downscale_is_safe(pred, obs):
    """True when dividing the data by a power of two to put the largest value at about 2**200 keeps every
    nonzero value above 2**-500, so that no square of a value falls into the subnormal range."""
    big = max(np.max(np.abs(pred)), np.max(np.abs(obs)))
    shift = int(np.frexp(big)[1]) - 200
    scaled = np.abs(np.ldexp(np.concatenate((pred, obs)), -shift))
    return float(scaled[scaled > 0].min()) > 2.0 ** -500


def _oracle(abbr, pred, obs):
    """{key: (value on data scaled down to about 2**200, k, shift)} for the keys with a measured k.

    Empty when the scaled data would have squares in the subnormal range (see _downscale_is_safe), where
    the value on the scaled data is not the true value. Also empty for a key whose value changes when the
    shift changes by 8 bits, which shows lost digits in the scaled computation.
    """
    if abbr in DATA_UNIT_ARGUMENTS or not _downscale_is_safe(pred, obs):
        return {}
    big = max(np.max(np.abs(pred)), np.max(np.abs(obs)))
    shift = int(np.frexp(big)[1]) - 200
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        small = _flat(abbr, ErrorMetrics(np.ldexp(pred, -shift), np.ldexp(obs, -shift)))
        other = _flat(abbr, ErrorMetrics(np.ldexp(pred, -shift - 8), np.ldexp(obs, -shift - 8)))
    out = {}
    for key, value in small.items():
        k = MEASURED[abbr].get(key)
        if k is None or not np.isfinite(value) or value == 0:
            continue
        if not math.isclose(math.ldexp(other[key], 8 * k), value, rel_tol=1e-12):
            continue
        out[key] = (value, k, shift)
    return out


@pytest.mark.parametrize("abbr", sorted(Registry.get_all_metrics()))
def test_large_values_give_the_true_value_for_every_metric_with_a_measured_degree(abbr):
    for name, (pred, obs) in CASES.items():
        expected = _oracle(abbr, pred, obs)
        if not expected:
            continue
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            got = _flat(abbr, ErrorMetrics(pred, obs))
        messages = [str(w.message) for w in record]
        for key, (value, k, shift) in expected.items():
            log2_true = math.log2(abs(value)) + k * shift
            if -1000 < log2_true < 1023.5:
                where = f"{key} on {name}"
                assert np.isfinite(got[key]), where
                assert got[key] == pytest.approx(math.ldexp(value, k * shift), rel=1e-12), where
                # Neither the first attempt's MetricWarning nor a NumPy RuntimeWarning may be left over. A
                # tuple metric with a component beyond the float range still says "the result overflows".
                whole = all(np.isfinite(v) for v in got.values())
                leaked = [w for w in record if not issubclass(w.category, MetricWarning)
                          or "1e150" in str(w.message) or (whole and "overflow" in str(w.message))]
                assert not leaked, (where, messages)
            elif log2_true > 1024.5 and _declared(abbr, key) is not None:
                assert np.isnan(got[key]), f"{key} on {name}"
                assert any("the result overflows" in m for m in messages), (key, name, messages)


def _window_cases():
    """Data scaled by 2 ** 495 to 2 ** 515, where the sums of squares begin to overflow: normal(5, 1) and normal(0, 1)."""
    rng = np.random.default_rng(0)
    cases = []
    for centre in (5, 0):
        for n in (2, 7, 64, 1000):
            obs, pred = rng.normal(centre, 1, n), rng.normal(centre, 1, n)
            for shift in range(495, 516):
                cases.append((f"normal({centre}, 1) N={n} 2^{shift}", np.ldexp(pred, shift), np.ldexp(obs, shift)))
    return cases


WINDOW_CASES = _window_cases()
DECLARED = sorted(a for a in Registry.get_all_metrics() if _spec(a).scale_degree is not None)


@pytest.mark.parametrize("abbr", DECLARED)
def test_every_component_matches_the_downscaled_value_where_the_sums_begin_to_overflow(abbr):
    # Every component is compared, the ones that were finite on the first attempt too: a share of an
    # infinite total is 0, which is finite and wrong.
    for name, pred, obs in WINDOW_CASES:
        expected = _oracle(abbr, pred, obs)
        if not expected:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = _flat(abbr, ErrorMetrics(pred, obs))
        for key, (value, k, shift) in expected.items():
            log2_true = math.log2(abs(value)) + k * shift
            if -1000 < log2_true < 1023.5:
                assert got[key] == pytest.approx(math.ldexp(value, k * shift), rel=1e-9), f"{key} on {name}"
            elif log2_true > 1024.5:
                assert np.isnan(got[key]), f"{key} on {name}"


def test_sma_shares_are_not_zero_when_the_total_overflows():
    rng = np.random.default_rng(0)
    obs, pred = rng.normal(5, 1, 64), rng.normal(5, 1, 64)
    small = ErrorMetrics(pred, obs).sma_decomposition()
    got = ErrorMetrics(np.ldexp(pred, 509), np.ldexp(obs, 509)).sma_decomposition()
    assert got[5] == pytest.approx(small[5], rel=1e-9) and got[6] == pytest.approx(small[6], rel=1e-9)
    assert 0.28 < got[5] < 0.29 and 99.7 < got[6] < 99.8
    assert got[2] == pytest.approx(math.ldexp(small[2], 1018), rel=1e-9)


def test_a_component_that_stays_nan_after_the_retry_gets_the_cause_from_the_retry():
    rng = np.random.default_rng(0)
    obs = np.ldexp(rng.normal(5, 1, 64), 509)
    with pytest.warns(MetricWarning) as record:
        value = ErrorMetrics(np.full(64, np.ldexp(5.0, 509)), obs).get_metrics(["MSDdecomposition"])["MSDdecomposition"]
    assert np.isfinite(value[0]) and np.isnan(value[2])
    texts = [str(w.message) for w in record if issubclass(w.category, MetricWarning)]
    assert texts == ["MSDdecomposition is NaN. Possible cause: all predictions are equal."]


def test_every_affected_metric_is_finite_on_some_large_case():
    finite_somewhere = set()
    for pred, obs in CASES.values():
        for abbr in AFFECTED:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                got = _flat(abbr, ErrorMetrics(pred, obs))
            if any(np.isfinite(v) for v in got.values()):
                finite_somewhere.add(abbr)
    assert finite_somewhere == set(AFFECTED)


WIDE = ("pred 1e308 and 1", "obs 1e308 and 1", "a few points 2^1020 larger")


@pytest.mark.parametrize("name", WIDE)
def test_sums_of_values_that_span_the_whole_float_range_are_finite(name):
    # The largest value is about 2**1023 and the smallest about 2**0, so a square of a small value cannot
    # be stored next to a square of a large one. Metrics made of sums of the values themselves still work.
    pred, obs = CASES[name]
    for abbr in ("MAE", "MAGE", "MB", "MEAN", "PinballLoss", "CRM", "MBF", "NMBF", "FBCH", "RMSE", "STD"):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            got = _flat(abbr, ErrorMetrics(pred, obs))
        assert all(np.isfinite(v) for v in got.values()), (abbr, name)
        assert not record, (abbr, name, [str(w.message) for w in record])


@pytest.mark.parametrize("name", WIDE)
def test_wide_range_data_gives_a_number_or_a_warned_nan_never_inf(name):
    pred, obs = CASES[name]
    for abbr in sorted(Registry.get_all_metrics()):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            got = _flat(abbr, ErrorMetrics(pred, obs))
        assert not any(np.isinf(v) for v in got.values()), (abbr, name)
        assert not [w for w in record if not issubclass(w.category, MetricWarning)], (abbr, name)
        if any(np.isnan(v) for v in got.values()):
            assert any(issubclass(w.category, MetricWarning) for w in record), (abbr, name)


def test_declared_degree_equals_the_degree_measured_on_ordinary_data():
    declared = [a for a in Registry.get_all_metrics() if _spec(a).scale_degree is not None]
    assert declared
    for abbr in declared:
        assert MEASURED[abbr], f"{abbr} has a scale_degree but no measured degree"
        for key, k in MEASURED[abbr].items():
            assert _declared(abbr, key) == k, f"{key}: declared {_declared(abbr, key)}, measured {k}"


def test_every_affected_metric_has_a_degree_or_a_stated_reason():
    registered = Registry.get_all_metrics()
    assert set(AFFECTED) <= set(registered)
    for abbr in AFFECTED:
        if _spec(abbr).scale_degree is not None:
            continue
        assert abbr in EXCLUDED, f"{abbr} is affected, homogeneous on ordinary data and has no scale_degree"
    for abbr, reason in EXCLUDED.items():
        assert reason and _spec(abbr).scale_degree is None


def test_a_metric_with_an_argument_in_data_units_has_no_degree():
    for abbr in (*DATA_UNIT_ARGUMENTS, "MSLE"):
        assert _spec(abbr).scale_degree is None


# Exact values: Fraction on the float inputs, rounded to the nearest float (hard-coded). The first
# case is pred 1e308, 1e308, 1 against obs 1, 2, 3; the third is the example in the RMSE docstring.
EXACT_CASES = [
    # (predictions, observations, MAE, RMSE, R2, WIA)
    ([1e308, 1e308, 1.0], [1.0, 2.0, 3.0], 6.666666666666666e307, 8.16496580927726e307, 0.75, None),
    ([1.0, 2.0, 3.0], [1e308, 1e308, 1.0], 6.666666666666666e307, 8.16496580927726e307, 0.75,
     0.47058823529411764),
    ([1.1e200, 2.1e200, 2.9e200], [1e200, 2e200, 3e200], 1.0000000000000003e199, 1.0000000000000003e199,
     0.9959016393442623, 0.995850622406639),
    ([5e307, 1e307, 3e307, 2e307], [4e307, 2e307, 3.5e307, 1e300], 1.124999975e307, 1.2499999600000005e307,
     0.47944701683555846, 0.803149614557629),
]
_METHODS = {"MAE": "mean_absolute_error", "RMSE": "root_mean_squared_error",
            "R2": "coefficient_of_determination", "WIA": "willmotts_index_of_agreement"}


def _exact(pred, obs):
    """MAE, RMSE, R2 and WIA by Fraction arithmetic on the float inputs, rounded once to a float."""
    getcontext().prec = 80
    p = [Fraction(x) for x in pred]
    o = [Fraction(x) for x in obs]
    n = len(p)
    d = [a - b for a, b in zip(p, o)]
    mp, mo = sum(p) / n, sum(o) / n
    cov = sum((a - mp) * (b - mo) for a, b in zip(p, o))
    r2 = cov * cov / (sum((a - mp) ** 2 for a in p) * sum((b - mo) ** 2 for b in o))
    wia = 1 - sum(x * x for x in d) / sum((abs(a - mo) + abs(b - mo)) ** 2 for a, b in zip(p, o))
    mse = sum(x * x for x in d) / n

    def rounded(fraction):
        return float(Decimal(fraction.numerator) / Decimal(fraction.denominator))

    return {"MAE": rounded(sum(abs(x) for x in d) / n),
            "RMSE": float((Decimal(mse.numerator) / Decimal(mse.denominator)).sqrt()),
            "R2": rounded(r2), "WIA": rounded(wia)}


@pytest.mark.parametrize("pred, obs, mae, rmse, r2, wia", EXACT_CASES, ids=range(len(EXACT_CASES)))
def test_values_on_mixed_magnitude_data_equal_the_exact_values(pred, obs, mae, rmse, r2, wia):
    exact = _exact(pred, obs)
    expected = {"MAE": mae, "RMSE": rmse, "R2": r2, "WIA": wia}
    for abbr, value in expected.items():
        if value is None:  # the exact WIA is 1e-308 times a rounding residue; nothing to compare
            continue
        assert exact[abbr] == pytest.approx(value, rel=1e-14), abbr
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # Direct method calls, so a NumPy RuntimeWarning would show up as well.
            got = getattr(ErrorMetrics(pred, obs), _METHODS[abbr])()
        assert got == pytest.approx(value, rel=1e-12), abbr


def test_rmse_example_in_the_docstring():
    value = ErrorMetrics([1.1e200, 2.1e200, 2.9e200], [1e200, 2e200, 3e200]).root_mean_squared_error()
    assert value == pytest.approx(1.0000000000000003e199, rel=1e-14)


def test_result_beyond_the_float_range_is_nan_with_the_reason():
    with pytest.warns(MetricWarning, match="the result overflows") as record:
        value = ErrorMetrics([1.1e200, 2.1e200, 2.9e200], [1e200, 2e200, 3e200]).get_metrics(["MSE"])["MSE"]
    assert np.isnan(value)
    texts = [str(w.message) for w in record if issubclass(w.category, MetricWarning)]
    assert texts == ["MSE is NaN because the result overflows."]


@pytest.mark.parametrize("pred, obs, sbf", [
    ([1e308, 1e308, 1.0], [1.1, 2.3, 3.7], None),
    ([1.1, 2.3, 3.7], [1e308, 1e308, 1.0], -2.0000000000000003e-308),  # exact SBF, by Fraction
])
def test_a_result_that_lost_digits_to_subnormal_numbers_stays_nan_with_the_first_warning(pred, obs, sbf):
    # After dividing by 2 ** 534 the squares of the small series are about 2 ** -1066. They are subnormal, so
    # a run on 2 ** 8 less data differs from a run on more, and R and R2 are not returned (exact R2: 0.7508).
    # SBF divides by the sum of squares of the large series only, so it keeps its value when that is the observations.
    with pytest.warns(MetricWarning) as record:
        result = ErrorMetrics(pred, obs).get_metrics(["R", "R2", "SBF"])
    assert np.isnan(result["R"]) and np.isnan(result["R2"])
    texts = sorted(str(w.message) for w in record if issubclass(w.category, MetricWarning))
    expected = ["R is NaN because a sum of squares overflows.", "R2 is NaN because a sum of squares overflows."]
    if sbf is None:
        assert np.isnan(result["SBF"])
        expected.append("SBF is NaN because a sum of products overflows.")
    else:
        assert result["SBF"] == pytest.approx(sbf, rel=1e-12)
    assert texts == expected


@pytest.mark.parametrize("pred, obs", [
    ([1e308, 1e308, 1.0], [1.1e-5, 2.3e-5, 3.7e-5]),
    ([1.1e-5, 2.3e-5, 3.7e-5], [1e308, 1e308, 1.0]),
])
def test_a_series_whose_squares_would_be_zero_after_rescaling_gets_no_retry(pred, obs):
    # The spread of the small series is 2.6e-5, about 2 ** -535 after the shift. Its sum of squares would be 0
    # in both runs, which gives R = -1 where the exact value is -0.887.
    assert ErrorMetrics(pred, obs)._rescaling_shift() is None
    with pytest.warns(MetricWarning):
        result = ErrorMetrics(pred, obs).get_metrics(["R", "R2"])
    assert np.isnan(result["R"]) and np.isnan(result["R2"])


def test_a_value_that_would_fall_below_the_smallest_float_keeps_the_nan():
    # The third observation, 1e-300, would be subnormal after dividing by 2 ** 528, so there is no retry.
    # The true MSPE is finite (about -1.0e302), but the first attempt overflows and stays NaN.
    pred, obs = [1.0, 2.0, 3.0], [1e308, 1e308, 1e-300]
    assert ErrorMetrics(pred, obs)._rescaling_shift() is None
    with pytest.warns(MetricWarning, match="MSPE is NaN") as record:
        assert np.isnan(ErrorMetrics(pred, obs).get_metrics(["MSPE"])["MSPE"])
    assert len([w for w in record if issubclass(w.category, MetricWarning)]) == 1


def test_a_failed_retry_keeps_the_first_warning_and_names_the_overflow_for_mbf():
    pred, obs = [1e308, 1e308, 1e-300], [1.0, 2.0, 3.0]
    with pytest.warns(MetricWarning) as record:
        result = ErrorMetrics(pred, obs).get_metrics(["MBF", "RMSE"])
    assert np.isnan(result["MBF"]) and np.isnan(result["RMSE"])
    texts = [str(w.message) for w in record if issubclass(w.category, MetricWarning)]
    assert "MBF is NaN because a sum of the values overflows." in texts
    assert not any("is 0 or negative" in t for t in texts)
    assert any(t.startswith("RMSE is NaN. Possible cause") for t in texts)


def test_mbf_keeps_the_zero_mean_cause_when_a_sum_also_overflows():
    # The observations are all 0, so the observation mean is 0 whatever the huge predictions do.
    with pytest.warns(MetricWarning) as record:
        value = ErrorMetrics([1e308, 1e308, 1e308], [0.0, 0.0, 0.0]).get_metrics(["MBF"])["MBF"]
    assert np.isnan(value)
    assert [str(w.message) for w in record] == ["MBF is NaN because the prediction or observation mean is 0 or negative."]


@pytest.mark.parametrize("pred, obs", [
    ([1e308, -1e308, 0.0], [-1e308, 1e308, 1.0]),  # pred - obs overflows
    ([1.5e308, 1.0], [1e308, 1.0]),                # pred + obs overflows
    ([1.5e308, 1.0, 2.0], [1e308, 1.0, 5.0]),
])
def test_a_single_pair_that_overflows_gets_no_retry(pred, obs, monkeypatch):
    def forbidden(self, shift):
        raise AssertionError("retry on a pair that overflows")
    monkeypatch.setattr(ErrorMetrics, "_rescaled", forbidden)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ErrorMetrics(pred, obs).all_metrics()


def test_ordinary_data_never_takes_the_retry_path(monkeypatch):
    def forbidden(self, shift):
        raise AssertionError("retry on ordinary data")
    monkeypatch.setattr(ErrorMetrics, "_rescaled", forbidden)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for pred, obs in ORDINARY:
            ErrorMetrics(pred, obs).all_metrics(params={k: v for k, v in PARAMS.items()})
            assert ErrorMetrics(pred, obs)._rescaling_shift() is None


def test_perfect_forecast_of_huge_values_keeps_the_best_value_rule(monkeypatch):
    def forbidden(self, shift):
        raise AssertionError("retry on a perfect forecast")
    monkeypatch.setattr(ErrorMetrics, "_rescaled", forbidden)
    data = np.array([1e200, 2e200, 3e200])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = ErrorMetrics(data, data).get_metrics(["R", "RMSE", "MSE", "WIA"])
    assert dict(result) == {"R": 1.0, "RMSE": 0.0, "MSE": 0.0, "WIA": 1.0}


def test_no_numpy_warning_leaks_from_any_metric_on_large_values():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        warnings.filterwarnings("ignore", category=MetricWarning)
        for name, (pred, obs) in CASES.items():
            ErrorMetrics(pred, obs).all_metrics(params=PARAMS)


def test_the_retry_keeps_shape_gaps_and_the_class():
    class Subclass(ErrorMetrics):
        pass

    pred = np.array([[1.1e200, np.nan, 2.1e200], [2.9e200, 1.5e200, 1.0e200]])
    obs = np.array([[1e200, 2e200, 3e200], [3e200, 1.4e200, 1.1e200]])
    base = Subclass(pred, obs)
    twin = base._rescaled(600)
    assert type(twin) is Subclass
    assert twin._input_shape == base._input_shape == (2, 3)
    assert twin._inner_gap == base._inner_gap
    assert np.array_equal(twin._keep_mask, base._keep_mask)
    assert twin.N == base.N == 5
    assert np.array_equal(np.ldexp(twin.predictions, 600), base.predictions)
    assert twin.diff is not base.diff and np.array_equal(np.ldexp(twin.diff, 600), base.diff)
    # Cached values of the original are not carried to the copy.
    base._common_scale  # noqa: B018 (fills a cached property)
    assert "_common_scale" in base.__dict__ and "_common_scale" not in base._rescaled(600).__dict__
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        value = base.root_mean_squared_error()
    assert np.isfinite(value)
    assert not record  # no second "removed" or overflow warning


def test_the_dropped_pair_warning_is_not_repeated_by_the_retry():
    pred = [1.1e200, np.inf, 2.1e200, 2.9e200]
    obs = [1e200, 2e200, 2e200, 3e200]
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        em = ErrorMetrics(pred, obs)
        before = len(record)
        assert np.isfinite(em.get_metrics(["RMSE", "R", "NMSE"])["RMSE"])
    assert len(record) == before


def test_the_retry_works_through_get_metrics_and_through_the_method():
    pred, obs = np.array([1e308, 1e308, 1.0]), np.array([1.0, 2.0, 3.0])
    via_method = ErrorMetrics(pred, obs).mean_absolute_error()
    via_get = ErrorMetrics(pred, obs).get_metrics(["MAE"])["MAE"]
    assert via_method == via_get == pytest.approx(6.666666666666666e307, rel=1e-15)


def test_nested_metrics_get_the_rescaled_data():
    # CI is R * WIA, and both call helpers on self, so the helpers must see the divided data too.
    pred, obs = CASES["signed*2^800"]
    value = ErrorMetrics(pred, obs).get_metrics(["CI"])["CI"]
    small = ErrorMetrics(np.ldexp(pred, -800), np.ldexp(obs, -800)).get_metrics(["CI"])["CI"]
    assert value == pytest.approx(small, rel=1e-12)


class _Tuple:
    """A temporary tuple metric with one degree per component."""

    @staticmethod
    def register(degree):
        @Registry.register("Temporary pair", "TMPPAIR", "two components", best=(0.0, 0.0), overall_first=True,
                           scale_degree=degree)
        def temporary_pair(self):
            from error_metrics._helpers import bn
            mean_square = float(bn.nanmean(self.diff ** 2))
            return (mean_square, mean_square ** 0.5)
        return temporary_pair


@pytest.mark.parametrize("degree, expect_first, expect_second", [
    ((2, 1), True, True),     # both components are rescaled
    ((None, 1), False, True),  # the first is not homogeneous, so it stays NaN
])
def test_a_tuple_metric_gets_one_degree_per_component(degree, expect_first, expect_second):
    function = _Tuple.register(degree)
    try:
        # Every difference is 1e154. The sum of three squares, 3e308, overflows; their mean, 1e308, does not.
        em = ErrorMetrics([2e154, 3e154, 4e154], [1e154, 2e154, 3e154])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            first, second = function(em)
        assert np.isfinite(first) == expect_first
        assert np.isfinite(second) == expect_second
        assert second == pytest.approx(1e154, rel=1e-12)
        if expect_first:
            assert first == pytest.approx(1e308, rel=1e-12)
    finally:
        Registry._unregister("TMPPAIR")


def test_scale_degree_facts_are_validated():
    bad = lambda: pytest.raises(ValueError, match="scale_degree")  # noqa: E731

    for degree in (1.5, True, "1", (), (1, "a")):
        with bad():
            _validate_facts({"X": _MetricFacts(best=0.0, scale_degree=degree)}, {})
    with bad():  # a tuple of degrees needs a tuple metric
        _validate_facts({"X": _MetricFacts(best=0.0, scale_degree=(1, 1))}, {})
    with bad():  # and one entry per component
        _validate_facts({"X": _MetricFacts(best=(0.0, 0.0), overall_first=True, scale_degree=(1,))}, {})
    for degree in (None, 0, 2, -1):
        _validate_facts({"X": _MetricFacts(best=0.0, scale_degree=degree)}, {})
    _validate_facts({"X": _MetricFacts(best=(0.0, 0.0), overall_first=True, scale_degree=(2, None))}, {})
