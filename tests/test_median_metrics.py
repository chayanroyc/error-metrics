"""MdAPE (Hyndman and Koehler 2006, section 2.2), MSA and SSPB (Morley et al. 2018, sections 4.1 and 4.2)."""
import math
import statistics
import warnings
from decimal import Decimal, getcontext

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning

METHODS = {
    "MdAPE": "median_absolute_percentage_error",
    "MSA": "median_symmetric_accuracy",
    "SSPB": "symmetric_signed_percentage_bias",
}
OBS = [3.0, 4.0, 8.0, 10.0]
PRED = [2.0, 5.0, 9.0, 7.0]


def _value(abbr, pred, obs):
    return getattr(ErrorMetrics(pred, obs), METHODS[abbr])()


def _run(abbr, pred, obs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = _value(abbr, pred, obs)
    return value, [str(w.message) for w in caught if issubclass(w.category, MetricWarning)]


def _reference(abbr, pred, obs):
    """The published formula with the standard library only: statistics.median and math.log."""
    if abbr == "MdAPE":
        return 100 * statistics.median(abs(p - o) / abs(o) for p, o in zip(pred, obs) if o != 0)
    logs = [math.log(p / o) for p, o in zip(pred, obs) if p > 0 and o > 0]
    if abbr == "MSA":
        return 100 * (math.exp(statistics.median(abs(x) for x in logs)) - 1)
    m = statistics.median(logs)
    return 100 * math.copysign(math.exp(abs(m)) - 1, m) if m else 0.0


def test_values_match_the_closed_forms_for_an_even_number_of_pairs():
    # |e/obs| = 1/3, 1/4, 1/8, 3/10: the middle two are 1/4 and 3/10.
    assert _value("MdAPE", PRED, OBS) == pytest.approx(100 * (1 / 4 + 3 / 10) / 2, rel=1e-15)
    # |ln(pred/obs)|: the middle two are ln(5/4) and ln(10/7), so exp(median) = sqrt(25/14).
    assert _value("MSA", PRED, OBS) == pytest.approx(100 * (math.sqrt(25 / 14) - 1), rel=1e-14)
    # ln(pred/obs): the middle two are ln(7/10) and ln(9/8), so M = ln(63/80) / 2 < 0.
    assert _value("SSPB", PRED, OBS) == pytest.approx(-100 * (math.sqrt(80 / 63) - 1), rel=1e-14)


def test_values_match_the_closed_forms_for_an_odd_number_of_pairs():
    pred, obs = [2.0, 5.0, 9.0], [3.0, 4.0, 8.0]
    assert _value("MdAPE", pred, obs) == pytest.approx(25.0, rel=1e-15)   # median of 1/3, 1/4, 1/8
    assert _value("MSA", pred, obs) == pytest.approx(25.0, rel=1e-14)     # median |ln| is ln(5/4)
    assert _value("SSPB", pred, obs) == pytest.approx(12.5, rel=1e-14)    # median ln is ln(9/8)


def test_a_factor_of_two_gives_100_and_the_sign_of_sspb_gives_the_direction():
    obs = [1.0, 2.0, 3.0, 7.5]
    double, half = [2 * o for o in obs], [o / 2 for o in obs]
    assert _value("MSA", double, obs) == pytest.approx(100.0, rel=1e-14)
    assert _value("MSA", half, obs) == pytest.approx(100.0, rel=1e-14)
    assert _value("SSPB", double, obs) == pytest.approx(100.0, rel=1e-14)
    assert _value("SSPB", half, obs) == pytest.approx(-100.0, rel=1e-14)
    # MdAPE is not symmetric in this sense: 100 for double, 50 for half.
    assert _value("MdAPE", double, obs) == pytest.approx(100.0, rel=1e-15)
    assert _value("MdAPE", half, obs) == pytest.approx(50.0, rel=1e-15)


def test_swapping_the_series_keeps_msa_and_flips_sspb():
    assert _value("MSA", OBS, PRED) == pytest.approx(_value("MSA", PRED, OBS), rel=1e-14)
    assert _value("SSPB", OBS, PRED) == pytest.approx(-_value("SSPB", PRED, OBS), rel=1e-14)


@pytest.mark.parametrize("n", [1, 2, 7, 50, 51])
@pytest.mark.parametrize("seed", range(4))
def test_random_data_match_the_standard_library_reference(n, seed):
    rng = np.random.default_rng(seed)
    obs = rng.lognormal(0.0, 1.0, n)
    pred = obs * rng.lognormal(0.1, 0.5, n)
    for abbr in METHODS:
        assert _value(abbr, pred, obs) == pytest.approx(_reference(abbr, pred.tolist(), obs.tolist()), rel=1e-12)
    # The median of |x| is never below |median(x)|, so MSA is never below |SSPB|.
    assert _value("MSA", pred, obs) >= abs(_value("SSPB", pred, obs)) * (1 - 1e-15)


def test_pairs_close_to_equal_keep_their_digits():
    getcontext().prec = 60
    obs = np.array([1e5, 2.5e5, 3.3e5])
    pred = obs * (1 + np.array([1e-12, 3e-12, -2e-12]))
    logs = [(Decimal(float(p)) / Decimal(float(o))).ln() for p, o in zip(pred, obs)]
    exact_msa = 100 * (sorted(abs(x) for x in logs)[1].exp() - 1)
    exact_sspb = 100 * (sorted(logs)[1].exp() - 1)          # the middle log ratio is positive here
    assert float(exact_sspb) > 0
    for abbr, exact in (("MSA", exact_msa), ("SSPB", exact_sspb)):
        relative_error = abs((Decimal(_value(abbr, pred, obs)) - exact) / exact)
        assert relative_error < Decimal("1e-14"), (abbr, relative_error)


def test_mdape_skips_zero_observations_with_a_warning():
    pred, obs = [1.0, 2.0, 3.0, 5.0], [0.0, 0.0, 2.0, 4.0]
    value, messages = _run("MdAPE", pred, obs)
    assert messages == ["MdAPE skipped 2 points where the observation is 0."]
    assert value == pytest.approx(100 * (1 / 2 + 1 / 4) / 2, rel=1e-15)


@pytest.mark.parametrize("abbr", ["MSA", "SSPB"])
def test_msa_and_sspb_skip_pairs_with_a_value_of_0_or_less_with_a_warning(abbr):
    pred, obs = [1.0, 2.0, 3.0, 5.0, 8.0], [0.0, -1.0, 4.0, 5.0, 4.0]
    value, messages = _run(abbr, pred, obs)
    assert messages == [f"{abbr} skipped 2 points with a value of 0 or less."]
    assert value == pytest.approx(_value(abbr, [3.0, 5.0, 8.0], [4.0, 5.0, 4.0]), rel=1e-15)
    _, one = _run(abbr, [1.0, 2.0, 3.0], [0.0, 2.5, 4.0])
    assert one == [f"{abbr} skipped 1 point with a value of 0 or less."]


@pytest.mark.parametrize("abbr, pred, obs, reason", [
    ("MdAPE", [1.0, 2.0], [0.0, 0.0], "every observation is 0"),
    ("MSA", [1.0, 2.0], [-1.0, 0.0], "no point has both values above 0"),
    ("SSPB", [-1.0, 2.0], [1.0, -2.0], "no point has both values above 0"),
])
def test_no_pair_left_gives_nan_with_the_reason(abbr, pred, obs, reason):
    value, messages = _run(abbr, pred, obs)
    assert np.isnan(value)
    assert messages == [f"{abbr} is NaN because {reason}."]


@pytest.mark.parametrize("abbr", list(METHODS))
def test_a_perfect_forecast_gives_0_also_with_values_of_0_or_less(abbr):
    value, messages = _run(abbr, [0.0, -1.0, 2.0], [0.0, -1.0, 2.0])
    assert value == 0.0
    assert messages == ([] if abbr == "MdAPE" else [f"{abbr} skipped 2 points with a value of 0 or less."])
    value, messages = _run(abbr, [0.0, 0.0], [0.0, 0.0])
    assert value == 0.0
    assert messages == [f"{abbr} is set to 0.0 because the predictions equal the observations. The formula alone gives NaN."]


def test_mdape_counts_a_pair_whose_difference_overflows_with_its_true_ratio():
    # True ratios |e/obs| are 2, 4 and 8, so MdAPE is 400. An infinite first ratio would give 800.
    assert _value("MdAPE", [-1e308, 5.0, 9.0], [1e308, 1.0, 1.0]) == pytest.approx(400.0, rel=1e-15)


def test_msa_and_sspb_count_a_pair_whose_ratio_overflows_or_underflows():
    # ln of the first pair is +-1381.6 and finite; the middle two |ln| values are 0 and ln(1.1).
    assert _value("MSA", [1e300, 2.0, 3.0, 4.4], [1e-300, 2.0, 3.0, 4.0]) == pytest.approx(
        100 * (math.sqrt(1.1) - 1), rel=1e-14)
    assert _value("SSPB", [1e300, 2.0, 3.0, 4.4], [1e-300, 2.0, 3.0, 4.0]) == pytest.approx(
        100 * (math.sqrt(1.1) - 1), rel=1e-14)
    # Sorted ln values -1381.6, 0, 0, ln(1.1): the middle two are 0 and 0. An infinite first value would sort the same,
    # but a NaN would not; this checks that the underflowing ratio gives a finite, negative log.
    assert _value("SSPB", [1e-300, 2.0, 3.0, 4.4], [1e300, 2.0, 3.0, 4.0]) == 0.0
    # Middle two ln values: ln(1e-300 / 1e300), from ln(pred) - ln(obs) because the ratio underflows, and 0.
    getcontext().prec = 60
    half = (Decimal(1e-300) / Decimal(1e300)).ln() / 2
    exact = -100 * ((-half).exp() - 1)
    assert _value("SSPB", [1e-300, 1e-300, 3.0, 4.0], [1e300, 1e300, 3.0, 4.0]) == pytest.approx(float(exact), rel=1e-12)


@pytest.mark.parametrize("abbr, pred, obs", [
    ("MdAPE", [1e308] * 3, [1e-308] * 3),
    ("MSA", [1e308] * 3, [1e-308] * 3),
    ("SSPB", [1e-308] * 3, [1e308] * 3),
])
def test_a_result_beyond_the_float_range_gives_nan(abbr, pred, obs):
    value, messages = _run(abbr, pred, obs)
    assert np.isnan(value)
    assert messages == [f"{abbr} is NaN because the result overflows."]


@pytest.mark.parametrize("abbr", list(METHODS))
def test_unequal_weights_are_refused_and_equal_weights_give_the_unweighted_value(abbr):
    with pytest.raises(ValueError, match=f"{abbr} has no weighted form in this library"):
        getattr(ErrorMetrics(PRED, OBS, point_weights=[1.0, 2.0, 1.0, 1.0]), METHODS[abbr])()
    equal = getattr(ErrorMetrics(PRED, OBS, point_weights=[3.0] * 4), METHODS[abbr])()
    assert equal == _value(abbr, PRED, OBS)


@pytest.mark.parametrize("abbr, name, description", [
    ("MdAPE", "Median Absolute Percentage Error", "Median absolute percentage error"),
    ("MSA", "Median Symmetric Accuracy", "Median symmetric accuracy"),
    ("SSPB", "Symmetric Signed Percentage Bias", "Symmetric signed percentage bias"),
])
def test_registry_entries(abbr, name, description):
    metric = MetricRegistry.get_metric(abbr)
    assert metric.name == name
    assert metric.function.__name__ == METHODS[abbr]
    assert metric.description == description
    assert ErrorMetrics(PRED, OBS).get_metrics([abbr])[abbr] == pytest.approx(_value(abbr, PRED, OBS))
