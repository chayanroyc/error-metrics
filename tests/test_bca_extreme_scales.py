"""BCa intervals at extreme scales: finite bounds where the numbers allow them, otherwise NaN and a note, never an exception.

The acceleration is unchanged when the leave-one-out values are multiplied by a positive constant, so it is
computed on values scaled by a power of two. Before, errors of about 1e150 raised ``OverflowError`` (``spread ** 1.5``),
errors of about 1e-150 raised ``ZeroDivisionError``, and scales of 1e100 to 1e160 or values near 1e306 gave a NaN
acceleration and "ValueError: Quantiles must be in the range [0, 1]".
"""

import warnings

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricWarning
from error_metrics._intervals import acceleration, bca_bounds

SCALES = [1e-150, 1e-100, 1e100, 1e150, 1e300, 1e306]
POWERS_OF_TWO = [-498, -332, 332, 498, 996, 1016]  # 2 ** -498 is about 1e-150, 2 ** 1016 about 1e306
EQUIVARIANT = ["MB", "MAE", "RMSE", "MedAE"]       # the value is multiplied by the scale when the data are
RELATIVE_TOLERANCE = 1e-9                          # of the interval width; the largest difference measured is 2.4e-15


def _data(n=60, seed=7):
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=n)
    return obs + rng.normal(size=n), obs


def _bca(pred, obs, names, weights=None):
    """(result, warnings raised), with every warning recorded."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = ErrorMetrics(pred, obs, point_weights=weights).get_metrics(
            names, ci=0.95, n_boot=100, seed=3, method="bca")
    return result, caught


def _jackknife(scale, seed=0, n=30):
    return np.random.default_rng(seed).normal(size=n) * scale


@pytest.mark.parametrize("scale", [1e-300, 1e-160, 1e-150, 1e-100, 1.0, 1e100, 1e150, 1e160, 1e300, 1e307])
def test_acceleration_does_not_depend_on_the_scale(scale):
    expected = acceleration(_jackknife(1.0))
    assert np.isfinite(expected)
    assert acceleration(_jackknife(scale)) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("power", [-1000, -500, 500, 1000])
def test_acceleration_is_exactly_the_same_for_a_power_of_two(power):
    values = _jackknife(1.0)
    assert acceleration(np.ldexp(values, power)) == acceleration(values)


@pytest.mark.parametrize("power", [-990, -500, 500, 1000])
def test_acceleration_of_equal_values_is_zero(power):
    assert acceleration(np.full(10, np.ldexp(1.0, power))) == 0.0  # the mean of equal powers of two is exact
    assert acceleration(np.zeros(10)) == 0.0


@pytest.mark.parametrize("value, n", [(0.1, 3), (0.1, 7), (0.7, 50), (123.456, 10), (-2.3, 11)])
def test_acceleration_of_equal_values_that_round_in_the_mean_is_zero(value, n):
    assert acceleration(np.full(n, value)) == 0.0  # the float mean of these differs from the values


def test_acceleration_of_non_finite_values_is_nan_and_does_not_raise():
    for bad in (np.nan, np.inf, -np.inf):
        values = _jackknife(1.0)
        values[3] = bad
        assert np.isnan(acceleration(values))


def test_acceleration_returns_a_python_float():
    assert type(acceleration(_jackknife(1e150))) is float
    assert type(acceleration(np.zeros(4))) is float


def test_bca_bounds_gives_nan_and_a_note_when_the_acceleration_is_not_finite(monkeypatch):
    import error_metrics._intervals as intervals
    monkeypatch.setattr(intervals, "acceleration", lambda jackknife: np.nan)
    values = np.random.default_rng(1).normal(size=200)
    low, high, note = bca_bounds(values, 0.1, values[:20], 0.95)
    assert np.isnan(low) and np.isnan(high)
    assert note == "the acceleration could not be computed"


def test_bca_bounds_gives_nan_and_a_note_when_a_limit_is_outside_0_and_1(monkeypatch):
    import error_metrics._intervals as intervals
    monkeypatch.setattr(intervals, "ndtr", lambda x: np.float64(1.5))
    values = np.random.default_rng(1).normal(size=200)
    low, high, note = bca_bounds(values, 0.1, values[:20], 0.95)
    assert np.isnan(low) and np.isnan(high)
    assert note == "a limit of the interval could not be computed"


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("weighted", [False, True])
def test_get_metrics_with_bca_never_raises_and_each_nan_has_a_note(scale, weighted):
    pred, obs = _data()
    weights = np.random.default_rng(2).random(obs.size) + 0.1 if weighted else None
    names = ["MB", "MAE", "RMSE", "KGE", "R"] + ([] if weighted else ["MedAE"])
    result, caught = _bca(pred * scale, obs * scale, names, weights)
    assert all(issubclass(w.category, MetricWarning) for w in caught), [str(w.message) for w in caught]
    assert result.intervals
    for key, interval in result.intervals.items():
        if np.isnan(interval.low) or np.isnan(interval.high):
            assert any(note.startswith(key) for note in result.interval_notes), key
        else:
            assert np.isfinite(interval.low) and np.isfinite(interval.high) and interval.low <= interval.high, key
    # These values are finite at every scale above, so MB, MAE and RMSE have an interval.
    for key in ("MB", "MAE", "RMSE"):
        assert np.isfinite(result.intervals[key].low) and np.isfinite(result.intervals[key].high), key


@pytest.mark.parametrize("scale", [1e100, 1e150])
def test_mse_has_an_interval_while_its_value_is_finite(scale):
    pred, obs = _data()
    result, caught = _bca(pred * scale, obs * scale, ["MSE"])
    assert not caught
    assert np.isfinite(result["MSE"])
    assert np.isfinite(result.intervals["MSE"].low) and np.isfinite(result.intervals["MSE"].high)


@pytest.mark.parametrize("scale", [1e300, 1e306])
def test_mse_is_nan_with_a_note_when_its_value_overflows(scale):
    pred, obs = _data()
    with pytest.warns(MetricWarning, match="MSE is NaN because the result overflows"):
        result = ErrorMetrics(pred * scale, obs * scale).get_metrics(["MSE"], ci=0.95, n_boot=100, seed=3, method="bca")
    assert np.isnan(result.intervals["MSE"].low) and np.isnan(result.intervals["MSE"].high)
    assert any(note.startswith("MSE is undefined for the full data") for note in result.interval_notes)


@pytest.mark.parametrize("power", POWERS_OF_TWO)
@pytest.mark.parametrize("name, weighted", [(name, weighted) for name in EQUIVARIANT for weighted in (False, True)
                                             if not (weighted and name == "MedAE")])  # MedAE has no weighted form
def test_bounds_scale_with_the_data_for_a_power_of_two(power, name, weighted):
    pred, obs = _data()
    weights = np.random.default_rng(2).random(obs.size) + 0.1 if weighted else None
    base, caught = _bca(pred, obs, [name], weights)
    assert not caught
    scaled, caught = _bca(np.ldexp(pred, power), np.ldexp(obs, power), [name], weights)
    assert not caught
    width = np.ldexp(base.intervals[name].high - base.intervals[name].low, power)
    for end in ("low", "high"):
        expected = np.ldexp(getattr(base.intervals[name], end), power)
        got = getattr(scaled.intervals[name], end)
        assert np.isfinite(got)
        assert abs(got - expected) <= RELATIVE_TOLERANCE * width


@pytest.mark.parametrize("power", [-498, 996])
def test_mse_bounds_scale_with_the_square_of_a_power_of_two(power):
    pred, obs = _data()
    base, _ = _bca(pred, obs, ["MSE"])
    scaled, caught = _bca(np.ldexp(pred, power), np.ldexp(obs, power), ["MSE"])
    if power == 996:  # the squares are above the float range
        assert np.isnan(scaled.intervals["MSE"].low)
        assert any(issubclass(w.category, MetricWarning) for w in caught)
        return
    assert not caught
    width = np.ldexp(base.intervals["MSE"].high - base.intervals["MSE"].low, 2 * power)
    for end in ("low", "high"):
        expected = np.ldexp(getattr(base.intervals["MSE"], end), 2 * power)
        assert abs(getattr(scaled.intervals["MSE"], end) - expected) <= RELATIVE_TOLERANCE * width
