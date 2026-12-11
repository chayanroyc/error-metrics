"""Rm when r^2 and r0^2 are equal or nearly equal, and the identity behind its formula.

r^2 - r0^2 = W (b * sxy - a * stt)^2 / (s_y * s_t * stt), with W the total weight, a and b the means of the
observations and predictions, sxy = sum(obs pred), stt = sum(pred^2), s_y and s_t the sums of squared deviations.
The tests check the identity in exact arithmetic and the library value against an exact reference.
"""
import warnings
from decimal import Decimal, localcontext
from fractions import Fraction as F

import numpy as np
import pytest

from error_metrics import ErrorMetrics
from error_metrics._helpers import _accurate_sum

EPS = np.finfo(float).eps

# Observations that sum to 0 (the case that gave about 1e-8 of noise), and data that do not.
ZERO_SUM = [3, -1, 4, -1, -5, 9, -2, -6, 5, 3, -5, 8, 9, -7, 9, 3, -2, -3, 8, -4, 6, -2, -6, -22]
FIXED = {
    "zero mean": ZERO_SUM,
    "ties": [2, 2, 3, 3, 3, 5, 5, 1, 1, 4],
    "negative": [-5, -3.5, -8, -2.25, -6, -4, -9.5, -1],
    "nearly constant": [5.000001, 4.999999, 5.0, 5.000002, 4.999998, 5.000001],
}


def _sums(pred, obs, weights):
    w = [F(x) for x in weights]
    total = sum(w)
    p, o = [F(float(x)) for x in pred], [F(float(x)) for x in obs]
    a = sum(wi * y for wi, y in zip(w, o)) / total
    b = sum(wi * x for wi, x in zip(w, p)) / total
    sxy = sum(wi * x * y for wi, x, y in zip(w, p, o))
    stt = sum(wi * x * x for wi, x in zip(w, p))
    s_y = sum(wi * (y - a) ** 2 for wi, y in zip(w, o))
    s_t = sum(wi * (x - b) ** 2 for wi, x in zip(w, p))
    cross = sum(wi * (x - b) * (y - a) for wi, x, y in zip(w, p, o))
    return w, total, p, o, a, b, sxy, stt, s_y, s_t, cross


def r2_and_r0(pred, obs, weights=None):
    """(r^2, r0^2, identity right-hand side) from the definitions, as Fractions."""
    w, total, p, o, a, b, sxy, stt, s_y, s_t, cross = _sums(pred, obs, weights or [1] * len(pred))
    r2 = cross * cross / (s_y * s_t)
    k = sxy / stt
    r0 = 1 - sum(wi * (y - k * x) ** 2 for wi, x, y in zip(w, p, o)) / s_y
    return r2, r0, total * (b * sxy - a * stt) ** 2 / (s_y * s_t * stt), total * (b * cross - a * s_t) ** 2 / (s_y * s_t * stt)


def exact_rm(pred, obs):
    """r^2 (1 - sqrt(|r^2 - r0^2|)) from the exact fractions, the root taken with 60 digits."""
    r2, r0, _, _ = r2_and_r0(pred, obs)
    with localcontext() as ctx:
        ctx.prec = 60
        dec = lambda x: Decimal(x.numerator) / Decimal(x.denominator)  # noqa: E731
        return dec(r2) * (1 - dec(abs(r2 - r0)).sqrt())


def ulps(value, reference):
    """Distance of value from the Decimal reference in spacings of the floats at max(1, |reference|)."""
    return float(abs(Decimal(value) - reference)) / np.spacing(max(1.0, abs(float(reference))))


def rm(pred, obs, weights=None):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return ErrorMetrics(pred, obs, point_weights=weights).get_metrics(["Rm"])["Rm"]


@pytest.mark.parametrize("name", sorted(FIXED))
@pytest.mark.parametrize("factor", [F(1), F(7, 3), F(-1, 2)])
def test_the_difference_of_r2_and_r0_squared_equals_the_closed_form_exactly(name, factor):
    obs = FIXED[name]
    pred = [float(F(x) * factor + F(i % 3, 7)) for i, x in enumerate(obs)]  # a scaled, shifted copy plus a pattern
    for weights in (None, [1 + (i * 5) % 4 for i in range(len(obs))]):
        r2, r0, form, centred_form = r2_and_r0(pred, obs, weights)
        assert r2 - r0 == form == centred_form
        assert form >= 0


def test_the_closed_form_is_zero_when_the_means_are_zero_and_pred_is_proportional():
    pred = [0.5 * x for x in ZERO_SUM]
    r2, r0, form, _ = r2_and_r0(pred, ZERO_SUM)
    assert r2 == r0 and form == 0


@pytest.mark.parametrize("factor", [0.5, 0.7, 2.5, -1.3])
def test_rm_is_accurate_when_r2_equals_r0_squared(factor):
    """The old value was off by 1e-8 here: the difference of two rounded values is noise of 1e-16, and its root is 1e-8."""
    obs = np.array(ZERO_SUM, dtype=float)
    pred = factor * obs
    reference = exact_rm(pred, obs)
    assert ulps(rm(pred, obs), reference) <= 4
    assert abs(rm(pred, obs) - 1.0) < 1e-14


def test_rm_is_accurate_on_a_zero_mean_series_with_noise():
    rng = np.random.default_rng(35)
    obs = rng.normal(0, 1, 24)
    obs -= obs.mean()
    pred = 0.9 * obs + rng.normal(0, 0.2, 24)
    pred -= pred.mean()
    assert ulps(rm(pred, obs), exact_rm(pred, obs)) <= 4


@pytest.mark.parametrize("name", ["zero mean", "ties", "negative"])  # r^2 itself is well conditioned here
def test_rm_stays_within_4_ulp_of_the_exact_value(name):
    obs = np.array(FIXED[name], dtype=float)
    pred = 0.8 * obs + np.cos(np.arange(obs.size))
    assert ulps(rm(pred, obs), exact_rm(pred, obs)) <= 4


def test_rm_is_at_most_1_when_r2_rounds_above_1():
    obs = np.array([3.0, -1.0, 4.0, -1.0, -5.0])
    assert rm(2.5 * obs, obs) <= 1.0


def test_weighted_rm_equals_rm_of_the_repeated_pairs_when_pred_is_proportional_to_obs():
    obs, counts = np.array(ZERO_SUM[:6], dtype=float), [1, 2, 3, 1, 2, 1]
    weighted = rm(0.7 * obs, obs, counts)
    repeated = rm(0.7 * np.repeat(obs, counts), np.repeat(obs, counts))
    assert abs(weighted - repeated) <= 4 * EPS
    assert abs(weighted - 1.0) <= 4 * EPS


def test_the_accurate_sum_keeps_digits_that_a_plain_sum_loses():
    values = np.array([1e16, 1.0, -1e16, 1.0] * 250 + [0.25])
    assert _accurate_sum(values) == 500.25
    assert _accurate_sum([]) == 0.0 and _accurate_sum([3.5]) == 3.5


def test_tiny_predictions_are_not_called_constant():
    """Predictions about 1e-170 times the observations: their squares round to 0, and the warning says so."""
    from error_metrics import MetricWarning

    obs = np.array([1.0, 2.0, 3.0, 5.0])
    em = ErrorMetrics(obs * 1e-170, obs)
    with pytest.warns(MetricWarning) as caught:
        em.get_metrics(["Rm", "GTcriteria"])
    texts = [str(w.message) for w in caught]
    assert all("constant" not in t for t in texts)
    assert any("Rm is NaN" in t and "squares round to 0" in t for t in texts)
    assert any(t.startswith("GTcriteria is NaN because the predictions are so small") and "R^2, k, R0^2 and R0'^2 are NaN" in t for t in texts)


def test_zero_predictions_keep_their_causes():
    from error_metrics import MetricWarning

    obs = np.array([1.0, 2.0, 3.0, 5.0])
    with pytest.warns(MetricWarning) as caught:
        ErrorMetrics(np.zeros(4), obs).get_metrics(["GTcriteria"])
    assert str(caught[0].message) == (
        "GTcriteria is NaN because the predictions are constant, so R^2 and R0'^2 are NaN. "
        "Also, every prediction is 0, so k and R0^2 are NaN."
    )
