"""MB is the mean of the pairwise differences, so huge and nearly equal means do not cancel."""
import warnings
from fractions import Fraction

import numpy as np
import pytest

from error_metrics import ErrorMetrics


def _mb(pred, obs, weights=None):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return ErrorMetrics(pred, obs, point_weights=weights).get_metrics(["MB"])["MB"]


def _exact(pred, obs):
    return sum(Fraction(float(p)) - Fraction(float(o)) for p, o in zip(pred, obs)) / len(pred)


def test_nearly_equal_huge_means_keep_every_digit():
    pred, obs = [1e306] * 150, [1e306] * 149 + [2e306]
    assert _mb(pred, obs) == pytest.approx(float(_exact(pred, obs)), rel=2.3e-16)


def test_a_pair_that_cancels_in_the_sums_still_counts():
    pred, obs = [9e307, 9e307, -9e307, 1.0], [9e307, 9e307, -9e307, 2.0]
    assert _mb(pred, obs) == -0.25


def test_a_pair_difference_beyond_the_float_range_falls_back_to_the_two_means():
    pred, obs = [1.7e308, -1.7e308], [-1.7e308, 1.7e308]
    assert _mb(pred, obs) == 0.0


def test_the_overflow_retry_still_gives_the_documented_value():
    assert _mb([1e308, 1e308, 1.0], [1.0, 2.0, 3.0]) == pytest.approx(6.666666666666666e307, rel=1e-15)


def test_a_constant_error_is_returned_exactly():
    obs = np.arange(1.0, 98.0)
    assert _mb(obs + 0.125, obs) == 0.125
