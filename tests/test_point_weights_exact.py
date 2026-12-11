"""Exact arithmetic: weighted metrics against independent Fraction formulas.

tests/_weights_reference.py holds, for metrics whose value is rational (no log, arctan, or an inner square
root), the definition written with Fractions: sum(w f) / sum(w) for means, the population form for variances.
The data lie on a grid of quarters and the weights are integers or halves whose largest value and sum are
powers of two, so the library's normalisation is exact in floating point.

* The references themselves are validated now, against the library with no weights (all weights 1), and
  against repeated rows (weights are multiplicities): a Fraction result must be identical, not close.
* A metric that the registry marks weighted is then compared with its reference. A metric with a square root
  in its value (RMSE, RMSD, RRSE, RMSPE, CRMSE, STD, R) is compared through its square, which is a rational
  reference.

How close the library value must be to the correctly rounded reference (``bound_ulps``):

* EXACT metrics, 0 ulp. Their value is a weighted mean of products and sums of grid values, or a difference
  of two such means. With these weights every weight share, product and partial sum is exactly
  representable, so no rounding happens and any difference is a wrong formula.
* Square-root metrics, SQRT_ULPS. The library rounds a root and the test squares it, which rounds a second
  time; the inner formula can add a division. The bound leaves room for those roundings and is to be
  tightened once each metric has been measured.
* Every other metric, DEFAULT_ULPS (4). The value divides one exact sum by another, which rounds once
  (half an ulp), and some metrics then subtract that ratio from 1 or scale it by a constant, which adds
  one more rounding each. 4 ulp covers that and fails on any change of formula.

An ulp here is the spacing of floats at max(1, |reference|).
"""
import warnings

import numpy as np
import pytest

import _weights_reference as R
from _weights_helpers import custom_metrics, weighted_metrics
from error_metrics import ErrorMetrics, MetricRegistry

EPS = np.finfo(float).eps
EXACT = frozenset({"MB", "MAE", "MAGE", "CRPS", "MSE"})
SQRT_ULPS = 32
DEFAULT_ULPS = 4


def bound_ulps(abbr):
    """The allowed distance, in ulps, between the library value of abbr and the reference."""
    if abbr in EXACT:
        return 0
    return SQRT_ULPS if abbr in R.SQUARED else DEFAULT_ULPS


UNWEIGHTED_TOLERANCE = 1e-12
REFERENCED = sorted(R.REFERENCES)
WEIGHTED_AND_REFERENCED = sorted(set(weighted_metrics()) & set(R.REFERENCES))


def _cases(abbr):
    """(label, pred, obs, w) for every data set of the kinds the metric accepts."""
    _, kinds = R.REFERENCES[abbr]
    for kind in kinds:
        for i, (pred, obs, w) in enumerate(R.DATASETS[kind]):
            yield f"{kind}[{i}]", pred, obs, w


def _library(abbr, pred, obs, w=None):
    """The library value (squared for the metrics that hold a square root), or NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        em = ErrorMetrics(pred, obs, point_weights=w)
        value = MetricRegistry.get_metric(abbr).function(em, **R.ARGUMENTS.get(abbr, {}))
    if abbr in R.TUPLES:
        return tuple(value)
    value = value[0] if isinstance(value, tuple) else value
    return value ** 2 if abbr in R.SQUARED else value


def _each(reference, value):
    """(reference, library) pairs: one for a scalar metric, one per component for a tuple metric.

    A reference of None means the metric is undefined for the data, so the library value must be NaN.
    """
    if isinstance(reference, tuple):
        return list(zip(reference, value))
    return [(reference, value)]


def _parametrize(abbrs):
    return pytest.mark.parametrize("abbr", abbrs if abbrs else [pytest.param(None, marks=pytest.mark.skip(
        reason="no metric with an exact reference is weighted yet"))])


def test_every_reference_names_a_registered_metric_and_has_data():
    registered = set(MetricRegistry.get_all_metrics())
    assert set(R.REFERENCES) <= registered
    assert len(R.REFERENCES) >= 45
    assert R.SQUARED <= set(R.REFERENCES)
    for abbr in R.REFERENCES:
        assert list(_cases(abbr)), abbr


@pytest.mark.parametrize("abbr", REFERENCED)
def test_the_reference_equals_the_library_without_weights(abbr):
    """With all weights 1 the reference is the plain definition, so it must match the unweighted library value."""
    compared = 0
    for label, pred, obs, w in _cases(abbr):
        ones = [1] * len(pred)
        reference = R.evaluate(abbr, pred, obs, ones)
        value = _library(abbr, pred, obs)
        for part, got in _each(reference, value):
            if part is None:
                assert np.isnan(got), (abbr, label, got)
                continue
            compared += 1
            expected = float(part)
            assert abs(got - expected) <= UNWEIGHTED_TOLERANCE * max(1.0, abs(expected)), (abbr, label, got, expected)
    assert compared, f"{abbr}: the reference was undefined on every data set"


@pytest.mark.parametrize("abbr", REFERENCED)
def test_the_reference_treats_weights_as_multiplicities_exactly(abbr):
    """Weighted pairs and the same pairs repeated, with weight 1, give the identical Fraction."""
    for label, pred, obs, w in _cases(abbr):
        weighted = R.evaluate(abbr, pred, obs, w)
        p, o, ones = R.duplicated(pred, obs, w)
        repeated = R.REFERENCES[abbr][0](p, o, ones, **R.REFERENCE_ARGUMENTS.get(abbr, {}))
        assert weighted == repeated, (abbr, label, weighted, repeated)


@pytest.mark.parametrize("abbr", REFERENCED)
def test_the_reference_changes_with_the_weights(abbr):
    """The weights are not irrelevant to the reference: on some data set it differs from the unweighted value."""
    differs = False
    for label, pred, obs, w in _cases(abbr):
        if len({x for x in w if x > 0}) < 2:
            continue
        differs |= R.evaluate(abbr, pred, obs, w) != R.evaluate(abbr, pred, obs, [1] * len(pred))
    assert differs, abbr


def check_against_reference(abbr, reference=None, ulps=None):
    """The weighted library value of abbr against the Fraction reference of ``reference`` (default abbr)."""
    reference = reference or abbr
    ulps = bound_ulps(abbr) if ulps is None else ulps
    compared = 0
    for label, pred, obs, w in _cases(reference):
        exact = R.evaluate(reference, pred, obs, w)
        value = _library(abbr, pred, obs, w)
        for part, got in _each(exact, value):
            if part is None:
                assert np.isnan(got), (abbr, label, got)
                continue
            compared += 1
            expected = float(part)
            bound = ulps * EPS * max(1.0, abs(expected))
            assert abs(got - expected) <= bound, (abbr, label, got, expected, (got - expected) / EPS)
    assert compared


@_parametrize(WEIGHTED_AND_REFERENCED)
def test_the_weighted_library_value_equals_the_exact_reference(abbr):
    check_against_reference(abbr)


@_parametrize(WEIGHTED_AND_REFERENCED)
def test_the_weighted_library_value_equals_the_unweighted_value_on_repeated_rows(abbr):
    for label, pred, obs, w in _cases(abbr):
        p, o, _ = R.duplicated(pred, obs, w)
        repeated = _library(abbr, [float(x) for x in p], [float(x) for x in o])
        weighted = _library(abbr, pred, obs, w)
        assert np.array_equal(np.isnan(weighted), np.isnan(repeated)), (abbr, label)
        finite = ~np.isnan(np.asarray(repeated, dtype=float))
        assert np.asarray(weighted, dtype=float)[finite] == pytest.approx(
            np.asarray(repeated, dtype=float)[finite], rel=1e-12, abs=1e-12), (abbr, label)


def test_the_unweighted_and_weighted_paths_agree_for_all_ones_on_the_reference_data():
    """Equal weights are the unweighted case, so any metric gives the same value (bit for bit)."""
    for abbr in REFERENCED:
        for label, pred, obs, w in _cases(abbr):
            a = _library(abbr, pred, obs)
            b = _library(abbr, pred, obs, [3] * len(pred))
            assert np.array_equal(a, b, equal_nan=True), (abbr, label)


def test_the_comparison_runs_on_test_only_weighted_metrics():
    """The exact comparison is exercised before any library metric is weighted: a weighted mean absolute error and
    mean squared error match their references bit for bit, and a metric that ignores its weights does not."""
    with custom_metrics("TWMAE", "TWMSE", "TBAD"):
        check_against_reference("TWMAE", "MAE", ulps=0)
        check_against_reference("TWMSE", "MSE", ulps=0)
        with pytest.raises(AssertionError):
            check_against_reference("TBAD", "MAE", ulps=0)
