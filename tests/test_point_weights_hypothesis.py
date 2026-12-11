"""Property-based tests of point_weights with Hypothesis (a test-only dependency).

For every metric the registry marks weighted, on random data with ties, zeros and wide magnitudes:

1. integer weights 0..5 give the same value as repeating each pair that many times;
2. float weights give the same value after they are multiplied by a constant;
3. equal weights, with or without zero-weight pairs, give exactly the unweighted value of the kept pairs.

The data lie on a power-of-two grid (k / 4 times 2 ** e), so the inputs are exact. Both sides of a property
must have the same NaN pattern. The run is derandomized with a bounded number of examples, so it is
repeatable and takes a few seconds per hundred metrics. The same properties run on test-only metrics, one
family that is correct and one that ignores its weights, so that the tests are known to pass and to fail.

The tolerance is 1e-7 of each component, plus 1e-7 of the data scale raised to the scale degree of the
metric (the floor for a component that is near 0). It is looser than in the fixed-data tests because
Hypothesis finds ill-conditioned inputs (a ratio of two nearly equal sums). A missing or wrongly scaled
weight still fails it, because that changes values by a relative 1e-2 or more.
"""
import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, given, settings, strategies as st  # noqa: E402

import numpy as np  # noqa: E402

import _weights_helpers as H  # noqa: E402

WEIGHTED = H.weighted_metrics()
RTOL = 1e-7
SETTINGS = settings(derandomize=True, deadline=None, max_examples=25, database=None,
                    suppress_health_check=list(HealthCheck))


def _accepted_kinds(abbr):
    """The kinds the metric accepts: plain data, constant observations, constant data, and zero-mean data."""
    return H.tied_kinds(abbr)


def _grid(kind, k_pred, k_obs, exponent):
    """Data of one kind from integer draws: values k / 4 (ties are likely), scaled by 2 ** exponent.

    constant_obs holds one observation value, constant_both one value for both series, and zero_mean mirrors the
    first half of each series with the opposite sign, so that a weight pattern mirrored the same way gives
    a mean of exactly 0.
    """
    p, o = np.array(k_pred, dtype=float) / 4, np.array(k_obs, dtype=float) / 4
    if kind == "continuous":  # positive, and every prediction differs from its observation (no exact-zero error)
        o = np.abs(o) + 0.25
        p = o + 0.125 * (1 + np.abs(p))
    elif kind in ("positive", "constant_obs", "constant_both"):
        p, o = np.abs(p) + 0.25, np.abs(o) + 0.25
        if kind == "constant_obs":
            o = np.full_like(o, o[0])
        elif kind == "constant_both":
            p = o = np.full_like(o, o[0])
    elif kind == "zeros":
        p, o = np.abs(p), np.abs(o)
    elif kind == "zero_predictions":
        p, o = np.abs(p), np.abs(o) + 0.25
    elif kind == "zero_mean":
        h = len(p) // 2
        p, o = np.r_[p[:h], -p[:h]], np.r_[o[:h], -o[:h]]
    return np.ldexp(p, exponent), np.ldexp(o, exponent)


@st.composite
def _case(draw, abbr, weights):
    """(pred, obs, weights, arguments); weights is 'counts' (integers 0..5) or 'floats'."""
    n = draw(st.integers(4, 12))
    kind = draw(st.sampled_from(_accepted_kinds(abbr)))
    exponent = draw(st.integers(-30, 30))
    k_pred = draw(st.lists(st.integers(-8, 8), min_size=n, max_size=n))
    k_obs = draw(st.lists(st.integers(-8, 8), min_size=n, max_size=n))
    pred, obs = _grid(kind, k_pred, k_obs, exponent)
    # The values stay below 2 ** 40, so no sum of the repeated rows overflows. With weights the sums are
    # weighted means and never overflow, so near the float range the two sides would differ by design (see
    # test_point_weights_helpers.py); the duplicate-rows property is only meant for ordinary magnitudes.
    assert max(np.abs(pred).max(), np.abs(obs).max()) < 2.0 ** 40
    if weights == "counts":
        w = np.array(draw(st.lists(st.integers(0, 5), min_size=n, max_size=n)), dtype=float)
    else:
        w = np.array(draw(st.lists(st.integers(0, 40), min_size=n, max_size=n)), dtype=float) / 8
    if kind == "zero_mean":  # mirror the weights, so that the weighted means are exactly 0
        h = n // 2
        w = np.r_[w[:h], w[:h]]
        n = 2 * h
    if np.count_nonzero(w) < 2 or len(np.unique(w[w > 0])) < 2:
        hypothesis.reject()  # at least two kept pairs, and weights that are not all equal
    return pred, obs, w, H.argument_sets(abbr, n)


def _same_pattern(abbr, pred, obs, got, expected, label):
    H.assert_close(got, expected, rtol=RTOL, label=label, floor=H.data_floor(abbr, pred, obs, got.size))


def property_duplicate_rows(abbr):
    @SETTINGS
    @given(_case(abbr, "counts"))
    def run(case):
        pred, obs, w, argument_sets = case
        counts = w.astype(int)
        for arguments in argument_sets:
            got = H.run(abbr, pred, obs, w, arguments)
            expected = H.run(abbr, np.repeat(pred, counts), np.repeat(obs, counts), None,
                             H.repeat_arguments(arguments, counts))
            _same_pattern(abbr, pred, obs, got, expected, f"{abbr} duplicate rows, arguments {sorted(arguments)}")
    run()


def property_scale(abbr):
    @SETTINGS
    @given(_case(abbr, "floats"), st.sampled_from([7.3, 1e-6, 1024.0, 0.1]))
    def run(case, factor):
        pred, obs, w, argument_sets = case
        for arguments in argument_sets:
            base = H.run(abbr, pred, obs, w, arguments)
            _same_pattern(abbr, pred, obs, H.run(abbr, pred, obs, w * factor, arguments), base, f"{abbr} weights x {factor}")
    run()


def property_equal_weights(abbr):
    @SETTINGS
    @given(_case(abbr, "counts"), st.sampled_from([1.0, 3.0, 0.25]))
    def run(case, level):
        pred, obs, w, argument_sets = case
        keep = w > 0
        equal = np.where(keep, level, 0.0)  # equal weights, with the zero-weight pairs kept as zeros
        arguments_all = argument_sets
        for arguments in arguments_all:
            kept_arguments = {k: (v[keep] if k in H.PER_POINT else v) for k, v in arguments.items()}
            got = H.run(abbr, pred, obs, equal, arguments)
            expected = H.run(abbr, pred[keep], obs[keep], None, kept_arguments)
            assert H.same_value(tuple(got.tolist()), tuple(expected.tolist())), (abbr, got, expected)
    run()


PROPERTIES = {
    "duplicate_rows": property_duplicate_rows,
    "scale": property_scale,
    "equal_weights": property_equal_weights,
}


def _parametrize(abbrs):
    return pytest.mark.parametrize("abbr", abbrs if abbrs else [pytest.param(None, marks=pytest.mark.skip(
        reason="no metric is weighted yet"))])


@_parametrize(WEIGHTED)
def test_integer_weights_equal_repeated_rows_on_random_data(abbr):
    property_duplicate_rows(abbr)


@_parametrize(WEIGHTED)
def test_weights_are_scale_free_on_random_data(abbr):
    property_scale(abbr)


@_parametrize(WEIGHTED)
def test_equal_weights_equal_the_unweighted_value_of_the_kept_pairs_on_random_data(abbr):
    property_equal_weights(abbr)


# ---- the properties on test-only metrics ----

@pytest.mark.parametrize("prop", sorted(PROPERTIES))
@pytest.mark.parametrize("abbr", H.GOOD_CUSTOM)
def test_the_properties_hold_for_correct_weighted_metrics(abbr, prop):
    with H.custom_metrics(abbr):
        PROPERTIES[prop](abbr)


def test_the_duplicate_rows_property_finds_a_metric_that_ignores_its_weights():
    with H.custom_metrics("TBAD"):
        with pytest.raises(AssertionError):
            property_duplicate_rows("TBAD")
