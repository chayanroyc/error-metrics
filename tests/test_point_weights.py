"""point_weights: validation, refusal, and the places that rebuild the data (intervals, rank, overflow retry).

No library metric needs to be weighted for these tests. Test-only metrics (see _weights_helpers.py) are
registered for the length of a test, so the infrastructure is proven on its own: the weights reach every
rebuilt ErrorMetrics, a refused metric raises, and the checks that need a weighted metric run.
"""
import warnings
from fractions import Fraction

import numpy as np
import pytest

import _weights_helpers as H
from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning, rank
from error_metrics._helpers import _ArgumentError
from error_metrics._pairs import cut_by_mask
from error_metrics._resample import _make_sampler, _resampling_rng
from _metric_probe_kwargs import required_kwargs
from test_warning_style import _check
from error_metrics.core import _MetricFacts, _names_text, _spec, _validate_facts
from error_metrics.ranking import _PointwiseTable, _resample_check, _resolve_metric

REFUSED = H.refused_metrics()
REFUSAL = "{} has no weighted form in this library; leave point_weights out to compute it"


def _data(n=30, seed=0):
    rng = np.random.default_rng(seed)
    obs = rng.gamma(4, 1.5, n) + 0.5
    pred = obs * rng.uniform(0.6, 1.4, n) + rng.normal(0, 0.5, n)
    return pred, obs


def _candidates(n=40, seed=1):
    pred, obs = _data(n, seed)
    rng = np.random.default_rng(seed + 100)
    return {"a": pred, "b": obs * rng.uniform(0.5, 1.5, n)}, obs


def _normalised(w):
    """The weights divided by their maximum, then by their sum; None when they are all equal."""
    w = np.asarray(w, dtype=float)
    if w.min() == w.max():
        return None
    scaled = w / w.max()
    return scaled / scaled.sum()


def _same_or_none(got, expected):
    if expected is None:
        assert got is None
    else:
        assert got is not None
        np.testing.assert_allclose(got, expected, rtol=1e-14, atol=0)


@pytest.fixture
def custom():
    with H.custom_metrics() as names:
        yield names


# ---- what the instance stores ----

def test_no_weights_and_equal_weights_keep_the_unweighted_path():
    pred, obs = _data()
    for weights in (None, np.full(30, 3.0), np.full(30, 3), [2.5] * 30):
        em = ErrorMetrics(pred, obs, point_weights=weights)
        assert em._w is None
        assert em._n_zero_weight == 0
        assert em.N == 30


def test_stored_weights_are_normalised_over_the_kept_pairs():
    pred, obs = _data()
    pred[2] = np.nan
    w = np.arange(30, dtype=float) % 7
    w[2] = 5.0  # a weight at a dropped pair does not count
    em = ErrorMetrics(pred, obs, point_weights=w)
    kept = np.isfinite(pred) & (w > 0)
    assert np.array_equal(em._keep_mask, kept)
    assert em.N == int(kept.sum())
    assert np.array_equal(em.predictions, pred[kept])
    _same_or_none(em._w, _normalised(w[kept]))
    assert em._w.sum() == pytest.approx(1.0, rel=1e-14)
    assert em._w.max() == pytest.approx(em._w.min() * w[kept].max() / w[kept].min(), rel=1e-12)


@pytest.mark.parametrize("scale", [1e300, 1e-300, 5e-324 * 4])
def test_extreme_weight_scales_do_not_overflow_or_vanish(scale):
    pred, obs = _data(12)
    w = (np.arange(12) % 4 + 1.0) * scale
    em = ErrorMetrics(pred, obs, point_weights=w)
    assert np.isfinite(em._w).all()
    assert em._w.sum() == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_allclose(em._w, ErrorMetrics(pred, obs, point_weights=np.arange(12) % 4 + 1.0)._w, rtol=1e-12)


def test_a_weight_that_underflows_after_scaling_counts_as_zero_weight(custom):
    pred, obs = _data(12)
    # 1e-300 / 1e300 is 0 in floating point, so that pair has no weight; 1 / 1e300 is not.
    w = np.array([1e300, 2.0, 1e-300, 1.0, 1e300, 5e299, 1.0, 3.0, 1e300, 1e-300, 7.0, 1e300])
    em = ErrorMetrics(pred, obs, point_weights=w)
    underflow = np.array([2, 9])
    assert not em._keep_mask[underflow].any() and em._keep_mask.sum() == 10
    assert em.N == 10 and em._n_zero_weight == 2 and em._n_dropped == 0 and em._inner_gap is True
    assert (em._w > 0).all() and em._w.sum() == pytest.approx(1.0, rel=1e-14)
    # The same pairs and weights with the two underflowing pairs removed by hand give the same result.
    keep = em._keep_mask
    twin = ErrorMetrics(pred[keep], obs[keep], point_weights=w[keep])
    np.testing.assert_array_equal(em._w, twin._w)
    assert H.same_value(em.get_metrics(["TWMAE", "TWVAR"])["TWVAR"], twin.get_metrics(["TWMAE", "TWVAR"])["TWVAR"])
    # The smallest positive float is lost once the share is divided by a sum above 2.
    tiny = ErrorMetrics(pred[:4], obs[:4], point_weights=[1.0, 1.0, 1.0, 5e-324])
    assert tiny.N == 3 and tiny._n_zero_weight == 1 and tiny._w is None
    assert ErrorMetrics(pred[:2], obs[:2], point_weights=[1.0, 5e-324]).N == 2
    # Intervals and rank agree with the stored weights: no draw sees a zero weight.
    H.RECORDED.clear()
    notes = ErrorMetrics(pred, obs, point_weights=w).get_metrics(["TREC"], ci=0.9, n_boot=12, seed=1).interval_notes
    assert all((r is None) or (r > 0).all() for r in H.RECORDED)
    assert "2 of 12 pairs had zero weight and were removed. The intervals use the 10 pairs that remain." in notes
    candidates, observations = _candidates(12)
    result = rank(candidates, observations, ["TWMAE"], point_weights=w)
    assert any("2 of 12 pairs had zero weight" in n for n in result.notes)


def test_zero_weight_pairs_are_removed_and_counted_apart_from_nan_pairs(custom):
    pred, obs = _data()
    pred[4] = np.nan
    w = np.arange(30, dtype=float) % 5
    em = ErrorMetrics(pred, obs, point_weights=w)
    zero_at_finite = int(((w == 0) & np.isfinite(pred)).sum())
    assert em._n_dropped == 1
    assert em._n_zero_weight == zero_at_finite
    assert em.N == 30 - 1 - zero_at_finite
    assert em._inner_gap  # interior zero-weight pairs are gaps
    keep = np.isfinite(pred) & (w > 0)
    twin = ErrorMetrics(pred[keep], obs[keep], point_weights=w[keep])
    for abbr in H.GOOD_CUSTOM:
        a = MetricRegistry.get_metric(abbr).function(em)
        b = MetricRegistry.get_metric(abbr).function(twin)
        assert H.same_value(a, b), abbr


def test_inner_gap_counts_zero_weight_pairs_like_nan_pairs():
    pred, obs = _data(10)
    w = np.ones(10)
    w[3] = 0.0
    w[4] = 2.0
    em = ErrorMetrics(pred, obs, point_weights=w)
    assert em._n_zero_weight == 1 and em._n_dropped == 0 and em._inner_gap is True
    edge = np.ones(10)
    edge[[0, 9]] = 0.0
    edge[3] = 2.0
    assert ErrorMetrics(pred, obs, point_weights=edge)._inner_gap is False  # leading and trailing drops are no gap
    nan = pred.copy()
    nan[3] = np.nan
    assert ErrorMetrics(nan, obs)._inner_gap is True


def _warning_texts(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = call()
    return value, [str(x.message) for x in caught if issubclass(x.category, MetricWarning)]


@pytest.mark.parametrize("method", ["MASE", "U2", "PCD", "PeakTiming"])
def test_time_order_metrics_see_zero_weight_gaps_like_nan_gaps(method):
    rng = np.random.default_rng(6)
    obs = np.round(rng.normal(10, 3, 12), 1)
    obs[4] = obs[3] + 5  # a peak for PeakTiming
    pred = obs + np.round(rng.normal(0, 1, 12), 1)
    w = np.ones(12)
    w[[2, 7]] = 0.0
    nan_pred = pred.copy()
    nan_pred[[2, 7]] = np.nan
    kwargs = {"PeakTiming": {"prominence": 0.0}}.get(method, {})
    got, got_texts = _warning_texts(lambda: ErrorMetrics(pred, obs, point_weights=w).get_metrics(
        [method], params={method: kwargs} if kwargs else None)[method])
    want, want_texts = _warning_texts(lambda: ErrorMetrics(nan_pred, obs).get_metrics(
        [method], params={method: kwargs} if kwargs else None)[method])
    assert H.same_value(got, want)
    assert got_texts and any("Inner gaps make the time steps uneven." in t for t in got_texts)
    # The count and the gap sentence match. Only the stated reason differs: zero weight, not NaN.
    assert [t.replace("with zero weight", "with NaN or infinite values") for t in got_texts] == want_texts


def test_mase_example_of_a_zero_one_mask():
    p = np.array([1, 2, 4, 3, 5, 6, 8, 7.0])
    o = np.array([1, 3, 3, 3, 6, 5, 9, 8.0])
    w = np.array([1, 1, 0, 1, 1, 1, 0, 1.0])
    _, texts = _warning_texts(lambda: ErrorMetrics(p, o, point_weights=w).get_metrics(["MASE"]))
    assert texts == ["MASE skipped 2 points with zero weight. Inner gaps make the time steps uneven."]


def test_time_order_notes_are_unchanged_without_zero_weights():
    pred, obs = _data(10)
    pred[3] = np.nan
    _, texts = _warning_texts(lambda: ErrorMetrics(pred, obs).get_metrics(["MASE"]))
    assert texts == ["MASE skipped 1 point with NaN or infinite values. Inner gaps make the time steps uneven."]
    _, texts = _warning_texts(lambda: ErrorMetrics(pred, obs, point_weights=None).get_metrics(["MASE"]))
    assert texts == ["MASE skipped 1 point with NaN or infinite values. Inner gaps make the time steps uneven."]


def test_a_nan_or_infinite_weight_is_accepted_at_a_dropped_pair():
    pred, obs = _data(12)
    pred[3], obs[5] = np.nan, np.inf
    w = np.arange(12) % 3 + 1.0
    base = ErrorMetrics(pred, obs, point_weights=w)
    for bad in (np.nan, np.inf, -np.inf, -2.0):
        w2 = w.copy()
        w2[3] = w2[5] = bad
        em = ErrorMetrics(pred, obs, point_weights=w2)
        np.testing.assert_array_equal(em._w, base._w)
        assert em.N == base.N


def test_masked_weights():
    pred, obs = _data(12)
    pred[3] = np.nan
    w = np.arange(12) % 3 + 1.0
    masked_at_dropped = np.ma.array(w, mask=np.arange(12) == 3)
    np.testing.assert_array_equal(ErrorMetrics(pred, obs, point_weights=masked_at_dropped)._w,
                                  ErrorMetrics(pred, obs, point_weights=w)._w)
    with pytest.raises(_ArgumentError, match="NaN or infinite value at a pair that has a finite"):
        ErrorMetrics(pred, obs, point_weights=np.ma.array(w, mask=np.arange(12) == 5))
    masked_pred = np.ma.array(pred, mask=np.arange(12) == 5)  # a masked prediction drops that pair, so its masked weight is fine
    ErrorMetrics(masked_pred, obs, point_weights=np.ma.array(w, mask=np.arange(12) == 5))
    integer = np.ma.array(np.arange(12) % 3 + 1, mask=np.arange(12) == 3)
    ErrorMetrics(pred, obs, point_weights=integer)


def test_weight_shapes():
    rng = np.random.default_rng(0)
    obs = rng.gamma(4, 1.5, (4, 3)) + 1
    pred = obs + rng.normal(0, 0.3, (4, 3))
    w = np.arange(12) % 4 + 1.0
    a = ErrorMetrics(pred, obs, point_weights=w.reshape(4, 3))
    b = ErrorMetrics(pred, obs, point_weights=w)
    np.testing.assert_array_equal(a._w, b._w)
    with pytest.raises(_ArgumentError, match=r"point_weights has shape \(3, 4\), but the observations have shape \(4, 3\)"):
        ErrorMetrics(pred, obs, point_weights=w.reshape(3, 4))
    with pytest.raises(_ArgumentError, match=r"point_weights has shape \(11,\)"):
        ErrorMetrics(pred, obs, point_weights=w[:11])
    with pytest.raises(_ArgumentError, match=r"point_weights has shape \(12, 1\)"):
        ErrorMetrics(pred.ravel(), obs.ravel(), point_weights=w.reshape(12, 1))


def test_integer_and_list_weights_equal_float_weights():
    pred, obs = _data(12)
    w = np.arange(12) % 3 + 1
    np.testing.assert_array_equal(ErrorMetrics(pred, obs, point_weights=w)._w,
                                  ErrorMetrics(pred, obs, point_weights=w.astype(float))._w)
    np.testing.assert_array_equal(ErrorMetrics(pred, obs, point_weights=list(w))._w,
                                  ErrorMetrics(pred, obs, point_weights=w.astype(float))._w)


# ---- labelled weights ----

def test_pandas_weights_are_checked_like_a_prediction():
    pd = pytest.importorskip("pandas")
    index = pd.Index(list("abcdefghij"))
    obs = pd.Series(np.arange(1.0, 11.0), index=index)
    pred = pd.Series(np.arange(1.5, 11.5), index=index)
    w = pd.Series(np.arange(10) % 3 + 1.0, index=index)
    em = ErrorMetrics(pred, obs, point_weights=w)
    np.testing.assert_array_equal(em._w, ErrorMetrics(pred, obs, point_weights=w.to_numpy())._w)
    with pytest.raises(ValueError, match=r"the indexes of the observations and point_weights differ.*"
                                         r"e\.g\. point_weights = point_weights\.reindex\(obs\.index\)"):
        ErrorMetrics(pred, obs, point_weights=w.iloc[::-1])
    with pytest.raises(ValueError, match="the indexes of the observations and point_weights differ"):
        ErrorMetrics(pred, obs, point_weights=pd.Series(w.to_numpy(), index=list("abcdefghiz")))
    with pytest.raises(ValueError, match=r"the indexes of the observations and the predictions differ.*e\.g\. pred = pred\.reindex"):
        ErrorMetrics(pred.iloc[::-1], obs, point_weights=w)  # the hint for a prediction is unchanged
    # Labels on one side only: the values pair by position.
    ErrorMetrics(pred.to_numpy(), obs.to_numpy(), point_weights=w)
    ErrorMetrics(pred, obs, point_weights=w.to_numpy())


class _FakeDataArray:
    """The attributes the label check reads from an xarray DataArray (xarray is not a dependency)."""

    def __init__(self, values, dims, coords):
        self._values = np.asarray(values, dtype=float)
        self.dims = tuple(dims)
        self.coords = {k: np.asarray(v) for k, v in coords.items()}
        self.shape = self._values.shape

    def __array__(self, dtype=None, copy=None):
        return self._values if dtype is None else self._values.astype(dtype)


def test_dataarray_weights_are_checked_like_a_prediction():
    v = np.arange(1.0, 7.0).reshape(2, 3)
    coords = {"y": [0, 1], "x": [10, 20, 30]}
    obs = _FakeDataArray(v, ("y", "x"), coords)
    pred = _FakeDataArray(v + 0.5, ("y", "x"), coords)
    w = np.array([[1.0, 2, 3], [4, 1, 2]])
    ErrorMetrics(pred, obs, point_weights=_FakeDataArray(w, ("y", "x"), coords))
    with pytest.raises(ValueError, match=r"coordinate 'x' differs between the observations and point_weights"):
        ErrorMetrics(pred, obs, point_weights=_FakeDataArray(w, ("y", "x"), {"y": [0, 1], "x": [10, 20, 31]}))
    with pytest.raises(ValueError, match=r"dimensions.*point_weights = point_weights\.transpose\(\*obs\.dims\)"):
        ErrorMetrics(pred, obs, point_weights=_FakeDataArray(w, ("x", "y"), coords))
    ErrorMetrics(pred, obs, point_weights=_FakeDataArray(w, ("y", "x"), {}))  # no coordinates on one side: by position


# ---- bad weights ----

def _bad_weight_cases():
    n = 12
    good = np.arange(n) % 3 + 1.0

    def with_value(i, value):
        w = good.copy()
        w[i] = value
        return w

    return {
        "negative": (with_value(4, -1.0), "negative value"),
        "nan at a kept pair": (with_value(4, np.nan), "NaN or infinite value"),
        "inf at a kept pair": (with_value(4, np.inf), "NaN or infinite value"),
        "-inf at a kept pair": (with_value(4, -np.inf), "NaN or infinite value"),
        "all zero": (np.zeros(n), "0 at every pair"),
        "wrong length": (good[:-1], r"point_weights has shape \(11,\)"),
        "too long": (np.r_[good, 1.0], r"point_weights has shape \(13,\)"),
        "scalar float": (2.0, "single number"),
        "scalar numpy": (np.float64(2.0), "single number"),
        "zero-d array": (np.array(2.0), "single number"),
        "boolean": (np.ones(n, dtype=bool), "bool values are not accepted"),
        "complex": (good.astype(complex), "complex128 values are not accepted"),
        "strings": (np.array(["1"] * n), "values are not accepted"),
        "None in a list": ([1.0] * (n - 1) + [None], "not accepted"),
    }


BAD_WEIGHTS = _bad_weight_cases()


@pytest.mark.parametrize("case", sorted(BAD_WEIGHTS))
def test_bad_weights_raise_a_clear_error(case):
    weights, text = BAD_WEIGHTS[case]
    pred, obs = _data(12)
    with pytest.raises(_ArgumentError, match=text):
        ErrorMetrics(pred, obs, point_weights=weights)
    assert issubclass(_ArgumentError, ValueError)


def test_weights_that_are_zero_everywhere_but_at_dropped_pairs_raise():
    pred, obs = _data(6)
    pred[5] = np.nan
    with pytest.raises(_ArgumentError, match="0 at every pair"):
        ErrorMetrics(pred, obs, point_weights=[0, 0, 0, 0, 0, 7.0])


def test_no_finite_pair_keeps_the_existing_error_text():
    with pytest.raises(ValueError, match="No valid data points"):
        ErrorMetrics([np.nan, np.nan], [1.0, 2.0], point_weights=[1.0, 2.0])


@pytest.mark.parametrize("case", sorted(BAD_WEIGHTS))
def test_rank_checks_the_weights_the_same_way(case):
    weights, text = BAD_WEIGHTS[case]
    candidates, obs = _candidates(12)
    with pytest.raises(_ArgumentError, match=text):
        rank(candidates, obs, ["MAE", "RMSE"], point_weights=weights)


# ---- refusal ----

def test_a_refused_custom_metric_raises_on_every_entry_point():
    with H.custom_metrics("TWMAE", "TREC", "TREF", "TNEST"):
        _refused_custom_metric_raises_on_every_entry_point()


def _refused_custom_metric_raises_on_every_entry_point():
    pred, obs = _data()
    w = H.unequal_weights(30)
    em = ErrorMetrics(pred, obs, point_weights=w)
    text = REFUSAL.format("TREF")
    with pytest.raises(_ArgumentError, match=text):
        MetricRegistry.get_metric("TREF").function(em)
    with pytest.raises(_ArgumentError, match=text):
        em.get_metrics(["TREF"])
    H.RECORDED.clear()
    with pytest.raises(_ArgumentError, match=text):
        em.get_metrics(["TREC", "TREF"])
    assert H.RECORDED == []  # the names are checked before any metric runs
    with pytest.raises(_ArgumentError, match=text):  # nested inside a weighted metric
        MetricRegistry.get_metric("TNEST").function(em)
    with pytest.raises(_ArgumentError, match=text):
        em.get_metrics(["TNEST"], ci=0.9, n_boot=5, seed=1)
    candidates, observations = _candidates()
    with pytest.raises(ValueError, match=text):
        rank(candidates, observations, ["TREF"], ideals={"TREF": 0.0}, point_weights=H.unequal_weights(40))


def test_a_refused_metric_names_no_other_text_and_is_computed_without_weights(custom):
    pred, obs = _data()
    assert MetricRegistry.get_metric("TREF").function(ErrorMetrics(pred, obs)) > 0
    # Equal weights are the unweighted case, so nothing is refused.
    assert MetricRegistry.get_metric("TREF").function(ErrorMetrics(pred, obs, point_weights=np.full(30, 2.0))) > 0


def test_a_refused_metric_does_not_block_the_weighted_ones_in_a_separate_call(custom):
    pred, obs = _data()
    em = ErrorMetrics(pred, obs, point_weights=H.unequal_weights(30))
    assert np.isfinite(em.get_metrics(["TWMAE"])["TWMAE"])


@pytest.mark.parametrize("abbr", REFUSED)
def test_every_refused_registry_metric_raises_with_weights(abbr):
    pred, obs = _data(40)
    w = H.unequal_weights(40)
    em = ErrorMetrics(pred, obs, point_weights=w)
    arguments = {abbr: required_kwargs(abbr)}
    text = REFUSAL.format(abbr)
    with pytest.raises(_ArgumentError, match=text):
        MetricRegistry.get_metric(abbr).function(em, **arguments[abbr])
    with pytest.raises(_ArgumentError, match=text):
        em.get_metrics([abbr], params=arguments if arguments[abbr] else None)
    name, ideals = H.rank_arguments(abbr)
    candidates, observations = _candidates()
    with pytest.raises(ValueError, match=text):
        rank(candidates, observations, [name], ideals=ideals, params=arguments if arguments[abbr] else None,
             point_weights=H.unequal_weights(40))


def test_the_refusal_is_not_an_overflow_retry_case(custom):
    """A refused metric on huge data raises at once: the retry never runs it."""
    pred, obs = _data()
    em = ErrorMetrics(pred * 2.0 ** 700, obs * 2.0 ** 700, point_weights=H.unequal_weights(30))
    with pytest.raises(_ArgumentError, match=REFUSAL.format("TREF")):
        MetricRegistry.get_metric("TREF").function(em)


def test_all_metrics_skips_refused_metrics_with_one_warning(custom):
    pred, obs = _data()
    em = ErrorMetrics(pred, obs, point_weights=H.unequal_weights(30))
    registry = MetricRegistry.get_all_metrics()
    names = [a for a in registry if not _spec(a).requires]
    refused = [a for a in names if not _spec(a).weighted]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = em.all_metrics()
    texts = H.metric_warning_texts(caught)
    assert len(texts) == 1
    assert texts[0].startswith("point_weights are set, so all_metrics skipped ")
    assert texts[0].endswith(_names_text(refused) + ". Leave point_weights out to compute them.")
    # The message follows the warning style (short plain sentences) apart from the list of names, which is
    # one element of its sentence, as in the warning about undefined resamples.
    _check(texts[0].replace(_names_text(refused), "NAMES"))
    assert f"skipped {len(refused)} metrics" in texts[0]
    assert set(result) == {a for a in names if _spec(a).weighted}
    assert {"TWMAE", "TWMSE", "TWVAR", "TBAD", "TREC"} <= set(result)
    assert "TREF" in refused and "TREF" not in result
    assert "\u2014" not in texts[0]


def test_all_metrics_warning_is_absent_without_weights_and_with_equal_weights(custom):
    pred, obs = _data()
    for weights in (None, np.full(30, 2.0)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = ErrorMetrics(pred, obs, point_weights=weights).all_metrics()
        assert not [t for t in H.metric_warning_texts(caught) if "point_weights" in t]
        assert "TREF" in result


def test_all_metrics_params_of_a_skipped_metric_do_not_raise(custom):
    pred, obs = _data()
    em = ErrorMetrics(pred, obs, point_weights=H.unequal_weights(30))
    params = {"EventScores": {"threshold": 3.0}, "TREF": {}}
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        result = em.all_metrics(params=params)
    assert "TREF" not in result


def test_all_metrics_values_equal_get_metrics_values(custom):
    pred, obs = _data()
    em = ErrorMetrics(pred, obs, point_weights=H.unequal_weights(30))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        every = em.all_metrics()
        for abbr in ("TWMAE", "TWMSE", "TWVAR"):
            assert H.same_value(every[abbr], em.get_metrics([abbr])[abbr])


# ---- registry facts ----

def test_every_builtin_metric_declares_weighted():
    for abbr in MetricRegistry.get_all_metrics():
        assert isinstance(_spec(abbr).weighted, bool), abbr


def test_validate_facts_requires_weighted_for_builtin_metrics_only_when_asked():
    undeclared = {"X": _MetricFacts(best=0.0)}
    _validate_facts(undeclared, {})  # custom metrics need not declare it
    with pytest.raises(ValueError, match="Facts of metric X: weighted is not declared"):
        _validate_facts(undeclared, {}, require_weighted=True)
    for value in (True, False):
        _validate_facts({"X": _MetricFacts(best=0.0, weighted=value)}, {}, require_weighted=True)
    for bad in ("yes", 1, 0.0):
        with pytest.raises(ValueError, match="weighted must be True or False"):
            _validate_facts({"X": _MetricFacts(best=0.0, weighted=bad)}, {})
    _validate_facts(dict(MetricRegistry._facts), None, require_weighted=True)


def test_register_validates_the_weighted_fact():
    with pytest.raises(ValueError, match="weighted must be True or False"):
        MetricRegistry.register("Bad", "BadWeightedZ", best=0.0, weighted="yes")(lambda self: 0.0)
    assert "BadWeightedZ" not in MetricRegistry.get_all_metrics()


def test_a_custom_metric_without_the_fact_counts_as_refused():
    MetricRegistry.register("Plain", "PlainCustomZ")(lambda self: 1.0)
    try:
        assert not _spec("PlainCustomZ").weighted
        pred, obs = _data()
        assert MetricRegistry.get_metric("PlainCustomZ").function(ErrorMetrics(pred, obs)) == 1.0
        with pytest.raises(_ArgumentError, match=REFUSAL.format("PlainCustomZ")):
            MetricRegistry.get_metric("PlainCustomZ").function(
                ErrorMetrics(pred, obs, point_weights=H.unequal_weights(30)))
    finally:
        MetricRegistry._unregister("PlainCustomZ")


# ---- confidence intervals rebuild the data ----

def _interval_data(n=36):
    pred, obs = _data(n, 3)
    pred[5] = np.nan
    w = H.unequal_weights(n).astype(float)
    w[[2, 9]] = 0.0
    w[5] = np.nan
    return pred, obs, w


def _expected_draws(em, n_boot, seed, method, kind="points", spec=None):
    """The normalised weights (or None) that each evaluation of the intervals must see, in order."""
    n = em.N
    sampler = _make_sampler(kind, n, spec)
    rng = _resampling_rng(seed)
    out = [_normalised(em._w[sampler(rng)]) for _ in range(n_boot)]
    if method == "bca":
        out += [_normalised(em._w[np.delete(np.arange(n), i)]) for i in range(n)]
    return out


@pytest.mark.parametrize("method", ["percentile", "bca"])
def test_interval_draws_carry_the_weights_of_the_drawn_pairs(custom, method):
    pred, obs, w = _interval_data()
    em = ErrorMetrics(pred, obs, point_weights=w)
    H.RECORDED.clear()
    result = em.get_metrics(["TREC"], ci=0.9, n_boot=15, seed=4, method=method)
    seen = H.RECORDED
    np.testing.assert_allclose(seen[0], em._w, rtol=1e-15)  # the point value
    expected = _expected_draws(em, 15, 4, method)
    assert len(seen) == 1 + len(expected)
    for got, want in zip(seen[1:], expected):
        _same_or_none(got, want)
    assert np.isfinite(result["TREC"])


def test_interval_draws_carry_the_weights_with_blocks_and_groups(custom):
    pred, obs, w = _interval_data()
    em = ErrorMetrics(pred, obs, point_weights=w)
    keep = em._keep_mask
    assert keep.size == 36 and em.N < 34  # a NaN pair and two zero-weight pairs are gone
    H.RECORDED.clear()
    em.get_metrics(["TREC"], ci=0.9, n_boot=8, seed=2, blocks=5)
    expected = _expected_draws(em, 8, 2, "percentile", "blocks", 5)
    for got, want in zip(H.RECORDED[1:], expected):
        _same_or_none(got, want)
    labels = np.arange(36) // 6
    H.RECORDED.clear()
    em.get_metrics(["TREC"], ci=0.9, n_boot=8, seed=2, blocks=labels)
    expected = _expected_draws(em, 8, 2, "percentile", "groups", cut_by_mask(labels, keep))
    assert len(H.RECORDED) == 9
    for got, want in zip(H.RECORDED[1:], expected):
        _same_or_none(got, want)


@pytest.mark.parametrize("method", ["percentile", "bca"])
def test_weights_change_the_interval(custom, method):
    pred, obs = _data(40, 7)
    kwargs = dict(ci=0.9, n_boot=60, seed=3, method=method)
    plain = ErrorMetrics(pred, obs).get_metrics(["TWMAE", "TWVAR"], **kwargs)
    weighted = ErrorMetrics(pred, obs, point_weights=H.unequal_weights(40)).get_metrics(["TWMAE", "TWVAR"], **kwargs)
    for key in plain.intervals:
        assert plain.intervals[key] != weighted.intervals[key], key
    assert plain["TWMAE"] != weighted["TWMAE"]


def test_equal_weights_give_the_unweighted_interval(custom):
    pred, obs = _data(40, 7)
    kwargs = dict(ci=0.9, n_boot=40, seed=3)
    plain = ErrorMetrics(pred, obs).get_metrics(["TWMAE"], **kwargs)
    equal = ErrorMetrics(pred, obs, point_weights=np.full(40, 4.0)).get_metrics(["TWMAE"], **kwargs)
    assert plain.intervals == equal.intervals and plain.interval_notes == equal.interval_notes


def test_interval_notes_name_the_zero_weight_pairs(custom):
    pred, obs = _data(40, 7)
    w = H.unequal_weights(40).astype(float)
    w[[1, 2, 3]] = 0.0
    notes = ErrorMetrics(pred, obs, point_weights=w).get_metrics(["TWMAE"], ci=0.9, n_boot=10, seed=1).interval_notes
    assert "3 of 40 pairs had zero weight and were removed. The intervals use the 37 pairs that remain." in notes
    pred[7] = np.nan
    notes = ErrorMetrics(pred, obs, point_weights=w).get_metrics(["TWMAE"], ci=0.9, n_boot=10, seed=1).interval_notes
    assert ("1 of 40 pairs were removed because the observation or the prediction was not finite. "
            "3 more pairs had zero weight and were removed too. The intervals use the 36 pairs that remain.") in notes
    w[[1, 2]] = 1.0
    notes = ErrorMetrics(pred, obs, point_weights=w).get_metrics(["TWMAE"], ci=0.9, n_boot=10, seed=1).interval_notes
    assert any("1 more pair had zero weight and was removed too." in n for n in notes)
    notes = ErrorMetrics(pred, obs, point_weights=w).get_metrics(["TWMAE"], ci=0.9, n_boot=10, seed=1, blocks=4).interval_notes
    assert any("after removing non-finite and zero-weight pairs" in n for n in notes)
    w[3] = 1.0
    notes = ErrorMetrics(pred, obs, point_weights=w).get_metrics(["TWMAE"], ci=0.9, n_boot=10, seed=1, blocks=4).interval_notes
    assert not any("zero weight" in n or "zero-weight" in n for n in notes)


def test_the_notes_of_a_nan_only_dataset_are_unchanged(custom):
    pred, obs = _data(40, 7)
    pred[7] = np.nan
    notes = ErrorMetrics(pred, obs).get_metrics(["TWMAE"], ci=0.9, n_boot=10, seed=1).interval_notes
    assert ("1 of 40 pairs were removed because the observation or the prediction was not finite. "
            "The intervals use the 39 pairs that remain.") in notes


# ---- rank ----

def _rank_weights(n=40):
    w = H.unequal_weights(n).astype(float)
    w[[3, 8]] = 0.0
    return w


def test_rank_scores_every_candidate_with_the_weights(custom):
    candidates, obs = _candidates()
    w = _rank_weights()
    result = rank(candidates, obs, ["TWMAE"], point_weights=w)
    plain = rank(candidates, obs, ["TWMAE"])
    keep = w > 0
    for name, series in candidates.items():
        expected = ErrorMetrics(series[keep], obs[keep], point_weights=w[keep]).get_metrics(["TWMAE"])["TWMAE"]
        assert result.raw[name]["TWMAE"] == expected
        assert result.raw[name]["TWMAE"] != plain.raw[name]["TWMAE"]
    assert any("2 of 40 pairs had zero weight and were removed for every candidate." == n for n in result.notes)


def test_rank_resamples_carry_the_weights_of_the_drawn_pairs(custom):
    candidates, obs = _candidates()
    w = _rank_weights()
    candidates["b"][11] = np.nan  # a candidate NaN removes the pair for everyone
    H.RECORDED.clear()
    rank(candidates, obs, ["TREC"], point_weights=w, n_resamples=12, seed=5)
    keep = np.isfinite(candidates["a"]) & np.isfinite(candidates["b"]) & (w > 0)
    kept_w = _normalised(w[keep])
    n = int(keep.sum())
    seen = H.RECORDED
    assert len(seen) == 2 + 12 * 2  # two scored candidates, then every draw scores both
    for got in seen[:2]:
        np.testing.assert_allclose(got, kept_w, rtol=1e-14)
    sampler, rng = _make_sampler("points", n, None), _resampling_rng(5)
    for b in range(12):
        want = _normalised(kept_w[sampler(rng)])
        for got in seen[2 + 2 * b:4 + 2 * b]:
            _same_or_none(got, want)


def test_rank_carries_the_weights_with_blocks_and_groups(custom):
    candidates, obs = _candidates()
    w = _rank_weights()
    keep = w > 0
    n = int(keep.sum())
    kept_w = _normalised(w[keep])
    H.RECORDED.clear()
    rank(candidates, obs, ["TREC"], point_weights=w, n_resamples=6, seed=5, blocks=5)
    sampler, rng = _make_sampler("blocks", n, 5), _resampling_rng(5)
    for b in range(6):
        want = _normalised(kept_w[sampler(rng)])
        for got in H.RECORDED[2 + 2 * b:4 + 2 * b]:
            _same_or_none(got, want)
    labels = np.arange(40) // 8
    H.RECORDED.clear()
    rank(candidates, obs, ["TREC"], point_weights=w, n_resamples=6, seed=5, blocks=labels)
    sampler, rng = _make_sampler("groups", n, labels[keep]), _resampling_rng(5)
    for b in range(6):
        want = _normalised(kept_w[sampler(rng)])
        for got in H.RECORDED[2 + 2 * b:4 + 2 * b]:
            _same_or_none(got, want)


def test_rank_with_stability_runs_and_changes_with_weights(custom):
    candidates, obs = _candidates()
    kwargs = dict(stability=True, n_draws=30, n_resamples=20, seed=1)
    plain = rank(candidates, obs, ["TWMAE", "TWMSE"], **kwargs)
    weighted = rank(candidates, obs, ["TWMAE", "TWMSE"], point_weights=H.unequal_weights(40), **kwargs)
    assert plain.raw != weighted.raw
    assert weighted.resampling is not None and weighted.resampling["n_resamples"] == 20


def test_rank_equal_weights_equal_no_weights(custom):
    candidates, obs = _candidates()
    kwargs = dict(stability=True, n_draws=30, n_resamples=15, seed=2)
    a = rank(candidates, obs, ["TWMAE", "TWMSE"], **kwargs)
    for weights in (None, np.full(40, 3.0)):
        b = rank(candidates, obs, ["TWMAE", "TWMSE"], point_weights=weights, **kwargs)
        assert repr(a.raw) == repr(b.raw) and a.order == b.order and a.notes == b.notes
        assert repr(a.resampling) == repr(b.resampling) and repr(a.stability) == repr(b.stability)


def test_rank_removes_zero_weight_pairs_for_every_candidate(custom):
    candidates, obs = _candidates()
    w = _rank_weights()
    keep = w > 0
    by_weights = rank(candidates, obs, ["TWMAE", "TWMSE"], point_weights=w)
    by_hand = rank({k: v[keep] for k, v in candidates.items()}, obs[keep], ["TWMAE", "TWMSE"], point_weights=w[keep])
    assert repr(by_weights.raw) == repr(by_hand.raw)


def test_rank_params_for_per_point_arguments_are_cut_by_the_combined_mask():
    from error_metrics.ranking import _align_per_point
    mask = np.array([True, False, True, True, False, True])
    params = {"INE": {"climatology": np.arange(6.0), "weights": np.arange(6.0) + 1}}
    out = _align_per_point(params, mask, ["INE"], (6,))
    np.testing.assert_array_equal(out["INE"]["climatology"], [0.0, 2.0, 3.0, 5.0])
    np.testing.assert_array_equal(out["INE"]["weights"], [1.0, 3.0, 4.0, 6.0])


def test_rank_labels_of_the_weights_are_checked_like_a_candidate(custom):
    pd = pytest.importorskip("pandas")
    index = pd.Index(list("abcdefghijklmnop"))
    obs = pd.Series(np.arange(1.0, 17.0) ** 1.2, index=index)
    candidates = {"a": obs * 1.1, "b": obs * 0.8 + 1}
    w = pd.Series(np.arange(16) % 4 + 1.0, index=index)
    rank(candidates, obs, ["TWMAE"], point_weights=w)
    with pytest.raises(ValueError, match="the indexes of the observations and point_weights differ"):
        rank(candidates, obs, ["TWMAE"], point_weights=w.iloc[::-1])
    rank(candidates, obs, ["TWMAE"], point_weights=w.to_numpy())  # no labels on the weights: by position


def test_the_pointwise_table_is_not_used_with_weights():
    rng = np.random.default_rng(0)
    obs = rng.gamma(4, 1.5, 30) + 1
    preds = {"a": obs + rng.normal(0, 1, 30), "b": obs * 1.1}
    specs = [_resolve_metric(name, None, None) for name in ("MAE", "RMSE")]
    assert _PointwiseTable.plan(obs, preds, ["a", "b"], specs, None, []) is not None
    assert _PointwiseTable.plan(obs, preds, ["a", "b"], specs, None, [], H.unequal_weights(30)) is None


def test_a_resample_without_positive_weight_is_unusable_not_a_crash(custom):
    candidates, obs = _candidates(12)
    w = np.r_[np.zeros(4), np.ones(8) * np.arange(1, 9)]
    specs = [_resolve_metric("TWMAE", None, None)]
    seen = {"n": 0}

    def sampler(rng):
        seen["n"] += 1
        return np.arange(4) if seen["n"] % 2 else np.arange(4, 12)  # odd draws hold zero weights only

    ranks, dropped, n_nan, n_unusable, n_no_metric = _resample_check(
        obs, candidates, ["a", "b"], specs, None, "promethee", "vector", 2.0, np.array([1.0]), "drop_candidate", 6,
        sampler, np.random.default_rng(0), point_weights=w)
    assert n_unusable == 3 and n_nan == 0
    assert (ranks[0] == 0).all() and (ranks[1] > 0).all()


# ---- the overflow retry keeps the weights ----

def _overflow_case():
    obs = np.arange(1.0, 11.0)
    pred = obs + 1.0
    pred[-1] = obs[-1] + 2.0 ** 520  # its square is infinite, but its weight is so small that the mean is finite
    w = np.r_[np.ones(9), 2.0 ** -30]
    return pred, obs, w


def test_the_overflow_retry_keeps_the_weights(custom):
    pred, obs, w = _overflow_case()
    em = ErrorMetrics(pred, obs, point_weights=w)
    with np.errstate(over="ignore"):
        assert not np.isfinite(np.square(pred - obs)[-1])
    ref = sum(Fraction(float(wi)) * (Fraction(float(p)) - Fraction(float(o))) ** 2
              for wi, p, o in zip(w, pred, obs)) / sum(Fraction(float(wi)) for wi in w)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        value = em.get_metrics(["TWMSE"])["TWMSE"]
    assert np.isfinite(value)
    assert value == pytest.approx(float(ref), rel=1e-12)
    # Without the weights the same data has no finite mean of squares.
    with pytest.warns(MetricWarning, match="TWMSE is NaN"):
        assert np.isnan(ErrorMetrics(pred, obs).get_metrics(["TWMSE"])["TWMSE"])


def test_rescaled_copy_keeps_the_weights_and_weights_its_means(custom):
    pred, obs, w = _overflow_case()
    em = ErrorMetrics(pred, obs, point_weights=w)
    twin = em._rescaled(25)
    assert twin._w is em._w
    assert twin.pred_mean == pytest.approx(np.ldexp(em.pred_mean, -25), rel=1e-12)
    assert twin.obs_mean == pytest.approx(np.ldexp(em.obs_mean, -25), rel=1e-12)
    assert em.obs_mean == pytest.approx(float(np.sum(em._w * obs)), rel=1e-15)
    assert em.obs_mean != pytest.approx(float(np.mean(obs)), rel=1e-6)
    plain = ErrorMetrics(pred, obs)
    assert plain._rescaled(25)._w is None
    assert plain._rescaled(25).pred_mean == _plain_mean(np.ldexp(pred, -25))


def _plain_mean(x):
    from error_metrics._helpers import _mean
    return _mean(x)


def test_weighted_means_of_a_constant_series_are_exact():
    pred, obs = _data(12)
    em = ErrorMetrics(np.full(12, 0.1), np.full(12, 7.3), point_weights=np.arange(12) % 5 + 1.0)
    assert em.pred_mean == 0.1 and em.obs_mean == 7.3
    em = ErrorMetrics(pred, obs, point_weights=np.arange(12) % 5 + 1.0)
    assert em.obs_mean == pytest.approx(np.average(obs, weights=np.arange(12) % 5 + 1.0), rel=1e-14)


# ---- INE ----

def test_ine_uses_the_point_weights_of_the_data():
    pred, obs = _data(30, 4)
    w = np.arange(30) % 4 + 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        by_data = ErrorMetrics(pred, obs, point_weights=w).get_metrics(["INE"])["INE"]
        by_argument = ErrorMetrics(pred, obs).get_metrics(["INE"], params={"INE": {"weights": w}})["INE"]
    np.testing.assert_allclose(by_data, by_argument, rtol=1e-12)
    assert by_data != ErrorMetrics(pred, obs).get_metrics(["INE"])["INE"]


@pytest.mark.parametrize("subtract_mean", [True, False])
def test_ine_with_point_weights_equals_ine_with_the_same_numbers_as_its_own_weights(subtract_mean):
    """Gaps, zero weights and a per-point climatology: both routes give the same six values (to rounding)."""
    rng = np.random.default_rng(7)
    n = 50
    obs = 10 + 3 * np.sin(np.arange(n) / 5) + rng.normal(0, 0.5, n)
    pred = 0.9 * obs + 1 + rng.normal(0, 0.6, n)
    clim = 9 + rng.normal(0, 0.3, n)
    pred[[4, 17]], obs[30] = np.nan, np.inf
    w = (np.arange(n) % 5 + 1.0) * 0.5
    w[[2, 11, 40]] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arguments = {"climatology": clim, "subtract_mean": subtract_mean}
        by_data = MetricRegistry.get_metric("INE").function(ErrorMetrics(pred, obs, point_weights=w), **arguments)
        by_argument = MetricRegistry.get_metric("INE").function(ErrorMetrics(pred, obs), weights=w, **arguments)
    assert np.all(np.isfinite(by_data))
    np.testing.assert_allclose(by_data, by_argument, rtol=1e-12)
    unweighted = MetricRegistry.get_metric("INE").function(ErrorMetrics(pred, obs), **arguments)
    assert not np.allclose(by_data, unweighted, rtol=1e-3)


def test_ine_refuses_two_sets_of_weights():
    pred, obs = _data(30, 4)
    w = np.arange(30) % 4 + 1.0
    with pytest.raises(_ArgumentError, match="INE got weights and the data has point_weights"):
        ErrorMetrics(pred, obs, point_weights=w).get_metrics(["INE"], params={"INE": {"weights": w}})
    with warnings.catch_warnings():  # equal point weights are no weights, so INE's own weights work
        warnings.simplefilter("ignore")
        ErrorMetrics(pred, obs, point_weights=np.full(30, 2.0)).get_metrics(["INE"], params={"INE": {"weights": w}})


def test_ine_climatology_is_cut_with_the_zero_weight_pairs():
    pred, obs = _data(30, 4)
    clim = np.round(np.random.default_rng(1).normal(5, 1, 30), 2)
    w = np.arange(30) % 4 + 0.0  # zeros included
    keep = w > 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = ErrorMetrics(pred, obs, point_weights=w).get_metrics(["INE"], params={"INE": {"climatology": clim}})["INE"]
        b = ErrorMetrics(pred[keep], obs[keep], point_weights=w[keep]).get_metrics(
            ["INE"], params={"INE": {"climatology": clim[keep]}})["INE"]
    np.testing.assert_allclose(a, b, rtol=1e-12)


def test_per_point_arguments_are_cut_with_the_zero_weight_pairs_in_rank_and_intervals():
    n = 40
    pred, obs = _data(n, 4)
    other = obs * np.random.default_rng(2).uniform(0.6, 1.4, n)
    clim = np.round(np.random.default_rng(1).normal(5, 1, n), 2)
    w = H.unequal_weights(n).astype(float)
    w[[3, 8, 20]] = 0.0
    keep = w > 0
    params, params_cut = {"INE": {"climatology": clim}}, {"INE": {"climatology": clim[keep]}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        by_weights = rank({"a": pred, "b": other}, obs, ["INE"], params=params, point_weights=w, n_resamples=12, seed=3)
        by_hand = rank({"a": pred[keep], "b": other[keep]}, obs[keep], ["INE"], params=params_cut,
                       point_weights=w[keep], n_resamples=12, seed=3)
        assert repr(by_weights.raw) == repr(by_hand.raw)
        assert repr(by_weights.resampling) == repr(by_hand.resampling)
        kwargs = dict(ci=0.9, n_boot=20, seed=3)
        ci_weights = ErrorMetrics(pred, obs, point_weights=w).get_metrics(["INE"], params=params, **kwargs)
        ci_hand = ErrorMetrics(pred[keep], obs[keep], point_weights=w[keep]).get_metrics(["INE"], params=params_cut, **kwargs)
        assert ci_weights.intervals == ci_hand.intervals
        assert ci_weights["INE"] == ci_hand["INE"]
        bca = dict(ci=0.9, n_boot=10, seed=3, method="bca")
        assert (ErrorMetrics(pred, obs, point_weights=w).get_metrics(["INE"], params=params, **bca).intervals
                == ErrorMetrics(pred[keep], obs[keep], point_weights=w[keep]).get_metrics(
                    ["INE"], params=params_cut, **bca).intervals)


def test_ine_without_weights_is_unchanged():
    pred, obs = _data(30, 4)
    w = np.arange(30) % 4 + 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = ErrorMetrics(pred, obs).get_metrics(["INE"], params={"INE": {"weights": w}})["INE"]
        again = ErrorMetrics(pred, obs, point_weights=None).get_metrics(["INE"], params={"INE": {"weights": w}})["INE"]
    assert base == again


# ---- documentation and the None path ----

@pytest.mark.parametrize("obj", [ErrorMetrics.__init__, rank])
def test_docstrings_describe_point_weights(obj):
    doc = obj.__doc__
    assert "point_weights" in doc and "weight 0" in doc and "weighted form" in doc
    assert "\u2014" not in doc and "\u2013" not in doc


def test_all_metrics_with_equal_weights_equal_all_metrics_without(custom):
    rng = np.random.default_rng(3)
    obs = rng.gamma(4, 1.5, 40) + 0.5
    pred = obs * rng.uniform(0.6, 1.4, 40) + rng.normal(0, 0.5, 40)
    params = {"EventScores": {"threshold": 3.0}, "ClassScores": {"threshold": 3.0}, "DiagRatios": {"threshold": 3.0},
              "PinballLoss": {"alpha": 0.9}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = ErrorMetrics(pred, obs).all_metrics(params=params)
        equal = ErrorMetrics(pred, obs, point_weights=np.full(40, 6.0)).all_metrics(params=params)
    assert list(plain) == list(equal)
    for key in plain:
        assert H.same_value(plain[key], equal[key]), key
