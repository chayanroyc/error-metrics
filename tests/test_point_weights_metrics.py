"""Properties that every weighted metric must have, checked for each metric the registry marks weighted=True.

The checks are the ones of _weights_helpers.py. They are parametrized from the registry, so a metric that
is switched to weighted=True is covered at once, and one that is not weighted yet is not tested here. A
test at the end runs the same checks on test-only metrics (one correct family, one that ignores its
weights) so that the checks themselves are known to pass and to fail.

1. Integer weights equal repeated rows. 2. Weights are scale free. 3. Equal weights equal no weights, on the
fixtures of the edge-case, overflow, scaling and masked-array tests. 4. Unequal weights change the result of
every entry point (a call, get_metrics, all_metrics, get_metrics with ci, rank), or raise.
"""
import warnings
from unittest import mock

import numpy as np
import pytest

import _weights_helpers as H
from _metric_probe_kwargs import required_kwargs
import error_metrics.core as core
import error_metrics.ranking as ranking
from error_metrics import ErrorMetrics, MetricRegistry, rank
from error_metrics.core import _spec
from test_edge_case_rule import DEGENERATE_CASES, DOMAIN_WARNINGS, PERFECT_CASES
from test_tiny_huge_scaling import OBS as SCALE_OBS, PRED as SCALE_PRED, SCALES

WEIGHTED = H.weighted_metrics()


def _parametrize(abbrs):
    """An empty list of metrics gives one skipped test, not an error."""
    return pytest.mark.parametrize("abbr", abbrs if abbrs else [pytest.param(None, marks=pytest.mark.skip(
        reason="no metric is weighted yet"))])


# ---- fixtures for the equal-weights test ----

def _masked_cases():
    rng = np.random.default_rng(4)
    obs = 10 + 3 * np.sin(np.arange(30) / 4) + rng.normal(0, 0.3, 30)
    pred = 0.9 * obs + 1 + rng.normal(0, 0.5, 30)
    mask = np.zeros(30, dtype=bool)
    mask[[3, 11, 12]] = True
    return {
        "masked predictions": (np.ma.array(pred, mask=mask), obs),
        "masked observations": (pred, np.ma.array(obs, mask=mask)),
        "masked integers": (np.ma.array(np.round(pred), mask=mask), np.round(obs)),
    }


def _overflow_cases():
    from test_overflow_retry import CASES
    return CASES


def _scaling_cases():
    return {f"scale {scale:g}": (SCALE_PRED * scale, SCALE_OBS * scale) for scale in SCALES}


def _fixture_cases():
    return {**{f"perfect {k}": v for k, v in PERFECT_CASES.items()},
            **{f"degenerate {k}": v for k, v in DEGENERATE_CASES.items()},
            **_scaling_cases(), **_masked_cases(), **_overflow_cases()}


# ---- 1, 2: duplicate rows and scale ----

@_parametrize(WEIGHTED)
def test_integer_weights_equal_repeated_rows(abbr):
    H.check_duplicate_rows(abbr)


@_parametrize(WEIGHTED)
def test_weights_are_scale_free(abbr):
    H.check_scale(abbr)


@_parametrize(WEIGHTED)
def test_every_argument_of_a_weighted_metric_has_a_non_default_case(abbr):
    """A weighted metric with an argument not in EXTRA_ARGUMENTS would pass the checks on its defaults only."""
    missing = H.argument_names(abbr) - H.covered_argument_names(abbr)
    assert not missing, (f"{abbr} has arguments {sorted(missing)} that tests/_weights_helpers.py does not exercise; "
                         f"add cases to EXTRA_ARGUMENTS")


# ---- 3: equal weights ----

@_parametrize(WEIGHTED)
def test_equal_weights_equal_no_weights_on_the_fixtures(abbr):
    H.check_equal_weights_match_unweighted(abbr, _fixture_cases())


@_parametrize(WEIGHTED)
def test_nearly_equal_weights_match_on_the_edge_case_fixtures(abbr):
    cases = {**{f"perfect {k}": v for k, v in PERFECT_CASES.items()},
             **{f"degenerate {k}": v for k, v in DEGENERATE_CASES.items()}}
    H.check_nearly_equal_weights(abbr, cases)


@_parametrize(WEIGHTED)
def test_equal_weights_keep_the_documented_domain_warnings(abbr):
    function = MetricRegistry.get_metric(abbr).function
    for (name, case), text in DOMAIN_WARNINGS.items():
        if name != abbr:
            continue
        pred, obs = DEGENERATE_CASES[case]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            function(ErrorMetrics(pred, obs, point_weights=np.full(np.size(pred), 3.0)), **required_kwargs(abbr))
        assert H.metric_warning_texts(caught) == [text], (abbr, case)


# ---- 4: no entry point may ignore the weights ----

def _good_kind(abbr):
    """A kind of data on which the metric has a finite value, with its arguments."""
    for kind in H.tied_kinds(abbr):
        if kind in ("constant_obs", "constant_both", "zero_mean"):
            continue
        pred, obs = H.data(kind, 40, 21)
        arguments = H.argument_sets(abbr, 40)[0]
        if np.isfinite(H.run(abbr, pred, obs, None, arguments)).any():
            return pred, obs, arguments
    raise AssertionError(f"{abbr} has no finite value on any data kind")


def _intervals_text(result):
    return repr(sorted(result.intervals.items()))


def _drop_weights_in_resampling():
    """A patch under which every ErrorMetrics that a resample builds in get_metrics(ci=...) has no weights.

    The point value is computed by the instance that the caller built, so only the draws (and the BCa
    jackknife) lose the weights. A result that is the same under this patch does not carry the weights.
    """
    class Dropping(core.ErrorMetrics):
        def __init__(self, predictions, observations, point_weights=None):
            super().__init__(predictions, observations)

    return mock.patch.object(core, "ErrorMetrics", Dropping)


def _drop_weights_in_rank_resampling():
    """A patch under which rank's data-resampling check scores the draws without weights (the table is weighted)."""
    original = ranking._resample_check

    def unweighted(*args, **kwargs):
        return original(*args, **{**kwargs, "point_weights": None})

    return mock.patch.object(ranking, "_resample_check", unweighted)


def _rank_candidates(abbr, kind, n):
    """Three candidates of the same kind and quality as the observations, so that the order changes between draws."""
    pred, obs = H.data(kind, n, 21)
    return {"a": pred, "b": H.data(kind, n, 22)[0], "c": H.data(kind, n, 23)[0]}, obs


def check_entry_points(abbr):
    """Unequal weights must change every entry point, and every place that rebuilds the data must carry them."""
    pred, obs, arguments = _good_kind(abbr)
    n = len(pred)
    w = H.strong_weights(n)
    assert H.weighted_differs(abbr), f"{abbr} gives the same value with unequal weights"
    function = MetricRegistry.get_metric(abbr).function
    params = {abbr: arguments} if arguments else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = H.components(function(ErrorMetrics(pred, obs), **arguments))
        direct = H.components(function(ErrorMetrics(pred, obs, point_weights=w), **arguments))
        via_get = H.components(ErrorMetrics(pred, obs, point_weights=w).get_metrics([abbr], params=params)[abbr])
    assert not np.array_equal(plain, direct, equal_nan=True), f"{abbr} direct call ignores the weights"
    H.assert_close(via_get, direct, rtol=1e-12, label=f"{abbr} get_metrics against the direct call",
                   floor=H.data_floor(abbr, pred, obs, direct.size))
    # Intervals: finite, different from the unweighted ones, and different when the draws lose their weights.
    for method in ("percentile", "bca"):
        kwargs = dict(ci=0.9, n_boot=40, seed=1, method=method, params=params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            base = ErrorMetrics(pred, obs).get_metrics([abbr], **kwargs)
            weighted = ErrorMetrics(pred, obs, point_weights=w).get_metrics([abbr], **kwargs)
            with _drop_weights_in_resampling():
                dropped = ErrorMetrics(pred, obs, point_weights=w).get_metrics([abbr], **kwargs)
        for key, interval in weighted.intervals.items():
            assert np.isfinite(interval.low) and np.isfinite(interval.high), f"{abbr} {method} interval of {key} is not finite"
        assert _intervals_text(base) != _intervals_text(weighted), f"{abbr} {method} interval ignores the weights"
        assert _intervals_text(dropped) != _intervals_text(weighted), f"{abbr} {method} resamples drop the weights"
    # rank: the table, the resampling summary, and the summary when the resamples lose their weights.
    if abbr in H.OBSERVATION_ONLY:
        return
    name, ideals = H.rank_arguments(abbr)
    candidates, observations = _rank_candidates(abbr, "positive" if H.tied_kinds(abbr)[0] == "positive" else H.tied_kinds(abbr)[0], 60)
    ranked = dict(ideals=ideals, params=params, n_resamples=200, seed=1, nan_policy="drop_metric")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = rank(candidates, observations, [name], **ranked)
        weighted = rank(candidates, observations, [name], point_weights=H.strong_weights(60), **ranked)
        with _drop_weights_in_rank_resampling():
            dropped = rank(candidates, observations, [name], point_weights=H.strong_weights(60), **ranked)
    assert repr(base.raw) != repr(weighted.raw), f"{abbr} rank table ignores the weights"
    assert repr(base.resampling) != repr(weighted.resampling), f"{abbr} rank resampling ignores the weights"
    assert repr(dropped.resampling) != repr(weighted.resampling), f"{abbr} rank resamples drop the weights"
    assert repr(dropped.raw) == repr(weighted.raw)


def check_rank_stability_entry(abbrs):
    """rank with stability=True over several metrics: the table and the resampling change with the weights."""
    pairs = [H.rank_arguments(a) for a in abbrs]
    names = [name for name, _ in pairs]
    ideals = {k: v for _, i in pairs if i for k, v in i.items()} or None
    params = {a: required_kwargs(a) for a in abbrs if _spec(a).requires} or None
    candidates, obs = _rank_candidates(abbrs[0], "positive", 60)
    ranked = dict(ideals=ideals, params=params, stability=True, n_draws=100, n_resamples=100, seed=2,
                  nan_policy="drop_metric")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = rank(candidates, obs, names, **ranked)
        weighted = rank(candidates, obs, names, point_weights=H.strong_weights(60), **ranked)
        with _drop_weights_in_rank_resampling():
            dropped = rank(candidates, obs, names, point_weights=H.strong_weights(60), **ranked)
    assert repr(base.raw) != repr(weighted.raw)
    # The stability shares are computed from the raw table (which differs, above), so they need not differ
    # when one candidate wins on every metric; the run must still produce them.
    assert weighted.stability is not None
    assert repr(base.resampling) != repr(weighted.resampling)
    assert repr(dropped.resampling) != repr(weighted.resampling), "rank resamples drop the weights"


def check_all_metrics_entry(abbrs):
    """all_metrics with weights holds exactly these metrics, with the values of get_metrics, and changes them."""
    pred, obs = H.data("positive", 40, 21)
    pred = pred + 0.5  # no pair has prediction equal to observation, so a geometric mean of the errors is not 0
    pred[::5] = pred[::5] * 3  # some pairs fall outside the ratio bands, so a share (FAC2, AIndex, ...) is not 1
    w = H.unequal_weights(40)
    params = {a: required_kwargs(a) for a in abbrs if _spec(a).requires}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        weighted = ErrorMetrics(pred, obs, point_weights=w).all_metrics(params=params)
        plain = ErrorMetrics(pred, obs).all_metrics(params=params)
        assert {a for a in weighted} >= set(abbrs)
        for abbr in abbrs:
            got = H.components(weighted[abbr])
            via_get = H.components(ErrorMetrics(pred, obs, point_weights=w).get_metrics(
                [abbr], params={abbr: params[abbr]} if abbr in params else None)[abbr])
            H.assert_close(got, via_get, rtol=1e-12, label=f"{abbr} all_metrics",
                           floor=H.data_floor(abbr, pred, obs, got.size))
            assert not np.array_equal(got, H.components(plain[abbr]), equal_nan=True), f"{abbr} all_metrics ignores the weights"


@_parametrize(WEIGHTED)
def test_no_entry_point_ignores_unequal_weights(abbr):
    check_entry_points(abbr)


def test_rank_stability_changes_with_the_weights():
    if not WEIGHTED:
        pytest.skip("no metric is weighted yet")
    usable = [a for a in WEIGHTED if a not in H.OBSERVATION_ONLY and np.isfinite(H.run(a, *H.data("positive", 60, 21), None, H.argument_sets(a, 60)[0])).all()]
    check_rank_stability_entry(usable[:12])


def test_all_metrics_changes_every_weighted_metric():
    if not WEIGHTED:
        pytest.skip("no metric is weighted yet")
    check_all_metrics_entry(WEIGHTED)


# ---- the checks themselves, on test-only metrics ----

@pytest.fixture
def custom():
    with H.custom_metrics() as names:
        yield names


@pytest.mark.parametrize("abbr", H.GOOD_CUSTOM)
def test_the_checks_pass_for_correct_weighted_metrics(custom, abbr):
    H.check_duplicate_rows(abbr)
    H.check_scale(abbr)
    assert not H.argument_names(abbr) - H.covered_argument_names(abbr)
    H.check_equal_weights_match_unweighted(abbr, _fixture_cases())
    H.check_nearly_equal_weights(abbr, {**{f"perfect {k}": v for k, v in PERFECT_CASES.items()},
                                        **{f"degenerate {k}": v for k, v in DEGENERATE_CASES.items()}})
    check_entry_points(abbr)


def test_the_rank_stability_check_passes_for_correct_weighted_metrics(custom):
    check_rank_stability_entry(["TWMAE", "TWMSE"])


def test_the_rank_stability_check_fails_for_a_metric_that_ignores_its_weights(custom):
    with pytest.raises(AssertionError):
        check_rank_stability_entry(["TBAD"])


def test_all_metrics_check_passes_for_correct_weighted_metrics(custom):
    check_all_metrics_entry(list(H.GOOD_CUSTOM))


def test_the_checks_fail_for_a_metric_that_ignores_its_weights(custom):
    with pytest.raises(AssertionError):
        H.check_duplicate_rows("TBAD")
    with pytest.raises(AssertionError):
        check_entry_points("TBAD")
    with pytest.raises(AssertionError):
        check_all_metrics_entry(["TBAD"])
    assert not H.weighted_differs("TBAD")


def test_the_checks_fail_for_a_metric_that_uses_the_wrong_weight_scale(custom):
    """A metric that sums w * |d| with weights normalised to sum 1, then divides by N, does not match repeated rows."""
    def wrong(self):
        d = np.abs(self.diff)
        return float(np.mean(d) if self._w is None else np.sum(self._w * d) / self.N)

    MetricRegistry.register("Wrong scale", "TWRONG", best=0.0, weighted=True)(wrong)
    try:
        with pytest.raises(AssertionError):
            H.check_duplicate_rows("TWRONG")
    finally:
        MetricRegistry._unregister("TWRONG")


def test_the_registry_lists_match_the_facts():
    assert set(H.weighted_metrics()) | set(H.refused_metrics()) == set(MetricRegistry.get_all_metrics())
    assert not set(H.weighted_metrics()) & set(H.refused_metrics())
