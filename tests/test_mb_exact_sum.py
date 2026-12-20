"""MB uses the exactly rounded sum when the float sum of the differences is zero up to rounding."""
import itertools
import warnings

import numpy as np
import pytest

import error_metrics.grouped as grouped_module
from error_metrics import ErrorMetrics, grouped_metrics, rank
from error_metrics._helpers import _differences_cancel, _mean
from error_metrics._intervals import mean_jackknife
from error_metrics.ranking import _PointwiseTable, _resolve_metric

FAIL_PRED = [1e16, 1.0, 1.0, -1e16]
FAIL_OBS = [1.0, 1.0, 1.0, 1.0]


def _mb(pred, obs, weights=None):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return ErrorMetrics(pred, obs, point_weights=weights).get_metrics(["MB"])["MB"]


@pytest.mark.parametrize("order", list(itertools.permutations(range(4))))
def test_cancelling_sum_gives_the_exact_value_in_every_row_order(order):
    pred, obs = np.array(FAIL_PRED)[list(order)], np.array(FAIL_OBS)[list(order)]
    assert _mb(pred, obs) == -0.5
    assert ErrorMetrics(pred, obs).mean_bias() == -0.5


def test_exact_value_is_one_sum_of_predictions_and_negated_observations():
    # fsum(pred) - fsum(obs) would give 0 here. The exact MB is 0.5.
    assert _mb([1e16, 1.0], [1e16, 0.0]) == 0.5


def test_documented_large_value_examples_still_hold():
    assert _mb([1e306] * 150, [1e306] * 149 + [2e306]) == -6.666666666666667e303
    assert _mb([9e307, 9e307, -9e307, 1.0], [9e307, 9e307, -9e307, 2.0]) == -0.25


def test_nan_pairs_are_left_out_of_the_exact_sum():
    pred = [np.nan, 1e16, 1.0, 1.0, -1e16, 5.0]
    obs = [3.0, 1.0, 1.0, 1.0, 1.0, np.nan]
    assert _mb(pred, obs) == -0.5


def test_unequal_weights_keep_the_weighted_value():
    weights = [4.0, 1.0, 2.0, 3.0]
    em = ErrorMetrics(FAIL_PRED, FAIL_OBS, point_weights=weights)
    assert em.mean_bias() == em._data_mean(em.diff)


def test_equal_weights_run_the_exact_path():
    assert _mb(FAIL_PRED, FAIL_OBS, weights=[2.0] * 4) == -0.5


def test_bca_interval_runs_and_the_value_is_exact():
    pred, obs = FAIL_PRED * 3, FAIL_OBS * 3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = ErrorMetrics(pred, obs).get_metrics(["MB"], ci=0.95, method="bca", seed=1)
    assert result["MB"] == -0.5


def test_grouped_fast_path_equals_the_reference_path_and_scores_the_triggering_group(monkeypatch):
    rng = np.random.default_rng(3)
    n_groups = grouped_module._FAST_MIN_GROUPS + 20
    obs = rng.normal(5.0, 2.0, (n_groups, 4))
    pred = obs + rng.normal(0.0, 1.0, obs.shape)
    pred[77], obs[77] = FAIL_PRED, FAIL_OBS
    seen = []
    real = grouped_module._fast_values

    def spy(*a, **k):
        values, trusted = real(*a, **k)
        seen.append(int(trusted.sum()))
        return values, trusted

    monkeypatch.setattr(grouped_module, "_fast_values", spy)
    fast = grouped_metrics(pred, obs, ["MB"], "rows")
    assert seen and seen[-1] == n_groups - 1  # every group but the triggering one was scored by the fast path
    monkeypatch.setattr(grouped_module, "_FAST", False)
    reference = grouped_metrics(pred, obs, ["MB"], "rows")
    a, b = fast.per_group["MB"], reference.per_group["MB"]
    assert a.tobytes() == b.tobytes()
    assert a[77] == -0.5


def test_pointwise_table_hands_a_triggering_draw_to_the_metric():
    n = 40
    obs = np.ones(n)
    pred = obs + np.random.default_rng(0).normal(0, 0.5, n)
    pred[3], pred[11] = 1e16, -1e16
    names = ["a"]
    table = _PointwiseTable(obs, {"a": pred}, names, [_resolve_metric("MB", {}, {})])
    both = np.arange(n)  # both extreme pairs, once each
    assert table.values("a", both, obs[both]) is None
    without = np.delete(np.arange(n), [3, 11])
    assert table.values("a", without, obs[without]) is not None


def test_rank_resampling_with_triggering_draws_equals_the_run_without_the_table(monkeypatch):
    n = 40
    rng = np.random.default_rng(1)
    obs = np.ones(n)
    a = obs + rng.normal(0, 0.5, n)
    a[3], a[11] = 1e16, -1e16
    cands = {"a": a, "b": obs + rng.normal(0, 0.4, n)}
    kw = dict(n_resamples=300, seed=2, stability=True, n_draws=10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fast = rank(cands, obs, ["MB", "MAE"], **kw)
        monkeypatch.setattr(_PointwiseTable, "plan", classmethod(lambda cls, *args, **kwargs: None))
        slow = rank(cands, obs, ["MB", "MAE"], **kw)
    assert np.array_equal(fast.resampling["ranks"], slow.resampling["ranks"])
    assert fast.resampling["p_rank1"] == slow.resampling["p_rank1"]
    assert fast.scores == slow.scores


def test_fast_jackknife_steps_aside_for_a_triggering_sample():
    pred, obs = np.array(FAIL_PRED), np.array(FAIL_OBS)
    assert mean_jackknife("MB", pred, obs) is None
    assert mean_jackknife("MAE", pred, obs) is not None


def test_fast_jackknife_matches_each_subset_when_only_a_subset_triggers():
    # The full sample does not trigger, but leaving out the last pair gives FAIL_PRED, FAIL_OBS, where MB is -0.5.
    pred, obs = np.array(FAIL_PRED + [1e10 + 1]), np.array(FAIL_OBS + [1.0])
    fast = mean_jackknife("MB", pred, obs)
    if fast is not None:
        keep = np.ones(pred.size, dtype=bool)
        for i in range(pred.size):
            keep[:] = True
            keep[i] = False
            assert fast[i] == pytest.approx(_mb(pred[keep], obs[keep]), rel=1e-9)


def _random_case(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 2001))
    kind = seed % 4
    obs = rng.normal(0.0, 3.0, n) if kind == 2 else rng.gamma(3.0, 2.0, n) + 1.0
    if kind == 1:
        obs = -obs
    pred = obs * rng.uniform(0.7, 1.3) + rng.normal(0.0, 1.0, n)
    if kind == 3:
        pred[rng.random(n) < 0.1] = np.nan
        obs[rng.random(n) < 0.05] = np.nan
    return pred, obs


@pytest.mark.parametrize("seed", range(300))
def test_ordinary_data_keeps_the_bits_of_the_plain_mean(seed):
    pred, obs = _random_case(seed)
    keep = np.isfinite(pred) & np.isfinite(obs)
    if keep.sum() < 1:
        pytest.skip("no pair")
    diff = pred[keep] - obs[keep]
    old = _mean(diff)
    assert not _differences_cancel(old, _mean(np.abs(diff)), diff.size)
    assert np.float64(_mb(pred, obs)).tobytes() == np.float64(old).tobytes()


@pytest.mark.parametrize("seed", range(40))
def test_unequal_weights_keep_the_old_weighted_value(seed):
    pred, obs = _random_case(seed)
    rng = np.random.default_rng(seed + 1000)
    weights = rng.lognormal(0.0, 1.0, obs.size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        em = ErrorMetrics(pred, obs, point_weights=weights)
        if em.N < 1:
            pytest.skip("no pair")
        value = em.mean_bias()
    assert np.float64(value).tobytes() == np.float64(em._data_mean(em.diff)).tobytes()
