"""MB uses the exactly rounded sum when the differences cancel or when the largest one dwarfs their mean."""
import itertools
import math
import warnings
from fractions import Fraction

import numpy as np
import pytest

import error_metrics.grouped as grouped_module
from error_metrics import ErrorMetrics, grouped_metrics, rank
from error_metrics._helpers import _differences_cancel, _mb_needs_exact_sum, _mean, bn
from error_metrics._intervals import mean_jackknife
from error_metrics.ranking import _PointwiseTable, _resolve_metric

FAIL_PRED = [1e16, 1.0, 1.0, -1e16]
FAIL_OBS = [1.0, 1.0, 1.0, 1.0]
# Cases where the float mean of pred - obs rounds badly although the sum is not zero up to rounding.
WIDE_CASES = [
    ([1.125899906842624e16, 24.0, -1.125899906842624e16], [1.0, 1.0, 1.0], 7.0),
    ([1e16, 42.0, -1e16], [0.0, 1.0, 0.0], 13.666666666666666),
]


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
    assert _mb(pred[:-1], obs[:-1]) == -0.5
    assert mean_jackknife("MB", pred, obs) is None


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


@pytest.mark.parametrize("pred, obs, exact", WIDE_CASES)
@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_a_large_difference_that_dwarfs_the_mean_gives_the_exact_value_in_every_row_order(pred, obs, exact, order):
    p, o = np.array(pred)[list(order)], np.array(obs)[list(order)]
    assert _mb(p, o) == exact
    assert ErrorMetrics(p, o).mean_bias() == exact


def test_grouped_fast_path_scores_a_group_whose_largest_difference_dwarfs_the_mean():
    rng = np.random.default_rng(5)
    n_groups = grouped_module._FAST_MIN_GROUPS + 20
    obs = rng.normal(5.0, 2.0, (n_groups, 3))
    pred = obs + rng.normal(0.0, 1.0, obs.shape)
    pred[123], obs[123] = WIDE_CASES[1][0], WIDE_CASES[1][1]
    seen = []
    real = grouped_module._fast_values

    def spy(*a, **k):
        values, trusted = real(*a, **k)
        seen.append(int(trusted.sum()))
        return values, trusted

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(grouped_module, "_fast_values", spy)
        fast = grouped_metrics(pred, obs, ["MB"], "rows")
        assert seen and seen[-1] == n_groups - 1
        mp.setattr(grouped_module, "_FAST", False)
        reference = grouped_metrics(pred, obs, ["MB"], "rows")
    a, b = fast.per_group["MB"], reference.per_group["MB"]
    assert a.tobytes() == b.tobytes()
    assert a[123] == 13.666666666666666


def test_pointwise_table_hands_a_draw_whose_largest_difference_dwarfs_the_mean_to_the_metric():
    n = 40
    obs = np.zeros(n)
    obs[1] = 1.0
    pred = np.random.default_rng(0).normal(0, 0.5, n) + 1.0
    pred[0], pred[1], pred[2] = 1e16, 42.0, -1e16
    pred[4:] = obs[4:] + np.random.default_rng(1).normal(0, 0.5, n - 4)
    table = _PointwiseTable(obs, {"a": pred}, ["a"], [_resolve_metric("MB", {}, {})])
    draw = np.array([0, 1, 2])
    assert table.values("a", draw, obs[draw]) is None
    other = np.arange(4, 20)
    assert table.values("a", other, obs[other]) is not None


def test_fast_jackknife_steps_aside_when_only_a_subset_has_a_dwarfing_difference():
    pred, obs = np.array([1e16, 42.0, -1e16, 1e11]), np.array([0.0, 1.0, 0.0, 0.0])
    diff = pred - obs
    full_mean = _mean(diff)
    assert np.abs(diff).max() <= 2.0 ** 20 * abs(full_mean)  # the full sample does not meet the rule
    assert _mb(pred[:3], obs[:3]) == 13.666666666666666  # the subset without the last pair does
    assert mean_jackknife("MB", pred, obs) is None


def _adversarial_case(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 51))
    pairs = 1 if n < 5 or rng.random() < 0.5 else 2
    # An obs entry of v counts as -v in the difference, so a pair in obs must carry the opposite sign.
    pred, obs = [], []
    for _ in range(pairs):
        x = float(10.0 ** rng.uniform(15, 17)) * rng.choice([-1.0, 1.0])
        y = -x * (1.0 + rng.integers(-3, 4) * 2.0 ** -52) if rng.random() < 0.5 else -x
        for v in (x, y):  # v is the wanted difference at this pair
            if rng.random() < 0.5:
                pred.append(v), obs.append(0.0)
            else:
                pred.append(0.0), obs.append(-v)
    while len(pred) < n:
        pred.append(float(rng.choice([-1, 1]) * 10.0 ** rng.uniform(-2, 3)))
        obs.append(float(10.0 ** rng.uniform(-2, 3)))
    order = rng.permutation(n)
    return np.array(pred)[order], np.array(obs)[order]


def _exact_mean(pred, obs):
    return sum(Fraction(float(p)) - Fraction(float(o)) for p, o in zip(pred, obs)) / len(pred)


def test_mb_is_accurate_on_20000_adversarial_cases():
    bad = []
    for seed in range(20000):
        pred, obs = _adversarial_case(seed)
        exact = _exact_mean(pred, obs)
        value = _mb(pred, obs)
        error = abs(Fraction(value) - exact)
        if not (error <= Fraction(1, 10 ** 8) * abs(exact) if exact != 0 else error <= Fraction(1, 10 ** 8)):
            bad.append((seed, value, float(exact)))
    assert not bad, bad[:5]


def _fires(pred, obs):
    keep = np.isfinite(pred) & np.isfinite(obs)
    diff = pred[keep] - obs[keep]
    mean = _mean(diff)
    return diff, mean, bool(_mb_needs_exact_sum(mean, np.abs(diff).max(), diff.size, lambda: _mean(np.abs(diff))))


def test_ordinary_data_keeps_the_plain_mean_and_a_firing_case_is_within_one_ulp_of_exact():
    fired = 0
    for seed in range(300):
        pred, obs = _random_case(seed)
        if (np.isfinite(pred) & np.isfinite(obs)).sum() < 1:
            continue
        diff, old, fires = _fires(pred, obs)
        value = _mb(pred, obs)
        if fires:
            fired += 1
            exact = float(_exact_mean(pred[np.isfinite(pred) & np.isfinite(obs)], obs[np.isfinite(pred) & np.isfinite(obs)]))
            assert abs(value - exact) <= np.spacing(abs(exact))
        else:
            assert np.float64(value).tobytes() == np.float64(old).tobytes()
    print("combined rule fires on", fired, "of 300 ordinary cases")


def test_the_rule_on_numbers_and_arrays():
    def never():
        raise AssertionError("the mean of |d| is not needed")

    assert _mb_needs_exact_sum(0.0, 1.0, 5, never)  # a mean of 0 with a nonzero largest difference
    assert not _mb_needs_exact_sum(0.0, 0.0, 5, never)  # every difference is 0
    assert not _mb_needs_exact_sum(1.0, 2.0 ** 20, 5, never)  # the ratio is not above the limit
    assert _mb_needs_exact_sum(1.0, 2.0 ** 20 * (1 + 1e-12), 5, never)
    assert not _mb_needs_exact_sum(np.nan, 1.0, 5, never)
    assert not _mb_needs_exact_sum(1.0, np.inf, 5, never)
    # With 2**33 pairs the cancel rule holds where the ratio rule does not: |mean| = 1, max = 1e6, mean(|d|) = 1e6.
    assert _mb_needs_exact_sum(1.0, 1e6, 2 ** 33, lambda: 1e6)
    out = _mb_needs_exact_sum(np.array([0.0, 1.0, np.nan, 1e-4]), np.array([1.0, 1.0, 1.0, 1e3]), 4, never)
    assert out.tolist() == [True, False, False, True]


def _exact_mbd(pred, obs):
    """100 * mean(pred - obs) / mean(obs) from exact rational arithmetic."""
    n = len(pred)
    mean_diff = sum(Fraction(p) - Fraction(o) for p, o in zip(pred, obs)) / n
    return 100 * mean_diff / (sum(Fraction(o) for o in obs) / n)


MBD_CASES = [
    ([1.125899906842624e16, 24.0, -1.125899906842624e16], [1.0, 1.0, 1.0], 700.0),
    ([1e16, 42.0, -1e16], [0.0, 1.0, 0.0], 4100.0),
]


@pytest.mark.parametrize("pred, obs, exact", MBD_CASES)
@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_mbd_uses_the_exact_mean_difference_when_mb_does(pred, obs, exact, order):
    p, o = np.array(pred)[list(order)], np.array(obs)[list(order)]
    assert _exact_mbd(p, o) == exact
    value = ErrorMetrics(p, o).get_metrics(["MBD"])["MBD"]
    assert abs(value - exact) <= math.ulp(exact)
    assert abs(ErrorMetrics(p, o).mean_bias_difference() - exact) <= math.ulp(exact)


def test_mbd_unequal_weights_keep_the_weighted_value():
    pred, obs = MBD_CASES[0][0], MBD_CASES[0][1]
    em = ErrorMetrics(pred, obs, point_weights=[4.0, 1.0, 2.0])
    assert em.mean_bias_difference() == 100 * (em._nan_mean(em.diff) / em.obs_mean)


@pytest.mark.parametrize("seed", range(100))
def test_mbd_ordinary_data_keeps_the_bits_of_the_plain_mean(seed):
    pred, obs = _random_case(seed)
    keep = np.isfinite(pred) & np.isfinite(obs)
    if keep.sum() < 1:
        pytest.skip("no pair")
    em = ErrorMetrics(pred, obs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = em.mean_bias_difference()
    old = 100 * (bn.nanmean(em.diff) / em.obs_mean) if em.obs_mean != 0 else np.nan
    assert np.float64(value).tobytes() == np.float64(old).tobytes() or (np.isnan(value) and np.isnan(old))
