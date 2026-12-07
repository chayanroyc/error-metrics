"""Tie rules of QuantileDecomposition (equal observations) and Gini (equal predictions)."""
import itertools
import math
import warnings

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricWarning


def _quiet(metrics, method, *args):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(metrics, method)(*args)


# ------------------------------------------------------------ QuantileDecomposition

def _quantile_reference(pred, obs, n_bins):
    """The rule stated in the docstring, written with np.searchsorted on the group edges."""
    order = np.argsort(obs, kind="stable")
    sorted_obs = obs[order]
    squared = ((pred - obs) ** 2)[order]
    count = len(obs)
    sizes = [count // n_bins + (1 if j < count % n_bins else 0) for j in range(n_bins)]
    last = np.cumsum(sizes)
    edges = sorted_obs[last - 1]  # an empty group repeats the previous edge
    group = np.searchsorted(edges, sorted_obs, side="left")
    shares = [float(squared[group == j].sum()) / count for j in range(n_bins)]
    return (float(squared.sum()) / count, *shares)


@pytest.mark.parametrize("n_bins", [1, 2, 3, 4, 7, 12])
@pytest.mark.parametrize("n", [1, 2, 5, 12, 57, 200])
def test_quantile_matches_the_edge_rule_on_tied_observations(n, n_bins):
    rng = np.random.default_rng(100 * n + n_bins)
    obs = np.round(rng.gamma(2, 2, n))
    pred = np.round(obs + rng.normal(0, 2, n))
    got = _quiet(ErrorMetrics(pred, obs), "quantile_decomposition", n_bins)
    assert got == pytest.approx(_quantile_reference(pred, obs, n_bins), rel=1e-12, abs=1e-12)


def test_quantile_shares_add_up_to_the_mse_with_ties():
    rng = np.random.default_rng(3)
    obs = np.round(rng.gamma(2, 2, 100))
    pred = obs + rng.normal(0, 2, 100)
    result = _quiet(ErrorMetrics(pred, obs), "quantile_decomposition", 5)
    assert sum(result[1:]) == pytest.approx(result[0], rel=1e-12)


@pytest.mark.parametrize("n_bins", [2, 4, 6])
def test_quantile_does_not_depend_on_the_row_order(n_bins):
    rng = np.random.default_rng(8)
    obs = np.round(rng.gamma(2, 2, 60))
    pred = np.round(obs + rng.normal(0, 2, 60))
    base = _quiet(ErrorMetrics(pred, obs), "quantile_decomposition", n_bins)
    for _ in range(20):
        order = rng.permutation(60)
        assert _quiet(ErrorMetrics(pred[order], obs[order]), "quantile_decomposition", n_bins) == pytest.approx(base, rel=1e-12, abs=1e-14)


def test_quantile_empty_group_from_ties_warns_with_its_cause():
    metrics = ErrorMetrics([1, 2, 3, 5, 4], [2, 2, 4, 4, 6])
    with pytest.warns(MetricWarning) as record:
        metrics.quantile_decomposition(4)
    assert [str(w.message) for w in record] == [
        "QuantileDecomposition has 5 points and 4 bins, but equal observations stay in one bin, so 1 bin is empty."]
    with pytest.warns(MetricWarning) as record:
        ErrorMetrics([1, 2, 3, 5, 4, 5], [2, 2, 2, 2, 2, 6]).quantile_decomposition(4)
    assert [str(w.message) for w in record] == [
        "QuantileDecomposition has 6 points and 4 bins, but equal observations stay in one bin, so 2 bins are empty."]


def test_quantile_ties_with_fewer_points_than_bins_count_every_empty_group():
    with pytest.warns(MetricWarning) as record:
        result = ErrorMetrics([2, 3, 6], [1, 1, 4]).quantile_decomposition(5)
    assert [str(w.message) for w in record] == [
        "QuantileDecomposition has 3 points but 5 bins, and equal observations stay in one bin, so 3 bins are empty."]
    assert result == pytest.approx((3.0, 5 / 3, 0.0, 4 / 3, 0.0, 0.0))


def test_quantile_warning_keeps_its_text_without_ties():
    with pytest.warns(MetricWarning) as record:
        ErrorMetrics([2, 3, 6], [1, 2, 4]).quantile_decomposition(5)
    assert [str(w.message) for w in record] == ["QuantileDecomposition has 3 points but 5 bins, so at least 2 bins are empty."]


def test_quantile_no_warning_when_every_group_has_a_pair():
    obs = [1, 1, 2, 2, 3, 3, 4, 4]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ErrorMetrics([1, 2, 2, 2, 3, 4, 4, 5], obs).quantile_decomposition(4)


def test_quantile_perfect_forecast_with_ties_returns_zeros_without_warning():
    obs = [2, 2, 2, 2, 2]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ErrorMetrics(obs, obs).quantile_decomposition(4) == (0.0,) * 5


# ------------------------------------------------------------ Gini

def _gini_for_order(obs, order):
    """Score of one fixed order of the pairs, from the loop of the definition."""
    n = len(obs)
    total = float(np.sum(obs))
    cumulative = score = 0.0
    for k, i in enumerate(order, start=1):
        cumulative += obs[i] / total
        score += cumulative - k / n
    return score / n


def _gini_average_over_tied_orders(pred, obs):
    """Mean score over every order of the pairs inside each block of equal predictions, blocks from high to low."""
    blocks = [[i for i in range(len(pred)) if pred[i] == value] for value in sorted(set(pred), reverse=True)]
    scores = [
        _gini_for_order(obs, [i for block in orders for i in block])
        for orders in itertools.product(*(itertools.permutations(block) for block in blocks))
    ]
    return math.fsum(scores) / len(scores)


def test_gini_is_the_mean_score_over_all_orders_of_the_tied_pairs():
    rng = np.random.default_rng(7)
    checked = 0
    for _ in range(400):
        n = int(rng.integers(1, 8))
        pred = rng.integers(0, 3, n).astype(float)
        obs = rng.integers(0, 5, n).astype(float) if rng.random() < 0.5 else rng.uniform(0.5, 4, n)
        if obs.sum() == 0:
            continue
        got = ErrorMetrics(pred, obs).gini_coefficient()
        assert got == pytest.approx(_gini_average_over_tied_orders(pred, obs), rel=1e-12, abs=1e-14)
        checked += 1
    assert checked > 300


def test_gini_hand_examples():
    # The tied pair (obs 1 and obs 0) has the same mean share in either order, so the two rows score alike.
    assert ErrorMetrics([1, 1, 0], [1, 0, 0]).gini_coefficient() == pytest.approx(1 / 6)
    assert ErrorMetrics([1, 1, 0], [0, 1, 0]).gini_coefficient() == pytest.approx(1 / 6)
    assert ErrorMetrics([1, 1, 0], [0, 0, 1]).gini_coefficient() == pytest.approx(-1 / 3)
    assert ErrorMetrics([2, 2, 1, 1], [3, 1, 0, 0]).gini_coefficient() == pytest.approx(0.25)


@pytest.mark.parametrize("obs", [[1, 2, 3], [3, 2, 1], [5, 0, 0, 1], [-1, 4, 2], [2.5]])
def test_gini_of_constant_predictions_is_exactly_zero(obs):
    assert ErrorMetrics([7.0] * len(obs), obs).gini_coefficient() == 0.0
    assert ErrorMetrics([0.0] * len(obs), obs).gini_coefficient() == 0.0


def test_gini_does_not_depend_on_the_row_order():
    rng = np.random.default_rng(12)
    for n in (12, 200):
        obs = np.round(rng.gamma(2, 2, n))
        pred = np.round(obs + rng.normal(0, 2, n))
        base = ErrorMetrics(pred, obs).gini_coefficient()
        for order in [rng.permutation(n) for _ in range(20)] + [np.argsort(-pred), np.argsort(pred), np.argsort(obs)]:
            assert ErrorMetrics(pred[order], obs[order]).gini_coefficient() == pytest.approx(base, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("scale", [1e-300, 1e300])
def test_gini_with_ties_keeps_its_value_at_extreme_scales(scale):
    obs = np.array([3.0, 1.0, 0.0, 0.0, 2.0])
    pred = np.array([2.0, 2.0, 1.0, 1.0, 5.0])
    expected = ErrorMetrics(pred, obs).gini_coefficient()
    assert ErrorMetrics(pred, obs * scale).gini_coefficient() == pytest.approx(expected, rel=1e-12)
    assert ErrorMetrics(pred * scale, obs * scale).gini_coefficient() == pytest.approx(expected, rel=1e-12)
    assert ErrorMetrics([1, 1, 1], [1 * scale, 2 * scale, 3 * scale]).gini_coefficient() == 0.0


def test_gini_edge_cases_with_ties():
    with pytest.warns(MetricWarning, match="Gini is NaN because the observations sum to 0"):
        assert np.isnan(ErrorMetrics([1, 1, 0], [0, 0, 0]).gini_coefficient())
    with pytest.warns(MetricWarning, match="Gini is NaN because the observations sum to 0"):
        assert np.isnan(ErrorMetrics([1, 1, 1], [1, -1, 0]).gini_coefficient())
    # Gini has no perfect-forecast value, so a perfect forecast with ties returns the formula value and no warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ErrorMetrics([1, 1, 2], [1, 1, 2]).gini_coefficient() == pytest.approx(1 / 12)
        assert ErrorMetrics([2, 2, 2], [2, 2, 2]).gini_coefficient() == 0.0


def test_gini_without_ties_is_the_score_of_the_descending_prediction_order():
    # No equal predictions: the score is the plain cumulative-share formula in descending prediction order.
    rng = np.random.default_rng(5)
    for n in (1, 2, 9, 300):
        pred = rng.permutation(n).astype(float)
        obs = rng.uniform(0.1, 5, n)
        order = np.argsort(-pred)
        assert ErrorMetrics(pred, obs).gini_coefficient() == pytest.approx(_gini_for_order(obs, order), rel=1e-12)
