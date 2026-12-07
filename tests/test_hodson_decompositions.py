"""Tests for the three MSE decompositions of Hodson, Over and Foks (2021)."""
import re
import warnings

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning

RNG = np.random.default_rng(20210)
OBS = RNG.normal(10, 3, 57)
PRED = 0.8 * OBS + RNG.normal(1.5, 2, 57)


def _quiet(metrics, method, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(metrics, method)(*args, **kwargs)


def test_registry_entries():
    expected = {
        "BVdecomposition": ("Bias-Variance Decomposition", "bias_variance_decomposition"),
        "BDSdecomposition": ("Bias-Distribution-Sequence Decomposition", "bias_distribution_sequence_decomposition"),
        "QuantileDecomposition": ("Quantile Decomposition", "quantile_decomposition"),
    }
    for abbr, (name, method) in expected.items():
        info = MetricRegistry.get_metric(abbr)
        assert info.name == name
        assert info.function.__name__ == method


def test_hand_example_reversed_series():
    metrics = ErrorMetrics([3, 2, 1], [1, 2, 3])
    assert metrics.bias_variance_decomposition() == pytest.approx((8 / 3, 0, 8 / 3))
    assert metrics.bias_distribution_sequence_decomposition() == pytest.approx((8 / 3, 0, 0, 8 / 3))


def test_hand_example_bias_and_wrong_spread():
    # e = [1, 2, 3, 4]: mean 2.5, MSE 7.5, Bias^2 6.25, Var(e) 1.25. Sorted pairing gives the same errors.
    metrics = ErrorMetrics([2, 4, 6, 8], [1, 2, 3, 4])
    assert metrics.bias_variance_decomposition() == pytest.approx((7.5, 6.25, 1.25))
    assert metrics.bias_distribution_sequence_decomposition() == pytest.approx((7.5, 6.25, 1.25, 0.0))


def test_hand_example_bias_and_wrong_order():
    # e = [5, 2, 0, 1]: mean 2, MSE 7.5, Bias^2 4, Var(e) 3.5. Sorted pred minus sorted obs = [2, 2, 2, 2].
    metrics = ErrorMetrics([6, 4, 3, 5], [1, 2, 3, 4])
    assert metrics.bias_variance_decomposition() == pytest.approx((7.5, 4.0, 3.5))
    assert metrics.bias_distribution_sequence_decomposition() == pytest.approx((7.5, 4.0, 0.0, 3.5))
    assert metrics.quantile_decomposition(2) == pytest.approx((7.5, 7.25, 0.25))
    assert metrics.quantile_decomposition() == pytest.approx((7.5, 6.25, 1.0, 0.0, 0.25))


@pytest.mark.parametrize("n_bins", [1, 3, 10])
def test_parts_sum_to_mse_on_random_data(n_bins):
    metrics = ErrorMetrics(PRED, OBS)
    bv = metrics.bias_variance_decomposition()
    bds = metrics.bias_distribution_sequence_decomposition()
    quantile = metrics.quantile_decomposition(n_bins)
    mse = float(np.mean((PRED - OBS) ** 2))
    assert bv[0] == pytest.approx(mse, rel=1e-12)
    assert bv[1] + bv[2] == pytest.approx(mse, rel=1e-12)
    assert bds[0] == pytest.approx(mse, rel=1e-12)
    assert sum(bds[1:]) == pytest.approx(mse, rel=1e-12)
    assert len(quantile) == n_bins + 1
    assert quantile[0] == pytest.approx(mse, rel=1e-12)
    assert sum(quantile[1:]) == pytest.approx(mse, rel=1e-12)


def test_default_parts_sum_to_mse():
    quantile = ErrorMetrics(PRED, OBS).quantile_decomposition()
    assert len(quantile) == 5
    assert sum(quantile[1:]) == pytest.approx(quantile[0], rel=1e-12)


def test_sequence_is_never_negative():
    rng = np.random.default_rng(5)
    for _ in range(300):
        n = int(rng.integers(2, 40))
        obs = rng.normal(0, 5, n)
        pred = obs + rng.normal(0, 2, n) if rng.random() < 0.5 else rng.normal(0, 5, n)
        _, _, distribution, sequence = ErrorMetrics(pred, obs).bias_distribution_sequence_decomposition()
        assert distribution >= 0
        assert sequence >= 0


@pytest.mark.parametrize("n_bins", [1, 2, 4, 7])
def test_quantile_shares_match_numpy_reference(n_bins):
    order = np.argsort(OBS, kind="stable")
    squared = ((PRED - OBS) ** 2)[order]
    # array_split gives the first (N mod k) groups one extra pair.
    sizes = [len(squared) // n_bins + (1 if j < len(squared) % n_bins else 0) for j in range(n_bins)]
    edges = np.concatenate(([0], np.cumsum(sizes)))
    reference = [squared[edges[j]:edges[j + 1]].sum() / len(squared) for j in range(n_bins)]
    result = ErrorMetrics(PRED, OBS).quantile_decomposition(n_bins)
    assert result[1:] == pytest.approx(reference, rel=1e-12)
    assert result[0] == pytest.approx(squared.mean(), rel=1e-12)


def test_quantile_groups_run_from_low_to_high_observations():
    # Only the highest observation has an error.
    metrics = ErrorMetrics([1, 2, 3, 14], [1, 2, 3, 4])
    assert metrics.quantile_decomposition() == pytest.approx((25.0, 0, 0, 0, 25.0))


def test_quantile_equal_observations_stay_in_one_group():
    # The group sizes are 2 and 2, but the three observations equal to 1 form the first group.
    metrics = ErrorMetrics([1, 1, 2, 2], [1, 1, 1, 2])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert metrics.quantile_decomposition(2) == pytest.approx((0.25, 0.25, 0.0))
    # The group edges are 2, 4, 4 and 6, so the observations equal to 4 fill the second group and the third is empty.
    metrics = ErrorMetrics([1, 2, 3, 5, 4], [2, 2, 4, 4, 6])
    with pytest.warns(MetricWarning, match="QuantileDecomposition has 5 points and 4 bins, but equal observations stay in one bin, so 1 bin is empty."):
        result = metrics.quantile_decomposition(4)
    assert result == pytest.approx((1.4, 0.2, 0.4, 0.0, 0.8))


def test_bds_unchanged_by_joint_reordering_but_sequence_changes_when_only_pred_shuffles():
    base = ErrorMetrics(PRED, OBS).bias_distribution_sequence_decomposition()
    order = np.random.default_rng(1).permutation(len(OBS))
    joint = ErrorMetrics(PRED[order], OBS[order]).bias_distribution_sequence_decomposition()
    assert joint == pytest.approx(base, rel=1e-12)
    shuffled = ErrorMetrics(np.random.default_rng(2).permutation(PRED), OBS).bias_distribution_sequence_decomposition()
    assert shuffled[1] == pytest.approx(base[1], rel=1e-12)
    assert shuffled[2] == pytest.approx(base[2], rel=1e-12)
    assert shuffled[3] != pytest.approx(base[3], rel=1e-6)
    assert shuffled[0] != pytest.approx(base[0], rel=1e-6)


@pytest.mark.parametrize("invalid", [0, -1, 1.5, True, np.bool_(True), np.int64(0), np.float64(3.0), "4", None, 2j])
def test_quantile_n_bins_validation(invalid):
    with pytest.raises(ValueError):
        ErrorMetrics([1, 2, 3], [1, 2, 4]).quantile_decomposition(invalid)
    with pytest.raises(ValueError):
        ErrorMetrics([1, 2, 3], [1, 2, 4]).quantile_decomposition(n_bins=invalid)


def test_quantile_accepts_numpy_integers():
    metrics = ErrorMetrics(PRED, OBS)
    assert metrics.quantile_decomposition(np.int64(3)) == metrics.quantile_decomposition(3)
    assert len(metrics.quantile_decomposition(np.int32(6))) == 7


def test_quantile_fewer_points_than_bins_warns_and_empty_groups_are_zero():
    metrics = ErrorMetrics([2, 3, 6], [1, 2, 4])
    with pytest.warns(MetricWarning, match=re.escape("QuantileDecomposition has 3 points but 5 bins, so at least 2 bins are empty.")):
        result = metrics.quantile_decomposition(5)
    assert result[0] == pytest.approx(2.0)
    assert result[1:] == pytest.approx((1 / 3, 1 / 3, 4 / 3, 0.0, 0.0))
    with pytest.warns(MetricWarning, match=re.escape("QuantileDecomposition has 3 points but 4 bins, so at least 1 bin is empty.")):
        metrics.quantile_decomposition()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        metrics.quantile_decomposition(3)


def test_perfect_forecast_returns_zeros_with_n_bins_length():
    metrics = ErrorMetrics([1.0, 2.5, 4.0, 7.0], [1.0, 2.5, 4.0, 7.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert metrics.bias_variance_decomposition() == (0.0, 0.0, 0.0)
        assert metrics.bias_distribution_sequence_decomposition() == (0.0, 0.0, 0.0, 0.0)
        assert metrics.quantile_decomposition() == (0.0,) * 5
        assert metrics.quantile_decomposition(2) == (0.0,) * 3
        assert metrics.quantile_decomposition(n_bins=3) == (0.0,) * 4
    assert _quiet(metrics, "quantile_decomposition", 9) == (0.0,) * 10


def test_overflow_gives_nan_tuple_of_matching_length():
    metrics = ErrorMetrics([1e200, 2e200, 3e200], [0.0, 1.0, 2.0])
    with pytest.warns(MetricWarning, match="QuantileDecomposition is NaN"):
        result = metrics.quantile_decomposition(2)
    assert len(result) == 3 and all(np.isnan(v) for v in result)


def test_nan_pairs_are_dropped():
    pred = np.array([1.0, np.nan, 3.0, 5.0, 2.0])
    obs = np.array([2.0, 2.0, np.nan, 3.0, 4.0])
    with_nan = ErrorMetrics(pred, obs)
    clean = ErrorMetrics([1.0, 5.0, 2.0], [2.0, 3.0, 4.0])
    for method in ("bias_variance_decomposition", "bias_distribution_sequence_decomposition"):
        assert _quiet(with_nan, method) == pytest.approx(_quiet(clean, method), rel=1e-12)
    assert _quiet(with_nan, "quantile_decomposition", 3) == pytest.approx(_quiet(clean, "quantile_decomposition", 3), rel=1e-12)


def test_get_metrics_passes_n_bins():
    metrics = ErrorMetrics(PRED, OBS)
    result = metrics.get_metrics(["BVdecomposition", "BDSdecomposition", "QuantileDecomposition"], params={"QuantileDecomposition": {"n_bins": 3}})
    assert len(result["BVdecomposition"]) == 3
    assert len(result["BDSdecomposition"]) == 4
    assert len(result["QuantileDecomposition"]) == 4
