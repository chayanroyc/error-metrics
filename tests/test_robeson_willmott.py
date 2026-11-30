"""Tests for MAEdecomposition and MSEsystematic (Robeson and Willmott 2023)."""
import warnings

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning

OBS_T1 = [-3, -2, 2, 3, 4, 5]
PRED_T1 = [0, -4, 0, 1, 4, 2]
RNG = np.random.default_rng(2023)


def _ols_port(pred, obs):
    """Port of the S1 File R code: lm(pre_prime ~ obs), then weights without a zero-denominator guard."""
    pred, obs = np.asarray(pred, float), np.asarray(obs, float)
    mbe = pred.mean() - obs.mean()
    pre_prime = pred - mbe
    slope, intercept = np.polyfit(obs, pre_prime, 1)
    phat_prime = intercept + slope * obs
    b = np.full(len(obs), abs(mbe))
    p = np.abs(phat_prime - obs)
    u = np.abs(pre_prime - phat_prime)
    denom = b + p + u
    abs_err = np.abs(pred - obs)
    return p, u, [np.sum(w / denom * abs_err) / len(obs) for w in (b, p, u)]


def _quiet(metrics, method):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(metrics, method)()


def test_registry_entries():
    for abbr, name, method in [
        ("MAEdecomposition", "MAE Decomposition", "mae_decomposition"),
        ("MSEsystematic", "Systematic and Unsystematic MSE", "mse_systematic_unsystematic"),
    ]:
        info = MetricRegistry.get_metric(abbr)
        assert info.name == name
        assert info.function.__name__ == method


def test_table_1_mae_decomposition():
    result = ErrorMetrics(PRED_T1, OBS_T1).mae_decomposition()
    assert result[0] == pytest.approx(2.0, rel=1e-12)
    assert sum(result[1:]) == pytest.approx(2.0, rel=1e-12)
    assert [round(x, 3) for x in result[1:]] == [0.670, 0.633, 0.697]


def test_table_1_intermediate_rows():
    p, u, _ = _ols_port(PRED_T1, OBS_T1)
    assert [round(x, 3) for x in p] == [1.766, 1.374, 0.196, 0.589, 0.981, 1.374]
    # Table 1 prints 2.237 for the first point. OLS gives 2.2336 (residuals sum to 0 and MSE_u = 2.63 only with it),
    # so the printed 2.237 is taken as a typo and 2.234 is asserted.
    assert [round(x, 3) for x in u] == [2.234, 2.374, 0.804, 0.411, 1.981, 0.626]


def test_table_1_mse_systematic():
    mse, mse_s, mse_u = ErrorMetrics(PRED_T1, OBS_T1).mse_systematic_unsystematic()
    assert mse == pytest.approx(5.0, rel=1e-12)
    assert mse_s + mse_u == pytest.approx(5.0, rel=1e-12)
    assert (round(mse_s, 2), round(mse_u, 2)) == (2.37, 2.63)


def test_mae_matches_numpy_port_of_s1_code():
    for _ in range(20):
        obs = RNG.normal(10, 3, 40)
        pred = 0.7 * obs + RNG.normal(2, 1.5, 40)
        got = ErrorMetrics(pred, obs).mae_decomposition()
        assert got[1:] == pytest.approx(_ols_port(pred, obs)[2], rel=1e-12)


@pytest.mark.parametrize("seed", range(10))
def test_parts_sum_to_total_and_are_nonnegative(seed):
    rng = np.random.default_rng(seed)
    obs = rng.normal(0, 5, 60)
    pred = rng.normal(1, 1, 60) * obs + rng.normal(0, 3, 60)
    metrics = ErrorMetrics(pred, obs)
    mae = metrics.mae_decomposition()
    mse = metrics.mse_systematic_unsystematic()
    assert sum(mae[1:]) == pytest.approx(mae[0], rel=1e-12)
    assert sum(mse[1:]) == pytest.approx(mse[0], rel=1e-12)
    assert all(x >= 0 for x in mae + mse)
    assert mae[0] == pytest.approx(np.mean(np.abs(pred - obs)), rel=1e-12)


def test_zero_denominator_points_are_excluded():
    # The last point lies exactly on the line y = x with no bias, so its error and weights are 0.
    obs = np.array([0.0, 1.0, 2.0, 3.0])
    pred = np.array([0.0, 2.0, 2.0, 3.0])
    result = ErrorMetrics(pred, obs).mae_decomposition()
    assert np.all(np.isfinite(result))
    assert sum(result[1:]) == pytest.approx(result[0], rel=1e-12)
    assert result[0] == pytest.approx(0.25)


def test_undefined_cases_return_nan_with_warning():
    for method, length in [("mae_decomposition", 4), ("mse_systematic_unsystematic", 3)]:
        for pred, obs in [([1, 2, 3], [5, 5, 5]), ([1], [2])]:
            with pytest.warns(MetricWarning):
                result = getattr(ErrorMetrics(pred, obs), method)()
            assert len(result) == length
            assert all(np.isnan(x) for x in result)


def test_perfect_forecast_returns_zeros():
    for data in ([1, 2, 3], [5, 5, 5]):
        metrics = ErrorMetrics(data, data)
        assert _quiet(metrics, "mae_decomposition") == (0.0, 0.0, 0.0, 0.0)
        assert _quiet(metrics, "mse_systematic_unsystematic") == (0.0, 0.0, 0.0)


def test_differs_from_msd_decomposition():
    metrics = ErrorMetrics(PRED_T1, OBS_T1)
    assert metrics.mse_systematic_unsystematic()[1:] != pytest.approx(metrics.msd_decomposition()[2:])
