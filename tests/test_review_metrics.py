"""Tests for MSE, SSE, RelSE, RRSE, GMAE, GRMSE, MSPE, RMSPE, MRAE, RD, FBmean, GTcriteria and Rm."""

import math
import warnings

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning

# Standard example: errors obs - pred = [1, -1, -1, 3], mean(obs) = 6.25.
OBS = [3.0, 4.0, 8.0, 10.0]
PRED = [2.0, 5.0, 9.0, 7.0]
SST = 10.5625 + 5.0625 + 3.0625 + 14.0625  # 32.75

METHODS = {
    "MSE": "mean_squared_error",
    "SSE": "sum_of_squared_errors",
    "RelSE": "relative_squared_error",
    "RRSE": "root_relative_squared_error",
    "GMAE": "geometric_mean_absolute_error",
    "GRMSE": "geometric_root_mean_squared_error",
    "MSPE": "mean_square_percentage_error",
    "RMSPE": "root_mean_square_percentage_error",
    "MRAE": "mean_relative_absolute_error",
    "RD": "relative_index_of_agreement",
    "FBmean": "fractional_bias_of_means",
    "GTcriteria": "golbraikh_tropsha_criteria",
    "Rm": "modified_squared_correlation",
}
NAMES = {
    "MSE": "Mean Squared Error",
    "SSE": "Sum of Squared Errors",
    "RelSE": "Relative Squared Error",
    "RRSE": "Root Relative Squared Error",
    "GMAE": "Geometric Mean Absolute Error",
    "GRMSE": "Geometric Root Mean Squared Error",
    "MSPE": "Mean Square Percentage Error",
    "RMSPE": "Root Mean Square Percentage Error",
    "MRAE": "Mean Relative Absolute Error",
    "RD": "Relative Index of Agreement",
    "FBmean": "Fractional Bias of the Means",
    "GTcriteria": "Golbraikh-Tropsha Criteria",
    "Rm": "Modified Squared Correlation",
}


def value(abbr, pred, obs):
    return getattr(ErrorMetrics(pred, obs), METHODS[abbr])()


def warned(abbr, pred, obs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = value(abbr, pred, obs)
    texts = [str(w.message) for w in caught if issubclass(w.category, MetricWarning)]
    return result, texts


@pytest.mark.parametrize("abbr", METHODS)
def test_registry_entry(abbr):
    info = MetricRegistry.get_metric(abbr)
    assert info.name == NAMES[abbr]
    assert info.function.__name__ == METHODS[abbr]


def test_rse_is_still_the_residual_standard_error():
    assert MetricRegistry.get_metric("RSE").name == "Residual Standard Error"


@pytest.mark.parametrize("abbr", METHODS)
def test_perfect_forecasts_reach_the_best_value(abbr):
    best = {"RD": 1.0, "Rm": 1.0, "GTcriteria": (1.0,) * 5}.get(abbr, 0.0)
    assert value(abbr, [2.0, 5.0, 9.0], [2.0, 5.0, 9.0]) == best


def test_mse_hand_computed():
    assert value("MSE", PRED, OBS) == 3.0
    assert value("MSE", [0.0, 0.0], [1.0, 3.0]) == 5.0  # (1 + 9) / 2


def test_sse_hand_computed():
    assert value("SSE", PRED, OBS) == 12.0
    assert value("SSE", [0.0, 0.0], [1.0, 3.0]) == 10.0


def test_mse_sse_relations():
    rng = np.random.default_rng(1)
    obs = rng.normal(5, 2, 30)
    pred = obs + rng.normal(0, 1, 30)
    assert value("SSE", pred, obs) == pytest.approx(30 * value("MSE", pred, obs), rel=1e-12)
    assert value("MSE", pred, obs) == pytest.approx(ErrorMetrics(pred, obs).root_mean_squared_error() ** 2, rel=1e-12)
    assert value("MSE", obs, pred) == pytest.approx(value("MSE", pred, obs), rel=1e-12)


def test_relse_rrse_hand_computed():
    assert value("RelSE", PRED, OBS) == pytest.approx(12.0 / SST, rel=1e-12)
    assert value("RRSE", PRED, OBS) == pytest.approx(math.sqrt(12.0 / SST), rel=1e-12)
    # Predicting the observation mean gives exactly 1.
    assert value("RelSE", [2.0, 2.0, 2.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0, rel=1e-12)
    assert value("RRSE", [2.0, 2.0, 2.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0, rel=1e-12)


def test_relse_is_one_minus_nse():
    rng = np.random.default_rng(2)
    obs = rng.normal(5, 2, 40)
    pred = obs + rng.normal(0.3, 1, 40)
    em = ErrorMetrics(pred, obs)
    assert em.relative_squared_error() == pytest.approx(1 - em.nash_sutcliffe_efficiency(), rel=1e-12)
    assert em.root_relative_squared_error() ** 2 == pytest.approx(em.relative_squared_error(), rel=1e-12)


def test_relse_keeps_digits_for_a_small_ratio_and_tiny_scale():
    obs = np.array([1.0, 2.0, 3.0, 4.0]) * 1e-170
    pred = obs + np.array([1.0, -1.0, 1.0, -1.0]) * 1e-180
    # SSE 4e-360 over SST 5e-340 is 8e-21; 1 - NSE would round to 0 here.
    assert value("RelSE", pred, obs) == pytest.approx(4e-20 / 5.0, rel=1e-9)


def test_relse_rrse_undefined_cases():
    for abbr in ("RelSE", "RRSE"):
        result, texts = warned(abbr, [1.0, 2.0, 3.0], [2.0, 2.0, 2.0])
        assert math.isnan(result)
        assert texts == [f"{abbr} is NaN because the observations are constant."]
        result, texts = warned(abbr, [0.0, 0.0], [0.0, 0.0])
        assert result == 0.0


def test_gmae_grmse_hand_computed():
    assert value("GMAE", PRED, OBS) == pytest.approx(3 ** 0.25, rel=1e-12)
    assert value("GRMSE", PRED, OBS) == pytest.approx(3 ** 0.25, rel=1e-12)
    # Errors 2 and 8: geometric mean sqrt(16) = 4.
    assert value("GMAE", [0.0, 0.0], [2.0, -8.0]) == pytest.approx(4.0, rel=1e-12)


def test_gmae_equals_grmse():
    rng = np.random.default_rng(3)
    obs = rng.normal(5, 2, 25)
    pred = obs + rng.normal(0, 1, 25)
    assert value("GMAE", pred, obs) == value("GRMSE", pred, obs)
    assert value("GMAE", pred, obs) <= ErrorMetrics(pred, obs).mean_absolute_error()


def test_gmae_zero_error_gives_zero():
    for abbr in ("GMAE", "GRMSE"):
        assert value(abbr, [1.0, 2.0, 3.0], [1.0, 5.0, 9.0]) == 0.0


def test_mspe_rmspe_hand_computed():
    # p = 100 * [1/3, -1/4, -1/8, 3/10] for the standard example.
    p = 100 * np.array([1 / 3, -0.25, -0.125, 0.3])
    assert value("MSPE", PRED, OBS) == pytest.approx(np.mean(p ** 2), rel=1e-12)
    assert value("MSPE", PRED, OBS) == pytest.approx(698.0902777777778, rel=1e-12)
    assert value("RMSPE", PRED, OBS) == pytest.approx(math.sqrt(698.0902777777778), rel=1e-12)
    # One pair: obs 4, pred 3 gives p = 25, so MSPE 625 and RMSPE 25.
    assert value("MSPE", [3.0], [4.0]) == pytest.approx(625.0, rel=1e-12)
    assert value("RMSPE", [3.0], [4.0]) == pytest.approx(25.0, rel=1e-12)


def test_mspe_review_factor():
    em = ErrorMetrics(PRED, OBS)
    review = 100 * np.mean(((np.array(OBS) - np.array(PRED)) / np.array(OBS)) ** 2)
    assert em.mean_square_percentage_error() == pytest.approx(100 * review, rel=1e-12)
    assert em.root_mean_square_percentage_error() == pytest.approx(10 * math.sqrt(review), rel=1e-12)


def test_mspe_rmspe_skip_zero_observations():
    # obs 0 is skipped: remaining p are 0 and 25 (obs 4, pred 3), MSPE (0 + 625) / 2.
    result, texts = warned("MSPE", [1.0, 2.0, 3.0], [0.0, 2.0, 4.0])
    assert result == pytest.approx(312.5, rel=1e-12)
    assert texts == ["MSPE skipped 1 point where the observation is 0."]
    result, texts = warned("RMSPE", [1.0, 2.0, 3.0], [0.0, 2.0, 4.0])
    assert result == pytest.approx(math.sqrt(312.5), rel=1e-12)
    assert texts == ["RMSPE skipped 1 point where the observation is 0."]
    for abbr in ("MSPE", "RMSPE"):
        result, texts = warned(abbr, [1.0, 2.0], [0.0, 0.0])
        assert math.isnan(result)
        assert texts == [f"{abbr} is NaN because every observation is 0."]


def test_mrae_hand_computed():
    expected = (1 / 3.25 + 1 / 2.25 + 1 / 1.75 + 3 / 3.75) / 4
    assert value("MRAE", PRED, OBS) == pytest.approx(expected, rel=1e-12)
    assert value("MRAE", PRED, OBS) == pytest.approx(0.5308913308913309, rel=1e-12)


def test_mrae_skips_observations_at_the_mean():
    # obs [1, 3, 5], mean 3: the middle pair is skipped. Errors 1 and 1 over distances 2 and 2.
    result, texts = warned("MRAE", [0.0, 3.0, 6.0], [1.0, 3.0, 5.0])
    assert result == pytest.approx(0.5, rel=1e-12)
    assert texts == ["MRAE skipped 1 point where the observation equals the observation mean."]
    # Constant observations skip every pair.
    result, texts = warned("MRAE", [1.0, 3.0], [2.0, 2.0])
    assert math.isnan(result)
    assert texts == ["MRAE is NaN because every observation equals the observation mean."]


def test_mrae_skips_an_observation_at_a_rounded_mean():
    # mean of [0.1, 0.2, 0.3] is 0.20000000000000004, not 0.2, but the middle pair still counts as at the mean.
    result, texts = warned("MRAE", [0.0, 0.3, 0.4], [0.1, 0.2, 0.3])
    assert result == pytest.approx(0.5 * (0.1 / 0.1 + 0.1 / 0.1), rel=1e-9)
    assert texts == ["MRAE skipped 1 point where the observation equals the observation mean."]


def test_relse_rrse_ratio_too_large_for_a_float():
    for abbr in ("RelSE", "RRSE"):
        result, texts = warned(abbr, [1e200, 1e200], [1.0, 2.0])
        assert math.isnan(result)
        assert texts == [f"{abbr} is NaN because the ratio is above about 1e308, too large to store as a float."]


def test_rd_hand_computed():
    num = 1 / 9 + 1 / 16 + 1 / 64 + 9 / 100
    den = 1.44 + 0.3136 + 0.5184 + 0.5184
    assert value("RD", PRED, OBS) == pytest.approx(1 - num / den, rel=1e-12)
    assert value("RD", PRED, OBS) == pytest.approx(0.8999297193552498, rel=1e-12)
    # obs 2 and 4 (mean 3), pred 2 and 2: numerator 0 + 1/4, denominator ((1+1)/3)^2 + ((1+1)/3)^2 = 8/9.
    assert value("RD", [2.0, 2.0], [2.0, 4.0]) == pytest.approx(1 - 0.25 / (8 / 9), rel=1e-12)


def test_rd_can_be_below_zero():
    assert value("RD", [10.0, 5.0, 9.9, 3.0, 4.0], [10.0, 0.1, 9.9, 3.0, 4.0]) < -100


def test_rd_undefined_cases():
    result, texts = warned("RD", [1.0, 2.0], [0.0, 3.0])
    assert math.isnan(result)
    assert texts == ["RD is NaN because some observations are 0."]
    result, texts = warned("RD", [1.0, 2.0], [-1.0, 1.0])
    assert math.isnan(result)
    assert texts == ["RD is NaN because the observation mean is 0."]


def test_fbmean_hand_computed():
    # mean(obs) 6.25, mean(pred) 5.75: 0.5 / (0.5 * 12) = 1/12.
    assert value("FBmean", PRED, OBS) == pytest.approx(1 / 12, rel=1e-12)
    assert value("FBmean", [1.0], [3.0]) == pytest.approx(1.0, rel=1e-12)  # (3 - 1) / (0.5 * 4)


def test_fbmean_sign_and_swap():
    assert value("FBmean", [1.0, 1.0], [3.0, 3.0]) > 0  # underprediction is positive
    assert value("FBmean", [3.0, 3.0], [1.0, 1.0]) < 0
    assert value("FBmean", PRED, OBS) == pytest.approx(-value("FBmean", OBS, PRED), rel=1e-12)
    # Opposite sign to the registered FB, which is pred - obs.
    em = ErrorMetrics([1.0, 1.0], [3.0, 3.0])
    assert em.fb() < 0 < em.fractional_bias_of_means()


def test_fbmean_undefined_and_negative():
    result, texts = warned("FBmean", [-1.0, 0.0], [1.0, 0.0])
    assert math.isnan(result)
    assert texts == ["FBmean is NaN because the observation mean plus the prediction mean is 0."]
    result, texts = warned("FBmean", [1.0, 2.0], [-1.0, 4.0])
    assert result == 0.0  # both means are 1.5
    assert any("negative values" in t for t in texts)


# ---- GTcriteria and Rm (standard example) ----
# sum(y y~) = 168, sum(y~^2) = 159, sum(y^2) = 189, SST(obs) = 32.75, SST(pred) = 26.75.
GT_EXPECTED = (
    24.25 ** 2 / (32.75 * 26.75),
    168 / 159,
    168 / 189,
    1 - (189 - 168 ** 2 / 159) / 32.75,
    1 - (159 - 168 ** 2 / 189) / 26.75,
)


def test_registry_entries_for_gtcriteria_and_rm():
    assert MetricRegistry.get_metric("GTcriteria").function.__name__ == "golbraikh_tropsha_criteria"
    assert MetricRegistry.get_metric("Rm").function.__name__ == "modified_squared_correlation"


def test_gtcriteria_hand_computed():
    result = ErrorMetrics(PRED, OBS).golbraikh_tropsha_criteria()
    assert result == pytest.approx(GT_EXPECTED, rel=1e-12)
    assert result == pytest.approx((0.6713, 1.0566, 0.8889, 0.6491, 0.6386), abs=5e-5)


def test_gtcriteria_swap_and_scale():
    em = ErrorMetrics(PRED, OBS)
    r2, k, kp, r0, r0p = em.golbraikh_tropsha_criteria()
    swapped = ErrorMetrics(OBS, PRED).golbraikh_tropsha_criteria()
    assert swapped == pytest.approx((r2, kp, k, r0p, r0), rel=1e-12)
    scaled = ErrorMetrics([1e-170 * v for v in PRED], [1e-170 * v for v in OBS]).golbraikh_tropsha_criteria()
    assert scaled == pytest.approx((r2, k, kp, r0, r0p), rel=1e-9)
    # obs = 2*pred gives k = 2, k' = 0.5 and R^2 = R0^2 = R0'^2 = 1.
    assert ErrorMetrics([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]).golbraikh_tropsha_criteria() == pytest.approx(
        (1.0, 2.0, 0.5, 1.0, 1.0), rel=1e-12)


def test_gtcriteria_printed_equation_differs():
    # Literal Eq. 6a: 1 - sum((y~ - k y~)^2) / sum((y~ - mean(y~))^2) is not the value returned.
    y, yt = np.array(OBS), np.array(PRED)
    k = (y * yt).sum() / (yt ** 2).sum()
    printed_6a = 1 - ((yt - k * yt) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()
    assert printed_6a == pytest.approx(0.980955739728443, rel=1e-12)
    assert ErrorMetrics(PRED, OBS).golbraikh_tropsha_criteria()[3] == pytest.approx(GT_EXPECTED[3], rel=1e-12)
    assert abs(printed_6a - GT_EXPECTED[3]) > 0.3


def test_gtcriteria_undefined_components():
    nan = math.isnan
    result, texts = warned("GTcriteria", [1.0, 2.0, 3.0], [2.0, 2.0, 2.0])
    assert nan(result[0]) and nan(result[3])
    assert result[1] == pytest.approx(12 / 14, rel=1e-12) and result[2] == pytest.approx(1.0)
    assert result[4] == 0.0
    assert texts == ["GTcriteria is NaN because the observations are constant, so R^2 and R0^2 are NaN."]
    result, texts = warned("GTcriteria", [0.0, 0.0, 0.0], [1.0, 2.0, 3.0])
    assert [nan(v) for v in result] == [True, True, False, True, True]
    assert len(texts) == 1 and "Every prediction is 0" in texts[0]


def test_rm_hand_computed():
    r2, r0 = GT_EXPECTED[0], GT_EXPECTED[3]
    expected = r2 * (1 - math.sqrt(abs(r2 - r0)))
    assert value("Rm", PRED, OBS) == pytest.approx(expected, rel=1e-12)
    assert value("Rm", PRED, OBS) == pytest.approx(0.5714, abs=5e-5)


def test_rm_undefined_and_best():
    result, texts = warned("Rm", [1.0, 2.0, 3.0], [2.0, 2.0, 2.0])
    assert math.isnan(result)
    assert texts == ["Rm is NaN because r^2 or r0^2 is undefined. Cause: the observations are constant."]
    assert value("Rm", [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 1.0


def test_rm_can_be_negative():
    # obs 10, 11, 12 and pred 1, 2, 3: r^2 = 1, k = 68/14, R0^2 = 1 - (34.69 / 2) = -16.35, so r_m^2 = 1 - sqrt(17.35).
    k = 68 / 14
    sse = (10 - k) ** 2 + (11 - 2 * k) ** 2 + (12 - 3 * k) ** 2
    expected = 1 - math.sqrt(abs(1 - (1 - sse / 2)))
    assert value("Rm", [1.0, 2.0, 3.0], [10.0, 11.0, 12.0]) == pytest.approx(expected, rel=1e-9)
    assert expected < -3
