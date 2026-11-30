"""Tests for KSdecomposition (Kobayashi and Salam 2000) and NSEdecomposition (Murphy 1988)."""
import warnings

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning

# Hand example: observations and predictions with 4 points.
OBS = [1, 2, 3, 4]
PRED = [2, 2, 5, 3]
# mean(obs) = 2.5, mean(pred) = 3, errors pred - obs = [1, 0, 2, -1]
# MSD = (1 + 0 + 4 + 1) / 4 = 1.5
# SB = (3 - 2.5)^2 = 0.25
# Var(obs) = (2.25 + 0.25 + 0.25 + 2.25) / 4 = 1.25
# Var(pred): deviations [-1, -1, 2, 0], (1 + 1 + 4 + 0) / 4 = 1.5
# cov: obs deviations [-1.5, -0.5, 0.5, 1.5], products [1.5, 0.5, 1, 0], sum 3, / 4 = 0.75
# SDSD = (sqrt(1.5) - sqrt(1.25))^2 = 2.75 - 2 sqrt(1.875)
# LCS = 2 * (sqrt(1.5 * 1.25) - 0.75) = 2 sqrt(1.875) - 1.5
# check: SB + SDSD + LCS = 0.25 + 2.75 - 1.5 = 1.5 = MSD
# Murphy: SS = 1 - 1.5 / 1.25 = -0.2
# r = 0.75 / sqrt(1.875), A = r^2 = 0.5625 / 1.875 = 0.3
# alpha = s_f / s_x = sqrt(1.2), r * alpha = cov / Var(obs) = 0.6, so B = r^2 + alpha^2 - 2 r alpha = 0.3 + 1.2 - 1.2 = 0.3
# C = (0.5)^2 / 1.25 = 0.2; check A - B - C = 0.3 - 0.3 - 0.2 = -0.2
RNG = np.random.default_rng(1988)


def _quiet(metrics, method):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(metrics, method)()


def _random_pair(n=50):
    obs = RNG.normal(10, 3, n)
    return 0.7 * obs + RNG.normal(2, 1.5, n), obs


def test_registered():
    assert MetricRegistry.get_metric("KSdecomposition").function.__name__ == "kobayashi_salam_decomposition"
    assert MetricRegistry.get_metric("NSEdecomposition").function.__name__ == "nse_decomposition"


def test_ks_hand_example():
    got = ErrorMetrics(PRED, OBS).kobayashi_salam_decomposition()
    root = np.sqrt(1.875)
    sdsd, lcs = 2.75 - 2 * root, 2 * root - 1.5
    want = (1.5, 0.25, sdsd, lcs, 0.25 / 1.5, sdsd / 1.5, lcs / 1.5)
    assert got == pytest.approx(want, rel=1e-12)


def test_nse_hand_example():
    got = ErrorMetrics(PRED, OBS).nse_decomposition()
    assert got == pytest.approx((-0.2, 0.3, 0.3, 0.2), rel=1e-12)


def test_ks_parts_sum_and_fractions_sum_to_one():
    for _ in range(20):
        pred, obs = _random_pair()
        msd, sb, sdsd, lcs, f_sb, f_sd, f_lcs = ErrorMetrics(pred, obs).kobayashi_salam_decomposition()
        assert msd == pytest.approx(np.mean((pred - obs) ** 2), rel=1e-12)
        assert sb + sdsd + lcs == pytest.approx(msd, rel=1e-12)
        assert f_sb + f_sd + f_lcs == pytest.approx(1.0, rel=1e-12)
        assert min(sb, sdsd, lcs) >= 0


def test_ks_matches_sma_mla_and_mlp():
    for _ in range(20):
        pred, obs = _random_pair()
        metrics = ErrorMetrics(pred, obs)
        _, sb, sdsd, lcs, *_ = metrics.kobayashi_salam_decomposition()
        _, _, _, mla, mlp, _, _ = metrics.sma_decomposition()
        assert sb + sdsd == pytest.approx(mla, rel=1e-12)
        assert lcs == pytest.approx(mlp, rel=1e-9)


def test_ks_lcs_matches_paper_form_with_r():
    pred, obs = _random_pair()
    lcs = ErrorMetrics(pred, obs).kobayashi_salam_decomposition()[3]
    r = np.corrcoef(pred, obs)[0, 1]
    assert lcs == pytest.approx(2 * pred.std() * obs.std() * (1 - r), rel=1e-9)


def test_nse_parts_and_equals_nse():
    for _ in range(20):
        pred, obs = _random_pair()
        metrics = ErrorMetrics(pred, obs)
        ss, a, b, c = metrics.nse_decomposition()
        assert ss == pytest.approx(a - b - c, rel=1e-9, abs=1e-12)
        assert ss == pytest.approx(metrics.nash_sutcliffe_efficiency(), rel=1e-12)
        r = np.corrcoef(pred, obs)[0, 1]
        alpha = pred.std() / obs.std()
        beta_n = (pred.mean() - obs.mean()) / obs.std()
        assert ss == pytest.approx(2 * alpha * r - alpha ** 2 - beta_n ** 2, rel=1e-9, abs=1e-12)
        assert min(a, b, c) >= 0


def test_ks_constant_series_stay_defined():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        const_pred = ErrorMetrics([3, 3, 3], [1, 2, 4]).kobayashi_salam_decomposition()
        const_obs = ErrorMetrics([1, 2, 4], [3, 3, 3]).kobayashi_salam_decomposition()
        both = ErrorMetrics([3, 3, 3], [5, 5, 5]).kobayashi_salam_decomposition()
    # obs [1, 2, 4]: mean 7/3, Var = (16/9 + 1/9 + 25/9) / 3 = 14/9; pred 3: SB = (2/3)^2 = 4/9
    # MSD = (4 + 1 + 1) / 3 = 2; SDSD = Var(obs) = 14/9; LCS = 0; 4/9 + 14/9 + 0 = 2
    assert const_pred == pytest.approx((2, 4 / 9, 14 / 9, 0, 2 / 9, 7 / 9, 0), rel=1e-12)
    assert const_obs == pytest.approx((2, 4 / 9, 14 / 9, 0, 2 / 9, 7 / 9, 0), rel=1e-12)
    # both constant: MSD = 4, SB = 4, SDSD = 0, LCS = 0
    assert both == pytest.approx((4, 4, 0, 0, 1, 0, 0), abs=1e-12)


def test_ks_single_point_defined():
    assert ErrorMetrics([5.0], [3.0]).kobayashi_salam_decomposition() == pytest.approx((4, 4, 0, 0, 1, 0, 0))


def test_nse_constant_observations_all_nan_with_warning():
    with pytest.warns(MetricWarning, match="observations are constant"):
        got = ErrorMetrics([1, 2, 4], [3, 3, 3]).nse_decomposition()
    assert len(got) == 4 and all(np.isnan(got))


def test_nse_constant_predictions_partial_nan():
    # obs [1, 2, 4]: mean 7/3, Var 14/9; pred 3: MSE = 2, SS = 1 - 2 / (14/9) = -2/7, C = (4/9) / (14/9) = 2/7
    with pytest.warns(MetricWarning):
        ss, a, b, c = ErrorMetrics([3, 3, 3], [1, 2, 4]).nse_decomposition()
    assert ss == pytest.approx(-2 / 7, rel=1e-12)
    assert c == pytest.approx(2 / 7, rel=1e-12)
    assert np.isnan(a) and np.isnan(b)


def test_nse_fewer_than_two_points_nan():
    with pytest.warns(MetricWarning, match="fewer than 2 points"):
        got = ErrorMetrics([1.0], [2.0]).nse_decomposition()
    assert all(np.isnan(got))


def test_nan_pairs_dropped():
    pred, obs = _random_pair(30)
    clean = ErrorMetrics(pred, obs)
    p2, o2 = pred.copy(), obs.copy()
    p2[3], o2[7] = np.nan, np.inf
    keep = np.ones(30, bool)
    keep[[3, 7]] = False
    dropped = ErrorMetrics(p2, o2)
    ref = ErrorMetrics(pred[keep], obs[keep])
    assert _quiet(dropped, "kobayashi_salam_decomposition") == pytest.approx(ref.kobayashi_salam_decomposition(), rel=1e-12)
    assert _quiet(dropped, "nse_decomposition") == pytest.approx(ref.nse_decomposition(), rel=1e-12)
    assert clean.kobayashi_salam_decomposition() != ref.kobayashi_salam_decomposition()


@pytest.mark.parametrize("values", [[1.0, 2.0, 5.0, 3.0], [4.0, 4.0, 4.0]])
def test_perfect_forecast_returns_ideal(values):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        metrics = ErrorMetrics(values, values)
        got = metrics.get_metrics(["KSdecomposition", "NSEdecomposition"]) if len(set(values)) > 1 else None
    if got is not None:
        assert got["KSdecomposition"] == (0.0,) * 7
        assert got["NSEdecomposition"] == (1.0, 1.0, 0.0, 0.0)
    else:
        # constant observations make NSEdecomposition undefined, so exact agreement returns the ideal with a warning
        with pytest.warns(MetricWarning):
            res = ErrorMetrics(values, values).get_metrics(["NSEdecomposition"])
        assert res["NSEdecomposition"] == (1.0, 1.0, 0.0, 0.0)
        assert ErrorMetrics(values, values).get_metrics(["KSdecomposition"])["KSdecomposition"] == (0.0,) * 7
