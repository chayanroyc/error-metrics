"""Tests for INE, the information and noise decomposition (Bonavita and Geer 2026)."""

import math
import warnings

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning, error_sources, rank


def ine(pred, obs, **kwargs):
    return ErrorMetrics(pred, obs).information_noise(**kwargs)


def _random_case(seed=0, n=80):
    rng = np.random.default_rng(seed)
    clim = 10 + 3 * np.sin(np.linspace(0, 6, n))
    obs = clim + rng.normal(0, 2, n)
    pred = clim + 0.6 * (obs - clim) + rng.normal(0, 1, n) + 0.5
    return pred, obs, clim


def test_registry_entry():
    info = MetricRegistry.get_metric("INE")
    assert info.function.__name__ == "information_noise"


def test_hand_worked_example_centred():
    # obs = [1, 2, 4, 3], pred = [2, 2, 5, 1], no climatology, means removed.
    # mean obs = 2.5, d_t = [-1.5, -0.5, 1.5, 0.5], SDAV^2 = (2.25+.25+2.25+.25)/4 = 1.25
    # mean pred = 2.5, d_f = [-0.5, -0.5, 2.5, -1.5], SDAF^2 = (.25+.25+6.25+2.25)/4 = 2.25
    # p = (0.75 + 0.25 + 3.75 - 0.75)/4 = 1.0
    # FI = p / SDAV^2 = 0.8; ACC = 1 / (1.5 * sqrt(1.25)); ratio = 1.5 / sqrt(1.25)
    # IE = |1 - 0.8| * sqrt(1.25) = 0.2 * sqrt(1.25)
    # e = pred - obs = [1, 0, 1, -2], mean 0, STDE = sqrt((1+0+1+4)/4) = sqrt(1.5)
    # NE^2 = 1.5 - IE^2 = 1.5 - 0.05 = 1.45 (rejection vector d_f - 0.8 d_t =
    # [0.7, -0.1, 1.3, -1.9], mean square (.49+.01+1.69+3.61)/4 = 1.45)
    total, ie, ne, fi, acc, ratio = ine([2, 2, 5, 1], [1, 2, 4, 3])
    assert total == pytest.approx(math.sqrt(1.5), rel=1e-12)
    assert ie == pytest.approx(0.2 * math.sqrt(1.25), rel=1e-12)
    assert ne == pytest.approx(math.sqrt(1.45), rel=1e-12)
    assert fi == pytest.approx(0.8, rel=1e-12)
    assert acc == pytest.approx(1 / (1.5 * math.sqrt(1.25)), rel=1e-12)
    assert ratio == pytest.approx(1.5 / math.sqrt(1.25), rel=1e-12)


def test_hand_worked_example_uncentred_with_climatology():
    # Same data, climatology = 1 everywhere, subtract_mean=False.
    # d_f = pred - 1 = [1, 1, 4, 0], SDAF^2 = (1+1+16+0)/4 = 4.5
    # d_t = obs - 1 = [0, 1, 3, 2], SDAV^2 = (0+1+9+4)/4 = 3.5
    # p = (0 + 1 + 12 + 0)/4 = 3.25, FI = 3.25/3.5 = 13/14, IE = (1/14) * sqrt(3.5)
    # RMSE = sqrt(mean([1, 0, 1, -2]^2)) = sqrt(1.5)
    # NE^2 = 1.5 - IE^2 = 1.5 - 3.5/196 = 1.5 - 1/56
    total, ie, ne, fi, acc, ratio = ine([2, 2, 5, 1], [1, 2, 4, 3], climatology=1.0, subtract_mean=False)
    assert total == pytest.approx(math.sqrt(1.5), rel=1e-12)
    assert fi == pytest.approx(13 / 14, rel=1e-12)
    assert ie == pytest.approx(math.sqrt(3.5) / 14, rel=1e-12)
    assert ne == pytest.approx(math.sqrt(1.5 - 1 / 56), rel=1e-12)
    assert acc == pytest.approx(3.25 / math.sqrt(4.5 * 3.5), rel=1e-12)
    assert ratio == pytest.approx(math.sqrt(4.5 / 3.5), rel=1e-12)


@pytest.mark.parametrize("subtract_mean", [True, False])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pythagoras_identity(subtract_mean, seed):
    pred, obs, clim = _random_case(seed)
    total, ie, ne, *_ = ine(pred, obs, climatology=clim, subtract_mean=subtract_mean)
    assert total ** 2 == pytest.approx(ie ** 2 + ne ** 2, rel=1e-10)


def test_matches_error_sources_at_lag_zero():
    rng = np.random.default_rng(3)
    obs = rng.normal(5, 2, 100)
    pred = 0.7 * obs + 1 + 0.3 * obs ** 2 / 10 + rng.normal(0, 0.5, 100)
    result = error_sources(pred, obs, max_lag=0)
    _, ie, ne, fi, _, _ = ine(pred, obs)
    assert ie ** 2 == pytest.approx(result.components["amplitude"], rel=1e-9)
    assert ne ** 2 == pytest.approx(result.components["nonlinearity"] + result.components["random"], rel=1e-9)
    assert fi == pytest.approx(result.slope, rel=1e-9)
    # A constant climatology gives the same numbers.
    assert ine(pred, obs, climatology=7.5) == pytest.approx(ine(pred, obs), rel=1e-9)


def test_acc_equals_pearson_for_constant_climatology():
    pred, obs, _ = _random_case(4)
    acc = ine(pred, obs, climatology=3.0)[4]
    assert acc == pytest.approx(np.corrcoef(pred, obs)[0, 1], rel=1e-10)


@pytest.mark.parametrize("subtract_mean", [True, False])
def test_constant_shift_invariance(subtract_mean):
    pred, obs, clim = _random_case(5)
    base = ine(pred, obs, climatology=clim, subtract_mean=subtract_mean)
    shifted = ine(pred + 250.0, obs + 250.0, climatology=clim + 250.0, subtract_mean=subtract_mean)
    assert shifted == pytest.approx(base, rel=1e-8, abs=1e-9)


@pytest.mark.parametrize("factor", [1e6, 1e-6])
def test_rescaling(factor):
    pred, obs, clim = _random_case(6)
    base = ine(pred, obs, climatology=clim)
    scaled = ine(pred * factor, obs * factor, climatology=clim * factor)
    for i in range(3):
        assert scaled[i] == pytest.approx(base[i] * factor, rel=1e-9)
    for i in range(3, 6):
        assert scaled[i] == pytest.approx(base[i], rel=1e-9)


def test_negative_fi():
    # pred is the reversed anomaly: FI = -1, ACC = -1.
    obs = np.array([1.0, 2.0, 3.0, 4.0])
    pred = 5.0 - obs
    total, ie, ne, fi, acc, ratio = ine(pred, obs)
    assert fi == pytest.approx(-1.0)
    assert acc == pytest.approx(-1.0)
    # d_t = [-1.5, -.5, .5, 1.5], SDAV = sqrt(1.25); IE = |1 - (-1)| * SDAV
    assert ie == pytest.approx(2 * math.sqrt(1.25))
    assert ne == pytest.approx(0.0, abs=1e-12)
    assert total == pytest.approx(ie)
    assert ratio == pytest.approx(1.0)


def test_fi_above_one():
    # pred anomaly is twice the observed anomaly: FI = 2, ACC = 1, IE = SDAV.
    obs = np.array([1.0, 2.0, 3.0, 5.0])
    pred = 2 * obs
    total, ie, ne, fi, acc, ratio = ine(pred, obs)
    sd_t = np.std(obs)
    assert fi == pytest.approx(2.0)
    assert acc == pytest.approx(1.0)
    assert ratio == pytest.approx(2.0)
    assert ie == pytest.approx(sd_t)
    assert ne == pytest.approx(0.0, abs=1e-12)
    assert total == pytest.approx(sd_t)


def test_nan_pairs_with_array_climatology():
    pred, obs, clim = _random_case(7, n=30)
    pred_n, obs_n, clim_n = pred.copy(), obs.copy(), clim.copy()
    pred_n[3] = np.nan
    obs_n[10] = np.inf
    clim_n[3] = np.nan  # not finite, but its pair is dropped
    keep = np.ones(30, bool)
    keep[[3, 10]] = False
    expected = ine(pred[keep], obs[keep], climatology=clim[keep])
    assert ine(pred_n, obs_n, climatology=clim_n) == pytest.approx(expected, rel=1e-12)


def test_two_dimensional_inputs_with_matching_climatology():
    pred, obs, clim = _random_case(8, n=24)
    flat = ine(pred, obs, climatology=clim)
    assert ine(pred.reshape(4, 6), obs.reshape(4, 6), climatology=clim.reshape(4, 6)) == pytest.approx(flat)
    assert ine(pred.reshape(4, 6), obs.reshape(4, 6), climatology=clim) == pytest.approx(flat)


def test_rank_with_nan_pairs_and_array_climatology():
    pred, obs, clim = _random_case(9, n=40)
    good, worse = pred.copy(), pred + 3 * np.random.default_rng(1).normal(size=40)
    good[5] = np.nan
    keep = np.ones(40, bool)
    keep[5] = False
    result = rank({"a": good, "b": worse}, obs, ["INE", "RMSE"], metric_params={"INE": {"climatology": clim}})
    direct = ErrorMetrics(good[keep], obs[keep]).get_metrics(["INE"], params={"INE": {"climatology": clim[keep]}})
    assert result.raw["a"]["INE"] == pytest.approx(direct["INE"][0])
    with pytest.raises(ValueError, match="climatology"):
        rank({"a": good, "b": worse}, obs, ["INE"], metric_params={"INE": {"climatology": clim[:10]}})


def test_invalid_climatology_raises():
    pred, obs, clim = _random_case(10, n=20)
    with pytest.raises(ValueError, match="climatology has shape"):
        ine(pred, obs, climatology=clim[:10])
    bad = clim.copy()
    bad[4] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        ine(pred, obs, climatology=bad)
    with pytest.raises(ValueError, match="needs a climatology"):
        ine(pred, obs, subtract_mean=False)
    with pytest.raises(ValueError, match="subtract_mean"):
        ine(pred, obs, subtract_mean="yes")
    with pytest.raises(ValueError, match="climatology"):
        ErrorMetrics(pred, obs).get_metrics(["INE"], params={"INE": {"climatology": clim[:3]}})


def test_default_get_metrics_runs():
    pred, obs, _ = _random_case(11)
    value = ErrorMetrics(pred, obs).get_metrics(["INE"])["INE"]
    assert len(value) == 6
    assert value == pytest.approx(ine(pred, obs))


def test_constant_observed_anomaly_is_nan_with_warning():
    with pytest.warns(MetricWarning, match="INE is NaN"):
        value = ErrorMetrics([1.0, 2.0, 3.0], [2.0, 2.0, 2.0]).get_metrics(["INE"])["INE"]
    assert all(np.isnan(v) for v in value)


def test_perfect_forecast_returns_best_values():
    obs = np.array([1.0, 3.0, 2.0, 5.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert ine(obs, obs.copy(), climatology=np.array([1.0, 1, 2, 2])) == (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)


def test_negligible_observed_anomaly_is_nan_with_warning():
    rng = np.random.default_rng(0)
    obs = np.linspace(280, 300, 50)
    clim = obs + 1e-13 * rng.normal(size=50)
    pred = obs + rng.normal(size=50)
    with pytest.warns(MetricWarning, match="INE is NaN"):
        value = ErrorMetrics(pred, obs).get_metrics(["INE"], params={"INE": {"climatology": clim}})["INE"]
    assert all(np.isnan(v) for v in value)


def test_zero_fi_is_positive_zero():
    obs = np.array([1.0, 2.0, 3.0, 4.0])
    pred = np.array([1.0, 0.0, 0.0, 1.0])  # uncorrelated with obs
    fi = ine(pred, obs)[3]
    assert fi == 0.0 and math.copysign(1.0, fi) == 1.0


def test_rank_ignores_ine_climatology_when_ine_is_not_ranked():
    obs = np.arange(10.0)
    cands = {"a": obs + 1, "b": obs + 2}
    # The climatology is not cut or length-checked. The generic unused-params error is the only one raised.
    with pytest.raises(ValueError, match="not in metric_names"):
        rank(cands, obs, ["RMSE"], metric_params={"INE": {"climatology": obs[:3]}})


def test_constant_climatology_far_from_data_matches_no_climatology():
    rng = np.random.default_rng(3)
    obs = rng.normal(1, 0.05, 50) * 1e-9
    pred = obs + rng.normal(0, 0.01, 50) * 1e-9
    plain = ErrorMetrics(pred, obs).information_noise()
    far = ErrorMetrics(pred, obs).information_noise(climatology=300.0)
    np.testing.assert_allclose(far, plain, rtol=1e-12)


# ---- weights ----

def _reference_ine(pred, obs, clim, w, subtract_mean):
    """Plain weighted implementation of Eq. A1-A12 with weights normalised to sum 1."""
    pred, obs, clim, w = (np.asarray(a, float) for a in (pred, obs, clim, w))
    w = w / w.sum()
    wm = lambda x: float(np.sum(w * x))
    d_f, d_t = pred - clim, obs - clim
    e = pred - obs
    if subtract_mean:
        d_f, d_t = d_f - wm(d_f), d_t - wm(d_t)
        e = e - wm(e)
    sdaf, sdav = math.sqrt(wm(d_f ** 2)), math.sqrt(wm(d_t ** 2))
    p = wm(d_f * d_t)
    fi = p / sdav ** 2
    return (math.sqrt(wm(e ** 2)), abs(1 - fi) * sdav, math.sqrt(wm((d_f - fi * d_t) ** 2)),
            fi, p / (sdaf * sdav), sdaf / sdav)


@pytest.mark.parametrize("subtract_mean", [True, False])
@pytest.mark.parametrize("value", [1, 5])
def test_constant_weights_equal_none(subtract_mean, value):
    pred, obs, clim = _random_case(21)
    expected = ine(pred, obs, climatology=clim, subtract_mean=subtract_mean)
    got = ine(pred, obs, climatology=clim, subtract_mean=subtract_mean, weights=np.full(80, value))
    assert got == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("factor", [1e-200, 1e200])
def test_weights_scale_invariance(factor):
    pred, obs, clim = _random_case(22)
    w = np.random.default_rng(3).uniform(0.1, 2, 80)
    assert ine(pred, obs, climatology=clim, weights=w * factor) == pytest.approx(
        ine(pred, obs, climatology=clim, weights=w), rel=1e-10)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("subtract_mean", [True, False])
def test_integer_weights_equal_repeated_pairs(seed, subtract_mean):
    pred, obs, clim = _random_case(30 + seed, n=25)
    w = np.random.default_rng(seed).integers(1, 5, 25)
    got = ine(pred, obs, climatology=clim, subtract_mean=subtract_mean, weights=w)
    expected = ine(np.repeat(pred, w), np.repeat(obs, w), climatology=np.repeat(clim, w), subtract_mean=subtract_mean)
    assert got == pytest.approx(expected, rel=1e-10)


def test_zero_weight_approximately_drops_the_point():
    pred, obs, clim = _random_case(40, n=30)
    w = np.ones(30)
    w[7] = 0.0
    keep = w > 0
    got = ine(pred, obs, climatology=clim, weights=w)
    assert got == pytest.approx(ine(pred[keep], obs[keep], climatology=clim[keep]), rel=1e-9)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_weighted_identity_and_fi_slope(seed):
    pred, obs, _ = _random_case(50 + seed)
    w = np.random.default_rng(seed).uniform(0.01, 3, 80)
    total, ie, ne, fi, _, _ = ine(pred, obs, weights=w)
    assert total ** 2 == pytest.approx(ie ** 2 + ne ** 2, rel=1e-10)
    wn = w / w.sum()
    mo, mp = np.sum(wn * obs), np.sum(wn * pred)
    slope = np.sum(wn * (obs - mo) * (pred - mp)) / np.sum(wn * (obs - mo) ** 2)
    assert fi == pytest.approx(slope, rel=1e-10)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("subtract_mean", [True, False])
def test_weights_match_independent_reference(seed, subtract_mean):
    pred, obs, clim = _random_case(60 + seed)
    w = np.random.default_rng(seed).uniform(0, 4, 80)
    got = ine(pred, obs, climatology=clim, subtract_mean=subtract_mean, weights=w)
    assert got == pytest.approx(_reference_ine(pred, obs, clim, w, subtract_mean), rel=1e-9)


def test_weights_two_dimensional():
    pred, obs, clim = _random_case(70, n=24)
    w = np.random.default_rng(4).uniform(0.1, 2, 24)
    flat = ine(pred, obs, climatology=clim, weights=w)
    assert ine(pred.reshape(4, 6), obs.reshape(4, 6), climatology=clim.reshape(4, 6),
               weights=w.reshape(4, 6)) == pytest.approx(flat, rel=1e-12)
    assert ine(pred.reshape(4, 6), obs.reshape(4, 6), weights=w) == pytest.approx(ine(pred, obs, weights=w), rel=1e-12)


def test_weights_with_nan_pairs():
    pred, obs, clim = _random_case(71, n=30)
    w = np.random.default_rng(5).uniform(0.1, 2, 30)
    pred_n, obs_n, w_n = pred.copy(), obs.copy(), w.copy()
    pred_n[3] = np.nan
    obs_n[10] = np.inf
    w_n[3] = np.nan  # not usable, but its pair is dropped
    keep = np.ones(30, bool)
    keep[[3, 10]] = False
    expected = ine(pred[keep], obs[keep], climatology=clim[keep], weights=w[keep])
    assert ine(pred_n, obs_n, climatology=clim, weights=w_n) == pytest.approx(expected, rel=1e-12)


def test_weights_validation():
    pred, obs, _ = _random_case(72, n=20)
    ok = np.ones(20)
    with pytest.raises(ValueError, match="same as weights=None"):
        ine(pred, obs, weights=2.0)
    with pytest.raises(ValueError, match="weights"):
        ine(pred, obs, weights=np.ones(20, bool))
    with pytest.raises(ValueError, match="weights"):
        ine(pred, obs, weights=ok + 0j)
    with pytest.raises(ValueError, match="weights"):
        ine(pred, obs, weights=["a"] * 20)
    with pytest.raises(ValueError, match="weights has shape"):
        ine(pred, obs, weights=ok[:10])
    for bad_value in (np.nan, np.inf, -1.0):
        bad = ok.copy()
        bad[4] = bad_value
        with pytest.raises(ValueError, match="weights"):
            ine(pred, obs, weights=bad)
    with pytest.raises(ValueError, match="sum to 0"):
        ine(pred, obs, weights=np.zeros(20))
    # weights are positive only at points whose pair is dropped
    pred_n = pred.copy()
    pred_n[:5] = np.nan
    only_dropped = np.zeros(20)
    only_dropped[:5] = 1.0
    with pytest.raises(ValueError, match="sum to 0"):
        ine(pred_n, obs, weights=only_dropped)


def test_rank_cuts_weights_to_kept_pairs():
    pred, obs, clim = _random_case(80, n=40)
    good, worse = pred.copy(), pred + 3 * np.random.default_rng(2).normal(size=40)
    good[5] = np.nan
    w = np.random.default_rng(6).uniform(0.1, 2, 40)
    keep = np.ones(40, bool)
    keep[5] = False
    params = {"INE": {"climatology": clim, "weights": w}}
    result = rank({"a": good, "b": worse}, obs, ["INE", "RMSE"], metric_params=params)
    direct = ErrorMetrics(good[keep], obs[keep]).get_metrics(
        ["INE"], params={"INE": {"climatology": clim[keep], "weights": w[keep]}})
    assert result.raw["a"]["INE"] == pytest.approx(direct["INE"][0])
    with pytest.raises(ValueError, match="weights"):
        rank({"a": good, "b": worse}, obs, ["INE"], metric_params={"INE": {"weights": w[:10]}})
    with pytest.raises(ValueError):
        rank({"a": good, "b": worse}, obs, ["INE"], metric_params={"INE": {"weights": w + 0j}})
