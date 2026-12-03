"""Tests for MSPAEF, SPAEF and Esp (spatial efficiency scores).

MSPAEF: Karpasitis, Hadjinicolaou and Zittis (2026), GMD 19:345-367, Eq. 7-9.
SPAEF: Demirel et al. (2018), HESS 22:1299-1315, Eq. 7; Koch, Demirel and Stisen (2018).
Esp: Dembele et al. (2020), Water Resources Research 56:e2019WR026085, Eq. 4-7.
"""
import math
import warnings

import numpy as np
import pytest
from scipy.stats import spearmanr

from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning

NAMES = {"MSPAEF": "modified_spatial_efficiency", "SPAEF": "spatial_efficiency", "Esp": "spatial_pattern_efficiency"}
WAS = "wasserstein_spatial_efficiency"
BEST = {"MSPAEF": (1.0, 1.0, 0.0, 0.0, 0.0), "SPAEF": (1.0,) * 4, "Esp": (1.0,) * 4}

# Hand-computable data for SPAEF and Esp (see the comments in the tests).
OBS4 = [1.0, 2.0, 3.0, 4.0]
PRED4 = [1.0, 2.0, 3.0, 10.0]


def _random(seed=0, n=200):
    rng = np.random.default_rng(seed)
    obs = rng.gamma(4.0, 2.0, n)
    pred = 0.8 * obs + rng.normal(1.0, 1.5, n)
    return pred, obs


def _clean(abbr, pred, obs, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return getattr(ErrorMetrics(pred, obs), NAMES[abbr])(**kwargs)


@pytest.mark.parametrize("abbr", list(NAMES))
def test_registered_with_names_and_best_values(abbr):
    info = MetricRegistry.get_metric(abbr)
    assert info.function.__name__ == NAMES[abbr]
    from error_metrics.core import _BEST_VALUES
    assert _BEST_VALUES[abbr] == BEST[abbr]
    taxonomy = MetricRegistry.taxonomy(abbr)
    assert taxonomy["coupling"] == "mixed" and taxonomy["aspect"] == "composite"


@pytest.mark.parametrize("abbr", list(NAMES))
def test_perfect_forecast_gives_best_values(abbr):
    _, obs = _random()
    assert _clean(abbr, obs.copy(), obs) == BEST[abbr]
    assert ErrorMetrics(obs, obs).get_metrics([abbr])[abbr] == BEST[abbr]


def test_mspaef_hand_computed_example():
    # obs 1..5, pred = 2 * obs. r = 1. IQR_obs = 4 - 2 = 2.
    # NRMSE^2 = mean([1, 2, 3, 4, 5]^2) / 4 = 11 / 4. G = |6 - 3| / 2 = 1.5.
    # s = 2, s^2 = 4, D^2 = (4 - 1)^2 + (1/4 - 1)^2 = 9.5625.
    score, r, nrmse, g, d = _clean("MSPAEF", [2, 4, 6, 8, 10], [1, 2, 3, 4, 5])
    assert r == pytest.approx(1.0)
    assert nrmse == pytest.approx(math.sqrt(11 / 4))
    assert g == pytest.approx(1.5)
    assert d == pytest.approx(math.sqrt(9.5625))
    assert score == pytest.approx(1 - 0.5 * math.sqrt(11 / 4 + 2.25 + 9.5625))


def test_mspaef_half_iqr_shift_example():
    _, obs = _random(1)
    iqr = np.percentile(obs, 75) - np.percentile(obs, 25)
    score, r, nrmse, g, d = _clean("MSPAEF", obs + 0.5 * iqr, obs)
    # r = 1 and D = 0; NRMSE = G = 0.5, so the score is 1 - 0.5 * sqrt(0.5).
    assert (r, d) == (pytest.approx(1.0), pytest.approx(0.0, abs=1e-12))
    assert nrmse == pytest.approx(0.5) and g == pytest.approx(0.5)
    assert score == pytest.approx(1 - 0.5 * math.sqrt(0.5))


@pytest.mark.parametrize("seed", range(5))
def test_mspaef_matches_the_authors_formula(seed):
    # Written from Metric_counterexample.py (Zenodo 10.5281/zenodo.15094921, CC BY 4.0, line 190):
    # their score is a distance with 0 best, and their std ratio is obs / model. Here x is the
    # observation and y the model, and the library value is one minus their distance.
    model, obs = _random(seed)
    x, y = obs, model
    iqr_x = np.percentile(x, 75) - np.percentile(x, 25)
    nrmse = math.sqrt(np.mean((y - x) ** 2)) / iqr_x
    std_ratio = np.std(x) / np.std(y)
    corr = np.corrcoef(x, y)[0, 1]
    theirs = math.sqrt(
        nrmse ** 2
        + (math.sqrt((std_ratio ** 2 - 1) ** 2 + (1 / std_ratio ** 2 - 1) ** 2)) ** 2
        + (abs(np.mean(x) - np.mean(y)) / iqr_x) ** 2
        + (1 - corr) ** 2
    ) / math.sqrt(4)
    assert _clean("MSPAEF", model, obs)[0] == pytest.approx(1 - theirs, rel=1e-12)


@pytest.mark.parametrize("scale", [0.5, 2.0, 3.7])
def test_mspaef_d_is_the_same_for_s_and_one_over_s(scale):
    obs = np.array([1.0, 2.0, 4.0, 7.0, 11.0, 16.0])
    centred = obs - obs.mean()
    # pred has std ratio s = scale; swapping to 1 / scale is done by scaling the obs side.
    up = _clean("MSPAEF", obs.mean() + scale * centred, obs)[4]
    down = _clean("MSPAEF", obs.mean() + centred / scale, obs)[4]
    assert up == pytest.approx(math.sqrt((scale ** 2 - 1) ** 2 + (1 / scale ** 2 - 1) ** 2))
    assert up == pytest.approx(
        math.sqrt((1 / scale ** 2 - 1) ** 2 + (scale ** 2 - 1) ** 2))
    assert down == pytest.approx(up)


def test_spaef_hand_computed_example():
    # obs [1,2,3,4], pred [1,2,3,10]. r = 14 / sqrt(250). CV ratio b = 0.625 * sqrt(10).
    # N = 4 gives 2 bins. z(obs) has 2 values on each side of the cut at 0.1775 (the middle of
    # the combined z range), z(pred) has 3 below and 1 above, so g = (2 + 1) / 4 = 0.75.
    score, a, b, g = _clean("SPAEF", PRED4, OBS4)
    assert a == pytest.approx(14 / math.sqrt(250))
    assert b == pytest.approx(0.625 * math.sqrt(10))
    assert g == pytest.approx(0.75)
    assert score == pytest.approx(1 - math.sqrt((a - 1) ** 2 + (b - 1) ** 2 + 0.25 ** 2))


@pytest.mark.parametrize("factor", [0.01, 3.0, 250.0])
def test_spaef_and_esp_ignore_a_constant_scale_factor_on_predictions(factor):
    pred, obs = _random(2)
    for abbr in ("SPAEF", "Esp"):
        assert _clean(abbr, pred * factor, obs) == pytest.approx(_clean(abbr, pred, obs), rel=1e-9)


def test_spaef_bins_default_and_validation():
    pred, obs = _random(3, n=100)
    default = _clean("SPAEF", pred, obs)
    assert default == _clean("SPAEF", pred, obs, n_bins=10)  # int(round(sqrt(100)))
    assert default[3] != _clean("SPAEF", pred, obs, n_bins=3)[3]
    assert _clean("SPAEF", pred, obs, n_bins=np.int64(10)) == default
    for bad in (0, -2, 2.5, True, "10", 1 + 1j):
        with pytest.raises(ValueError):
            ErrorMetrics(pred, obs).spatial_efficiency(n_bins=bad)


def test_spaef_histogram_part_uses_common_bins():
    # Reference written with plain loops: n bins over the combined z range.
    pred, obs = _random(4, n=64)
    zo, zp = (obs - obs.mean()) / obs.std(), (pred - pred.mean()) / pred.std()
    lo, hi, n = min(zo.min(), zp.min()), max(zo.max(), zp.max()), 8  # sqrt(64)
    width = (hi - lo) / n
    def counts(z):
        out = [0] * n
        for v in z:
            out[min(int((v - lo) / width), n - 1)] += 1
        return out
    k, l = counts(zo), counts(zp)
    expected = sum(min(a, b) for a, b in zip(k, l)) / sum(k)
    assert _clean("SPAEF", pred, obs)[3] == pytest.approx(expected)


def test_esp_hand_computed_example():
    # Same data as the SPAEF example. The ranks agree, so rs = 1. g = 0.625 * sqrt(10).
    # Both z-scores have mean 0 and variance 1, so mean((zP - zO)^2) = 2 - 2 r and
    # a = 1 - sqrt(2 - 2 r) with r = 14 / sqrt(250).
    score, rs, g, a = _clean("Esp", PRED4, OBS4)
    r = 14 / math.sqrt(250)
    assert rs == pytest.approx(1.0)
    assert g == pytest.approx(0.625 * math.sqrt(10))
    assert a == pytest.approx(1 - math.sqrt(2 - 2 * r))
    assert score == pytest.approx(1 - math.sqrt((g - 1) ** 2 + (a - 1) ** 2))


def test_esp_uses_average_ranks_for_ties():
    obs = [1.0, 2.0, 2.0, 5.0, 7.0]
    pred = [1.0, 3.0, 3.0, 3.0, 9.0]
    rs = _clean("Esp", pred, obs)[1]
    assert rs == pytest.approx(spearmanr(pred, obs)[0])
    # Average ranks by hand: obs ranks [1, 2.5, 2.5, 4, 5], pred ranks [1, 3, 3, 3, 5].
    ro, rp = np.array([1, 2.5, 2.5, 4, 5]), np.array([1, 3, 3, 3, 5])
    assert rs == pytest.approx(np.corrcoef(ro, rp)[0, 1])


@pytest.mark.parametrize("abbr", list(NAMES))
@pytest.mark.parametrize("pred, obs, reason", [
    ([1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0], "observations are constant"),
    ([5.0, 5.0, 5.0, 5.0], [1.0, 2.0, 3.0, 4.0], "predictions are constant"),
])
def test_constant_series_are_undefined(abbr, pred, obs, reason):
    with pytest.warns(MetricWarning, match=f"{abbr} is NaN because the {reason}") as record:
        result = ErrorMetrics(pred, obs).get_metrics([abbr])[abbr]
    assert len(result) == len(BEST[abbr]) and all(math.isnan(v) for v in result)


def test_zero_iqr_is_undefined_for_mspaef_only():
    obs = [1.0, 1.0, 1.0, 1.0, 9.0]
    pred = [1.0, 2.0, 1.5, 1.0, 8.0]
    with pytest.warns(MetricWarning, match="MSPAEF is NaN because the interquartile range of the observations is 0"):
        result = ErrorMetrics(pred, obs).get_metrics(["MSPAEF"])["MSPAEF"]
    assert all(math.isnan(v) for v in result)
    assert not math.isnan(_clean("SPAEF", pred, obs)[0])


@pytest.mark.parametrize("abbr", ["SPAEF", "Esp"])
def test_zero_mean_is_undefined_for_cv_based_scores(abbr):
    with pytest.warns(MetricWarning, match=f"{abbr} is NaN because the observation mean is 0"):
        ErrorMetrics([1.0, 2.0, 3.0, 4.0], [-1.0, 0.0, 0.0, 1.0]).get_metrics([abbr])
    with pytest.warns(MetricWarning, match=f"{abbr} is NaN because the prediction mean is 0"):
        ErrorMetrics([-1.0, 0.0, 0.0, 1.0], [1.0, 2.0, 3.0, 4.0]).get_metrics([abbr])


def test_mspaef_stays_defined_with_zero_means():
    result = _clean("MSPAEF", [-1.0, 0.5, -0.5, 1.0, 0.0], [-2.0, 0.0, -1.0, 1.0, 2.0])
    assert all(math.isfinite(v) for v in result)


@pytest.mark.parametrize("abbr", list(NAMES))
def test_single_point_is_undefined(abbr):
    with pytest.warns(MetricWarning, match=f"{abbr} is"):
        ErrorMetrics([2.0], [3.0]).get_metrics([abbr])


@pytest.mark.parametrize("abbr", list(NAMES))
@pytest.mark.parametrize("factor", [1e-170, 1e160])
def test_result_does_not_change_when_both_series_are_scaled(abbr, factor):
    pred, obs = _random(5)
    base = _clean(abbr, pred, obs)
    scaled = _clean(abbr, pred * factor, obs * factor)
    assert scaled == pytest.approx(base, rel=1e-9)


@pytest.mark.parametrize("abbr", ["SPAEF", "Esp"])
@pytest.mark.parametrize("which, factor", [
    ("pred", 1e-160), ("pred", 1e-200), ("pred", 1e200), ("obs", 1e-170)])
def test_spaef_and_esp_ignore_a_scale_factor_on_either_series(abbr, which, factor):
    rng = np.random.default_rng(9)
    obs = rng.normal(5, 1, 50)
    pred = obs + rng.normal(0, 0.3, 50)
    base = _clean(abbr, pred, obs)
    if which == "pred":
        scaled = _clean(abbr, pred * factor, obs)  # _clean fails on any warning
    else:
        scaled = _clean(abbr, pred, obs * factor)
    assert scaled == pytest.approx(base, rel=1e-9)


def test_mspaef_tiny_predictions_give_the_spread_reason():
    rng = np.random.default_rng(9)
    obs = rng.normal(5, 1, 50)
    pred = obs + rng.normal(0, 0.3, 50)
    with pytest.warns(MetricWarning, match="MSPAEF is NaN because the spread of a series is too small to measure next to its largest value"):
        result = ErrorMetrics(pred * 1e-170, obs).get_metrics(["MSPAEF"])["MSPAEF"]
    assert all(math.isnan(v) for v in result)


@pytest.mark.parametrize("ratio", [1e80, 1e-80])
def test_mspaef_extreme_sd_ratio_is_defined_or_undefined_cleanly(ratio):
    _, obs = _random(7)
    pred = obs.mean() + (obs - obs.mean()) * ratio
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = ErrorMetrics(pred, obs).get_metrics(["MSPAEF"])["MSPAEF"]
    assert not any("negative" in str(w.message) for w in caught)
    assert not any(math.isinf(v) for v in result)
    if ratio > 1:
        assert math.isfinite(result[0]) and result[4] == pytest.approx(ratio ** 2, rel=1e-9)


def test_mspaef_unstorable_sd_ratio_warns_with_plain_reason():
    _, obs = _random(8)
    pred = obs.mean() + (obs - obs.mean()) * 1e160
    with pytest.warns(MetricWarning, match="MSPAEF is NaN because the ratio of the standard deviations"):
        result = ErrorMetrics(pred, obs).get_metrics(["MSPAEF"])["MSPAEF"]
    assert math.isnan(result[0])


def _was(pred, obs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return getattr(ErrorMetrics(pred, obs), WAS)()


def test_waspaef_perfect_forecast_gives_best_values():
    _, obs = _random()
    assert _was(obs.copy(), obs) == (0.0, 1.0, 1.0, 0.0)
    assert ErrorMetrics(obs, obs).get_metrics(["WASPAEF"])["WASPAEF"] == (0.0, 1.0, 1.0, 0.0)
    assert MetricRegistry.get_metric("WASPAEF").function.__name__ == WAS
    assert MetricRegistry.taxonomy("WASPAEF")["coupling"] == "mixed"


def test_waspaef_hand_computed_shift_example():
    # pred = obs + std(obs): r = 1, c = 1. The centred z-scores are equal, so the sorted z differences are 0,
    # and the mean gap is g = (mean(obs) + s - mean(obs)) / s = 1. phi = sqrt(g^2 + 0) = 1 and the
    # score is sqrt(0 + 0 + 1) = 1.
    _, obs = _random(11, n=50)
    score, r, c, phi = _was(obs + np.std(obs), obs)
    assert (score, r, c, phi) == pytest.approx((1.0, 1.0, 1.0, 1.0))


def test_waspaef_phi_does_not_depend_on_n():
    for n in (10, 100, 10000):
        obs = np.linspace(1.0, 9.0, n)
        phi = _was(obs + np.std(obs), obs)[3]
        assert phi == pytest.approx(1.0)


def test_waspaef_shuffling_changes_r_but_not_phi_or_c():
    pred, obs = _random(12)
    base = _was(pred, obs)
    shuffled = _was(np.random.default_rng(0).permutation(pred), obs)
    assert shuffled[1] != pytest.approx(base[1], abs=1e-3)
    assert shuffled[2] == pytest.approx(base[2], rel=1e-12)
    assert shuffled[3] == pytest.approx(base[3], rel=1e-12)


@pytest.mark.parametrize("factor", [1e-170, 1e160])
def test_waspaef_ignores_scaling_of_both_series(factor):
    pred, obs = _random(13)
    assert _was(pred * factor, obs * factor) == pytest.approx(_was(pred, obs), rel=1e-9)


@pytest.mark.parametrize("pred, obs", [([1.0, 2.0, 3.0], [4.0, 4.0, 4.0]), ([4.0, 4.0, 4.0], [1.0, 2.0, 3.0])])
def test_waspaef_constant_series_are_undefined(pred, obs):
    with pytest.warns(MetricWarning, match="WASPAEF is NaN because"):
        result = ErrorMetrics(pred, obs).get_metrics(["WASPAEF"])["WASPAEF"]
    assert all(math.isnan(v) for v in result)


def test_waspaef_sd_ratio_is_model_over_reference():
    obs = np.array([1.0, 2.0, 4.0, 7.0, 11.0])
    score, r, c, phi = _was(2 * obs, obs)
    # Same z-scores, so phi is the mean gap g = (2 mean - mean) / std = mean / std in observation SDs.
    g = np.mean(obs) / np.std(obs)
    assert r == pytest.approx(1.0) and c == pytest.approx(2.0) and phi == pytest.approx(g)
    assert score == pytest.approx(math.hypot(1.0, g))


def _was_reference(pred, obs):
    # First form of the definition: sqrt(mean((sort(zp) + g - sort(zo))^2)).
    zo, zp = np.sort((obs - np.mean(obs)) / np.std(obs)), np.sort((pred - np.mean(pred)) / np.std(pred))
    g = (np.mean(pred) - np.mean(obs)) / np.std(obs)
    phi = math.sqrt(sum((p + g - o) ** 2 for p, o in zip(zp, zo)) / len(zo))
    r = np.corrcoef(pred, obs)[0, 1]
    c = np.std(pred) / np.std(obs)
    return (math.sqrt((r - 1) ** 2 + (c - 1) ** 2 + phi ** 2), r, c, phi)


@pytest.mark.parametrize("sign", ["positive", "negative", "mixed"])
@pytest.mark.parametrize("seed", range(3))
def test_waspaef_matches_an_independent_reference(sign, seed):
    rng = np.random.default_rng(seed)
    obs = rng.gamma(3.0, 2.0, 80)
    pred = 0.7 * obs + rng.normal(1.0, 1.5, 80)
    shift = {"positive": 0.0, "negative": -40.0, "mixed": -8.0}[sign]
    obs, pred = obs + shift, pred + shift
    assert _was(pred, obs) == pytest.approx(_was_reference(pred, obs), rel=1e-9)


def test_waspaef_different_factors_change_c_and_the_mean_gap():
    rng = np.random.default_rng(14)
    obs = rng.normal(2, 1, 60)
    pred = obs + rng.normal(0, 0.4, 60)
    base = _was(pred, obs)
    scaled = _was(pred * 1e-150, obs)
    assert scaled[1] == pytest.approx(base[1], rel=1e-9)
    assert scaled[2] == pytest.approx(base[2] * 1e-150, rel=1e-9)
    assert scaled == pytest.approx(_was_reference(pred * 1e-150, obs), rel=1e-9)


@pytest.mark.parametrize("shift", [-1e6, 3.0, 1e6])
def test_waspaef_same_constant_added_to_both_leaves_the_tuple_unchanged(shift):
    pred, obs = _random(21)
    assert _was(pred + shift, obs + shift) == pytest.approx(_was(pred, obs), rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("factor", [1e-3, 2.5, 1e4])
def test_waspaef_same_factor_on_both_leaves_the_tuple_unchanged(factor):
    pred, obs = _random(22)
    assert _was(pred * factor, obs * factor) == pytest.approx(_was(pred, obs), rel=1e-9)


@pytest.mark.parametrize("k", [-2.0, 0.5, 3.0])
def test_waspaef_pure_mean_shift_of_k_observation_sds_gives_phi_k(k):
    _, obs = _random(23)
    score, r, c, phi = _was(obs + k * np.std(obs), obs)
    assert (r, c) == pytest.approx((1.0, 1.0)) and phi == pytest.approx(abs(k)) and score == pytest.approx(abs(k))


def test_waspaef_mean_gap_is_in_observation_sd_units():
    # obs sd 1, pred sd 2, mean gap 4: g = 4 / 1 = 4, not 4 / 2.
    rng = np.random.default_rng(24)
    z = np.sort(rng.normal(size=200))
    z = (z - z.mean()) / z.std()
    score, r, c, phi = _was(2 * z + 4.0, z)
    assert c == pytest.approx(2.0)
    # both series have the same z-scores, so only the gap remains: phi = 4 (not 2, which 4 / sd_pred would give).
    assert phi == pytest.approx(4.0)


def test_waspaef_both_forms_of_phi_agree():
    pred, obs = _random(25)
    zo, zp = np.sort((obs - obs.mean()) / obs.std()), np.sort((pred - pred.mean()) / pred.std())
    g = (pred.mean() - obs.mean()) / obs.std()
    first = math.sqrt(np.mean((zp + g - zo) ** 2))
    second = math.sqrt(g ** 2 + np.mean((zp - zo) ** 2))
    assert first == pytest.approx(second, rel=1e-12)
    assert _was(pred, obs)[3] == pytest.approx(first, rel=1e-12)


def test_waspaef_c_is_finite_when_only_an_intermediate_product_would_overflow():
    rng = np.random.default_rng(15)
    pred = np.full(100, 1e308)
    pred[0] *= 1 - 1e-12
    obs = np.full(100, 1e307)
    obs[:50] *= 1 - 1e-10 * rng.uniform(size=50)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = ErrorMetrics(pred, obs).wasserstein_spatial_efficiency()
    assert math.isfinite(result[2]) and math.isfinite(result[0])


def test_waspaef_unstorable_sd_ratio_warns_with_plain_reason():
    rng = np.random.default_rng(16)
    pred = rng.normal(size=50) * 1e300
    obs = rng.normal(size=50) * 1e-300
    with pytest.warns(MetricWarning, match="WASPAEF is NaN because the ratio of the standard deviations"):
        result = ErrorMetrics(pred, obs).get_metrics(["WASPAEF"])["WASPAEF"]
    assert math.isnan(result[0]) and not any(math.isinf(v) for v in result)
