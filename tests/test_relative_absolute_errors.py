"""Tests for RelAE, the point-by-point benchmark-relative errors (Hyndman and Koehler 2006, section 2.3)."""

import math
import warnings

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning, rank

OBS = np.array([10.0, 12.0, 11.0, 15.0, 14.0])
PRED = np.array([11.0, 13.0, 13.0, 14.0, 15.0])


def relae(pred, obs, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ErrorMetrics(pred, obs).relative_absolute_errors(**kwargs)


def test_registry_entry():
    info = MetricRegistry.get_metric("RelAE")
    assert info.function.__name__ == "relative_absolute_errors"


def test_hand_computed_random_walk():
    # e_t = pred - obs = [1, 1, 2, -1, 1]. The first pair has no previous observation and is dropped.
    # Random walk: e*_t = obs_{t-1} - obs_t, for t = 2..5:
    #   t=2: 10 - 12 = -2    t=3: 12 - 11 = 1    t=4: 11 - 15 = -4    t=5: 15 - 14 = 1
    # r_t = e_t / e*_t: 1/-2 = -0.5, 2/1 = 2, -1/-4 = 0.25, 1/1 = 1.
    # |r_t| = [0.5, 2, 0.25, 1].
    # MRAE = 3.75 / 4 = 0.9375. MdRAE = mean of the middle pair of [0.25, 0.5, 1, 2] = 0.75.
    # GMRAE = (0.5 * 2 * 0.25 * 1)^(1/4) = 0.25^(1/4) = sqrt(0.5).
    result = relae(PRED, OBS)
    assert result == pytest.approx((0.9375, 0.75, math.sqrt(0.5)), rel=1e-12)


def test_array_benchmark():
    # Benchmark forecasts F* = [9, 13, 13, 13, 16]. e*_t = F* - obs = [-1, 1, 2, -2, 2].
    # e_t = pred - obs = [1, 1, 2, -1, 1]. r_t = [-1, 1, 1, 0.5, 0.5], so |r_t| = [1, 1, 1, 0.5, 0.5].
    # MRAE = 4 / 5 = 0.8. MdRAE = 1. GMRAE = (1 * 1 * 1 * 0.5 * 0.5)^(1/5) = 0.25^(1/5).
    bench = np.array([9.0, 13.0, 13.0, 13.0, 16.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = ErrorMetrics(PRED, OBS).relative_absolute_errors(benchmark=bench)
    assert result == pytest.approx((0.8, 1.0, 0.25 ** 0.2), rel=1e-12)


def test_any_zero_benchmark_error_makes_all_three_nan():
    # Random-walk errors for t = 2..5 are obs_{t-1} - obs_t = 0, 0, -3, 2: two points are 0.
    obs = np.array([1.0, 1.0, 1.0, 4.0, 2.0])
    pred = np.array([2.0, 2.0, 2.0, 3.0, 3.0])
    with pytest.warns(MetricWarning, match=r"RelAE is NaN because 2 points have a benchmark error of 0"):
        result = ErrorMetrics(pred, obs).relative_absolute_errors()
    assert len(result) == 3 and all(np.isnan(result))


def test_zero_benchmark_error_in_an_array_benchmark():
    bench = np.array([9.0, 12.0, 13.0, 13.0, 16.0])  # e* = F* - obs = [-1, 0, 2, -2, 2]
    with pytest.warns(MetricWarning, match=r"RelAE is NaN because 1 point has a benchmark error of 0"):
        result = ErrorMetrics(PRED, OBS).relative_absolute_errors(benchmark=bench)
    assert all(np.isnan(result))


def test_constant_observations_with_the_default_benchmark_are_nan():
    obs = np.full(4, 5.0)
    pred = np.array([4.0, 6.0, 5.0, 7.0])
    with pytest.warns(MetricWarning, match="RelAE is NaN because 3 points have a benchmark error of 0"):
        result = ErrorMetrics(pred, obs).relative_absolute_errors()
    assert len(result) == 3 and all(np.isnan(result))


def test_zero_forecast_error_gives_zero_gmrae():
    # pred = [11, 12, 13, 14, 15] gives e_t = [1, 0, 2, -1, 1]. For t = 2..5: e = 0, 2, -1, 1 and
    # e* = -2, 1, -4, 1, so |r| = [0, 2, 0.25, 1].
    # MRAE = 3.25 / 4 = 0.8125. MdRAE = (0.25 + 1) / 2 = 0.625. GMRAE = (0 * 2 * 0.25 * 1)^(1/4) = 0.
    pred = np.array([11.0, 12.0, 13.0, 14.0, 15.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no log(0) warning, no MetricWarning
        result = ErrorMetrics(pred, OBS).relative_absolute_errors()
    assert result[:2] == pytest.approx((0.8125, 0.625))
    assert result[2] == 0.0


def test_nan_pairs_with_array_benchmark_are_aligned():
    obs = np.array([10.0, 12.0, np.nan, 15.0, 14.0, 13.0])
    pred = np.array([11.0, 13.0, 13.0, 14.0, 15.0, 12.0])
    bench = np.array([9.0, 13.0, np.nan, 13.0, 16.0, 14.0])  # NaN only where the pair is dropped
    # Kept points 0, 1, 3, 4, 5: e = [1, 1, -1, 1, -1], e* = bench - obs = [-1, 1, -2, 2, 1].
    # |r| = [1, 1, 0.5, 0.5, 1]. MRAE = 4 / 5 = 0.8. MdRAE = 1. GMRAE = 0.25^(1/5).
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = ErrorMetrics(pred, obs).relative_absolute_errors(benchmark=bench)
    assert result == pytest.approx((0.8, 1.0, 0.25 ** 0.2), rel=1e-12)
    texts = [str(w.message) for w in caught]
    assert any("skipped 1 point with NaN or infinite values" in t for t in texts)
    assert not any("Inner gaps" in t for t in texts)
    keep = np.isfinite(obs)
    assert relae(pred[keep], obs[keep], benchmark=bench[keep]) == pytest.approx(result)


def test_nan_pair_breaks_the_random_walk_spacing_and_warns():
    obs = np.array([10.0, 12.0, np.nan, 15.0, 14.0])
    pred = np.array([11.0, 13.0, 13.0, 14.0, 15.0])
    with pytest.warns(MetricWarning, match="Inner gaps make the time steps uneven"):
        result = ErrorMetrics(pred, obs).relative_absolute_errors()
    keep = np.isfinite(obs)
    assert result == pytest.approx(relae(pred[keep], obs[keep]))


def test_benchmark_given_as_the_random_walk_forecast_matches_the_default():
    # F*_t = obs_{t-1}. The first benchmark value is any number, because that pair is not comparable.
    # With the array form the first pair stays. Its e*_1 = F*_1 - obs_1 is chosen as 5.
    bench = np.r_[OBS[0] + 5.0, OBS[:-1]]
    with_array = relae(PRED, OBS, benchmark=bench)
    default = relae(PRED[1:], OBS[1:], benchmark=OBS[:-1])
    assert default == pytest.approx(relae(PRED, OBS))
    r = np.abs(PRED - OBS) / np.abs(bench - OBS)
    assert with_array[0] == pytest.approx(r.mean())


def test_array_benchmark_with_the_input_shape():
    bench = np.array([9.0, 13.0, 13.0, 13.0, 16.0])
    flat = relae(PRED, OBS, benchmark=bench)
    assert relae(PRED.reshape(5, 1), OBS.reshape(5, 1), benchmark=bench.reshape(5, 1)) == pytest.approx(flat)
    assert relae(PRED.reshape(5, 1), OBS.reshape(5, 1), benchmark=bench) == pytest.approx(flat)


def test_argument_errors():
    em = ErrorMetrics(PRED, OBS)
    with pytest.raises(ValueError, match="single number is not accepted"):
        em.relative_absolute_errors(benchmark=3.0)
    with pytest.raises(ValueError, match="benchmark has shape"):
        em.relative_absolute_errors(benchmark=np.ones(4))
    with pytest.raises(ValueError, match="benchmark must be"):
        em.relative_absolute_errors(benchmark="abc")
    with pytest.raises(ValueError, match="benchmark must be"):
        em.relative_absolute_errors(benchmark=[1.0, 2.0, "x", 4.0, 5.0])
    with pytest.raises(ValueError, match="real number"):
        em.relative_absolute_errors(benchmark=1 + 2j)
    with pytest.raises(ValueError, match="benchmark is not finite"):
        em.relative_absolute_errors(benchmark=np.array([1.0, np.nan, 3.0, 4.0, 5.0]))
    with pytest.raises(ValueError, match="benchmark is not finite"):
        em.relative_absolute_errors(benchmark=np.array([1.0, np.inf, 3.0, 4.0, 5.0]))


def test_non_finite_benchmark_at_a_dropped_pair_is_accepted():
    obs = np.array([10.0, np.nan, 11.0, 15.0])
    pred = np.array([11.0, 13.0, 13.0, 14.0])
    bench = np.array([9.0, np.inf, 13.0, 13.0])
    assert np.all(np.isfinite(relae(pred, obs, benchmark=bench)))


def test_one_point_without_benchmark_is_nan():
    with pytest.warns(MetricWarning, match="RelAE is NaN because there are fewer than 2 points"):
        result = ErrorMetrics([1.0], [2.0]).relative_absolute_errors()
    assert len(result) == 3 and all(np.isnan(result))


def test_one_point_with_array_benchmark_is_defined():
    result = relae([3.0], [2.0], benchmark=[4.0])
    assert result == pytest.approx((0.5, 0.5, 0.5))


def test_perfect_forecast_gives_zeros_by_the_formulas():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = ErrorMetrics(OBS, OBS.copy()).relative_absolute_errors()
    assert result == (0.0, 0.0, 0.0)


def test_scale_and_offset_invariance():
    base = relae(PRED, OBS)
    assert relae(PRED * 1e6, OBS * 1e6) == pytest.approx(base)
    assert relae(PRED + 100.0, OBS + 100.0) == pytest.approx(base)


def test_get_metrics_and_all_metrics_use_the_default_benchmark():
    em = ErrorMetrics(PRED, OBS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = em.get_metrics(["RelAE"])["RelAE"]
        everything = em.all_metrics()
    assert value == pytest.approx((0.9375, 0.75, math.sqrt(0.5)))
    assert everything["RelAE"] == pytest.approx(value)


def test_rank_with_a_fixed_benchmark_array_and_a_nan_observation():
    rng = np.random.default_rng(3)
    n = 40
    obs = 10 + np.cumsum(rng.normal(size=n))
    bench = obs + rng.normal(scale=1.0, size=n)
    good = obs + rng.normal(scale=0.3, size=n)
    worse = obs + rng.normal(scale=2.0, size=n)
    obs_nan = obs.copy()
    obs_nan[7] = np.nan
    bench_nan = bench.copy()
    bench_nan[7] = np.nan  # the benchmark need not be finite where the pair is dropped
    keep = np.isfinite(obs_nan)
    result = rank(obs_nan, {"good": good, "worse": worse}, ["RelAE[0]", "RelAE[2]"],
                  metric_params={"RelAE": {"benchmark": bench_nan}})
    direct = relae(good[keep], obs_nan[keep], benchmark=bench[keep])
    assert result.raw["good"]["RelAE[0]"] == pytest.approx(direct[0])
    assert result.raw["good"]["RelAE[2]"] == pytest.approx(direct[2])
    assert result.order[0] == "good"
    with pytest.raises(ValueError, match="RelAE benchmark has 10 values"):
        rank(obs_nan, {"good": good, "worse": worse}, ["RelAE[0]"],
             metric_params={"RelAE": {"benchmark": bench[:10]}})


def test_rank_default_benchmark_uses_the_same_points_for_every_candidate():
    rng = np.random.default_rng(4)
    obs = 10 + np.cumsum(rng.normal(size=30))
    good = obs + rng.normal(scale=0.3, size=30)
    worse = obs + rng.normal(scale=2.0, size=30)
    worse[3] = np.nan
    keep = np.ones(30, bool)
    keep[3] = False
    result = rank(obs, {"good": good, "worse": worse}, ["RelAE[0]"])
    assert result.raw["good"]["RelAE[0]"] == pytest.approx(relae(good[keep], obs[keep])[0])


def test_ine_climatology_alignment_is_unchanged():
    rng = np.random.default_rng(9)
    obs = rng.normal(size=20)
    pred = obs + rng.normal(size=20)
    clim = rng.normal(size=20)
    pred_nan = pred.copy()
    pred_nan[2] = np.nan
    keep = np.isfinite(pred_nan)
    direct = ErrorMetrics(pred[keep], obs[keep]).information_noise(climatology=clim[keep])
    assert ErrorMetrics(pred_nan, obs).information_noise(climatology=clim) == pytest.approx(direct)
    with pytest.raises(ValueError, match="climatology has shape"):
        ErrorMetrics(pred, obs).information_noise(climatology=clim[:3])


def test_rank_with_a_repeated_observation_has_no_usable_value():
    # obs_2 = obs_3 makes the random-walk benchmark error 0 there, so RelAE is NaN for every candidate.
    obs = np.array([1.0, 2.0, 2.0, 4.0, 5.0, 7.0, 8.0, 9.0])
    cands = {"a": obs + 0.3 * np.sin(np.arange(8)), "b": obs + 1.0}
    with pytest.warns(MetricWarning, match="RelAE is NaN because 1 point has a benchmark error of 0"):
        with pytest.raises(ValueError, match="Fewer than 2 candidates are left"):
            rank(obs, cands, ["RelAE[0]"])
