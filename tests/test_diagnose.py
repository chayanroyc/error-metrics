import warnings
from dataclasses import replace

import numpy as np
import pytest

from error_metrics import ErrorMetrics, ErrorSourcesResult, MetricWarning, error_sources
from error_metrics import diagnose

KEYS = ("timing", "bias", "amplitude", "nonlinearity", "scatter")


def _series(n=1440, seed=0, noise=0.5):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    base = 10 + 5 * np.sin(2 * np.pi * t / 24) + 3 * np.sin(2 * np.pi * t / 311) + rng.normal(0, 0.5, n)
    return base, rng


def _late(x, k):
    """Series that is `k` steps late: out[i + k] = x[i]."""
    return np.roll(x, k)


def test_error_sources_takes_the_predictions_first():
    o, rng = _series(n=400)
    p = 0.8 * _late(o, 2) + 3 + rng.normal(0, 1, o.size)
    first = error_sources(p, o, max_lag=6, seed=0)
    assert first.bias == error_sources(predictions=p, observations=o, max_lag=6, seed=0).bias
    assert first.bias != error_sources(o, p, max_lag=6, seed=0).bias


def test_parts_sum_to_mse_exactly():
    o, rng = _series()
    p = 0.8 * _late(o, 2) + 3 + rng.normal(0, 1, o.size)
    r = error_sources(p, o, max_lag=6)
    assert r.lag == 2
    assert sum(r.components.values()) == pytest.approx(r.mse, rel=1e-9)
    assert sum(r.shares.values()) == pytest.approx(1.0, rel=1e-9)
    window = slice(6, o.size - 6)
    assert r.mse == pytest.approx(np.mean((p[window] - o[window]) ** 2), rel=1e-12)
    assert all(v >= 0 for v in r.components.values())


def test_sum_identity_without_time_order_and_with_curve():
    rng = np.random.default_rng(1)
    o = rng.uniform(0, 10, 600)
    p = np.minimum(o, 6) + rng.normal(0, 0.3, 600)
    r = error_sources(p, o)
    assert r.lag == 0 and r.max_lag is None and r.lag_curve is None
    assert r.components["timing"] == 0
    assert sum(r.components.values()) == pytest.approx(r.mse, rel=1e-9)
    assert r.shares["nonlinearity"] > 0.1
    assert r.shape["text"]
    assert any("max_lag not given" in n for n in r.notes)


def test_bias_and_amplitude_match_mse_systematic_on_aligned_data():
    rng = np.random.default_rng(2)
    o = rng.normal(5, 2, 400)
    p = 1 + 0.7 * o + rng.normal(0, 1, 400)
    r = error_sources(p, o)
    total, systematic, unsystematic = ErrorMetrics(observations=o, predictions=p).mse_systematic_unsystematic()
    assert r.mse == pytest.approx(total, rel=1e-12)
    assert r.components["bias"] + r.components["amplitude"] == pytest.approx(systematic, rel=1e-9)
    assert r.components["nonlinearity"] + r.components["scatter"] == pytest.approx(unsystematic, rel=1e-9)


def test_pure_lag_recovered_with_right_sign():
    o, _ = _series(seed=3)
    for k in (1, 3, -2, -4):
        r = error_sources(_late(o, k), o, max_lag=6, time_step="1 h")
        assert r.lag == k
        assert r.shares["timing"] > 0.9
        assert r.lag_label == f"{k} h"
        assert r.lag_gain > 0.9
    text = repr(error_sources(_late(o, 2), o, max_lag=6, time_step="30 min"))
    assert "model 60 min late (bootstrap range 60 min)" in text
    assert "model 3 steps early" in repr(error_sources(_late(o, -3), o, max_lag=6))


def test_pure_bias_pure_amplitude():
    o, _ = _series(seed=4)
    r = error_sources(o + 2.5, o, max_lag=4)
    assert r.lag == 0
    assert r.bias == pytest.approx(2.5)
    assert r.shares["bias"] == pytest.approx(1.0)
    assert r.slope == pytest.approx(1.0)
    r = error_sources(o.mean() + 0.6 * (o - o.mean()), o, max_lag=4)
    assert r.slope == pytest.approx(0.6)
    assert r.shares["amplitude"] == pytest.approx(1.0, abs=1e-4)  # window mean differs slightly from the whole-series mean
    assert abs(r.bias) < 0.01


def test_lag_rejected_when_only_part_of_the_series_is_shifted():
    o, rng = _series(n=1500, seed=5)
    p = o.copy()
    p[:450] = _late(o, 3)[:450]  # shifted in the first 30% only: the bootstrap range reaches 0
    r = error_sources(p, o, max_lag=6)
    assert r.lag == 0
    assert r.components["timing"] == 0
    assert any("rejected" in n and "bootstrap range" in n for n in r.notes)
    assert len(r.lag_curve["lags"]) == 13 and r.lag_gain > 0.05


def test_best_shift_at_search_edge_is_flagged_not_accepted():
    o, _ = _series(seed=6)
    r = error_sources(_late(o, 4), o, max_lag=4, seed=0)
    assert r.lag == 0 and r.lag_at_edge and r.best_lag == 4
    assert r.components["timing"] == 0
    assert any("widen max_lag" in n for n in r.notes)
    assert "lag at the search edge" in repr(r) and "widen max_lag" in repr(r)
    r2 = error_sources(_late(o, -6), o, max_lag=6, seed=0)
    assert r2.lag_at_edge and r2.best_lag == -6
    ok = error_sources(_late(o, 4), o, max_lag=6, seed=0)
    assert ok.lag == 4 and not ok.lag_at_edge and ok.best_lag == 4


def test_trend_does_not_fake_a_lag():
    rng = np.random.default_rng(7)
    t = np.arange(800)
    o = 0.02 * t + rng.normal(0, 1, 800)
    p = o + 3 + rng.normal(0, 1, 800)  # bias plus trend, no shift
    r = error_sources(p, o, max_lag=5)
    assert r.lag == 0


def test_pava_matches_brute_force_min_max():
    rng = np.random.default_rng(8)
    for _ in range(200):
        m = int(rng.integers(1, 9))
        y = rng.normal(size=m)
        w = rng.integers(1, 5, size=m).astype(float)
        fit = diagnose._pava(y, w)
        assert np.all(np.diff(fit) >= -1e-12)
        # min-max formula: f_i = max_{s<=i} min_{t>=i} weighted mean of y[s..t]
        ref = np.empty(m)
        for i in range(m):
            ref[i] = max(min(np.sum(w[s:t + 1] * y[s:t + 1]) / np.sum(w[s:t + 1]) for t in range(i, m)) for s in range(i + 1))
        assert fit == pytest.approx(ref, abs=1e-12)
        # no nearby nondecreasing fit is better
        base = np.sum(w * (y - fit) ** 2)
        for _ in range(20):
            alt = np.maximum.accumulate(fit + rng.normal(0, 0.2, m))
            assert np.sum(w * (y - alt) ** 2) >= base - 1e-12


def test_isotonic_merges_ties_and_clamps_outside_range():
    x = np.array([1.0, 1.0, 2.0, 3.0, 3.0, 3.0])
    y = np.array([0.0, 2.0, 5.0, 1.0, 1.0, 4.0])
    ux, fit = diagnose._iso_fit(x, y)
    assert list(ux) == [1.0, 2.0, 3.0]
    assert fit == pytest.approx([1.0, 2.75, 2.75])  # values 2 (5.0, weight 1) and 3 (mean 2.0, weight 3) pool to 11 / 4
    pred = diagnose._iso_predict(ux, fit, np.array([-10.0, 1.5, 100.0]))
    assert pred[0] == fit[0] and pred[2] == fit[-1]


def test_cv_clamps_linear_data_has_no_nonlinearity_and_scatter_nonnegative():
    rng = np.random.default_rng(9)
    o = rng.uniform(0, 10, 900)
    p = 2 + 0.9 * o + rng.normal(0, 1, 900)
    r = error_sources(p, o)
    assert r.shares["nonlinearity"] < 0.02
    assert r.components["scatter"] >= 0 and r.components["nonlinearity"] >= 0
    assert r.shape is None


def test_curve_step_skipped_for_short_series_and_block_reduction():
    rng = np.random.default_rng(10)
    o = rng.normal(size=50)
    p = o + rng.normal(size=50)
    r = error_sources(p, o)
    assert not r.nonlinearity_estimated
    assert r.components["nonlinearity"] == 0
    assert any("Nonlinearity not estimated" in n for n in r.notes)
    assert "not estimated" in repr(r)
    o = rng.normal(size=100)
    r = error_sources(o + rng.normal(size=100), o)
    assert r.nonlinearity_estimated
    assert any("3 time blocks" in n for n in r.notes)


def test_outlier_indicator():
    rng = np.random.default_rng(11)
    o = rng.normal(size=4000)
    r = error_sources(o + rng.normal(size=4000), o)
    assert r.outlier_ratio == pytest.approx(1.2533, abs=0.05)
    spikes = rng.normal(size=4000)
    spikes[rng.choice(4000, 40, replace=False)] *= 30
    r2 = error_sources(o + spikes, o)
    assert r2.outlier_ratio > 1.7
    assert "large errors dominate" in r2.outlier_text


def test_missing_values_share_one_window():
    o, rng = _series(n=600, seed=12)
    p = _late(o, 2) + rng.normal(0, 0.3, o.size)
    o2, p2 = o.copy(), p.copy()
    p2[300] = np.nan
    o2[100] = np.nan
    r = error_sources(p2, o2, max_lag=4)
    assert r.lag == 2
    # index 300 is a missing partner for indices 296..304; 100 for itself
    assert r.n_used == 600 - 8 - 1 - 9
    assert any("dropped" in n for n in r.notes)
    r0 = error_sources(p2, o2)
    assert r0.n_used == 600 - 2


def test_constant_observations_warn_and_nan():
    p = np.arange(30.0)
    with pytest.warns(MetricWarning, match="constant"):
        r = error_sources(p, np.full(30, 4.0), max_lag=3)
    assert np.isnan(r.components["amplitude"]) and np.isnan(r.components["scatter"]) and np.isnan(r.slope)
    assert r.components["bias"] > 0 and r.lag == 0
    assert "undefined" in repr(r)


def test_perfect_prediction_gives_zeros():
    o, _ = _series(n=200)
    r = error_sources(o.copy(), o, max_lag=3)
    assert r.mse == 0 and all(v == 0 for v in r.components.values())


@pytest.mark.parametrize("kwargs, text", [
    (dict(max_lag=-1), "max_lag"),
    (dict(max_lag=2.5), "max_lag"),
    (dict(max_lag=True), "max_lag"),
    (dict(max_lag=25), "n / 4"),
    (dict(max_lag=30), "n / 4"),
    (dict(n_blocks=1), "n_blocks"),
    (dict(n_blocks=2.0), "n_blocks"),
    (dict(time_step="soon", max_lag=2), "time_step"),
    (dict(time_step=0, max_lag=2), "time_step"),
    (dict(time_step=-1.0), "time_step"),
])
def test_argument_errors(kwargs, text):
    x = np.random.default_rng(0).normal(size=100)
    with pytest.raises(ValueError, match=text):
        error_sources(x + 1, x, **kwargs)


def test_data_errors_and_minimum_length():
    x = np.random.default_rng(0).normal(size=40)
    with pytest.raises(ValueError, match="1-D"):
        error_sources(x.reshape(4, 10), x.reshape(4, 10))
    with pytest.raises(ValueError, match="same length"):
        error_sources(x[:-1], x)
    with pytest.raises(ValueError, match="numeric"):
        error_sources(x[:30], ["a"] * 30)
    with pytest.raises(ValueError, match="At least 20"):
        error_sources(x[:19] + 1, x[:19])
    assert isinstance(error_sources(x[:20] + 1, x[:20]), ErrorSourcesResult)


def test_too_few_points_after_nan():
    x = np.random.default_rng(0).normal(size=40)
    y = x.copy()
    y[::2] = np.nan
    y[1] = np.nan
    with pytest.raises(ValueError, match="At least 20"):
        error_sources(y, x)
    y = x.copy()
    y[[10, 20]] = np.nan
    with pytest.raises(ValueError, match="At least 20"):
        error_sources(y, x, max_lag=9)  # each missing value removes 19 indices from the window


def test_time_step_labels():
    o, _ = _series(n=300, seed=13)
    p = _late(o, 2)
    assert error_sources(p, o, max_lag=4, time_step="1 h").lag_label == "2 h"
    assert error_sources(p, o, max_lag=4, time_step="0.5 d").lag_label == "1 d"
    assert error_sources(p, o, max_lag=4, time_step=15).lag_label == "30 time units"
    assert error_sources(p, o, max_lag=4).lag_label is None


def test_result_is_read_only():
    o, _ = _series(n=300, seed=14)
    r = error_sources(_late(o, 1), o, max_lag=3)
    with pytest.raises(AttributeError):
        r.lag = 5
    with pytest.raises(TypeError):
        r.components["bias"] = 1.0
    with pytest.raises(ValueError):
        r.lag_curve["centred_mse"][0] = 0.0
    assert isinstance(r.notes, tuple)


@pytest.mark.parametrize("scale", [1e-150, 1e150])
def test_shares_invariant_to_scale(scale):
    o, rng = _series(n=600, seed=15)
    p = 0.8 * _late(o, 2) + 1 + rng.normal(0, 0.5, o.size)
    ref = error_sources(p, o, max_lag=5)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MetricWarning)
        big = error_sources(p * scale, o * scale, max_lag=5)
    assert big.lag == ref.lag
    for k in KEYS:
        assert big.shares[k] == pytest.approx(ref.shares[k], rel=1e-9, abs=1e-12)
        assert big.components[k] == pytest.approx(ref.components[k] * scale ** 2, rel=1e-9, abs=1e-300)
    assert big.slope == pytest.approx(ref.slope)
    assert big.bias == pytest.approx(ref.bias * scale)


def test_repr_is_plain_language():
    o, rng = _series(seed=16)
    p = 0.8 * _late(o, 2) + 3 + rng.normal(0, 1, o.size)
    text = repr(error_sources(p, o, max_lag=6, time_step="1 h"))
    for word in ("timing:", "bias:", "amplitude:", "nonlinearity:", "scatter:", "outliers:", "model 2 h late", "slope 0.79;"):
        assert word in text
    assert "—" not in text


def test_bias_amplitude_match_mse_systematic_after_a_shift():
    o, rng = _series(n=900, seed=17)
    p = 2 + 0.8 * _late(o, 3) + rng.normal(0, 0.7, o.size)
    r = error_sources(p, o, max_lag=6)
    assert r.lag == 3
    idx = np.arange(6, o.size - 6)
    total, systematic, unsystematic = ErrorMetrics(predictions=p[idx + 3], observations=o[idx]).mse_systematic_unsystematic()
    assert r.components["bias"] + r.components["amplitude"] == pytest.approx(systematic, rel=1e-9)
    assert r.components["nonlinearity"] + r.components["scatter"] == pytest.approx(unsystematic, rel=1e-9)
    assert r.components["timing"] + total == pytest.approx(r.mse, rel=1e-9)


def test_small_gain_shift_is_rejected_with_note():
    t = np.arange(600)
    rng = np.random.default_rng(0)
    o = np.sin(2 * np.pi * t / 50) + 0.3 * np.sin(2 * np.pi * t / 13) + rng.normal(0, 0.05, 600)
    p = np.roll(o, 1) + 0.005 * t  # a 1-step shift, hidden by a drift
    r = error_sources(p, o, max_lag=6)
    assert r.lag == 0 and r.components["timing"] == 0
    assert 0 < r.lag_gain < 0.05
    assert any("rejected" in n and "at least 5% needed" in n for n in r.notes)


def test_negative_cv_gain_is_clamped_to_zero_nonlinearity():
    rng = np.random.default_rng(9)
    o = rng.uniform(0, 10, 900)
    p = 2 + 0.9 * o + rng.normal(0, 1, 900)
    r = error_sources(p, o)
    assert r.components["nonlinearity"] == 0.0
    assert r.components["scatter"] > 0


def test_missing_prediction_hint():
    q = np.random.default_rng(1).normal(size=100)
    pq = q.copy()
    pq[::7] = np.nan
    with pytest.raises(ValueError, match="smaller max_lag"):
        error_sources(pq, q, max_lag=5)


def test_near_constant_observations_are_treated_as_constant():
    o = 0.1 + (np.arange(100) % 2) * 1e-15
    with pytest.warns(MetricWarning, match="constant"):
        r = error_sources(np.random.default_rng(0).normal(size=100), o)
    assert np.isnan(r.slope)


def test_unrelated_white_noise_gives_cant_tell():
    rng = np.random.default_rng(5)
    o = rng.normal(size=500)
    p = rng.normal(size=500)
    r = error_sources(p, o, max_lag=10, seed=0)
    assert r.lag == 0
    assert r.lag_range is not None and r.lag_range[0] <= 0 <= r.lag_range[1] and r.lag_range != (0, 0)
    assert "can't tell if there is a timing shift" in repr(r)
    assert any("includes 0" in n or "at least 5% needed" in n for n in r.notes)


@pytest.mark.parametrize("n_boot", [200, 0])  # with 0 there is no bootstrap range
def test_a_shift_rejected_by_the_plain_mse_is_printed_as_not_accepted(n_boot):
    # 2 steps late, with an offset that partly cancels the trend: the shift cuts the mean-removed MSE, not the plain MSE.
    noise = np.random.default_rng(5).normal(size=217)
    o = np.convolve(noise, np.ones(8) / 8, "valid") + 0.02 * np.arange(210)
    r = error_sources(o[8:-2] + 0.6, o[10:], max_lag=5, seed=0, n_boot=n_boot)
    assert r.lag == 0 and r.best_lag == 2 and not r.lag_at_edge
    assert r.lag_range == ((2, 2) if n_boot else None)
    assert any("it did not reduce the plain MSE" in note for note in r.notes)
    line = next(text for text in repr(r).splitlines() if "timing:" in text)
    assert "best shift +2 steps was not accepted" in line
    assert "includes 0" not in line and "no shift found" not in line


def test_a_skipped_timing_step_has_no_lag_label():
    o, _ = _series(n=200)
    perfect = error_sources(o, o, max_lag=3, time_step="1 h")
    with pytest.warns(MetricWarning, match="constant"):
        constant = error_sources(o, np.full(200, 3.0), max_lag=3, time_step="1 h")
    for r in (perfect, constant):
        assert r.max_lag is None and r.lag_label is None and "not tested" in repr(r)


def test_noisy_true_lag_is_accepted_with_a_range_around_it():
    o, _ = _series(seed=21)
    p = _late(o, 2) + np.random.default_rng(3).normal(0, 0.5 * o.std(), o.size)
    r = error_sources(p, o, max_lag=6, time_step="1 h", seed=7)
    assert r.lag == 2
    lo, hi = r.lag_range
    assert 0 < lo <= 2 <= hi
    assert r.lag_sign_share > 0.9
    text = repr(r)
    assert "model 2 h late (bootstrap range" in text and "of the error" in text


def test_bootstrap_reproducible_with_seed_and_generator():
    o, _ = _series(seed=22)
    p = _late(o, 1) + np.random.default_rng(4).normal(0, 1.5, o.size)
    a = error_sources(p, o, max_lag=6, seed=3)
    b = error_sources(p, o, max_lag=6, seed=3)
    c = error_sources(p, o, max_lag=6, seed=np.random.default_rng(3))
    assert a.lag_range == b.lag_range == c.lag_range
    assert a.lag_sign_share == b.lag_sign_share == c.lag_sign_share


def test_block_length_and_n_boot_validation_and_default():
    x = np.random.default_rng(0).normal(size=200)
    for bad in (0, -3, 2.5, True):
        with pytest.raises(ValueError, match="block_length"):
            error_sources(x + 1, x, max_lag=2, block_length=bad)
    with pytest.raises(ValueError, match="block_length"):
        error_sources(x + 1, x, max_lag=2, block_length=10_000)
    for bad in (-1, 2.5, True):
        with pytest.raises(ValueError, match="n_boot"):
            error_sources(x + 1, x, max_lag=2, n_boot=bad)
    r = error_sources(x + 1, x, max_lag=2, seed=0)
    assert r.block_length == max(5, round(len(x) ** (1 / 3)))
    assert error_sources(x + 1, x, max_lag=2, seed=0, block_length=24).block_length == 24


def test_n_boot_zero_uses_gain_rule_alone_with_note():
    rng = np.random.default_rng(5)
    o = rng.normal(size=500)
    p = rng.normal(size=500)
    r = error_sources(p, o, max_lag=10, n_boot=0)
    assert r.lag == -8 and r.lag_range is None and r.block_length is None
    assert any("n_boot=0" in n for n in r.notes)


def test_bootstrap_with_missing_values():
    o, rng = _series(n=800, seed=23)
    p = _late(o, 2) + rng.normal(0, 0.3, o.size)
    p[400] = np.nan
    r = error_sources(p, o, max_lag=5, seed=0)
    assert r.lag == 2


def test_time_step_labels_range_in_units():
    o, _ = _series(seed=24)
    r = error_sources(_late(o, 3), o, max_lag=6, time_step="30 min", seed=0)
    assert "model 90 min late" in repr(r)
    r0 = error_sources(_late(o, 3), o, max_lag=6, seed=0)
    assert "model 3 steps late" in repr(r0)


@pytest.mark.parametrize("max_lag", [None, 0, 3])
def test_timing_line_gives_the_true_reason_when_no_shift_is_tested(max_lag):
    def timing(pred, obs):
        r = error_sources(pred, obs, max_lag=max_lag, seed=0)
        line = next(x for x in repr(r).splitlines() if x.strip().startswith("timing:"))
        text = line.split("timing:")[1].strip()
        assert text in r._repr_html_().replace("&#x27;", "'")
        return text

    o, _ = _series(n=200)
    assert timing(o.copy(), o) == "not tested (the predictions equal the observations)"
    with pytest.warns(MetricWarning, match="The observations are constant"):
        assert timing(np.arange(40.0), np.full(40, 4.0)) == "not tested (the observations are constant)"
    text = timing(_late(o, 1), o)
    assert (text == "not tested (max_lag not given or 0)") if not max_lag else ("not tested" not in text)


def test_skipped_timing_paths_report_max_lag_none_and_reasons():
    p = np.arange(40.0)
    with pytest.warns(MetricWarning):
        r = error_sources(p, np.full(40, 4.0), max_lag=5)
    assert r.max_lag is None
    text = repr(r)
    assert "not tested" in text and "tested up to" not in text
    assert "not computed (the observations are constant)" in r.outlier_text
    assert not any("shift partners" in n for n in r.notes)
    o, _ = _series(n=200)
    z = error_sources(o.copy(), o, max_lag=3)
    assert z.max_lag is None and "not tested" in repr(z)
    assert "not computed (the predictions equal the observations)" in z.outlier_text
    assert not any("shift partners" in n for n in z.notes)
    # a constant residual elsewhere still reads as "final residual is zero"
    assert "final residual is zero" in diagnose._outlier_text(float("nan"))


def test_exact_zero_parts_stay_zero_at_extreme_scale():
    o, _ = _series(n=300, seed=30)
    with pytest.warns(MetricWarning):
        r = error_sources((o + 2.5) * 1e200, o * 1e200, max_lag=3, seed=0)
    assert r.components["timing"] == 0.0  # exact zero, not NaN from 0 * inf
    assert np.isnan(r.components["bias"])       # truly too large to store
    assert r.shares["bias"] == pytest.approx(1.0, abs=1e-6)
    z = error_sources((o * 1e200).copy(), o * 1e200)
    assert z.mse == 0.0 and all(v == 0.0 for v in z.components.values())


def test_error_sources_printout_layout_and_html():
    o = np.sin(np.arange(200) / 5.0) * 10 + 40 + np.random.default_rng(0).normal(0, 1, 200)
    r = error_sources(_late(o, 2), o, max_lag=6, time_step="1 h", seed=0)
    text = repr(r)
    lines = text.splitlines()
    assert lines[0].startswith("Error sources: MSE ") and "points" in lines[0] and lines[1] == ""
    assert any(ln.lstrip().startswith("timing:") for ln in lines)
    assert "see .notes" not in text and (not r.notes or "Notes (" in text)
    html = r._repr_html_()
    assert html.startswith("<div") and "timing:" in html
    for note in r.notes:
        assert note.split()[0] in html


# ---- a curve that also shows up as bias and amplitude ---------------------------------------

CURVE_NOTE = "read bias, amplitude and nonlinearity together"


def _hourly(seed, n=1440):
    """An hourly series with a daily cycle and a slow wave, plus white noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return 40 + 15 * np.sin(2 * np.pi * t / 24) + 8 * np.sin(2 * np.pi * t / 130 + rng.uniform(0, 6)) + rng.normal(0, 3, n), rng


@pytest.mark.parametrize("quantile", [0.9, 0.75, 0.6, 0.3])
@pytest.mark.parametrize("noise", [0.0, 2.0])
def test_a_ceiling_gets_a_note_that_bias_and_amplitude_can_share_its_cause(quantile, noise):
    obs, rng = _hourly(1)
    pred = np.minimum(obs, np.quantile(obs, quantile)) + rng.normal(0, 1, obs.size) * noise
    result = error_sources(pred, obs, seed=0)
    assert result.shares["bias"] + result.shares["amplitude"] > 0.05  # the ceiling is the only systematic error
    assert sum(CURVE_NOTE in note for note in result.notes) == 1 and "Notes" in repr(result)
    assert sum(result.components.values()) == pytest.approx(result.mse, rel=1e-12)


@pytest.mark.parametrize("change", [
    lambda o, r: o + r.normal(0, 6, o.size),
    lambda o, r: o.mean() + 0.6 * (o - o.mean()),
    lambda o, r: o.mean() + 0.6 * (o - o.mean()) + r.normal(0, 3, o.size),
    lambda o, r: 1.2 * o + r.normal(0, 3, o.size),
    lambda o, r: o + 5.0,
    lambda o, r: o,
], ids=["noise", "too smooth", "too smooth and noisy", "too high and noisy", "biased", "exact"])
def test_errors_without_a_curve_get_no_curve_note(change):
    for seed in range(5):
        obs, rng = _hourly(seed)
        assert not any(CURVE_NOTE in note for note in error_sources(change(obs, rng), obs, seed=0).notes)


def test_no_curve_note_when_the_curve_step_did_not_run_or_little_is_shared():
    obs, _ = _hourly(1)
    short = error_sources(np.minimum(obs, np.quantile(obs, 0.6))[:50], obs[:50], seed=0)
    assert not short.nonlinearity_estimated and not any(CURVE_NOTE in note for note in short.notes)
    clipped = np.minimum(obs, np.quantile(obs, 0.6))
    matched = obs.mean() + (clipped - clipped.mean()) * obs.std() / clipped.std()  # bias 0, little amplitude
    result = error_sources(matched, obs, seed=0)
    assert result.shares["bias"] + result.shares["amplitude"] < 0.05 < result.shares["nonlinearity"]
    assert not any(CURVE_NOTE in note for note in result.notes)


def test_a_single_note_is_one_line_in_text_and_in_html_as_in_rank():
    rng = np.random.default_rng(0)
    obs = np.cumsum(rng.normal(0, 1, 200))
    result = error_sources(obs + rng.normal(0, 0.5, 200), obs, n_boot=20)
    one = replace(result, notes=("Lag < 3 & more.",))
    assert repr(one).endswith("\nNotes (1): Lag < 3 & more.")
    assert "<p><b>Notes (1):</b> Lag &lt; 3 &amp; more.</p>" in one._repr_html_() and "<ol>" not in one._repr_html_()
    two = replace(result, notes=("First.", "Second."))
    assert repr(two).endswith("\nNotes (2):\n  1. First.\n  2. Second.")
    assert "<p><b>Notes (2):</b></p><ol><li>First.</li><li>Second.</li></ol>" in two._repr_html_()
    assert "Notes" not in repr(replace(result, notes=())) + replace(result, notes=())._repr_html_()
