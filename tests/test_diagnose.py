import warnings

import numpy as np
import pytest

from error_metrics import ErrorMetrics, ErrorSourcesResult, MetricWarning, error_sources
from error_metrics import diagnose

KEYS = ("displacement", "bias", "amplitude", "nonlinearity", "random")


def _series(n=1440, seed=0, noise=0.5):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    base = 10 + 5 * np.sin(2 * np.pi * t / 24) + 3 * np.sin(2 * np.pi * t / 311) + rng.normal(0, 0.5, n)
    return base, rng


def _late(x, k):
    """Series that is `k` steps late: out[i + k] = x[i]."""
    return np.roll(x, k)


def test_parts_sum_to_mse_exactly():
    o, rng = _series()
    p = 0.8 * _late(o, 2) + 3 + rng.normal(0, 1, o.size)
    r = error_sources(o, p, max_lag=6, n_surrogates=0)  # noisy lag: the chance test would reject it, see docs
    assert r.lag == 2
    assert sum(r.parts.values()) == pytest.approx(r.mse, rel=1e-9)
    assert sum(r.shares.values()) == pytest.approx(1.0, rel=1e-9)
    window = slice(6, o.size - 6)
    assert r.mse == pytest.approx(np.mean((p[window] - o[window]) ** 2), rel=1e-12)
    assert all(v >= 0 for v in r.parts.values())


def test_sum_identity_without_time_order_and_with_curve():
    rng = np.random.default_rng(1)
    o = rng.uniform(0, 10, 600)
    p = np.minimum(o, 6) + rng.normal(0, 0.3, 600)
    r = error_sources(o, p)
    assert r.lag == 0 and r.max_lag is None and r.lag_curve is None
    assert r.parts["displacement"] == 0
    assert sum(r.parts.values()) == pytest.approx(r.mse, rel=1e-9)
    assert r.shares["nonlinearity"] > 0.1
    assert r.shape["text"]
    assert any("max_lag not given" in n for n in r.notes)


def test_bias_and_amplitude_match_mse_systematic_on_aligned_data():
    rng = np.random.default_rng(2)
    o = rng.normal(5, 2, 400)
    p = 1 + 0.7 * o + rng.normal(0, 1, 400)
    r = error_sources(o, p)
    total, systematic, unsystematic = ErrorMetrics(observations=o, predictions=p).mse_systematic_unsystematic()
    assert r.mse == pytest.approx(total, rel=1e-12)
    assert r.parts["bias"] + r.parts["amplitude"] == pytest.approx(systematic, rel=1e-9)
    assert r.parts["nonlinearity"] + r.parts["random"] == pytest.approx(unsystematic, rel=1e-9)


def test_pure_lag_recovered_with_right_sign():
    o, _ = _series(seed=3)
    for k in (1, 3, -2, -4):
        r = error_sources(o, _late(o, k), max_lag=6, time_step="1 h")
        assert r.lag == k
        assert r.shares["displacement"] > 0.9
        assert r.lag_label == f"{k} h"
        assert r.lag_gain > 0.9
    text = repr(error_sources(o, _late(o, 2), max_lag=6, time_step="30 min"))
    assert "model late by 2 steps (60 min)" in text
    assert "model early by 3 steps" in repr(error_sources(o, _late(o, -3), max_lag=6))


def test_pure_bias_pure_amplitude():
    o, _ = _series(seed=4)
    r = error_sources(o, o + 2.5, max_lag=4)
    assert r.lag == 0
    assert r.bias == pytest.approx(2.5)
    assert r.shares["bias"] == pytest.approx(1.0)
    assert r.slope == pytest.approx(1.0)
    r = error_sources(o, o.mean() + 0.6 * (o - o.mean()), max_lag=4)
    assert r.slope == pytest.approx(0.6)
    assert r.shares["amplitude"] == pytest.approx(1.0, abs=1e-4)  # window mean differs slightly from the whole-series mean
    assert abs(r.bias) < 0.01


def test_lag_rejected_when_only_part_of_the_series_is_shifted():
    o, rng = _series(n=1500, seed=5)
    p = o.copy()
    p[:450] = _late(o, 3)[:450]  # shifted in the first 30% only: 2 of 5 time blocks
    r = error_sources(o, p, max_lag=6)
    assert r.lag == 0
    assert r.parts["displacement"] == 0
    assert any("rejected" in n and "time blocks" in n for n in r.notes)
    assert len(r.lag_curve["lags"]) == 13 and r.lag_gain > 0.05


def test_lag_flag_at_edge():
    o, _ = _series(seed=6)
    r = error_sources(o, _late(o, 4), max_lag=4)
    assert r.lag == 4
    assert any("true lag may be larger" in n for n in r.notes)


def test_trend_does_not_fake_a_lag():
    rng = np.random.default_rng(7)
    t = np.arange(800)
    o = 0.02 * t + rng.normal(0, 1, 800)
    p = o + 3 + rng.normal(0, 1, 800)  # bias plus trend, no shift
    r = error_sources(o, p, max_lag=5)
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


def test_cv_clamps_linear_data_has_no_nonlinearity_and_random_nonnegative():
    rng = np.random.default_rng(9)
    o = rng.uniform(0, 10, 900)
    p = 2 + 0.9 * o + rng.normal(0, 1, 900)
    r = error_sources(o, p)
    assert r.shares["nonlinearity"] < 0.02
    assert r.parts["random"] >= 0 and r.parts["nonlinearity"] >= 0
    assert r.shape is None


def test_curve_step_skipped_for_short_series_and_block_reduction():
    rng = np.random.default_rng(10)
    o = rng.normal(size=50)
    p = o + rng.normal(size=50)
    r = error_sources(o, p)
    assert not r.nonlinearity_estimated
    assert r.parts["nonlinearity"] == 0
    assert any("Non-linearity not estimated" in n for n in r.notes)
    assert "not estimated" in repr(r)
    o = rng.normal(size=100)
    r = error_sources(o, o + rng.normal(size=100))
    assert r.nonlinearity_estimated
    assert any("3 time blocks" in n for n in r.notes)


def test_outlier_indicator():
    rng = np.random.default_rng(11)
    o = rng.normal(size=4000)
    r = error_sources(o, o + rng.normal(size=4000))
    assert r.outlier_ratio == pytest.approx(1.2533, abs=0.05)
    spikes = rng.normal(size=4000)
    spikes[rng.choice(4000, 40, replace=False)] *= 30
    r2 = error_sources(o, o + spikes)
    assert r2.outlier_ratio > 1.7
    assert "large errors dominate" in r2.outlier_text


def test_missing_values_share_one_window():
    o, rng = _series(n=600, seed=12)
    p = _late(o, 2) + rng.normal(0, 0.3, o.size)
    o2, p2 = o.copy(), p.copy()
    p2[300] = np.nan
    o2[100] = np.nan
    r = error_sources(o2, p2, max_lag=4)
    assert r.lag == 2
    # index 300 is a missing partner for indices 296..304; 100 for itself
    assert r.n_used == 600 - 8 - 1 - 9
    assert any("dropped" in n for n in r.notes)
    r0 = error_sources(o2, p2)
    assert r0.n_used == 600 - 2


def test_constant_observations_warn_and_nan():
    p = np.arange(30.0)
    with pytest.warns(MetricWarning, match="constant"):
        r = error_sources(np.full(30, 4.0), p, max_lag=3)
    assert np.isnan(r.parts["amplitude"]) and np.isnan(r.parts["random"]) and np.isnan(r.slope)
    assert r.parts["bias"] > 0 and r.lag == 0
    assert "undefined" in repr(r)


def test_perfect_prediction_gives_zeros():
    o, _ = _series(n=200)
    r = error_sources(o, o.copy(), max_lag=3)
    assert r.mse == 0 and all(v == 0 for v in r.parts.values())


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
        error_sources(x, x + 1, **kwargs)


def test_data_errors_and_minimum_length():
    x = np.random.default_rng(0).normal(size=40)
    with pytest.raises(ValueError, match="1-D"):
        error_sources(x.reshape(4, 10), x.reshape(4, 10))
    with pytest.raises(ValueError, match="same length"):
        error_sources(x, x[:-1])
    with pytest.raises(ValueError, match="numeric"):
        error_sources(["a"] * 30, x[:30])
    with pytest.raises(ValueError, match="At least 20"):
        error_sources(x[:19], x[:19] + 1)
    assert isinstance(error_sources(x[:20], x[:20] + 1), ErrorSourcesResult)


def test_too_few_points_after_nan():
    x = np.random.default_rng(0).normal(size=40)
    y = x.copy()
    y[::2] = np.nan
    y[1] = np.nan
    with pytest.raises(ValueError, match="At least 20"):
        error_sources(x, y)
    y = x.copy()
    y[[10, 20]] = np.nan
    with pytest.raises(ValueError, match="At least 20"):
        error_sources(x, y, max_lag=9)  # each missing value removes 19 indices from the window


def test_time_step_labels():
    o, _ = _series(n=300, seed=13)
    p = _late(o, 2)
    assert error_sources(o, p, max_lag=4, time_step="1 h").lag_label == "2 h"
    assert error_sources(o, p, max_lag=4, time_step="0.5 d").lag_label == "1 d"
    assert error_sources(o, p, max_lag=4, time_step=15).lag_label == "30 time units"
    assert error_sources(o, p, max_lag=4).lag_label is None


def test_result_is_read_only():
    o, _ = _series(n=300, seed=14)
    r = error_sources(o, _late(o, 1), max_lag=3)
    with pytest.raises(AttributeError):
        r.lag = 5
    with pytest.raises(TypeError):
        r.parts["bias"] = 1.0
    with pytest.raises(ValueError):
        r.lag_curve["centred_mse"][0] = 0.0
    assert isinstance(r.notes, tuple)


@pytest.mark.parametrize("scale", [1e-150, 1e150])
def test_shares_invariant_to_scale(scale):
    o, rng = _series(n=600, seed=15)
    p = 0.8 * _late(o, 2) + 1 + rng.normal(0, 0.5, o.size)
    ref = error_sources(o, p, max_lag=5, n_surrogates=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MetricWarning)
        big = error_sources(o * scale, p * scale, max_lag=5, n_surrogates=0)
    assert big.lag == ref.lag
    for k in KEYS:
        assert big.shares[k] == pytest.approx(ref.shares[k], rel=1e-9, abs=1e-12)
        assert big.parts[k] == pytest.approx(ref.parts[k] * scale ** 2, rel=1e-9, abs=1e-300)
    assert big.slope == pytest.approx(ref.slope)
    assert big.bias == pytest.approx(ref.bias * scale)


def test_repr_is_plain_language():
    o, rng = _series(seed=16)
    p = 0.8 * _late(o, 2) + 3 + rng.normal(0, 1, o.size)
    text = repr(error_sources(o, p, max_lag=6, time_step="1 h", n_surrogates=0))
    for word in ("timing:", "bias:", "amplitude:", "non-linearity:", "random:", "outliers:", "model late by 2 steps (2 h)", "too flat"):
        assert word in text
    assert "—" not in text


def test_bias_amplitude_match_mse_systematic_after_a_shift():
    o, rng = _series(n=900, seed=17)
    p = 2 + 0.8 * _late(o, 3) + rng.normal(0, 0.7, o.size)
    r = error_sources(o, p, max_lag=6)
    assert r.lag == 3
    idx = np.arange(6, o.size - 6)
    total, systematic, unsystematic = ErrorMetrics(predictions=p[idx + 3], observations=o[idx]).mse_systematic_unsystematic()
    assert r.parts["bias"] + r.parts["amplitude"] == pytest.approx(systematic, rel=1e-9)
    assert r.parts["nonlinearity"] + r.parts["random"] == pytest.approx(unsystematic, rel=1e-9)
    assert r.parts["displacement"] + total == pytest.approx(r.mse, rel=1e-9)


def test_small_gain_shift_is_rejected_with_note():
    t = np.arange(600)
    rng = np.random.default_rng(0)
    o = np.sin(2 * np.pi * t / 50) + 0.3 * np.sin(2 * np.pi * t / 13) + rng.normal(0, 0.05, 600)
    p = np.roll(o, 1) + 0.005 * t  # a 1-step shift, hidden by a drift
    r = error_sources(o, p, max_lag=6)
    assert r.lag == 0 and r.parts["displacement"] == 0
    assert 0 < r.lag_gain < 0.05
    assert any("rejected" in n and "at least 5% needed" in n for n in r.notes)


def test_negative_cv_gain_is_clamped_to_zero_nonlinearity():
    rng = np.random.default_rng(9)
    o = rng.uniform(0, 10, 900)
    p = 2 + 0.9 * o + rng.normal(0, 1, 900)
    r = error_sources(o, p)
    assert r.parts["nonlinearity"] == 0.0
    assert r.parts["random"] > 0


def test_missing_prediction_hint():
    q = np.random.default_rng(1).normal(size=100)
    pq = q.copy()
    pq[::7] = np.nan
    with pytest.raises(ValueError, match="smaller max_lag"):
        error_sources(q, pq, max_lag=5)


def test_near_constant_observations_are_treated_as_constant():
    o = 0.1 + (np.arange(100) % 2) * 1e-15
    with pytest.warns(MetricWarning, match="constant"):
        r = error_sources(o, np.random.default_rng(0).normal(size=100))
    assert np.isnan(r.slope)


def test_unrelated_smooth_series_get_lag_zero_and_chance_note():
    for seed in range(8):
        o, _ = _series(n=1440, seed=100 + seed)
        p, _ = _series(n=1440, seed=200 + seed)
        r = error_sources(o, p, max_lag=6, seed=0)
        assert r.lag == 0
    assert r.lag_p_value is None or r.lag_p_value > 0.05


def test_true_lag_has_small_p_value_and_is_reproducible():
    o, _ = _series(seed=21)
    p = 0.9 * _late(o, 2) + np.random.default_rng(3).normal(0, 0.5, o.size)
    a = error_sources(o, p, max_lag=6, seed=7)
    b = error_sources(o, p, max_lag=6, seed=7)
    assert a.lag == 2 and a.lag_p_value <= 0.01
    assert a.lag_p_value == b.lag_p_value
    assert "against chance" in repr(a)
    g = error_sources(o, p, max_lag=6, seed=np.random.default_rng(7))
    assert g.lag_p_value == a.lag_p_value


def test_chance_test_can_be_switched_off():
    rng = np.random.default_rng(5)
    o = rng.normal(size=500)
    p = rng.normal(size=500)
    r = error_sources(o, p, max_lag=10, n_surrogates=0)
    assert r.lag == -8 and r.lag_p_value is None  # the old rules alone accept this false shift
    assert any("n_surrogates=0" in n for n in r.notes)
    assert error_sources(o, p, max_lag=10, seed=0).lag == 0


def test_n_surrogates_validation():
    x = np.random.default_rng(0).normal(size=100)
    for bad in (-1, 2.5, True):
        with pytest.raises(ValueError, match="n_surrogates"):
            error_sources(x, x + 1, max_lag=2, n_surrogates=bad)


def test_surrogates_with_missing_values():
    o, rng = _series(n=800, seed=22)
    p = _late(o, 2) + rng.normal(0, 0.3, o.size)
    p[400] = np.nan
    r = error_sources(o, p, max_lag=5, seed=0)
    assert r.lag == 2


def test_chance_level_wording_when_shift_is_rejected():
    o, rng = _series(seed=16)
    p = 0.8 * _late(o, 2) + 3 + rng.normal(0, 1, o.size)  # real but noisy shift: rejected as not clearly above chance
    r = error_sources(o, p, max_lag=6, seed=0)
    assert r.lag == 0 and r.lag_p_value > 0.05
    assert "no clear timing shift (chance level" in repr(r)
