"""Tests for PeakTiming (Kratzert et al. 2021, Appendix B; NeuralHydrology mean_peak_timing)."""
import warnings

import numpy as np
import pytest
from scipy.signal import find_peaks

from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning

T = np.arange(600)
OBS = 10 + np.sin(2 * np.pi * T / 120)  # peaks at 30, 150, 270, 390, 510


def _clean(pred, obs, **kwargs):
    """Call peak_timing and fail on any warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return ErrorMetrics(pred, obs).peak_timing(**kwargs)


def _reference(pred, obs, window=3, distance=100, prominence=None):
    """Independent plain-loop version of the rule, written from the paper text and the
    NeuralHydrology behaviour: observed peaks by find_peaks, simulated peak at the same
    index when it is a strict local maximum, else the first highest value in the window."""
    obs, pred = list(map(float, obs)), list(map(float, pred))
    spread = float(np.std(obs)) if prominence is None else prominence
    peaks = find_peaks(np.array(obs), distance=distance, prominence=spread)[0]
    offsets = []
    for i in peaks:
        if i < window or i + window >= len(obs):
            continue
        if pred[i - 1] < pred[i] and pred[i + 1] < pred[i]:
            offsets.append(0)
            continue
        local = pred[i - window:i + window + 1]
        best = max(range(len(local)), key=lambda k: (local[k], -k))
        offsets.append(best - window)
    if not offsets:
        return None
    return (sum(abs(o) for o in offsets) / len(offsets), len(offsets))


def test_registered_with_default_arguments():
    info = MetricRegistry.get_metric("PeakTiming")
    assert info.name == "Peak Timing Error"
    assert info.function.__name__ == "peak_timing"
    assert MetricRegistry.taxonomy("PeakTiming")["aspect"] == "timing"
    assert MetricRegistry.filter(aspect="timing") == ["PeakTiming"]


def test_late_and_early_shift():
    late = _clean(np.roll(OBS, 2), OBS)
    early = _clean(np.roll(OBS, -2), OBS)
    assert late == (2.0, 5)
    assert early == (2.0, 5)
    assert isinstance(late[1], int)


def test_perfect_forecast_returns_zero_offsets_and_peak_count():
    assert _clean(OBS.copy(), OBS) == (0.0, 5)


@pytest.mark.parametrize("shift", [10, -10, 40])
def test_shift_beyond_window_is_capped_at_window(shift):
    # The predicted peak lies outside the window, so the highest value in the window is
    # its edge nearest to it: the offset is window in size, not the true shift.
    assert _clean(np.roll(OBS, shift), OBS) == (3.0, 5)
    assert _clean(np.roll(OBS, shift), OBS, window=1) == (1.0, 5)


def test_window_argument_changes_the_search_range():
    assert _clean(np.roll(OBS, 5), OBS, window=6) == (5.0, 5)


def test_perfect_forecast_on_a_plateau_peak_is_zero_with_a_warning():
    obs = np.zeros(60)
    obs[28:32] = 5.0  # a flat top: find_peaks gives its middle, the first highest value is at 28
    obs[27], obs[32] = 2.0, 2.0
    with pytest.warns(MetricWarning, match="PeakTiming is set to"):
        assert ErrorMetrics(obs.copy(), obs).peak_timing() == (0.0, 1)


def test_local_maximum_rule_differs_from_the_window_maximum():
    # The prediction has a local maximum exactly at the observed peak (index 30) and a
    # higher value at index 32. The rule used here (NeuralHydrology) keeps index 30; the
    # literal paper wording (highest value in the window) would give an offset of 2.
    obs = np.zeros(61)
    obs[28:33] = [1, 2, 5, 2, 1]
    pred = np.zeros(61)
    pred[29:34] = [1, 3, 1, 8, 1]  # local maximum at 30, higher value at 32
    assert pred[30] > pred[29] and pred[30] > pred[31]
    assert _clean(pred, obs) == (0.0, 1)
    pred[30] = 0.5  # now index 30 is not a local maximum: highest in window wins
    assert _clean(pred, obs) == (2.0, 1)


def test_ties_take_the_first_highest_value():
    obs = np.zeros(61)
    obs[28:33] = [1, 2, 5, 2, 1]
    pred = np.zeros(61)
    pred[28], pred[32] = 4.0, 4.0
    assert _clean(pred, obs) == (2.0, 1)


@pytest.mark.parametrize("obs", [np.arange(50.0), np.full(50, 4.0), OBS[:6]])
def test_no_observed_peak_is_nan_with_a_warning(obs):
    pred = obs + 1.0
    with pytest.warns(MetricWarning, match="PeakTiming is NaN") as record:
        result = ErrorMetrics(pred, obs).peak_timing()
    assert len(record) == 1
    assert np.isnan(result[0]) and result[1] == 0


def test_peaks_too_close_to_the_ends_are_not_scored():
    obs = np.zeros(60)
    obs[2], obs[57] = 5.0, 5.0
    with pytest.warns(MetricWarning, match="no observed peak passes the filters"):
        assert np.isnan(ErrorMetrics(obs + 1, obs).peak_timing()[0])


def test_prominence_and_distance_arguments():
    with pytest.warns(MetricWarning, match="no observed peak"):
        assert np.isnan(ErrorMetrics(np.roll(OBS, 2), OBS).peak_timing(prominence=5.0)[0])
    assert _clean(np.roll(OBS, 2), OBS, prominence=0) == (2.0, 5)
    assert _clean(np.roll(OBS, 2), OBS, distance=np.int64(300))[1] == 2


def test_argument_validation():
    em = ErrorMetrics(np.roll(OBS, 2), OBS)
    for name in ("window", "distance"):
        for bad in (0, -1, 1.5, 3.0, True, np.bool_(True), np.int64(0), np.float64(3.0), "3", None, 1j):
            with pytest.raises(ValueError):
                em.peak_timing(**{name: bad})
        assert em.peak_timing(**{name: np.int64(3)}) is not None
    for bad in (-1, -0.5, np.nan, np.inf, True, "a", 1j, [1.0]):
        with pytest.raises(ValueError):
            em.peak_timing(prominence=bad)
    for good in (None, 0, 0.5, np.float64(0.5), np.int64(0)):
        em.peak_timing(prominence=good)


def test_nan_gaps_warn_and_follow_the_filtered_series():
    pred = np.roll(OBS, 2)
    obs_gap, pred_gap = OBS.copy(), pred.copy()
    obs_gap[100] = np.nan
    with pytest.warns(MetricWarning) as record:
        gapped = ErrorMetrics(pred_gap, obs_gap).peak_timing()
    text = " ".join(str(w.message) for w in record)
    assert "PeakTiming skipped 1 point with NaN or infinite values. Inner gaps make the time steps uneven." in text
    keep = np.arange(600) != 100
    assert gapped == _clean(pred[keep], OBS[keep])


def test_outer_gaps_do_not_claim_uneven_steps():
    obs, pred = OBS.copy(), np.roll(OBS, 2)
    obs[0] = np.nan
    with pytest.warns(MetricWarning) as record:
        ErrorMetrics(pred, obs).peak_timing()
    text = " ".join(str(w.message) for w in record)
    assert "skipped 1 point" in text and "Inner gaps" not in text


@pytest.mark.parametrize("seed", range(12))
def test_matches_independent_reference_on_random_smooth_series(seed):
    rng = np.random.default_rng(seed)
    n = 900
    t = np.arange(n)
    obs = 5 + np.zeros(n)
    for _ in range(3):
        obs += rng.uniform(0.5, 2) * np.sin(2 * np.pi * t / rng.uniform(100, 250) + rng.uniform(0, 6.3))
    smooth = np.convolve(rng.normal(0, 1, n), np.ones(9) / 9, mode="same")
    pred = np.roll(obs, int(rng.integers(-4, 5))) + 0.6 * smooth
    expected = _reference(pred, obs)
    assert expected is not None
    got = _clean(pred, obs)
    assert got[1] == expected[1]
    assert got[0] == pytest.approx(expected[0], abs=1e-12)
    for kwargs in ({"window": 5}, {"distance": 60}, {"prominence": 0.2}):
        ref = _reference(pred, obs, **kwargs)
        if ref is None:
            continue
        assert _clean(pred, obs, **kwargs) == pytest.approx(ref, abs=1e-12)


def test_swapping_prediction_and_observation_changes_the_result():
    rng = np.random.default_rng(3)
    obs = OBS + rng.normal(0, 0.05, 600)
    pred = np.roll(OBS, 2) + rng.normal(0, 0.05, 600)
    assert _clean(pred, obs) != _clean(obs, pred)


def test_late_peak_outside_a_flat_window_counts_as_the_window_size():
    # The predicted peak is 5 steps late, outside the window. The predictions inside the
    # window are flat, so the first point wins and the offset has size window.
    obs = np.array([0, 5, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    pred = np.array([0, 0, 0, 0, 0, 0, 9, 0, 0, 0], dtype=float)
    assert _clean(pred, obs, window=1, distance=1) == (1.0, 1)


def test_tuple_has_two_elements_and_the_count_is_not_rankable():
    from error_metrics import rank_table
    assert len(_clean(np.roll(OBS, 2), OBS)) == 2
    with pytest.raises(ValueError, match="count"):
        rank_table({"a": {"PeakTiming": (1.0, 5)}, "b": {"PeakTiming": (2.0, 5)}}, ["PeakTiming[1]"])
    assert rank_table({"a": {"PeakTiming": (1.0, 5)}, "b": {"PeakTiming": (2.0, 5)}},
                      ["PeakTiming"]).order == ("a", "b")


@pytest.mark.parametrize("seed", range(6))
def test_mean_absolute_offset_matches_the_definition(seed):
    # Offsets recomputed here from the definition with plain loops, for random series.
    rng = np.random.default_rng(100 + seed)
    n, window = 700, int(rng.integers(1, 6))
    t = np.arange(n)
    obs = 5 + sum(rng.uniform(0.5, 2) * np.sin(2 * np.pi * t / rng.uniform(80, 200) + rng.uniform(0, 6.3)) for _ in range(3))
    pred = np.roll(obs, int(rng.integers(-8, 9))) + rng.normal(0, 0.3, n)
    peaks = find_peaks(obs, distance=60, prominence=float(np.std(obs)))[0]
    total, used = 0, 0
    for i in peaks:
        if i - window < 0 or i + window >= n:
            continue
        if pred[i] > pred[i - 1] and pred[i] > pred[i + 1]:
            j = i
        else:
            j = i - window + int(np.argmax(pred[i - window:i + window + 1]))
        total += abs(j - i)
        used += 1
    assert used > 0
    assert _clean(pred, obs, window=window, distance=60) == (pytest.approx(total / used, abs=1e-12), used)
