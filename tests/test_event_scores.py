"""Tests for EventScores, the binary event scores of a 2x2 contingency table."""

import math
import warnings

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning, rank
from error_metrics.core import REQUIRED_PARAMS

NAMES = ("FBI", "POD", "FAR", "POFD", "CSI", "ETS", "HSS", "PSS", "SEDI")


def table(a, b, c, d, high=10.0, low=0.0):
    """Series whose 2x2 table is (a, b, c, d) for any threshold in (low, high]."""
    obs = np.r_[np.full(a, high), np.full(b, low), np.full(c, high), np.full(d, low)]
    pred = np.r_[np.full(a, high), np.full(b, high), np.full(c, low), np.full(d, low)]
    return pred, obs


def scores(a, b, c, d, **kwargs):
    pred, obs = table(a, b, c, d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ErrorMetrics(pred, obs).event_scores(5.0, **kwargs)


def test_registry_entry():
    info = MetricRegistry.get_metric("EventScores")
    assert info.function.__name__ == "event_scores"


def test_hand_computed_table():
    # a = 50 hits, b = 20 false alarms, c = 10 misses, d = 120 correct negatives, T = 200.
    # H = 50/60 = 5/6, F = 20/140 = 1/7.
    # FBI = 70/60 = 7/6. POD = 5/6. FAR = 20/70 = 2/7. POFD = 1/7. CSI = 50/80 = 5/8.
    # a_r = 70 * 60 / 200 = 21, so ETS = (50 - 21) / (80 - 21) = 29/59.
    # HSS = 2 (50*120 - 20*10) / (60*130 + 70*140) = 11600 / 17600 = 29/44.
    # PSS = 5/6 - 1/7 = 29/42.
    # SEDI = (ln F - ln H - ln(1-F) + ln(1-H)) / (ln F + ln H + ln(1-F) + ln(1-H))
    #      with F = 1/7, H = 5/6, 1-F = 6/7, 1-H = 1/6.
    ln_f, ln_h, ln_nf, ln_nh = math.log(1 / 7), math.log(5 / 6), math.log(6 / 7), math.log(1 / 6)
    sedi = (ln_f - ln_h - ln_nf + ln_nh) / (ln_f + ln_h + ln_nf + ln_nh)
    expected = (7 / 6, 5 / 6, 2 / 7, 1 / 7, 5 / 8, 29 / 59, 29 / 44, 29 / 42, sedi)
    assert sedi == pytest.approx(0.8348254682, abs=1e-9)
    result = scores(50, 20, 10, 120)
    assert len(result) == len(NAMES)
    assert result == pytest.approx(expected, rel=1e-12)


def test_contingency_table_returns_ints():
    pred, obs = table(50, 20, 10, 120)
    counts = ErrorMetrics(pred, obs).contingency_table(5.0)
    assert counts == (50, 20, 10, 120)
    assert all(type(n) is int for n in counts)
    assert "contingency_table" not in {i.function.__name__ for i in MetricRegistry.get_all_metrics().values()}


def test_hss_equals_cohens_kappa():
    a, b, c, d = 50, 20, 10, 120
    total = a + b + c + d
    observed = (a + d) / total
    chance = ((a + b) * (a + c) + (c + d) * (b + d)) / total ** 2
    assert scores(a, b, c, d)[6] == pytest.approx((observed - chance) / (1 - chance), rel=1e-12)


def test_csi_equals_fom_for_binary_series():
    pred, obs = table(30, 12, 8, 50, high=1.0)
    m = ErrorMetrics(pred, obs)
    assert m.event_scores(1.0)[4] == pytest.approx(m.figure_of_merit() / 100, rel=1e-12)


def test_inclusive_versus_exclusive_at_the_threshold():
    obs = np.array([5.0, 5.0, 1.0, 9.0])
    pred = np.array([5.0, 1.0, 5.0, 9.0])
    m = ErrorMetrics(pred, obs)
    # Value 5 is an event only when inclusive.
    assert m.contingency_table(5.0) == (2, 1, 1, 0)
    assert m.contingency_table(5.0, inclusive=False) == (1, 0, 0, 3)
    assert m.contingency_table(5.0, True) == m.contingency_table(5.0)
    assert m.event_scores(5.0, inclusive=False)[4] == 1.0


def test_nan_and_infinite_pairs_are_dropped_before_counting():
    obs = np.array([10.0, np.nan, 10.0, 0.0, 0.0, np.inf])
    pred = np.array([10.0, 10.0, np.nan, 10.0, 0.0, 10.0])
    m = ErrorMetrics(pred, obs)
    assert m.contingency_table(5.0) == (1, 1, 0, 1)
    assert sum(m.contingency_table(5.0)) == 3


def test_threshold_is_in_data_units_and_may_be_negative():
    obs = np.array([-3.0, -1.0, -3.0, -1.0])
    pred = np.array([-3.0, -3.0, -1.0, -1.0])
    assert ErrorMetrics(pred, obs).contingency_table(-2.0) == (1, 1, 1, 1)
    assert ErrorMetrics(pred, obs).contingency_table(np.float64(-2.0)) == (1, 1, 1, 1)
    assert ErrorMetrics(pred, obs).contingency_table(np.int64(-2)) == (1, 1, 1, 1)


def _undefined_parts(result):
    return {name for name, v in zip(NAMES, result) if v != v}


@pytest.mark.parametrize(
    "counts, nan_parts, defined",
    [
        # a + c = 0: no observed event.
        ((0, 4, 0, 6), {"FBI", "POD", "PSS", "SEDI"}, {"FAR": 1.0, "POFD": 0.4, "CSI": 0.0, "ETS": 0.0}),
        # b + d = 0: every observation is an event.
        ((6, 0, 4, 0), {"POFD", "PSS", "SEDI"}, {"FBI": 0.6, "POD": 0.6, "FAR": 0.0, "CSI": 0.6}),
        # a + b = 0: no predicted event.
        ((0, 0, 4, 6), {"FAR", "SEDI"}, {"FBI": 0.0, "POD": 0.0, "POFD": 0.0, "CSI": 0.0, "ETS": 0.0, "PSS": 0.0}),
        # a + b + c = 0: no event in either series.
        ((0, 0, 0, 7), {"FBI", "POD", "FAR", "CSI", "ETS", "HSS", "PSS", "SEDI"}, {"POFD": 0.0}),
        # every pair is a hit: ETS and HSS denominators are 0.
        ((7, 0, 0, 0), {"POFD", "PSS", "SEDI", "ETS", "HSS"}, {"FBI": 1.0, "POD": 1.0, "FAR": 0.0, "CSI": 1.0}),
    ],
)
def test_zero_denominators(counts, nan_parts, defined):
    pred, obs = table(*counts)
    if pred.tolist() == obs.tolist():
        pred = pred + 0.5  # same event status, but not a perfect forecast
    m = ErrorMetrics(pred, obs)
    with pytest.warns(MetricWarning, match="EventScores is NaN because") as caught:
        result = m.event_scores(5.0)
    assert len(caught) == 1
    assert _undefined_parts(result) == nan_parts
    for name, value in defined.items():
        assert result[NAMES.index(name)] == pytest.approx(value)


def test_zero_denominator_reason_names_the_cause():
    pred, obs = table(0, 4, 0, 6)
    with pytest.warns(MetricWarning) as caught:
        ErrorMetrics(pred, obs).event_scores(5.0)
    text = str(caught[0].message)
    assert "no event (a + c = 0)" in text and "FBI, POD, PSS and SEDI" in text


@pytest.mark.parametrize("counts, cause", [
    ((5, 0, 3, 4), "SEDI"),   # F = 0
    ((5, 2, 0, 4), "SEDI"),   # H = 1
    ((0, 2, 3, 4), "SEDI"),   # H = 0
    ((5, 2, 3, 0), "SEDI"),   # F = 1
])
def test_sedi_is_nan_when_a_rate_is_0_or_1(counts, cause):
    with pytest.warns(MetricWarning, match="logarithm of 0"):
        result = ErrorMetrics(*table(*counts)).event_scores(5.0)
    assert _undefined_parts(result) == {cause}


def test_all_defined_gives_no_warning():
    pred, obs = table(5, 2, 3, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ErrorMetrics(pred, obs).event_scores(5.0)


def test_perfect_forecast_with_events_and_non_events_returns_the_best_tuple_without_a_warning():
    obs = np.array([0.0, 10.0, 3.0, 12.0, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = ErrorMetrics(obs.copy(), obs).event_scores(5.0)
    assert result == (1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0)


def test_perfect_forecast_without_events_still_returns_the_best_tuple():
    obs = np.array([0.0, 1.0, 2.0])
    with pytest.warns(MetricWarning):
        result = ErrorMetrics(obs.copy(), obs).event_scores(5.0)
    assert result == (1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0)


def test_all_misses_has_the_worst_values():
    result = scores(0, 0, 10, 10)
    assert result[1] == 0.0 and result[4] == 0.0 and result[7] == 0.0


@pytest.mark.parametrize("threshold", [None, True, False, np.bool_(True), 1 + 2j, np.complex128(1), float("nan"),
                                       float("inf"), -float("inf"), "5", [5], np.array([5.0]), 10 ** 400])
def test_bad_threshold_raises(threshold):
    m = ErrorMetrics([1.0, 6.0], [2.0, 7.0])
    with pytest.raises(ValueError):
        m.event_scores(threshold)
    with pytest.raises(ValueError):
        m.contingency_table(threshold)


@pytest.mark.parametrize("inclusive", [None, 1, 0, "yes", 1.0])
def test_bad_inclusive_raises(inclusive):
    m = ErrorMetrics([1.0, 6.0], [2.0, 7.0])
    with pytest.raises(ValueError):
        m.event_scores(5.0, inclusive=inclusive)
    with pytest.raises(ValueError):
        m.contingency_table(5.0, inclusive=inclusive)


def test_threshold_is_required_through_get_metrics():
    with pytest.raises(ValueError):
        ErrorMetrics([1.0, 6.0], [2.0, 7.0]).get_metrics(["EventScores"])


def test_get_metrics_with_params():
    pred, obs = table(50, 20, 10, 120)
    m = ErrorMetrics(pred, obs)
    out = m.get_metrics(["EventScores", "MAE"], params={"EventScores": {"threshold": 5}})
    assert out["EventScores"] == pytest.approx(m.event_scores(5.0))
    rounded = m.get_metrics(["EventScores"], round_factor=2, params={"EventScores": {"threshold": 5, "inclusive": False}})
    assert rounded["EventScores"] == tuple(round(v, 2) for v in m.event_scores(5.0, inclusive=False))


def test_all_metrics_skips_event_scores_without_a_threshold():
    pred, obs = table(50, 20, 10, 120)
    m = ErrorMetrics(pred, obs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        without = m.all_metrics()
        with_other_params = m.all_metrics(params={"MAE": {}})
        with_threshold = m.all_metrics(params={"EventScores": {"threshold": 5}, "ClassScores": {"threshold": 5},
                                               "DiagRatios": {"threshold": 5}, "PinballLoss": {"alpha": 0.9}})
    assert "EventScores" not in without
    assert "EventScores" not in with_other_params
    assert len(without) == len(MetricRegistry.get_all_metrics()) - len(REQUIRED_PARAMS)
    assert list(with_threshold) == list(MetricRegistry.get_all_metrics())
    assert with_threshold["EventScores"] == pytest.approx(m.event_scores(5.0))


@pytest.mark.filterwarnings("ignore::error_metrics.MetricWarning")
def test_all_metrics_with_an_entry_but_no_threshold_raises():
    with pytest.raises(ValueError, match="threshold"):
        ErrorMetrics([1.0, 6.0, 3.0], [2.0, 7.0, 4.0]).all_metrics(params={"EventScores": {"inclusive": False}})


@pytest.mark.filterwarnings("ignore::error_metrics.MetricWarning")
def test_all_metrics_with_a_bad_threshold_raises():
    with pytest.raises(ValueError):
        ErrorMetrics([1.0, 6.0, 3.0], [2.0, 7.0, 4.0]).all_metrics(params={"EventScores": {"threshold": float("nan")}})


def test_ranking_on_csi():
    rng = np.random.default_rng(3)
    obs = rng.gamma(2.0, 3.0, 200)
    good = obs + rng.normal(0, 0.5, 200)
    bad = obs + rng.normal(0, 4.0, 200)
    result = rank({"good": good, "bad": bad}, obs, ["EventScores[4]"],
                  metric_params={"EventScores": {"threshold": 6.0}})
    csi = {k: ErrorMetrics(v, obs).event_scores(6.0)[4] for k, v in {"good": good, "bad": bad}.items()}
    assert csi["good"] > csi["bad"]
    assert result.order[0] == "good"


@pytest.mark.filterwarnings("ignore::error_metrics.MetricWarning")
def test_ranking_scores_fbi_by_distance_to_one():
    # 100 observed events and 100 observed non-events.
    # "under" predicts 60 events (FBI 0.6), "over" predicts 150 (FBI 1.5) and
    # "none" predicts no event (FBI 0). FBI can be 0, so rank uses |FBI - 1|:
    # 0.4, 0.5 and 1.0. The order is under, over, none, and "none" is kept.
    obs = np.r_[np.full(100, 10.0), np.full(100, 0.0)]
    under = np.r_[np.full(60, 10.0), np.full(40, 0.0), np.full(100, 0.0)]
    over = np.r_[np.full(100, 10.0), np.full(50, 10.0), np.full(50, 0.0)]
    none = np.zeros(200)
    assert ErrorMetrics(under, obs).event_scores(5.0)[0] == pytest.approx(0.6)
    assert ErrorMetrics(over, obs).event_scores(5.0)[0] == pytest.approx(1.5)
    assert ErrorMetrics(none, obs).event_scores(5.0)[0] == 0.0
    result = rank({"under": under, "over": over, "none": none}, obs, ["EventScores[0]"],
                  metric_params={"EventScores": {"threshold": 5.0}})
    assert list(result.order) == ["under", "over", "none"]


def test_ranking_needs_a_component_index():
    with pytest.raises(ValueError):
        rank({"a": [1.0, 6.0, 4.0, 8.0]}, [1.0, 6.0, 3.0, 8.0], ["EventScores"],
             metric_params={"EventScores": {"threshold": 5.0}})


# direction="below": an event is a value <= threshold (inclusive=True) or < threshold (inclusive=False).

def _tie_arrays(seed):
    """Integer-valued series on 0..6, so many values equal the threshold."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 60))
    return rng.integers(0, 7, n).astype(float), rng.integers(0, 7, n).astype(float)


@pytest.mark.parametrize("inclusive", [True, False])
def test_below_equals_above_on_negated_data(inclusive):
    ties = 0
    for seed in range(200):
        pred, obs = _tie_arrays(seed)
        threshold = float(seed % 5 + 1)
        ties += int(np.count_nonzero(obs == threshold)) + int(np.count_nonzero(pred == threshold))
        below = ErrorMetrics(pred, obs).contingency_table(threshold, inclusive, direction="below")
        above = ErrorMetrics(-pred, -obs).contingency_table(-threshold, inclusive)
        assert below == above
    assert ties > 500  # the arrays do hit the threshold


def test_below_inclusive_is_the_complement_of_above_exclusive():
    # below-inclusive event = not (above-exclusive event) in both series, so a <-> d and b <-> c.
    ties = 0
    for seed in range(200):
        pred, obs = _tie_arrays(seed)
        threshold = float(seed % 5 + 1)
        ties += int(np.count_nonzero(obs == threshold))
        m = ErrorMetrics(pred, obs)
        a, b, c, d = m.contingency_table(threshold, True, direction="below")
        assert m.contingency_table(threshold, False, direction="above") == (d, c, b, a)
        a, b, c, d = m.contingency_table(threshold, False, direction="below")
        assert m.contingency_table(threshold, True, direction="above") == (d, c, b, a)
    assert ties > 200


def test_below_hand_counted_table_at_the_threshold():
    # Threshold 2. obs [1, 2, 3, 2], pred [2, 3, 1, 2].
    # Inclusive (<= 2): obs events at 0, 1, 3 and pred events at 0, 2, 3, so a = 2 (pairs 0, 3), b = 1 (pair 2),
    # c = 1 (pair 1), d = 0. Exclusive (< 2): obs event at 0 only, pred event at 2 only, so a = 0, b = 1, c = 1, d = 2.
    m = ErrorMetrics([2.0, 3.0, 1.0, 2.0], [1.0, 2.0, 3.0, 2.0])
    assert m.contingency_table(2.0, True, direction="below") == (2, 1, 1, 0)
    assert m.contingency_table(2.0, False, direction="below") == (0, 1, 1, 2)
    assert m.contingency_table(2.0, True) == (2, 1, 1, 0)  # above-inclusive: >= 2


def test_direction_default_is_above_and_positional_calls_are_unchanged():
    pred, obs = _tie_arrays(7)
    m = ErrorMetrics(pred, obs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert m.contingency_table(3.0, False) == m.contingency_table(3.0, False, direction="above")
        assert m.event_scores(3.0, False) == pytest.approx(m.event_scores(3.0, False, direction="above"), nan_ok=True)
    with pytest.raises(TypeError):
        m.contingency_table(3.0, True, "below")  # direction is keyword-only
    with pytest.raises(TypeError):
        m.event_scores(3.0, True, "below")


@pytest.mark.parametrize("direction", ["Below", "ABOVE", "up", "", " below", None, 1, 0, True, False, b"below", ["below"],
                                       np.array(["below"])])
def test_bad_direction_raises(direction):
    m = ErrorMetrics([1.0, 6.0], [2.0, 7.0])
    with pytest.raises(ValueError, match="direction"):
        m.contingency_table(5.0, direction=direction)
    with pytest.raises(ValueError, match="direction"):
        m.event_scores(5.0, direction=direction)
    with pytest.raises(ValueError, match="direction"):
        m.class_scores(5.0, direction=direction)
    with pytest.raises(ValueError, match="direction"):
        m.diagnostic_ratios(5.0, direction=direction)


def test_bad_direction_raises_through_get_metrics():
    m = ErrorMetrics([1.0, 6.0, 3.0], [2.0, 7.0, 4.0])
    for abbr in ("EventScores", "ClassScores", "DiagRatios"):
        with pytest.raises(ValueError, match="direction"):
            m.get_metrics([abbr], params={abbr: {"threshold": 5, "direction": "Below"}})


def test_direction_flows_through_get_metrics_and_all_metrics():
    # Table (50, 20, 10, 120) above the threshold is the table (120, 10, 20, 50) below it.
    pred, obs = table(50, 20, 10, 120)
    m = ErrorMetrics(pred, obs)
    assert m.contingency_table(5.0) == (50, 20, 10, 120)
    assert m.contingency_table(5.0, direction="below") == (120, 10, 20, 50)
    methods = {"EventScores": m.event_scores, "ClassScores": m.class_scores, "DiagRatios": m.diagnostic_ratios}
    params = {abbr: {"threshold": 5, "direction": "below"} for abbr in methods}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # all_metrics warns for other metrics on this data
        got = m.get_metrics(list(methods), params=params)
        everything = m.all_metrics(params={**params, "PinballLoss": {"alpha": 0.9}})
        for abbr, method in methods.items():
            below = method(5.0, direction="below")
            assert got[abbr] == pytest.approx(below, rel=1e-12)
            assert everything[abbr] == pytest.approx(below, rel=1e-12)
            assert below != pytest.approx(method(5.0), rel=1e-6)  # the direction changes the numbers
            swapped = ErrorMetrics(*table(120, 10, 20, 50))
            assert below == pytest.approx(getattr(swapped, method.__name__)(5.0), rel=1e-12)
    inclusive = m.get_metrics(["EventScores"], params={"EventScores": {"threshold": 5, "inclusive": False, "direction": "below"}})
    assert inclusive["EventScores"] == pytest.approx(m.event_scores(5.0, False, direction="below"))


# SEDI of a table without misses or false alarms (b = c = 0, a > 0, d > 0) is 1, the same value a perfect forecast returns.

BEST = (1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0)


def _same_table_different_arrays():
    obs = np.array([0.0, 10.0, 3.0, 12.0, 1.0, 7.0])
    pred = np.array([1.5, 11.0, 2.0, 5.5, 0.0, 9.0])
    assert not np.array_equal(pred, obs)
    return pred, obs


@pytest.mark.parametrize("direction", ["above", "below"])
def test_perfect_table_from_different_arrays_gives_the_best_tuple_without_a_warning(direction):
    pred, obs = _same_table_different_arrays()
    m = ErrorMetrics(pred, obs)
    a, b, c, d = m.contingency_table(5.0, direction=direction)
    assert b == 0 and c == 0 and a > 0 and d > 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = m.event_scores(5.0, direction=direction)
        assert result == BEST
        out = m.get_metrics(["EventScores"], params={"EventScores": {"threshold": 5, "direction": direction}})
        assert out["EventScores"] == BEST


def test_perfect_table_gives_the_same_tuple_for_identical_and_different_arrays():
    pred, obs = _same_table_different_arrays()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ErrorMetrics(pred, obs).event_scores(5.0) == ErrorMetrics(obs.copy(), obs).event_scores(5.0) == BEST
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for a, d in [(1, 1), (3, 9), (40, 2)]:
            assert ErrorMetrics(*table(a, 0, 0, d)).event_scores(5.0) == BEST


def test_perfect_table_in_all_metrics_has_no_eventscores_warning():
    pred, obs = _same_table_different_arrays()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = ErrorMetrics(pred, obs).all_metrics(params={"EventScores": {"threshold": 5}})
    assert out["EventScores"] == BEST
    assert not [w for w in caught if "EventScores" in str(w.message)]


@pytest.mark.parametrize("counts", [(5, 0, 3, 4), (5, 3, 0, 4)])
def test_one_sided_perfect_table_keeps_sedi_nan_with_a_warning(counts):
    # b = 0 with c > 0 (F = 0) and c = 0 with b > 0 (H = 1) both need ln 0.
    pred, obs = table(*counts)
    with pytest.warns(MetricWarning, match="logarithm of 0") as caught:
        result = ErrorMetrics(pred, obs).event_scores(5.0)
    assert len(caught) == 1
    assert _undefined_parts(result) == {"SEDI"}


@pytest.mark.parametrize("counts", [(0, 0, 0, 6), (6, 0, 0, 0), (0, 0, 4, 6), (0, 4, 0, 6)])
def test_tables_without_both_classes_still_give_nan_sedi(counts):
    pred, obs = table(*counts)
    pred = pred + 0.25  # keeps the event status, so the arrays differ
    with pytest.warns(MetricWarning):
        result = ErrorMetrics(pred, obs).event_scores(5.0)
    assert math.isnan(result[NAMES.index("SEDI")])
