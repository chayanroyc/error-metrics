"""Tests for ClassScores and DiagRatios, the classification scores of the 2x2 contingency table (Naser and Alavi 2023, Table 2)."""

import math
import re
import warnings
from decimal import Decimal

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning, rank
from error_metrics.core import REQUIRED_PARAMS

NAMES = ("TNR", "NPV", "FOR", "LR-", "ACC", "F1", "F2", "MCC", "MK", "BA")
RATIOS = ("LR+", "DOR")
EVENT_NAMES = ("FBI", "POD", "FAR", "POFD", "CSI", "ETS", "HSS", "PSS", "SEDI")


def table(a, b, c, d, high=10.0, low=0.0):
    """Series whose 2x2 table is (a, b, c, d) for any threshold in (low, high]."""
    obs = np.r_[np.full(a, high), np.full(b, low), np.full(c, high), np.full(d, low)]
    pred = np.r_[np.full(a, high), np.full(b, high), np.full(c, low), np.full(d, low)]
    return pred, obs


def not_perfect(a, b, c, d):
    pred, obs = table(a, b, c, d)
    if pred.tolist() == obs.tolist():
        pred = pred + 0.5  # same event status, but not a perfect forecast
    return pred, obs


def scores(a, b, c, d, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ErrorMetrics(*not_perfect(a, b, c, d)).class_scores(5.0, **kwargs)


def ratios(a, b, c, d, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ErrorMetrics(*not_perfect(a, b, c, d)).diagnostic_ratios(5.0, **kwargs)


def events(a, b, c, d):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dict(zip(EVENT_NAMES, ErrorMetrics(*not_perfect(a, b, c, d)).event_scores(5.0)))


def test_registry_entries():
    for abbr, name, method in (("ClassScores", "Classification Scores", "class_scores"),
                               ("DiagRatios", "Diagnostic Ratios", "diagnostic_ratios")):
        info = MetricRegistry.get_metric(abbr)
        assert info.name == name and info.function.__name__ == method
        assert REQUIRED_PARAMS[abbr] == ("threshold",)
    facts = MetricRegistry._facts
    assert tuple(n for n, _ in facts["ClassScores"].components) == NAMES
    assert facts["ClassScores"].best == (1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    assert facts["ClassScores"].overall_first is False
    assert tuple(n for n, _ in facts["DiagRatios"].components) == RATIOS
    assert facts["DiagRatios"].nan_length == 2


def test_hand_computed_table():
    # a = 50 hits, b = 20 false alarms, c = 10 misses, d = 120 correct negatives, T = 200.
    # TNR = 120/140 = 6/7. NPV = 120/130 = 12/13. FOR = 10/130 = 1/13.
    # LR- = (10/60) / (120/140) = 7/36. ACC = 170/200 = 17/20.
    # F1 = 100 / (100 + 20 + 10) = 10/13. F2 = 250 / (250 + 40 + 20) = 25/31.
    # MCC = (50*120 - 20*10) / sqrt(70 * 60 * 140 * 130) = 5800 / sqrt(76440000).
    # MK = 50/70 + 12/13 - 1 = 58/91. BA = (5/6 + 6/7) / 2 = 71/84.
    mcc = 5800 / math.sqrt(70 * 60 * 140 * 130)
    expected = (6 / 7, 12 / 13, 1 / 13, 7 / 36, 17 / 20, 10 / 13, 25 / 31, mcc, 58 / 91, 71 / 84)
    assert mcc == pytest.approx(0.6633880657639, abs=1e-12)
    result = scores(50, 20, 10, 120)
    assert len(result) == len(NAMES)
    assert result == pytest.approx(expected, rel=1e-12)


def test_diagnostic_ratios_hand_computed():
    # LR+ = (50/60) / (20/140) = 35/6. DOR = 50*120 / (20*10) = 30.
    assert ratios(50, 20, 10, 120) == pytest.approx((35 / 6, 30.0), rel=1e-12)


@pytest.mark.parametrize(
    "counts, nan_components, defined",
    [
        # a + c = 0: no observed event.
        ((0, 4, 0, 6), {"LR-", "MCC", "BA"},
         {"TNR": 0.6, "NPV": 1.0, "FOR": 0.0, "ACC": 0.6, "F1": 0.0, "F2": 0.0, "MK": 0.0}),
        # b + d = 0: every observation is an event.
        ((6, 0, 4, 0), {"TNR", "LR-", "MCC", "BA"},
         {"NPV": 0.0, "FOR": 1.0, "ACC": 0.6, "F1": 0.75, "F2": 30 / 46, "MK": 0.0}),
        # a + b = 0: no predicted event.
        ((0, 0, 4, 6), {"MCC", "MK"},
         {"TNR": 1.0, "NPV": 0.6, "FOR": 0.4, "LR-": 1.0, "ACC": 0.6, "F1": 0.0, "F2": 0.0, "BA": 0.5}),
        # c + d = 0: no predicted non-event (and b + d = 0 here).
        ((5, 0, 0, 0), {"TNR", "NPV", "FOR", "LR-", "MCC", "MK", "BA"}, {"ACC": 1.0, "F1": 1.0, "F2": 1.0}),
        # a + b + c = 0: no event in either series.
        ((0, 0, 0, 7), {"LR-", "F1", "F2", "MCC", "MK", "BA"}, {"TNR": 1.0, "NPV": 1.0, "FOR": 0.0, "ACC": 1.0}),
        # d = 0 with events and non-events observed: only LR- has a zero denominator.
        ((5, 2, 3, 0), {"LR-"}, {"TNR": 0.0, "NPV": 0.0, "FOR": 1.0, "ACC": 0.5}),
        # c + d = 0 with a non-event observed: NPV, FOR and MK are empty, MCC too, and d = 0 empties LR-.
        ((3, 2, 0, 0), {"NPV", "FOR", "LR-", "MCC", "MK"}, {"TNR": 0.0, "BA": 0.5, "ACC": 0.6, "F1": 0.75}),
    ],
)
def test_zero_denominators(counts, nan_components, defined):
    pred, obs = not_perfect(*counts)
    with pytest.warns(MetricWarning, match="ClassScores is NaN because") as caught:
        result = ErrorMetrics(pred, obs).class_scores(5.0)
    assert len(caught) == 1
    assert {n for n, v in zip(NAMES, result) if v != v} == nan_components
    for name, value in defined.items():
        assert result[NAMES.index(name)] == pytest.approx(value)


def test_zero_denominator_reason_names_the_cause():
    with pytest.warns(MetricWarning) as caught:
        ErrorMetrics(*not_perfect(0, 4, 0, 6)).class_scores(5.0)
    text = str(caught[0].message)
    assert "no event (a + c = 0)" in text and "LR-, MCC and BA" in text
    with pytest.warns(MetricWarning, match=r"no correct negative \(d = 0\)"):
        ErrorMetrics(*not_perfect(5, 2, 3, 0)).class_scores(5.0)


def test_f_scores_use_the_count_form_and_are_defined_without_predicted_events():
    # PPV is undefined (a + b = 0) but the count form 2a / (2a + b + c) is 0, as is 5a / (5a + 4c + b).
    result = scores(0, 0, 4, 6)
    assert result[NAMES.index("F1")] == 0.0 and result[NAMES.index("F2")] == 0.0


def test_accuracy_is_always_defined():
    for counts in ((0, 0, 0, 7), (7, 0, 0, 0), (0, 4, 0, 6), (0, 0, 4, 6), (0, 3, 3, 0)):
        assert scores(*counts)[NAMES.index("ACC")] == (counts[0] + counts[3]) / sum(counts)


@pytest.mark.parametrize("counts", [(5, 2, 3, 4), (5, 2, 0, 4), (0, 2, 3, 4), (5, 0, 3, 4), (1, 1, 1, 1)])
def test_all_defined_gives_no_warning(counts):
    pred, obs = not_perfect(*counts)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = ErrorMetrics(pred, obs).class_scores(5.0)
    assert all(v == v for v in result)


def test_perfect_forecast_with_events_and_non_events_returns_the_best_tuple_without_a_warning():
    obs = np.array([0.0, 10.0, 3.0, 12.0, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = ErrorMetrics(obs.copy(), obs).class_scores(5.0)
    assert result == (1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)


@pytest.mark.parametrize("obs", [[0.0, 1.0, 2.0], [6.0, 7.0, 8.0]])
def test_perfect_forecast_without_two_classes_returns_the_best_tuple_with_a_warning(obs):
    obs = np.array(obs)
    with pytest.warns(MetricWarning, match="ClassScores is set to") as caught:
        result = ErrorMetrics(obs.copy(), obs).class_scores(5.0)
    assert len(caught) == 1
    assert result == (1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)


def test_worst_forecast():
    # Every event missed and every non-event alarmed: a = d = 0.
    result = dict(zip(NAMES, scores(0, 6, 4, 0)))
    assert result["ACC"] == 0.0 and result["TNR"] == 0.0 and result["BA"] == 0.0
    assert result["MCC"] == -1.0 and result["MK"] == -1.0 and result["NPV"] == 0.0 and result["FOR"] == 1.0


@pytest.mark.parametrize("counts", [(50, 20, 10, 120), (7, 3, 9, 2), (1, 30, 25, 4), (40, 1, 1, 40), (3, 8, 2, 90)])
def test_equivalence_identities(counts):
    a, b, c, d = counts
    total = a + b + c + d
    s = dict(zip(NAMES, scores(*counts)))
    e = events(*counts)
    r = dict(zip(RATIOS, ratios(*counts)))
    # TNR is 1 - POFD. NPV and FOR add to 1.
    assert s["TNR"] == pytest.approx(1 - e["POFD"], rel=1e-12)
    assert s["NPV"] + s["FOR"] == pytest.approx(1.0, rel=1e-12)
    # BA is the mean of POD and TNR, and (PSS + 1) / 2.
    assert s["BA"] == pytest.approx((e["POD"] + s["TNR"]) / 2, rel=1e-12)
    assert s["BA"] == pytest.approx((e["PSS"] + 1) / 2, rel=1e-12)
    # ACA of Bhowan et al. (2012), W TPR + (1 - W) TNR with W = 1/2, is BA.
    w = 0.5
    assert s["BA"] == pytest.approx(w * a / (a + c) + (1 - w) * d / (b + d), rel=1e-12)
    # Hamming loss of one binary label is the share of wrong pairs, which is 1 - ACC.
    assert 1 - s["ACC"] == pytest.approx((b + c) / total, rel=1e-12)
    # MK = PPV + NPV - 1 = 1 - FAR - FOR.
    assert s["MK"] == pytest.approx(1 - e["FAR"] - s["FOR"], rel=1e-12)
    # MCC squared is PSS times MK (Powers 2011) and shares their sign.
    assert s["MCC"] ** 2 == pytest.approx(e["PSS"] * s["MK"], rel=1e-12)
    assert np.sign(s["MCC"]) == np.sign(e["PSS"]) == np.sign(s["MK"])
    # F1 and F2 are F_beta of precision and recall.
    precision, recall = 1 - e["FAR"], e["POD"]
    for beta, name in ((1, "F1"), (2, "F2")):
        assert s[name] == pytest.approx((1 + beta ** 2) * precision * recall / (beta ** 2 * precision + recall), rel=1e-12)
    assert s["F1"] == pytest.approx(2 * e["CSI"] / (1 + e["CSI"]), rel=1e-12)
    # LR+ = POD / POFD, LR- = (1 - POD) / TNR, and DOR = LR+ / LR-.
    assert r["LR+"] == pytest.approx(e["POD"] / e["POFD"], rel=1e-12)
    assert s["LR-"] == pytest.approx((1 - e["POD"]) / s["TNR"], rel=1e-12)
    assert r["DOR"] == pytest.approx(r["LR+"] / s["LR-"], rel=1e-12)


def test_dor_is_defined_when_lr_minus_is_not():
    # d = 0: LR- has a specificity of 0 in its denominator, but ad / (bc) = 0 is defined.
    assert math.isnan(scores(5, 2, 3, 0)[NAMES.index("LR-")])
    assert ratios(5, 2, 3, 0)[1] == 0.0


def test_dor_is_unchanged_when_predictions_and_observations_swap():
    pred, obs = table(50, 20, 10, 120)
    assert ErrorMetrics(pred, obs).diagnostic_ratios(5.0)[1] == ErrorMetrics(obs, pred).diagnostic_ratios(5.0)[1]


@pytest.mark.parametrize(
    "counts, nan_components, defined",
    [
        ((0, 4, 0, 6), {"LR+", "DOR"}, {}),          # a + c = 0, c = 0
        ((5, 0, 3, 4), {"LR+", "DOR"}, {}),          # b = 0
        ((5, 2, 0, 4), {"DOR"}, {"LR+": 5 * 6 / (2 * 5)}),   # c = 0
        ((0, 2, 3, 4), set(), {"LR+": 0.0, "DOR": 0.0}),     # a = 0 gives 0, not NaN
        ((0, 0, 0, 7), {"LR+", "DOR"}, {}),
    ],
)
def test_diagnostic_ratios_zero_denominators(counts, nan_components, defined):
    pred, obs = not_perfect(*counts)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = ErrorMetrics(pred, obs).diagnostic_ratios(5.0)
    assert {n for n, v in zip(RATIOS, result) if v != v} == nan_components
    if nan_components:
        assert [w.category for w in caught] == [MetricWarning]
        assert "DiagRatios is NaN because" in str(caught[0].message)
    else:
        assert caught == []
    for name, value in defined.items():
        assert result[RATIOS.index(name)] == pytest.approx(value)


@pytest.mark.parametrize("obs", [[0.0, 10.0, 3.0, 12.0, 1.0], [0.0, 1.0, 2.0]])
def test_diagnostic_ratios_perfect_forecast_is_undefined(obs):
    # b = c = 0 makes both ratios infinite. The metric has no best value, so both are NaN with one warning.
    obs = np.array(obs)
    with pytest.warns(MetricWarning, match="DiagRatios is NaN because") as caught:
        result = ErrorMetrics(obs.copy(), obs).diagnostic_ratios(5.0)
    assert len(caught) == 1
    assert all(math.isnan(v) for v in result)


def test_matches_scikit_learn_on_random_tables():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(7)
    checked = 0
    for _ in range(300):
        a, b, c, d = (int(x) for x in rng.integers(1, 60, 4))
        pred, obs = table(a, b, c, d)
        y_true, y_pred = (obs >= 5).astype(int), (pred >= 5).astype(int)
        s = dict(zip(NAMES, ErrorMetrics(pred, obs).class_scores(5.0)))
        lr_pos, dor = ErrorMetrics(pred, obs).diagnostic_ratios(5.0)
        lr_pos_sk, lr_neg_sk = sk.class_likelihood_ratios(y_true, y_pred)
        assert s["ACC"] == pytest.approx(sk.accuracy_score(y_true, y_pred), rel=1e-12)
        assert s["F1"] == pytest.approx(sk.f1_score(y_true, y_pred), rel=1e-12)
        assert s["F2"] == pytest.approx(sk.fbeta_score(y_true, y_pred, beta=2), rel=1e-12)
        assert s["MCC"] == pytest.approx(sk.matthews_corrcoef(y_true, y_pred), rel=1e-12, abs=1e-12)
        assert s["BA"] == pytest.approx(sk.balanced_accuracy_score(y_true, y_pred), rel=1e-12)
        assert 1 - s["ACC"] == pytest.approx(sk.hamming_loss(y_true, y_pred), rel=1e-12)
        assert s["NPV"] == pytest.approx(sk.precision_score(y_true, y_pred, pos_label=0), rel=1e-12)
        assert s["TNR"] == pytest.approx(sk.recall_score(y_true, y_pred, pos_label=0), rel=1e-12)
        assert s["LR-"] == pytest.approx(lr_neg_sk, rel=1e-12)
        assert lr_pos == pytest.approx(lr_pos_sk, rel=1e-12)
        assert dor == pytest.approx(lr_pos_sk / lr_neg_sk, rel=1e-12)
        checked += 1
    assert checked == 300


def test_inclusive_versus_exclusive_at_the_threshold():
    obs = np.array([5.0, 5.0, 1.0, 9.0])
    pred = np.array([5.0, 1.0, 5.0, 9.0])
    m = ErrorMetrics(pred, obs)
    # Value 5 is an event only when inclusive: (a, b, c, d) = (2, 1, 1, 0) or (1, 0, 0, 3).
    with pytest.warns(MetricWarning, match=re.escape("ClassScores is NaN because some components have a zero denominator. There is no correct negative (d = 0), so LR- has a specificity of 0 in its denominator.")):
        assert m.class_scores(5.0)[NAMES.index("ACC")] == pytest.approx(0.5)
    assert m.class_scores(5.0, inclusive=False)[NAMES.index("ACC")] == 1.0
    with pytest.warns(MetricWarning, match=re.escape("ClassScores is NaN because some components have a zero denominator. There is no correct negative (d = 0), so LR- has a specificity of 0 in its denominator.")):
        assert m.class_scores(5.0, True) == pytest.approx(m.class_scores(5.0), nan_ok=True)
    # Inclusive: a = 2, b = 1, c = 1, d = 0 gives LR+ = 2 * 1 / (1 * 3) and DOR = 0.
    assert m.diagnostic_ratios(5.0) == pytest.approx((2 * 1 / (1 * 3), 0.0))
    # Exclusive: a = 1, b = c = 0 gives b = 0, so both ratios are NaN.
    with pytest.warns(MetricWarning):
        assert all(math.isnan(v) for v in m.diagnostic_ratios(5.0, inclusive=False))


def test_nan_and_infinite_pairs_are_dropped_before_counting():
    obs = np.array([10.0, np.nan, 10.0, 0.0, 0.0, np.inf, 0.0])
    pred = np.array([10.0, 10.0, np.nan, 10.0, 0.0, 10.0, 0.0])
    m = ErrorMetrics(pred, obs)
    assert m.contingency_table(5.0) == (1, 1, 0, 2)
    result = dict(zip(NAMES, m.class_scores(5.0)))
    assert result["ACC"] == pytest.approx(3 / 4) and result["TNR"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("name", ["class_scores", "diagnostic_ratios"])
@pytest.mark.parametrize("threshold", [None, True, False, np.bool_(True), 1 + 2j, np.complex128(1), float("nan"),
                                       float("inf"), -float("inf"), "5", [5], np.array([5.0]), 10 ** 400])
def test_bad_threshold_raises(name, threshold):
    with pytest.raises(ValueError):
        getattr(ErrorMetrics([1.0, 6.0], [2.0, 7.0]), name)(threshold)


@pytest.mark.parametrize("name", ["class_scores", "diagnostic_ratios"])
@pytest.mark.parametrize("inclusive", [None, 1, 0, "yes", 1.0])
def test_bad_inclusive_raises(name, inclusive):
    with pytest.raises(ValueError):
        getattr(ErrorMetrics([1.0, 6.0], [2.0, 7.0]), name)(5.0, inclusive=inclusive)


@pytest.mark.parametrize("name", ["class_scores", "diagnostic_ratios"])
def test_threshold_accepts_number_types_and_matches_float(name):
    pred, obs = table(5, 2, 3, 4)
    m = ErrorMetrics(pred, obs)
    ref = getattr(m, name)(5.0)
    assert getattr(m, name)(np.int64(5)) == ref
    assert getattr(m, name)(Decimal("5")) == ref


@pytest.mark.parametrize("abbr", ["ClassScores", "DiagRatios"])
def test_threshold_is_required_through_get_metrics(abbr):
    with pytest.raises(ValueError):
        ErrorMetrics([1.0, 6.0], [2.0, 7.0]).get_metrics([abbr])


def test_get_metrics_with_params_and_component_rows():
    pred, obs = table(50, 20, 10, 120)
    m = ErrorMetrics(pred, obs)
    params = {"ClassScores": {"threshold": 5}, "DiagRatios": {"threshold": 5, "inclusive": False}}
    out = m.get_metrics(["ClassScores", "DiagRatios", "MAE"], params=params)
    assert out["ClassScores"] == pytest.approx(m.class_scores(5.0))
    assert out["DiagRatios"] == pytest.approx(m.diagnostic_ratios(5.0, inclusive=False))
    component = m.get_metrics(["ClassScores[7]"], params={"ClassScores": {"threshold": 5}})
    assert component["ClassScores[7]"] == pytest.approx(m.class_scores(5.0)[7])
    text = str(m.get_metrics(["ClassScores", "DiagRatios"], params=params, round_factor=3))
    for name in NAMES + RATIOS:
        assert f"  {name} " in text
    assert "none" in text  # DiagRatios has no perfect value


def test_all_metrics_skips_both_without_a_threshold():
    pred, obs = table(50, 20, 10, 120)
    m = ErrorMetrics(pred, obs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        without = m.all_metrics(params={"EventScores": {"threshold": 5}})
        with_params = m.all_metrics(params={
            "EventScores": {"threshold": 5}, "ClassScores": {"threshold": 5}, "DiagRatios": {"threshold": 5},
            "PinballLoss": {"alpha": 0.9}})
    assert "ClassScores" not in without and "DiagRatios" not in without
    assert list(with_params) == list(MetricRegistry.get_all_metrics())
    assert with_params["ClassScores"] == pytest.approx(m.class_scores(5.0))
    assert with_params["DiagRatios"] == pytest.approx(m.diagnostic_ratios(5.0))


@pytest.mark.parametrize("abbr", ["ClassScores", "DiagRatios"])
@pytest.mark.filterwarnings("ignore::error_metrics.MetricWarning")
def test_all_metrics_with_an_entry_but_no_threshold_raises(abbr):
    with pytest.raises(ValueError, match="threshold"):
        ErrorMetrics([1.0, 6.0, 3.0], [2.0, 7.0, 4.0]).all_metrics(params={abbr: {"inclusive": False}})


def test_ranking_on_mcc():
    rng = np.random.default_rng(3)
    obs = rng.gamma(2.0, 3.0, 200)
    good = obs + rng.normal(0, 0.5, 200)
    bad = obs + rng.normal(0, 4.0, 200)
    result = rank({"good": good, "bad": bad}, obs, ["ClassScores[7]"],
                  metric_params={"ClassScores": {"threshold": 6.0}})
    assert result.order[0] == "good"


def test_ranking_needs_a_component_index():
    with pytest.raises(ValueError):
        rank({"a": [1.0, 6.0, 4.0, 8.0]}, [1.0, 6.0, 3.0, 8.0], ["ClassScores"],
             metric_params={"ClassScores": {"threshold": 5.0}})


def test_ranking_diagnostic_ratios_needs_an_ideal():
    # DiagRatios has no finite best value, so rank needs ideals for it (a large DOR is better).
    rng = np.random.default_rng(3)
    obs = rng.gamma(2.0, 3.0, 200)
    good = obs + rng.normal(0, 0.5, 200)
    bad = obs + rng.normal(0, 4.0, 200)
    result = rank({"good": good, "bad": bad}, obs, ["DiagRatios[1]"], ideals={"DiagRatios[1]": 1e6},
                  metric_params={"DiagRatios": {"threshold": 6.0}})
    assert result.order[0] == "good"
    with pytest.raises(ValueError):
        rank({"good": good, "bad": bad}, obs, ["DiagRatios[1]"], metric_params={"DiagRatios": {"threshold": 6.0}})


def test_direction_below_hand_worked_example():
    # Threshold 2, direction="below", inclusive=True: an event is a value <= 2 in both series.
    # obs  = [1, 2, 2, 5, 9, 2, 8, 3] is an event at pairs 0, 1, 2, 5.
    # pred = [1, 3, 2, 2, 7, 4, 2, 1] is an event at pairs 0, 2, 3, 6, 7.
    # Pairs 0 and 2 are hits (a = 2). Pairs 3, 6 and 7 are false alarms (b = 3).
    # Pairs 1 and 5 are misses (c = 2). Pair 4 is a correct negative (d = 1). T = 8.
    obs = np.array([1.0, 2.0, 2.0, 5.0, 9.0, 2.0, 8.0, 3.0])
    pred = np.array([1.0, 3.0, 2.0, 2.0, 7.0, 4.0, 2.0, 1.0])
    m = ErrorMetrics(pred, obs)
    assert m.contingency_table(2.0, direction="below") == (2, 3, 2, 1)
    # TNR = 1/4, NPV = 1/3, FOR = 2/3, LR- = (2/4) / (1/4) = 2, ACC = 3/8, F1 = 4/9, F2 = 10/21,
    # MCC = (2 * 1 - 3 * 2) / sqrt(5 * 4 * 4 * 3) = -4 / sqrt(240), MK = 2/5 + 1/3 - 1 = -4/15, BA = (1/2 + 1/4) / 2 = 3/8.
    expected = (1 / 4, 1 / 3, 2 / 3, 2.0, 3 / 8, 4 / 9, 10 / 21, -4 / math.sqrt(240), -4 / 15, 3 / 8)
    assert m.class_scores(2.0, direction="below") == pytest.approx(expected, rel=1e-12)
    # LR+ = a (b + d) / [b (a + c)] = 2 * 4 / (3 * 4) = 2/3 and DOR = ad / (bc) = 2 / 6 = 1/3.
    assert m.diagnostic_ratios(2.0, direction="below") == pytest.approx((2 / 3, 1 / 3), rel=1e-12)
    # inclusive=False: an event is a value < 2. Only pair 0 of obs, and pairs 0 and 7 of pred: (a, b, c, d) = (1, 1, 0, 6).
    assert m.contingency_table(2.0, False, direction="below") == (1, 1, 0, 6)
    # ACC = 7/8 and BA = (1 + 6/7) / 2 = 13/14. LR+ = 1 * 7 / (1 * 1) = 7 and DOR has c = 0, so it is NaN.
    exclusive = dict(zip(NAMES, m.class_scores(2.0, False, direction="below")))
    assert exclusive["ACC"] == pytest.approx(7 / 8) and exclusive["BA"] == pytest.approx(13 / 14)
    with pytest.warns(MetricWarning):
        lr_pos, dor = m.diagnostic_ratios(2.0, False, direction="below")
    assert lr_pos == pytest.approx(7.0) and math.isnan(dor)


def test_direction_below_matches_above_on_negated_data():
    rng = np.random.default_rng(11)
    for _ in range(50):
        obs = rng.integers(0, 7, 40).astype(float)
        pred = rng.integers(0, 7, 40).astype(float)
        for inclusive in (True, False):
            below = ErrorMetrics(pred, obs)
            above = ErrorMetrics(-pred, -obs)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                assert below.class_scores(3.0, inclusive, direction="below") == pytest.approx(
                    above.class_scores(-3.0, inclusive), nan_ok=True, rel=1e-12)
                assert below.diagnostic_ratios(3.0, inclusive, direction="below") == pytest.approx(
                    above.diagnostic_ratios(-3.0, inclusive), nan_ok=True, rel=1e-12)


def test_direction_flows_through_get_metrics_for_class_scores_and_diag_ratios():
    pred, obs = table(50, 20, 10, 120)
    m = ErrorMetrics(pred, obs)
    params = {"ClassScores": {"threshold": 5, "direction": "below"},
              "DiagRatios": {"threshold": 5, "inclusive": False, "direction": "below"}}
    out = m.get_metrics(["ClassScores", "DiagRatios"], params=params)
    assert out["ClassScores"] == pytest.approx(m.class_scores(5.0, direction="below"))
    assert out["DiagRatios"] == pytest.approx(m.diagnostic_ratios(5.0, False, direction="below"))
    assert out["ClassScores"] != pytest.approx(m.class_scores(5.0))
    component = m.get_metrics(["ClassScores[7]"], params={"ClassScores": {"threshold": 5, "direction": "below"}})
    assert component["ClassScores[7]"] == pytest.approx(m.class_scores(5.0, direction="below")[7])


@pytest.mark.parametrize("name", ["class_scores", "diagnostic_ratios"])
@pytest.mark.parametrize("direction", ["Below", "up", None, 1, True])
def test_bad_direction_raises(name, direction):
    with pytest.raises(ValueError, match="direction"):
        getattr(ErrorMetrics([1.0, 6.0], [2.0, 7.0]), name)(5.0, direction=direction)
