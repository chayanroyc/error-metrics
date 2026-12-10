"""rank, rank_table, error_sources and the metrics accept number types the same way."""

from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

import error_metrics as em
from error_metrics import ErrorMetrics, error_sources, rank, rank_table

SCORES = {"a": {"MAE": 1.0, "RMSE": 2.0}, "b": {"MAE": 2.0, "RMSE": 1.5}, "c": {"MAE": 1.5, "RMSE": 3.0}}
OBS = np.sin(np.linspace(0, 12, 120)) + 2.0
PRED = OBS + 0.3 * np.cos(np.linspace(0, 40, 120))
CANDS = {"x": PRED, "y": OBS * 1.1}


def _same(r1, r2):
    assert list(r1.order) == list(r2.order)
    assert np.array_equal(np.asarray(list(r1.scores.values()), float), np.asarray(list(r2.scores.values()), float))


NUMBERS = [(Decimal("0.5"), 0.5), (Fraction(1, 2), 0.5), (Decimal("3"), 3.0), (Fraction(3), 3.0)]


@pytest.mark.parametrize("number,flt", [(Decimal("2"), 2.0), (Fraction(2), 2.0)])
def test_rank_table_weights_ideals_p_scores(number, flt):
    base = rank_table(SCORES, metrics=["MAE", "RMSE"], weights={"MAE": 2.0, "RMSE": 1.0},
                      ideals={"MAE": 0.5}, method="distance_to_perfect", p=2.0)
    got = rank_table(SCORES, metrics=["MAE", "RMSE"], weights={"MAE": number, "RMSE": 1},
                     ideals={"MAE": Decimal("0.5")}, method="distance_to_perfect", p=number)
    _same(base, got)
    scores = {k: {m: Decimal(str(v)) for m, v in row.items()} for k, row in SCORES.items()}
    _same(rank_table(SCORES, metrics=["MAE", "RMSE"]), rank_table(scores, metrics=["MAE", "RMSE"]))
    fr = {k: {m: Fraction(v) for m, v in row.items()} for k, row in SCORES.items()}
    _same(rank_table(SCORES, metrics=["MAE", "RMSE"]), rank_table(fr, metrics=["MAE", "RMSE"]))


def test_rank_accepts_decimal_options():
    base = rank(CANDS, OBS, metrics=["MAE", "RMSE"], method="distance_to_perfect", p=3.0,
                weights={"MAE": 1.0, "RMSE": 3.0})
    got = rank(CANDS, OBS, metrics=["MAE", "RMSE"], method="distance_to_perfect", p=Decimal("3"),
               weights={"MAE": Decimal("1"), "RMSE": Fraction(3)})
    _same(base, got)
    assert got.p == 3.0


def test_p_infinity_and_stability_with_decimal_p():
    a = rank_table(SCORES, metrics=["MAE", "RMSE"], method="distance_to_perfect", p=np.inf)
    b = rank_table(SCORES, metrics=["MAE", "RMSE"], method="distance_to_perfect", p=Decimal("Infinity"))
    _same(a, b)
    s = rank_table(SCORES, metrics=["MAE", "RMSE"], method="distance_to_perfect", p=Decimal("2"),
                   stability=True, n_draws=50, seed=1)
    t = rank_table(SCORES, metrics=["MAE", "RMSE"], method="distance_to_perfect", p=2.0,
                   stability=True, n_draws=50, seed=1)
    _same(s, t)


BAD = [Decimal("NaN"), Decimal("sNaN"), Decimal("Infinity"), Decimal("-Infinity"), Fraction(10**400),
       True, np.bool_(True), 1j, "1", None, np.array(1.0)]


@pytest.mark.parametrize("bad", BAD)
def test_rank_table_rejects_bad_numbers(bad):
    for kwargs in ({"weights": {"MAE": bad, "RMSE": 1.0}}, {"ideals": {"MAE": bad}}):
        with pytest.raises(ValueError):
            rank_table(SCORES, metrics=["MAE", "RMSE"], **kwargs)


@pytest.mark.parametrize("bad", [Decimal("sNaN"), Fraction(10**400), True, np.bool_(True), 1j, "1", None,
                                 np.array(1.0)])
def test_rank_table_rejects_bad_scores(bad):
    scores = {k: dict(row) for k, row in SCORES.items()}
    scores["a"]["MAE"] = bad
    with pytest.raises(ValueError):
        rank_table(scores, metrics=["MAE", "RMSE"])


@pytest.mark.parametrize("bad", [Decimal("NaN"), Decimal("Infinity"), Decimal("1e999")])
def test_rank_table_nonfinite_decimal_score_acts_like_float(bad):
    flt = np.nan if bad.is_nan() else np.inf
    out = []
    for value in (bad, flt):
        scores = {k: dict(row) for k, row in SCORES.items()}
        scores["a"]["MAE"] = value
        with pytest.warns(em.MetricWarning):
            out.append(rank_table(scores, metrics=["MAE", "RMSE"]))
    _same(*out)


def test_timedelta64_keeps_old_behaviour():
    # a unitless timedelta64 is a NumPy integer and still counts as a number; one with a unit never worked
    base = rank_table(SCORES, metrics=["MAE", "RMSE"], weights={"MAE": 2.0, "RMSE": 1.0})
    got = rank_table(SCORES, metrics=["MAE", "RMSE"], weights={"MAE": np.timedelta64(2), "RMSE": 1})
    _same(base, got)
    with pytest.raises(ValueError):
        rank_table(SCORES, metrics=["MAE", "RMSE"], weights={"MAE": np.timedelta64(2, "s"), "RMSE": 1})


@pytest.mark.parametrize("bad", [Decimal("NaN"), Decimal("sNaN"), Fraction(10**400), True, 1j, "2", 0.5, 0, None])
def test_rank_p_rejects(bad):
    with pytest.raises(ValueError):
        rank_table(SCORES, metrics=["MAE", "RMSE"], method="distance_to_perfect", p=bad)


def test_n_draws_rules():
    kw = dict(metrics=["MAE", "RMSE"], stability=True, seed=0)
    rank_table(SCORES, n_draws=1000.0, **kw)
    rank_table(SCORES, n_draws=Decimal("50"), **kw)
    for bad in (Decimal("2.5"), Decimal("NaN"), 2.5, np.nan, np.inf, True, 0, "5"):
        with pytest.raises(ValueError):
            rank_table(SCORES, n_draws=bad, **kw)


def test_error_sources_time_step():
    a = error_sources(PRED, OBS, max_lag=2, time_step=2.5, n_boot=20, seed=1)
    for ts in (Decimal("2.5"), Fraction(5, 2)):
        b = error_sources(PRED, OBS, max_lag=2, time_step=ts, n_boot=20, seed=1)
        assert str(a) == str(b)
    for bad in (Decimal("NaN"), Decimal("sNaN"), Decimal("-1"), Decimal("Infinity"), Fraction(10**400),
                True, 1j, 0):
        with pytest.raises(ValueError):
            error_sources(PRED, OBS, max_lag=2, time_step=bad, n_boot=20, seed=1)


@pytest.mark.filterwarnings("ignore::error_metrics.MetricWarning")
def test_metric_arguments_match_float():
    m = ErrorMetrics(PRED, OBS)
    for ok in (Decimal("1.5"), Fraction(3, 2)):
        assert m.nmaep(p=ok) == m.nmaep(p=1.5)
    for bad in (Decimal("NaN"), Decimal("sNaN"), Decimal("Infinity"), Decimal("0"), Fraction(10**400),
                True, np.bool_(True), 1j, "2"):
        with pytest.raises(ValueError):
            m.nmaep(p=bad)
    for ok in (Decimal("0.3"), Fraction(3, 10)):
        assert m.pinball_loss(alpha=ok) == m.pinball_loss(alpha=0.3)
    thr = m.event_scores(threshold=Decimal("2.5"))
    ref = m.event_scores(threshold=2.5)
    assert np.array_equal(np.asarray(thr), np.asarray(ref), equal_nan=True)
    for bad in (Decimal("NaN"), Decimal("sNaN"), Decimal("1e999"), Fraction(10**400), True, np.bool_(True), 1j,
                "0.3"):
        with pytest.raises(ValueError):
            m.pinball_loss(alpha=bad)
        with pytest.raises(ValueError):
            m.event_scores(threshold=bad)


def test_n_draws_too_large_for_a_float_is_rejected():
    import decimal
    import numpy as np
    import pytest
    from error_metrics import rank
    obs = np.arange(10.0)
    cands = {"a": obs + 1, "b": obs * 1.1}
    with pytest.raises(ValueError, match="n_draws"):
        rank(cands, obs, ["MAE", "RMSE"], stability=True, n_draws=decimal.Decimal("1e400"))
