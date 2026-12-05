"""VIKOR, PROMETHEE II and the Kuo (2017) TOPSIS in rank and rank_table."""

from decimal import Decimal

import numpy as np
import pytest

from error_metrics import rank, rank_table
from error_metrics.ranking import _kuo_index, _promethee_flows, _share

# Hand example: distances from 0 are the values.  MAE: A 1, B 2, C 3.  RMSE: A 4, B 2, C 3.
TABLE = {"A": {"MAE": 1.0, "RMSE": 4.0}, "B": {"MAE": 2.0, "RMSE": 2.0}, "C": {"MAE": 3.0, "RMSE": 3.0}}


# ----------------------------------------------------------------------------- VIKOR

def test_vikor_by_hand():
    # Min-max scaled distances: MAE (0, .5, 1), RMSE (1, 0, .5). Weights .5.
    # S = (.5, .25, .75), R = (.5, .25, .5). Q = .5 (S-S*)/(S-S*) + .5 (R-R*)/(R-R*) = (.75, 0, 1).
    res = rank_table(TABLE, method="vikor")
    assert res.scores == pytest.approx({"A": 0.75, "B": 0.0, "C": 1.0})
    assert res.order == ("B", "A", "C") and res.higher_is_better is False
    d = res.method_details
    assert d["S"] == pytest.approx({"A": 0.5, "B": 0.25, "C": 0.75})
    assert d["R"] == pytest.approx({"A": 0.5, "B": 0.25, "C": 0.5})
    assert d["Q"] == pytest.approx(dict(res.scores))
    assert res.normalization is None and res.p is None


def test_vikor_with_weights_and_v():
    # Weights .75 and .25: scaled MAE (0, .5, 1), RMSE (1, 0, .5).
    # S = (.25, .375, .875), R = (.25, .375, .75).
    w = {"MAE": 3, "RMSE": 1}
    half = rank_table(TABLE, method="vikor", weights=w)
    assert half.scores == pytest.approx({"A": 0.0, "B": 0.225, "C": 1.0})
    only_s = rank_table(TABLE, method="vikor", weights=w, v=1.0)
    assert only_s.scores == pytest.approx({"A": 0.0, "B": 0.2, "C": 1.0})
    only_r = rank_table(TABLE, method="vikor", weights=w, v=0.0)
    assert only_r.scores == pytest.approx({"A": 0.0, "B": 0.25, "C": 1.0})
    assert half.method_details["v"] == 0.5 and only_s.method_details["v"] == 1.0


def test_vikor_acceptance_conditions_are_reported_not_applied():
    res = rank_table(TABLE, method="vikor")
    d = res.method_details
    assert d["dq"] == pytest.approx(0.5)  # 1/(J-1) with J = 3
    assert d["acceptable_advantage"] and d["acceptable_stability"] and d["compromise_set"] == ("B",)
    assert any("acceptable advantage met" in n for n in res.notes)
    close = rank_table(TABLE, method="vikor", weights={"MAE": 3, "RMSE": 1})
    c = close.method_details
    assert not c["acceptable_advantage"] and c["acceptable_stability"]  # Q gap .225 < .5
    assert c["compromise_set"] == ("A", "B")
    assert close.order == ("A", "B", "C")
    assert any("acceptable advantage not met" in n and "compromise set is 'A', 'B'" in n for n in close.notes)


def test_vikor_s_equals_syi_and_constant_metric_does_not_give_nan():
    table = {"A": {"x": 1.0, "y": 5.0, "z": 2.0}, "B": {"x": 2.0, "y": 5.0, "z": 1.0},
             "C": {"x": 3.0, "y": 5.0, "z": 3.0}}  # y is the same for all candidates
    ideals = {"x": 0.0, "y": 0.0, "z": 0.0}
    vik = rank_table(table, method="vikor", ideals=ideals)
    syi = rank_table(table, method="syi", ideals=ideals)
    assert vik.method_details["S"] == pytest.approx(dict(syi.scores))
    assert all(np.isfinite(list(vik.scores.values())))
    assert any("Metric 'y' was dropped" in n for n in vik.notes)


def test_vikor_zero_range_of_s_and_r_gives_equal_q():
    # Mirror image: S and R are equal for both candidates, so nobody is set apart.
    res = rank_table({"A": {"x": 0.0, "y": 1.0}, "B": {"x": 1.0, "y": 0.0}}, method="vikor",
                     ideals={"x": 0.0, "y": 0.0})
    assert res.scores == {"A": 0.0, "B": 0.0} and res.ranks == {"A": 1, "B": 1}


def test_vikor_matches_the_published_example_of_pymcdm():
    # Matrix and result from the pymcdm VIKOR documentation (all four criteria are benefits, v = 0.5).
    M = np.array([[78, 56, 34, 6], [4, 45, 3, 97], [18, 2, 50, 63], [9, 14, 11, 92], [85, 9, 100, 29]], float)
    table = {f"c{i}": {f"m{j}": M[i, j] for j in range(4)} for i in range(5)}
    ideals = {f"m{j}": M[:, j].max() for j in range(4)}  # distance = best - value
    res = rank_table(table, method="vikor", ideals=ideals)
    assert [round(v, 4) for v in res.scores.values()] == [0.5679, 0.7667, 1.0, 0.7493, 0.0]


@pytest.mark.parametrize("bad", [-0.1, 1.1, True, np.nan, "0.5", None, 1j, Decimal("NaN")])
def test_vikor_v_validation(bad):
    with pytest.raises(ValueError, match="v must be"):
        rank_table(TABLE, v=bad)


def test_vikor_dominator_is_first():
    rng = np.random.default_rng(1)
    for _ in range(30):
        base = rng.uniform(1, 5, size=(3, 4))
        base[0] = base[1:].min(axis=0) * rng.uniform(0.2, 0.9, 4)  # candidate 0 dominates
        table = {f"c{i}": {f"m{j}": base[i, j] for j in range(4)} for i in range(3)}
        res = rank_table(table, method="vikor", ideals={f"m{j}": 0.0 for j in range(4)})
        assert res.dominance["dominator"] == "c0" and res.ranks["c0"] == 1


# ------------------------------------------------------------------------- PROMETHEE II

def test_promethee_by_hand():
    # Usual criterion. pi(A,B)=.5 pi(A,C)=.5 pi(B,A)=.5 pi(B,C)=1 pi(C,A)=.5 pi(C,B)=0.
    res = rank_table(TABLE, method="promethee")
    d = res.method_details
    assert d["phi_plus"] == pytest.approx({"A": 1.0, "B": 1.5, "C": 0.5})
    assert d["phi_minus"] == pytest.approx({"A": 1.0, "B": 0.5, "C": 1.5})
    assert res.scores == pytest.approx({"A": 0.0, "B": 1.0, "C": -1.0})
    assert res.higher_is_better is True and res.order == ("B", "A", "C")
    assert d["net_flow"] == pytest.approx(dict(res.scores)) and d["thresholds"] == {}


def test_promethee_with_thresholds_by_hand():
    # MAE with q=.5, p=1.5: preference (x - .5) / 1 for a difference x between .5 and 1.5.
    # pi(A,B)=.25 pi(A,C)=.5 pi(B,A)=.5 pi(B,C)=.75 pi(C,A)=.5 pi(C,B)=0.
    res = rank_table(TABLE, method="promethee", promethee_thresholds={"MAE": (0.5, 1.5)})
    assert res.method_details["phi_plus"] == pytest.approx({"A": 0.75, "B": 1.25, "C": 0.5})
    assert res.method_details["phi_minus"] == pytest.approx({"A": 1.0, "B": 0.25, "C": 1.25})
    assert res.scores == pytest.approx({"A": -0.25, "B": 1.0, "C": -0.75})
    assert res.method_details["thresholds"] == {"MAE": (0.5, 1.5)}


def test_promethee_equal_q_and_p_is_a_step():
    # q = p = 1: a difference of exactly 1 is no preference, anything above 1 is full preference.
    res = rank_table(TABLE, method="promethee", promethee_thresholds={"MAE": (1.0, 1.0)})
    # MAE preferences: A over C only (difference 2); A over B and B over C differ by exactly 1, so 0.
    # RMSE (usual): B over A, B over C, C over A.  pi(A,C)=.5, pi(B,A)=.5, pi(B,C)=.5, pi(C,A)=.5.
    assert res.method_details["phi_plus"] == pytest.approx({"A": 0.5, "B": 1.0, "C": 0.5})


def _mean_rank_and_net_flow(table, ideals, weights=None):
    mr = rank_table(table, ideals=ideals, weights=weights, method="mean_rank")
    pr = rank_table(table, ideals=ideals, weights=weights, method="promethee")
    return mr, pr


@pytest.mark.parametrize("seed", range(5))
def test_usual_promethee_equals_mean_rank_order(seed):
    rng = np.random.default_rng(seed)
    n, k = 6, 4
    D = np.round(rng.uniform(0, 3, size=(n, k)), 0)  # rounding makes many ties
    table = {f"c{i}": {f"m{j}": D[i, j] for j in range(k)} for i in range(n)}
    ideals = {f"m{j}": 0.0 for j in range(k)}
    weights = {f"m{j}": float(x) for j, x in enumerate(rng.uniform(0.5, 2, k))}
    mr, pr = _mean_rank_and_net_flow(table, ideals, weights)
    # net flow = n + 1 - 2 * (weighted mean of the average ranks)
    for c in table:
        assert pr.scores[c] == pytest.approx(n + 1 - 2 * mr.scores[c], abs=1e-9)
    assert pr.ranks == mr.ranks and pr.order == mr.order


def test_promethee_scores_follow_the_1985_paper_flows_not_n_minus_1_scaling():
    # phi+ and phi- are plain sums over the other candidates (Eqs. 5.1, 5.2), so the net flows sum to 0.
    res = rank_table(TABLE, method="promethee")
    assert sum(res.scores.values()) == pytest.approx(0.0)


def test_promethee_reproduces_brans_and_vincke_1985_numerical_application():
    # Table I of the paper with its six generalized criteria (Eqs. 3.5-3.10); weights 1/6 (Eq. 4.1).
    # The paper's flows come from pi rounded to 3 decimals (Tables II and III), so allow 3e-3.
    f = np.array([[80, 65, 83, 40, 52, 94], [90, 58, 60, 80, 72, 96], [60, 20, 40, 100, 60, 70],
                  [5.4, 9.7, 7.2, 7.5, 2, 3.6], [8, 1, 4, 7, 3, 5], [5, 1, 7, 10, 8, 6]], float)
    minimized = {0, 2, 3, 4}

    def pref(j, x):
        if j == 0:
            return 1.0 if x > 10 else 0.0
        if j == 1:
            return 0.0 if x <= 0 else min(x / 30, 1.0)
        if j == 2:
            return 0.0 if x <= 5 else min((x - 5) / 45, 1.0)
        if j == 3:
            return 0.0 if x <= 1 else (0.5 if x <= 6 else 1.0)
        if j == 4:
            return 1.0 if x > 0 else 0.0
        return 0.0 if x <= 0 else 1 - np.exp(-x * x / 50)

    P = np.zeros((6, 6, 6))
    for j in range(6):
        for a in range(6):
            for b in range(6):
                x = f[j, b] - f[j, a] if j in minimized else f[j, a] - f[j, b]
                P[a, b, j] = pref(j, x)
    plus, minus, net = _promethee_flows(P, np.full(6, 1 / 6))
    assert plus == pytest.approx([1.099, 1.980, 1.234, 1.644, 2.274, 1.500], abs=3e-3)
    # Table III prints phi-(a4) = 1.786 and phi-(a6) = 1.744. The column sums of the paper's own Table II
    # give 1.746 and 1.774, and so do the net flows (6.7), so the two printed values are inconsistent with
    # the rest of the paper. The values obtained here agree with Table II. The other four agree with Table III.
    assert minus[[0, 1, 2, 4]] == pytest.approx([1.827, 1.895, 1.681, 0.808], abs=3e-3)
    assert minus[[3, 5]] == pytest.approx([1.644 + 0.102, 1.500 + 0.274], abs=3e-3)
    assert net == pytest.approx([-0.728, 0.085, -0.447, -0.102, 1.466, -0.274], abs=3e-3)


def test_promethee_reproduces_the_worked_example_of_yang_et_al():
    # Table 98.1 of Yang, Wang, Chen and Deveci (2026), chapter 98: each criterion is a linear preference
    # whose full-preference threshold is the range of the criterion (q = 0, p = range). Their flows are
    # divided by (m - 1), the paper's are not, so compare net flow / (m - 1) with Table 98.6.
    Z = np.array([[6, 6, 3, 7, 4, 6], [5, 7, 2, 6, 3, 7], [7, 6, 5, 6, 5, 6], [6, 6, 4, 5, 4, 5],
                  [6, 5, 6, 6, 6, 5], [7, 6, 4, 6, 4, 6]], float)
    cost = {2, 4}
    names = [f"Z{i + 1}" for i in range(6)]
    metrics = [f"r{j + 1}" for j in range(6)]
    table = {n: {m: Z[i, j] for j, m in enumerate(metrics)} for i, n in enumerate(names)}
    ideals = {m: (Z[:, j].min() if j in cost else Z[:, j].max()) for j, m in enumerate(metrics)}
    thresholds = {m: (0.0, float(np.ptp(Z[:, j]))) for j, m in enumerate(metrics)}
    weights = dict(zip(metrics, [0.125, 0.17, 0.2, 0.18, 0.175, 0.15]))
    res = rank_table(table, metrics=metrics, method="promethee", ideals=ideals, weights=weights,
                     promethee_thresholds=thresholds)
    net = np.array([res.scores[n] for n in names]) / 5
    assert net == pytest.approx([0.1938, 0.3328, -0.0292, -0.1722, -0.4262, 0.1008], abs=1e-4)
    plus = np.array([res.method_details["phi_plus"][n] for n in names]) / 5
    assert plus == pytest.approx([0.2725, 0.4383, 0.1492, 0.0945, 0.0305, 0.1925], abs=1e-4)
    assert [res.ranks[n] for n in names] == [2, 1, 4, 5, 6, 3]


@pytest.mark.parametrize("bad", [(1.0, 0.5), (-1.0, 1.0), (0.0, -1.0), (np.nan, 1.0), (0.0, np.inf),
                                 (True, 1.0), "ab", (1.0,), (0.0, 1.0, 2.0), None, 0.5, (Decimal("NaN"), 1.0)])
def test_promethee_threshold_values_are_validated(bad):
    with pytest.raises(ValueError):
        rank_table(TABLE, promethee_thresholds={"MAE": bad})


def test_promethee_threshold_keys_and_container_are_validated():
    with pytest.raises(ValueError, match="not in metrics"):
        rank_table(TABLE, promethee_thresholds={"NOPE": (0.0, 1.0)})
    with pytest.raises(ValueError, match="dict"):
        rank_table(TABLE, promethee_thresholds=[(0.0, 1.0)])
    with pytest.raises(ValueError, match="q must not exceed p"):
        rank_table(TABLE, promethee_thresholds={"MAE": (2.0, 1.0)})
    ok = rank_table(TABLE, method="promethee", promethee_thresholds={"MAE": (Decimal("0"), 1)})
    assert ok.method_details["thresholds"] == {"MAE": (0.0, 1.0)}


def test_promethee_threshold_of_a_dropped_metric_is_ignored():
    table = {"A": {"x": 1.0, "y": 5.0}, "B": {"x": 2.0, "y": 5.0}, "C": {"x": 3.0, "y": 5.0}}
    ideals = {"x": 0.0, "y": 0.0}
    res = rank_table(table, method="promethee", ideals=ideals, promethee_thresholds={"y": (0.0, 1.0)})
    assert res.order == ("A", "B", "C") and res.method_details["thresholds"] == {}


def test_dominator_is_never_below_under_promethee():
    rng = np.random.default_rng(3)
    for _ in range(30):
        base = rng.uniform(1, 5, size=(4, 3))
        base[0] = base[1:].min(axis=0) * rng.uniform(0.2, 0.9, 3)
        table = {f"c{i}": {f"m{j}": base[i, j] for j in range(3)} for i in range(4)}
        ideals = {f"m{j}": 0.0 for j in range(3)}
        for th in (None, {"m0": (0.1, 1.0), "m1": (0.0, 2.0)}):
            res = rank_table(table, method="promethee", ideals=ideals, promethee_thresholds=th)
            assert res.dominance["dominator"] == "c0"
            assert res.scores["c0"] >= max(res.scores.values()) - 1e-12
            if th is None:
                assert res.ranks["c0"] == 1


# ------------------------------------------------------------------------- Kuo TOPSIS

def _sep(table_values, weights, normalization):
    """D+ and D- by the textbook steps, for the Kuo hand check."""
    D = np.array(table_values, float)
    top = D.max(axis=0)
    if normalization == "minmax":
        N = (D - D.min(axis=0)) / (D.max(axis=0) - D.min(axis=0))
    else:
        N = D / top
    V = N * weights
    return (np.sqrt(((V - V.min(axis=0)) ** 2).sum(axis=1)), np.sqrt(((V - V.max(axis=0)) ** 2).sum(axis=1)))


def test_kuo_by_hand():
    # Min-max scaled distances: A (0, 1), B (.5, 0), C (1, .5); weights .5.
    # D+ = (.5, .25, .5590), D- = (.5, .5590, .25), both sum to 1.3090.
    res = rank_table(TABLE, method="topsis_kuo", normalization="minmax")
    total = 0.5 + 0.25 + np.sqrt(0.3125)
    expected = {"A": 0.0, "B": 0.5 * (np.sqrt(0.3125) - 0.25) / total, "C": 0.5 * (0.25 - np.sqrt(0.3125)) / total}
    assert res.scores == pytest.approx(expected)
    assert res.order == ("B", "A", "C") and res.higher_is_better is True and res.normalization == "minmax"
    d_plus, d_minus = _sep([[1, 4], [2, 2], [3, 3]], np.array([0.5, 0.5]), "minmax")
    for i, c in enumerate("ABC"):
        assert res.scores[c] == pytest.approx(0.5 * d_minus[i] / d_minus.sum() - 0.5 * d_plus[i] / d_plus.sum())


def test_kuo_w_plus_changes_the_weights_of_the_two_separations():
    low = rank_table(TABLE, method="topsis_kuo", normalization="minmax", w_plus=0.2)
    d_plus, d_minus = _sep([[1, 4], [2, 2], [3, 3]], np.array([0.5, 0.5]), "minmax")
    for i, c in enumerate("ABC"):
        assert low.scores[c] == pytest.approx(0.2 * d_minus[i] / d_minus.sum() - 0.8 * d_plus[i] / d_plus.sum())


def test_kuo_scores_lie_in_minus_one_to_one_and_average_to_w_difference_over_m():
    # Kuo (2017), after Eq. 4: -1 <= RC <= 1 and the mean of RC is (w+ - w-)/m.
    rng = np.random.default_rng(5)
    for w_plus in (0.5, 0.3, 0.9):
        D = rng.uniform(0.1, 5, size=(6, 3))
        table = {f"c{i}": {f"m{j}": D[i, j] for j in range(3)} for i in range(6)}
        res = rank_table(table, method="topsis_kuo", w_plus=w_plus, ideals={f"m{j}": 0.0 for j in range(3)})
        values = np.array(list(res.scores.values()))
        assert values.min() >= -1 and values.max() <= 1
        assert values.mean() == pytest.approx((w_plus - (1 - w_plus)) / 6)


def test_kuo_proposition_5_two_alternatives_are_mirror_images():
    res = rank_table({"A": {"x": 1.0, "y": 4.0}, "B": {"x": 3.0, "y": 2.0}}, method="topsis_kuo",
                     ideals={"x": 0.0, "y": 0.0})
    assert res.scores["B"] == pytest.approx(-res.scores["A"])


@pytest.mark.parametrize("normalization", ["vector", "max", "minmax"])
def test_kuo_proposition_6_two_alternatives_order_like_topsis(normalization):
    rng = np.random.default_rng(8)
    for _ in range(100):
        D = rng.uniform(0.1, 5, size=(2, 3))
        table = {f"c{i}": {f"m{j}": D[i, j] for j in range(3)} for i in range(2)}
        ideals = {f"m{j}": 0.0 for j in range(3)}
        a = rank_table(table, method="topsis", normalization=normalization, ideals=ideals)
        b = rank_table(table, method="topsis_kuo", normalization=normalization, ideals=ideals)
        assert a.order == b.order


def test_kuo_orders_differently_from_topsis_with_more_than_two_candidates():
    # Found by search: TOPSIS puts c2 above c3 and the Kuo index puts c3 above c2.
    D = [[1.0, 8.0, 1.0], [4.0, 3.0, 9.0], [6.0, 9.0, 4.0], [5.0, 5.0, 7.0]]
    table = {f"c{i}": {f"m{j}": D[i][j] for j in range(3)} for i in range(4)}
    ideals = {f"m{j}": 0.0 for j in range(3)}
    plain = rank_table(table, method="topsis", ideals=ideals)
    kuo = rank_table(table, method="topsis_kuo", ideals=ideals)
    assert plain.order == ("c0", "c1", "c2", "c3")
    assert kuo.order == ("c0", "c1", "c3", "c2")


@pytest.mark.parametrize("bad", [-0.2, 1.5, True, np.nan, "0.5", None, 1j, Decimal("NaN")])
def test_kuo_w_plus_validation(bad):
    with pytest.raises(ValueError, match="w_plus must be"):
        rank_table(TABLE, w_plus=bad)


def test_kuo_accepts_decimal_w_plus():
    a = rank_table(TABLE, method="topsis_kuo", w_plus=Decimal("0.25"))
    b = rank_table(TABLE, method="topsis_kuo", w_plus=0.25)
    assert a.scores == b.scores


def test_share_helper_with_a_zero_sum_gives_zeros_not_nan():
    # Documented convention: a term whose sum over the candidates is 0 contributes 0 to every candidate.
    assert np.array_equal(_share(np.zeros(3)), np.zeros(3))
    assert _share(np.array([1.0, 3.0])) == pytest.approx([0.25, 0.75])


# --------------------------------------------------------------------- shared behaviour

@pytest.mark.parametrize("method", ["vikor", "promethee", "topsis_kuo"])
def test_new_methods_in_grid_stability_and_printout(method):
    res = rank_table(TABLE, method=method, stability=True, seed=0)
    assert res.method_ranks[method] == dict(res.ranks)
    cols = res.rank_grid().columns
    assert {"VIKOR", "PROMETHEE II", "TOPSIS (Kuo)"} <= set(cols)
    assert set(res.stability["method_agreement"]["first_by_method"]) == set(res.method_ranks)
    line = [ln for ln in repr(res).splitlines() if "ranking methods" in ln or " pick" in ln][0]
    n_methods = len(res.method_ranks)
    assert f"All {n_methods} ranking methods pick" in line or (
        "VIKOR" in line and "PROMETHEE II" in line and "TOPSIS (Kuo)" in line)


@pytest.mark.parametrize("method", ["vikor", "promethee", "topsis_kuo"])
def test_new_methods_work_with_the_weight_sweep_leave_outs_and_rank(method):
    rng = np.random.default_rng(2)
    obs = np.sin(np.arange(80) / 7.0) + 2
    cands = {"a": obs + rng.normal(0, 0.1, 80), "b": obs + rng.normal(0, 0.4, 80), "c": obs * 0.8 + 0.3}
    res = rank(obs, cands, ["MAE", "RMSE", "R", "MB"], method=method, stability=True, seed=0, n_resamples=20,
               promethee_thresholds={"MAE": (0.0, 0.5)}, v=0.3, w_plus=0.4)
    assert res.stability["weights"]["mode"] == "dirichlet"
    assert res.stability["leave_one_metric_out"] is not None
    assert res.resampling["n_ranked"] == 20
    assert res.order[0] == "a"


def test_options_reach_the_method_ranks_of_every_result():
    base = rank_table(TABLE, method="mean_rank", weights={"MAE": 3, "RMSE": 1}, v=1.0)
    only_s = rank_table(TABLE, method="vikor", weights={"MAE": 3, "RMSE": 1}, v=1.0)
    assert base.method_ranks["vikor"] == dict(only_s.ranks)
    assert base.method_details is None


# ------------------------------------------------------------ reviewer regressions and paper tables

def test_vikor_reproduces_table_3_of_opricovic_and_tzeng_2004():
    # Section 5, problem f: risk (cost, perfect 1) and altitude (benefit, perfect 4500), equal weights.
    table = {"A1": {"f1": 1.0, "f2": 3000.0}, "A2": {"f1": 2.0, "f2": 3750.0}, "A3": {"f1": 5.0, "f2": 4500.0}}
    ideals = {"f1": 1.0, "f2": 4500.0}
    res = rank_table(table, method="vikor", ideals=ideals)
    d = res.method_details
    assert [d["S"][a] for a in ("A1", "A2", "A3")] == pytest.approx([0.5, 0.375, 0.5])
    assert [d["R"][a] for a in ("A1", "A2", "A3")] == pytest.approx([0.5, 0.25, 0.5])
    assert [d["Q"][a] for a in ("A1", "A2", "A3")] == pytest.approx([1.0, 0.0, 1.0])
    assert res.ranks == {"A1": 2, "A2": 1, "A3": 2}  # A2 first, A1 and A3 tied
    # problem phi: phi_1 = f_1 + 5 and phi_2 = f_2 / 1000 - 1 give the same distances, so the same result
    table_phi = {"A1": {"f1": 6.0, "f2": 2.0}, "A2": {"f1": 7.0, "f2": 2.75}, "A3": {"f1": 10.0, "f2": 3.5}}
    phi = rank_table(table_phi, method="vikor", ideals={"f1": 6.0, "f2": 3.5})
    assert dict(phi.scores) == pytest.approx(dict(res.scores))


def test_vikor_keeps_a_small_but_real_spread():
    # S and R differ by 2.5e-13, a real difference that a 1e-12 cut-off would have erased.
    table = {"A": {"x": 0.0, "y": 1.0}, "B": {"x": 1.0, "y": 0.0}}
    res = rank_table(table, method="vikor", ideals={"x": 0.0, "y": 0.0},
                     weights={"x": 0.50000000000025, "y": 0.49999999999975})
    assert res.scores == pytest.approx({"A": 0.0, "B": 1.0}, abs=1e-9)
    assert res.order == ("A", "B")


def test_promethee_exact_ties_stay_ties():
    # Exact net flows (-2/11, 2/11, 2/11, -2/11); the float sums differ in the last digits.
    D = [[2, 1, 2, 0], [0, 1, 2, 1], [0, 2, 1, 1], [0, 2, 2, 1]]
    table = {f"c{i}": {f"m{j}": float(D[i][j]) for j in range(4)} for i in range(4)}
    kw = dict(ideals={f"m{j}": 0.0 for j in range(4)}, weights={"m0": 5, "m1": 1, "m2": 1, "m3": 4})
    res = rank_table(table, method="promethee", **kw)
    assert res.ranks == {"c0": 3, "c1": 1, "c2": 1, "c3": 3}
    assert rank_table(table, method="mean_rank", **kw).ranks == res.ranks


def test_promethee_constant_metric_keeps_its_weight():
    # A constant criterion has P = 0 in both directions, so it adds nothing to a flow but its weight stays in
    # Eq. 4.1: the flows are those of the other criteria times their share of the weight.
    base = rank_table(TABLE, method="promethee")
    table = {c: {**row, "Z": 7.0} for c, row in TABLE.items()}
    res = rank_table(table, method="promethee", ideals={"Z": 0.0}, weights={"MAE": 1, "RMSE": 1, "Z": 2})
    assert res.scores == pytest.approx({c: base.scores[c] * 0.5 for c in TABLE})
    assert res.method_details["phi_plus"] == pytest.approx({c: v * 0.5 for c, v in base.method_details["phi_plus"].items()})
    assert res.order == base.order


def test_kuo_index_reproduces_the_paper_example_1():
    # Section 5, Example 1 (p. 157): separations of two, then three alternatives, w+ = w- = 0.5.
    two = _kuo_index(np.array([0.504, 0.143]), np.array([0.457, 0.142]), 0.5)
    assert two == pytest.approx([-0.008, 0.008], abs=5e-4)
    three = _kuo_index(np.array([0.504, 0.143, 0.506]), np.array([0.457, 0.142, 0.375]), 0.5)
    assert three[:2] == pytest.approx([0.016, 0.0109], abs=1e-3)
    # Proposition 5: with two alternatives and w+ = w- the scores are mirror images.
    assert two[1] == pytest.approx(-two[0])


def test_kuo_endpoints_through_the_public_api():
    table = {"A": {"x": 1.0, "y": 4.0}, "B": {"x": 3.0, "y": 2.0}, "C": {"x": 2.0, "y": 2.5}}
    ideals = {"x": 0.0, "y": 0.0}
    for w_plus in (0, 1, 0.0, 1.0):
        res = rank_table(table, method="topsis_kuo", ideals=ideals, w_plus=w_plus)
        assert all(np.isfinite(list(res.scores.values())))
