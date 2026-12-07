import math
import warnings

import numpy as np
import pytest

import error_metrics
from error_metrics import ErrorMetrics, MetricWarning, RankResult, rank, rank_table

# Hand example: three candidates, two metrics with perfect value 0.
#   MAE:  A 1, B 2, C 3        RMSE: A 4, B 2, C 3
TABLE = {
    "A": {"MAE": 1.0, "RMSE": 4.0},
    "B": {"MAE": 2.0, "RMSE": 2.0},
    "C": {"MAE": 3.0, "RMSE": 3.0},
}


def test_exports():
    assert error_metrics.rank is rank
    assert error_metrics.rank_table is rank_table
    assert error_metrics.RankResult is RankResult


def test_mean_rank_by_hand():
    # Ranks on MAE: A1 B2 C3. Ranks on RMSE: A3 B1 C2. Mean ranks: A 2, B 1.5, C 2.5.
    res = rank_table(TABLE, method="mean_rank")
    assert res.scores == {"A": 2.0, "B": 1.5, "C": 2.5}
    assert res.order == ("B", "A", "C")
    assert res.ranks == {"B": 1, "A": 2, "C": 3}
    assert res.higher_is_better is False
    assert res.normalization is None


def test_mean_rank_weighted_and_ties():
    res = rank_table(TABLE, weights={"MAE": 3, "RMSE": 1}, method="mean_rank")
    assert res.weights == {"MAE": 0.75, "RMSE": 0.25}
    assert res.scores["A"] == pytest.approx(0.75 * 1 + 0.25 * 3)
    tied = rank_table({"A": {"x": 1.0, "y": 2.0}, "B": {"x": 2.0, "y": 1.0}}, ideals={"x": 0.0, "y": 0.0},
                      method="mean_rank")
    assert tied.scores == {"A": 1.5, "B": 1.5}
    assert tied.ranks == {"A": 1, "B": 1}
    assert tied.order == ("A", "B")


def test_topsis_vector_by_hand():
    # Textbook steps (Hwang and Yoon 1981) on the distance matrix, weights 0.5 each:
    #   column norms sqrt(14) and sqrt(29); ideal = column min, anti-ideal = column max
    #   of the weighted normalized matrix; closeness = d- / (d+ + d-).
    res = rank_table(TABLE, method="topsis")
    expected = {"A": 0.59003722, "B": 0.63127203, "C": 0.24708153}
    for name, value in expected.items():
        assert res.scores[name] == pytest.approx(value, abs=1e-7)
    assert res.higher_is_better is True
    assert res.order == ("B", "A", "C")
    assert res.normalization == "vector"


def test_topsis_matches_independent_formula_on_random_data():
    rng = np.random.default_rng(3)
    D = rng.uniform(0.1, 5, size=(6, 4))
    w = np.array([0.1, 0.2, 0.3, 0.4])
    table = {f"c{i}": {f"m{j}": D[i, j] for j in range(4)} for i in range(6)}
    ideals = {f"m{j}": 0.0 for j in range(4)}
    res = rank_table(table, method="topsis", weights={f"m{j}": w[j] for j in range(4)}, ideals=ideals)
    V = D / np.sqrt((D ** 2).sum(0)) * w
    dp = np.sqrt(((V - V.min(0)) ** 2).sum(1))
    dm = np.sqrt(((V - V.max(0)) ** 2).sum(1))
    for i in range(6):
        assert res.scores[f"c{i}"] == pytest.approx(dm[i] / (dp[i] + dm[i]))


def test_distance_to_perfect_by_hand():
    # max normalization: MAE [1/3, 2/3, 1], RMSE [1, 1/2, 3/4]; p = 2, weights 0.5.
    res = rank_table(TABLE, method="distance_to_perfect", normalization="max")
    assert res.scores["A"] == pytest.approx(math.sqrt(0.5 * (1 / 9 + 1)))
    assert res.scores["B"] == pytest.approx(math.sqrt(0.5 * (4 / 9 + 0.25)))
    assert res.scores["C"] == pytest.approx(math.sqrt(0.5 * (1 + 0.5625)))
    assert res.order == ("B", "A", "C")
    assert res.p == 2.0
    p1 = rank_table(TABLE, method="distance_to_perfect", normalization="max", p=1)
    assert p1.scores["A"] == pytest.approx(0.5 * (1 / 3 + 1))
    inf = rank_table(TABLE, method="distance_to_perfect", normalization="max", p=np.inf)
    assert inf.scores["A"] == pytest.approx(0.5)   # max(0.5 * 1/3, 0.5 * 1)
    assert inf.scores["B"] == pytest.approx(1 / 3)  # max(0.5 * 2/3, 0.5 * 1/2)


def test_minmax_normalization():
    res = rank_table(TABLE, method="distance_to_perfect", normalization="minmax", p=1)
    # MAE (D - 1) / 2 = [0, .5, 1]; RMSE (D - 2) / 2 = [1, 0, .5]
    assert res.scores["A"] == pytest.approx(0.5)
    assert res.scores["B"] == pytest.approx(0.25)
    assert res.scores["C"] == pytest.approx(0.75)


def test_identical_candidates_tie():
    table = {"A": {"MAE": 1.0, "RMSE": 2.0}, "B": {"MAE": 1.0, "RMSE": 2.0},
             "C": {"MAE": 5.0, "RMSE": 6.0}}
    for method in ("mean_rank", "topsis", "distance_to_perfect"):
        res = rank_table(table, method=method)
        assert res.ranks["A"] == res.ranks["B"] == 1
        assert res.ranks["C"] == 3


@pytest.mark.parametrize("method", ["mean_rank", "topsis", "distance_to_perfect"])
@pytest.mark.parametrize("normalization", ["vector", "max", "minmax"])
def test_dominance_implies_rank_one(method, normalization):
    rng = np.random.default_rng(11)
    base = rng.uniform(1, 5, size=(5, 3))
    base[0] = base.min(axis=0) - 0.5  # candidate 0 beats everyone on every metric
    table = {f"c{i}": {f"m{j}": base[i, j] for j in range(3)} for i in range(5)}
    ideals = {f"m{j}": 0.0 for j in range(3)}
    res = rank_table(table, method=method, normalization=normalization, ideals=ideals, stability=True,
                     seed=0)
    assert res.dominance["dominator"] == "c0"
    assert res.ranks["c0"] == 1
    weights = res.stability["weights"]
    assert weights["p_rank1"]["c0"] == 1.0
    assert weights["rank_5_95"]["c0"] == (1, 1)
    # every method agrees on the winner
    assert all(f == ("c0",) for f in res.stability["method_agreement"]["first_by_method"].values())


def test_dominance_structure_without_dominator():
    res = rank_table(TABLE)
    assert res.dominance["dominator"] is None
    # C is dominated by B (2 <= 3 and 2 <= 3, strictly better on both)
    assert res.dominance["dominated_by"]["C"] == ("B",)
    assert set(res.dominance["non_dominated"]) == {"A", "B"}


def test_ratio_symmetry():
    table = {"two": {"GMB": 2.0, "MB": 1.0}, "half": {"GMB": 0.5, "MB": 1.0},
             "one": {"GMB": 1.0, "MB": 3.0}}
    res = rank_table(table)
    assert res.distances["two"]["GMB"] == pytest.approx(math.log(2))
    assert res.distances["two"]["GMB"] == pytest.approx(res.distances["half"]["GMB"])
    assert res.distances["one"]["GMB"] == 0.0
    assert any("ln" in n for n in res.notes)
    # SBF is a slope, not a ratio: plain distance
    slope = rank_table({"a": {"SBF": 2.0, "MB": 0.0}, "b": {"SBF": 0.5, "MB": 1.0}})
    assert slope.distances["a"]["SBF"] == pytest.approx(1.0)
    assert slope.distances["b"]["SBF"] == pytest.approx(0.5)


def test_nonpositive_ratio_is_nan_and_dropped():
    table = {"a": {"GMB": -1.0, "MB": 1.0}, "b": {"GMB": 1.2, "MB": 2.0}, "c": {"GMB": 0.9, "MB": 0.5}}
    with pytest.warns(MetricWarning, match="'a'"):
        res = rank_table(table)
    assert set(res.order) == {"b", "c"}


def test_bounded_scores_use_plain_distance():
    res = rank_table({"a": {"NSE": 0.5, "VAF": 90.0}, "b": {"NSE": 0.9, "VAF": 80.0}})
    assert res.distances["a"] == {"NSE": 0.5, "VAF": 10.0}
    assert res.distances["b"]["NSE"] == pytest.approx(0.1)


def test_rank_equals_rank_table_on_get_metrics_output():
    rng = np.random.default_rng(5)
    obs = rng.gamma(3, 2, 150)
    cands = {"good": obs + rng.normal(0, 0.5, 150), "biased": obs * 1.3 + 1, "noisy": obs + rng.normal(0, 3, 150)}
    names = ["KGEdp", "KendallTau", "MAE"]
    table = {k: ErrorMetrics(v, obs).get_metrics(names) for k, v in cands.items()}
    for method in ("mean_rank", "topsis", "distance_to_perfect"):
        a = rank(cands, obs, names, method=method)
        b = rank_table(table, names, method=method)
        assert a.order == b.order
        assert dict(a.scores) == dict(b.scores)
        assert dict(a.raw) == dict(b.raw)
    assert a.order[0] == "good"


def test_rank_uses_common_pairs():
    obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    a = np.array([1.1, 2.1, np.nan, 4.1, 5.1, 6.1])
    b = np.array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5])
    res = rank({"a": a, "b": b}, obs, ["MAE"])
    assert res.raw["b"]["MAE"] == pytest.approx(0.5)
    assert any("same pairs" in n for n in res.notes)


def test_stability_reproducible_with_seed():
    rng = np.random.default_rng(2)
    D = rng.uniform(0.1, 5, size=(4, 4))
    table = {f"c{i}": {f"m{j}": D[i, j] for j in range(4)} for i in range(4)}
    ideals = {f"m{j}": 0.0 for j in range(4)}
    kw = dict(method="topsis", ideals=ideals, stability=True, n_draws=200)
    r1 = rank_table(table, seed=7, **kw)
    r2 = rank_table(table, seed=7, **kw)
    r3 = rank_table(table, seed=8, **kw)
    assert r1.stability["weights"]["p_rank1"] == r2.stability["weights"]["p_rank1"]
    assert r1.stability["weights"]["mode"] == "dirichlet"
    assert sum(r1.stability["weights"]["p_rank1"].values()) >= 1.0
    assert r3.stability["weights"]["mode"] == "dirichlet"
    gen = rank_table(table, seed=np.random.default_rng(7), **kw)
    assert gen.stability["weights"]["p_rank1"] == r1.stability["weights"]["p_rank1"]


def test_stability_not_requested():
    assert rank_table(TABLE).stability is None


def test_two_metric_exact_sweep():
    # Candidate X is better on metric a, Y on metric b. Mean rank with weight t on a:
    #   X: t*1 + (1-t)*2, Y: t*2 + (1-t)*1 -> X first for t > 0.5.
    table = {"X": {"a": 1.0, "b": 2.0}, "Y": {"a": 2.0, "b": 1.0}}
    ideals = {"a": 0.0, "b": 0.0}
    res = rank_table(table, ideals=ideals, stability=True)
    w = res.stability["weights"]
    assert w["mode"] == "sweep" and w["sweep_metric"] == "a"
    (lo, hi), = w["rank1_intervals"]["X"]
    assert lo == pytest.approx(0.5, abs=1e-6) and hi == 1.0
    (lo, hi), = w["rank1_intervals"]["Y"]
    assert lo == 0.0 and hi == pytest.approx(0.5, abs=1e-6)
    assert w["p_rank1"]["X"] == pytest.approx(0.5, abs=1e-3)
    # TOPSIS with a uneven split: X is first only above a threshold found numerically
    top = rank_table(table, ideals=ideals, method="topsis", stability=True)
    (lo, _), = top.stability["weights"]["rank1_intervals"]["X"]
    assert lo == pytest.approx(0.5, abs=1e-6)


def test_method_agreement_and_leave_one_out():
    rng = np.random.default_rng(4)
    D = rng.uniform(0.1, 5, size=(5, 4))
    table = {f"c{i}": {f"m{j}": D[i, j] for j in range(4)} for i in range(5)}
    ideals = {f"m{j}": 0.0 for j in range(4)}
    res = rank_table(table, ideals=ideals, stability=True, seed=1)
    agree = res.stability["method_agreement"]["spearman"]
    methods = ["promethee", "mean_rank", "topsis", "topsis_kuo", "distance_to_perfect", "syi", "vikor"]
    assert set(agree) == {f"{a} vs {b}" for i, a in enumerate(methods) for b in methods[i + 1:]}
    assert all(-1.0 <= v <= 1.0 for v in agree.values())
    assert set(res.stability["leave_one_metric_out"]) == {"m0", "m1", "m2", "m3"}
    assert all(len(o) == 5 for o in res.stability["leave_one_metric_out"].values())
    loc = res.stability["leave_one_candidate_out"]
    assert set(loc) == set(table) and all(isinstance(v["reversal"], bool) for v in loc.values())


def test_leave_one_metric_out_needs_three_metrics():
    res = rank_table(TABLE, stability=True)
    assert res.stability["leave_one_metric_out"] is None
    assert res.stability["leave_one_candidate_out"] is not None
    two = rank_table({"A": TABLE["A"], "B": TABLE["B"]}, stability=True)
    assert two.stability["leave_one_candidate_out"] is None


def test_rank_reversal_detected():
    # Classic reversal under max-normalization distance to perfect when a candidate is removed.
    table = {
        "A": {"x": 1.0, "y": 8.0}, "B": {"x": 4.0, "y": 4.0}, "C": {"x": 8.0, "y": 1.0},
        "D": {"x": 100.0, "y": 100.0},
    }
    res = rank_table(table, method="distance_to_perfect", normalization="max", ideals={"x": 0.0, "y": 0.0},
                     stability=True)
    loc = res.stability["leave_one_candidate_out"]
    assert all(isinstance(v["reversal"], bool) for v in loc.values())
    assert loc["D"]["order"][0] in {"A", "B", "C"}


def test_redundancy_note():
    res = rank_table({"a": {"NSE": 0.5, "SS": 0.5, "MAE": 1.0}, "b": {"NSE": 0.7, "SS": 0.7, "MAE": 2.0}})
    assert any("NSE" in n and "SS" in n and "engine" in n for n in res.notes)
    plain = rank_table(TABLE)
    assert not any("engine" in n for n in plain.notes)


def test_result_is_read_only_and_has_repr():
    res = rank_table(TABLE, stability=True, seed=0)
    with pytest.raises(AttributeError):
        res.order = ()
    with pytest.raises(TypeError):
        res.scores["A"] = 0.0
    with pytest.raises(TypeError):
        res.stability["weights"]["mode"] = "x"
    assert isinstance(res.order, tuple) and isinstance(res.notes, tuple)
    text = repr(res)
    assert "Ranking of 3 candidates" in text and "B" in text and "higher is better" in text


# ---- tuple components -------------------------------------------------------

def _tuple_table():
    rng = np.random.default_rng(6)
    obs = rng.gamma(3, 2, 120)
    cands = {"a": obs + rng.normal(0, 0.5, 120), "b": obs * 1.4, "c": obs * 0.8 + rng.normal(0, 1, 120)}
    return obs, cands


def test_tuple_overall_and_components():
    obs, cands = _tuple_table()
    res = rank(cands, obs, ["KGE"])
    table = {k: ErrorMetrics(v, obs).get_metrics(["KGE"]) for k, v in cands.items()}
    for k in cands:
        assert res.raw[k]["KGE"] == table[k]["KGE"][0]
        assert res.distances[k]["KGE"] == pytest.approx(abs(table[k]["KGE"][0] - 1.0))
    comp = rank(cands, obs, ["KGE[2]", "KGE[3]", "KGE[1]"])
    assert comp.raw["b"]["KGE[3]"] == pytest.approx(1.4)
    assert comp.distances["b"]["KGE[3]"] == pytest.approx(math.log(1.4))   # ratio: |ln|
    assert comp.distances["b"]["KGE[1]"] == pytest.approx(abs(table["b"]["KGE"][1] - 1.0))  # r: plain
    kgedp = rank(cands, obs, ["KGEdp[3]"])  # normalized bias, ideal 0
    assert kgedp.distances["b"]["KGEdp[3]"] == pytest.approx(abs(ErrorMetrics(cands["b"], obs).get_metrics(["KGEdp"])["KGEdp"][3]))


def test_tuple_without_index_rejected_for_non_overall():
    obs, cands = _tuple_table()
    with pytest.raises(ValueError, match=r"SMAdecomposition\[0\]"):
        rank(cands, obs, ["SMAdecomposition"])
    with pytest.raises(ValueError, match="one number"):
        rank(cands, obs, ["MAE[0]"])
    with pytest.raises(ValueError, match="components 0 to 3"):
        rank(cands, obs, ["KGE[4]"])


def test_peaktiming_count_rejected():
    obs, cands = _tuple_table()
    with pytest.raises(ValueError, match="count"):
        rank(cands, obs, ["PeakTiming[1]"])
    with pytest.raises(ValueError, match="count"):
        rank_table({"a": {"PeakTiming": (1.0, 5)}, "b": {"PeakTiming": (2.0, 5)}},
                   ["PeakTiming[1]"])
    ok = rank_table({"a": {"PeakTiming": (1.0, 5)}, "b": {"PeakTiming": (2.0, 5)}},
                    ["PeakTiming"])
    assert ok.order == ("a", "b")


def test_quantile_decomposition_n_bins():
    obs, cands = _tuple_table()
    res = rank(cands, obs, ["QuantileDecomposition[5]"], metric_params={"QuantileDecomposition": {"n_bins": 5}})
    assert res.order  # component 5 exists with 5 bins
    with pytest.raises(ValueError, match="components 0 to 4"):
        rank(cands, obs, ["QuantileDecomposition[5]"])  # default 4 bins: components 0 to 4
    with pytest.raises(ValueError, match="components 0 to 5"):
        rank(cands, obs, ["QuantileDecomposition[6]"], metric_params={"QuantileDecomposition": {"n_bins": 5}})
    total = rank(cands, obs, ["QuantileDecomposition"], metric_params={"QuantileDecomposition": {"n_bins": 3}})
    assert total.distances["a"]["QuantileDecomposition"] >= 0
    # rank_table checks the index against the data
    with pytest.raises(ValueError, match="only 5 values"):
        rank_table({"a": {"QuantileDecomposition": (1.0,) * 5}, "b": {"QuantileDecomposition": (2.0,) * 5}},
                   ["QuantileDecomposition[5]"])


def test_ideals_for_no_ideal_and_custom_metrics():
    obs, cands = _tuple_table()
    with pytest.raises(ValueError, match="no fixed perfect value"):
        rank(cands, obs, ["STD", "MAE"])
    table = {"a": {"STD": 2.0, "mine": 5.0}, "b": {"STD": 3.5, "mine": 9.0}}
    with pytest.raises(ValueError, match="no fixed perfect value"):
        rank_table(table, ["STD"])
    with pytest.raises(ValueError, match="not a library metric"):
        rank_table(table, ["mine"])
    res = rank_table(table, ideals={"STD": 3.0, "mine": 10.0})
    assert res.distances["a"] == {"STD": 1.0, "mine": 5.0}
    assert res.order == ("b", "a")


# ---- NaN policies -----------------------------------------------------------

def _nan_table():
    return {"a": {"m1": 1.0, "m2": 2.0, "m3": 3.0}, "b": {"m1": 2.0, "m2": float("nan"), "m3": 1.0},
            "c": {"m1": 3.0, "m2": 1.0, "m3": 2.0}}


IDEALS = {"m1": 0.0, "m2": 0.0, "m3": 0.0}


def test_nan_drop_candidate():
    with pytest.warns(MetricWarning, match=r"'b'.*m2"):
        res = rank_table(_nan_table(), ideals=IDEALS)
    assert set(res.order) == {"a", "c"}
    assert any("'b'" in n for n in res.notes)


def test_nan_drop_metric():
    with pytest.warns(MetricWarning, match=r"'m2'.*'b'"):
        res = rank_table(_nan_table(), ideals=IDEALS, nan_policy="drop_metric")
    assert set(res.order) == {"a", "b", "c"}
    assert set(res.weights) == {"m1", "m3"}
    assert sum(res.weights.values()) == pytest.approx(1.0)


def test_nan_raise_and_infinity():
    with pytest.raises(ValueError, match="'b'"):
        rank_table(_nan_table(), ideals=IDEALS, nan_policy="raise")
    table = _nan_table()
    table["b"]["m2"] = float("inf")
    with pytest.raises(ValueError, match="not finite"):
        rank_table(table, ideals=IDEALS, nan_policy="raise")
    with pytest.warns(MetricWarning):
        res = rank_table(table, ideals=IDEALS)
    assert set(res.order) == {"a", "c"}


def test_degenerate_inputs():
    table = {"a": {"m1": 1.0, "m2": float("nan")}, "b": {"m1": 2.0, "m2": 1.0}}
    with pytest.warns(MetricWarning), pytest.raises(ValueError, match="Fewer than 2 candidates"):
        rank_table(table, ideals={"m1": 0.0, "m2": 0.0})
    table = {"a": {"m1": float("nan")}, "b": {"m1": float("nan")}}
    with pytest.warns(MetricWarning), pytest.raises(ValueError, match="No metric is left"):
        rank_table(table, ideals={"m1": 0.0}, nan_policy="drop_metric")
    with pytest.raises(ValueError, match="same distance"):
        rank_table({"a": {"MAE": 1.0}, "b": {"MAE": 1.0}})
    res = rank_table({"a": {"MAE": 1.0, "RMSE": 5.0}, "b": {"MAE": 2.0, "RMSE": 5.0}})
    assert set(res.weights) == {"MAE"} and any("RMSE" in n for n in res.notes)


# ---- argument errors --------------------------------------------------------

@pytest.mark.parametrize("kwargs, match", [
    ({"method": "bogus"}, "method"),
    ({"normalization": "none"}, "normalization"),
    ({"nan_policy": "ignore"}, "nan_policy"),
    ({"stability": "yes"}, "stability"),
    ({"n_draws": 0}, "n_draws"),
    ({"n_draws": 2.5}, "n_draws"),
    ({"p": 0.5}, "p must"),
    ({"p": True}, "p must"),
    ({"weights": [1, 2]}, "weights must"),
    ({"weights": {"MAE": 1}}, "missing"),
    ({"weights": {"MAE": 1, "RMSE": 1, "X": 1}}, "not in metrics"),
    ({"weights": {"MAE": -1, "RMSE": 1}}, "0 or more"),
    ({"weights": {"MAE": 0, "RMSE": 0}}, "all zero"),
    ({"weights": {"MAE": float("nan"), "RMSE": 1}}, "0 or more"),
    ({"ideals": {"MAE": 0, "ZZ": 1}}, "not in metrics"),
    ({"ideals": {"MAE": "x"}}, "finite number"),
    ({"ideals": [1]}, "ideals must"),
    ({"metrics": []}, "empty"),
    ({"metrics": "MAE"}, "list of metric names"),
    ({"metrics": ["MAE", "MAE"]}, "more than once"),
    ({"metrics": ["MAE", 3]}, "strings"),
    ({"metrics": ["Nope"]}, "not a library metric"),
])
def test_rank_table_argument_errors(kwargs, match):
    kwargs.setdefault("metrics", ["MAE", "RMSE"])
    with pytest.raises(ValueError, match=match):
        rank_table(TABLE, **kwargs)


def test_rank_table_structure_errors():
    with pytest.raises(ValueError, match="at least 2"):
        rank_table({"a": {"MAE": 1.0}})
    with pytest.raises(ValueError, match="dict"):
        rank_table([1, 2])
    with pytest.raises(ValueError, match="no value"):
        rank_table({"a": {"MAE": 1.0}, "b": {"RMSE": 1.0}}, ["MAE"])
    with pytest.raises(ValueError, match="not a number"):
        rank_table({"a": {"MAE": "x"}, "b": {"MAE": 1.0}})
    with pytest.raises(ValueError, match="not a number"):
        rank_table({"a": {"MAE": True}, "b": {"MAE": 1.0}})
    with pytest.raises(ValueError, match="several values"):
        rank_table({"a": {"SMAdecomposition": (1.0,) * 7}, "b": {"SMAdecomposition": (2.0,) * 7}})


@pytest.mark.parametrize("kwargs, match", [
    ({"candidates": {"a": [1.0, 2.0]}}, "at least 2"),
    ({"candidates": [1, 2]}, "dict"),
    ({"candidates": {"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0]}}, "observations"),
    ({"metrics": ["Nope"]}, "not a library metric"),
    ({"metric_params": [1]}, "metric_params"),
    ({"metric_params": {"MAE": {"bad": 1}}}, "does not accept"),
    ({"metric_params": {"RMSE": {}}}, "not in metric_names"),
    ({"method": "x"}, "method"),
    ({"weights": {"MAE": 1}}, "missing"),
])
def test_rank_argument_errors(kwargs, match):
    args = dict(observations=[1.0, 2.0, 3.0], candidates={"a": [1.1, 2.1, 3.1], "b": [1.5, 2.5, 3.5]},
                metrics=["MAE", "MB"])
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        rank(**args)


def test_rank_takes_the_candidates_first():
    obs = [1.0, 2.0, 3.0, 4.0]
    candidates = {"a": [1.1, 2.1, 3.1, 4.1], "b": [1.5, 2.5, 3.5, 4.5]}
    assert rank(candidates, obs, ["MAE"]).scores == rank(candidates=candidates, observations=obs, metrics=["MAE"]).scores
    with pytest.raises(ValueError, match=r"as in rank\(candidates, observations, metrics\)"):
        rank(obs, candidates, ["MAE"])


def test_rank_no_finite_pairs():
    with pytest.raises(ValueError, match="No pair is finite"):
        rank({"a": [1.0, np.nan], "b": [2.0, np.nan]}, [np.nan, 1.0], ["MAE"])


def test_no_warning_noise_on_clean_run():
    obs, cands = _tuple_table()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rank(cands, obs, ["KGEdp", "KendallTau"], stability=True, seed=0)


# ---- review fixes -----------------------------------------------------------

@pytest.mark.parametrize("method", ["distance_to_perfect", "topsis"])
def test_tiny_distances_are_not_tied(method):
    res = rank_table({"a": {"M": 1e-14}, "b": {"M": 5e-14}, "c": {"M": 1.0}}, ["M"], ideals={"M": 0.0},
                     method=method)
    assert [res.ranks[c] for c in "abc"] == [1, 2, 3]


def test_rank_accepts_ideals():
    obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    cands = {"a": obs + 0.1, "b": obs * 1.5}
    res = rank(cands, obs, ["STD", "MAE"], ideals={"STD": float(obs.std())})
    assert res.order[0] == "a"
    with pytest.raises(ValueError, match="not in metrics"):
        rank(cands, obs, ["MAE"], ideals={"STD": 1.0})
    mean = rank(cands, obs, ["MEAN[0]", "MAE"], ideals={"MEAN[0]": float(obs.mean())})
    assert mean.order[0] == "a"
    with pytest.raises(ValueError, match="several values"):
        rank(cands, obs, ["MEAN", "MAE"], ideals={"MEAN": 3.5})


def test_chebyshev_is_weighted_max():
    D = np.array([[1.0, 4.0], [2.0, 2.0], [3.0, 3.0]])
    res = rank_table(TABLE, method="distance_to_perfect", normalization="max", p=np.inf,
                     weights={"MAE": 0.8, "RMSE": 0.2})
    N = D / D.max(axis=0)
    expected = (N * np.array([0.8, 0.2])).max(axis=1)
    for c, v in zip("ABC", expected):
        assert res.scores[c] == pytest.approx(v)


def test_zero_weight_metric_excluded_from_dominance():
    # b is equal to a on M and strictly better on N, and better than c on both.
    table = {"a": {"M": 1.0, "N": 5.0}, "b": {"M": 1.0, "N": 1.0}, "c": {"M": 2.0, "N": 3.0}}
    ideals = {"M": 0.0, "N": 0.0}
    res = rank_table(table, ideals=ideals, weights={"M": 1, "N": 0})
    assert res.dominance["dominator"] is None
    assert not any("at least as good" in n for n in res.notes)
    full = rank_table(table, ideals=ideals)
    assert full.dominance["dominator"] == "b"


def test_dominance_note_not_emitted_for_single_metric():
    res = rank_table({"a": {"MAE": 1.0}, "b": {"MAE": 2.0}})
    assert res.dominance["dominator"] == "a"
    assert not any("at least as good" in n for n in res.notes)


def test_chebyshev_dominator_can_tie():
    # a dominates b (the p=inf score is set by column z for both), yet they tie.
    table = {"a": {"x": 1.0, "y": 1.0, "z": 4.0}, "b": {"x": 2.0, "y": 2.0, "z": 4.0},
             "c": {"x": 3.0, "y": 3.0, "z": 1.0}}
    ideals = {"x": 0.0, "y": 0.0, "z": 0.0}
    res = rank_table(table, ideals=ideals, method="distance_to_perfect", normalization="max", p=np.inf)
    assert res.dominance["dominated_by"]["b"] == ("a",)
    assert res.scores["a"] == pytest.approx(1 / 3)
    assert res.scores["b"] == pytest.approx(1 / 3)
    assert res.ranks["a"] == res.ranks["b"] == 1
    finite = rank_table(table, ideals=ideals, method="distance_to_perfect", normalization="max", p=2)
    assert finite.ranks["a"] < finite.ranks["b"]


# ---- repr summary -----------------------------------------------------------

IDL3 = {"a": 0.0, "b": 0.0, "c": 0.0}
MIRROR = {"X": {"a": 1.0, "b": 2.0}, "Y": {"a": 2.0, "b": 1.0}}
IDL2 = {"a": 0.0, "b": 0.0}


def _line(text, label):
    rows = [ln for ln in text.splitlines() if ln.strip().lstrip("✓~· ").startswith(label)]
    assert len(rows) == 1, (label, text)
    return rows[0]


def _three(**kw):
    table = {"A": {"a": 3.0, "b": 3.0, "c": 3.0}, "B": {"a": 2.0, "b": 2.0, "c": 2.0},
             "C": {"a": 1.0, "b": 1.5, "c": 1.2}}
    return rank_table(table, ideals=IDL3, **kw)


def _with_stability(res, **changes):
    st = dict(res.stability)
    st.update(changes)
    return RankResult(**{**res.__dict__, "stability": st})


def test_repr_layout_sections_and_marks():
    text = repr(rank_table(MIRROR, ideals=IDL2, stability=True, seed=0))
    lines = text.splitlines()
    assert lines[0] == "Ranking of 2 candidates on 2 metrics (PROMETHEE II, higher is better)"
    assert lines[1] == "Metrics: a, b"
    assert lines[3].split() == ["#", "candidate", "score"]
    assert lines[4].split() == ["1", "X", "+0.00"] and lines[5].split() == ["1", "Y", "+0.00"]
    assert lines.index("How robust is this?") > lines.index("") and "Verdict: no clear winner between 'X' and 'Y'" in lines
    start = lines.index("How robust is this?") + 1
    end = lines.index("", start) if "" in lines[start:] else len(lines)
    marks = [ln.strip()[0] for ln in lines[start:end]]
    assert all(m in "✓~·" for m in marks) and marks[-1] == "·"  # dominance is information only
    assert lines.index("Verdict: no clear winner between 'X' and 'Y'") < lines.index("How robust is this?")


def test_repr_marks_agree_mixed_and_information():
    res = rank_table(MIRROR, ideals=IDL2, stability=True)  # a tie for first
    assert _line(repr(res), "All 7 ranking methods pick 'X' and 'Y'").lstrip().startswith("✓")
    assert _line(repr(res), "Metric weights").lstrip().startswith("~")
    assert _line(repr(rank_table({"A": {"MAE": 1.0}, "B": {"MAE": 2.0}}, stability=True)),
                 "Metric weights").lstrip().startswith("·")
    fake = _with_stability(res, method_agreement={
        "first_by_method": {"mean_rank": ("X",), "topsis": ("Y",)}, "spearman": {}, "note": ""})
    assert _line(repr(fake), "mean rank picks").lstrip().startswith("~")


def test_repr_prints_note_texts_and_html_has_the_same_content():
    res = _three(stability=True, seed=0)
    text = repr(res)
    assert "see .notes" not in text
    for note in res.notes:
        assert note.split()[0] in text
    assert text.count("Notes (") == 1
    html = res._repr_html_()
    assert "Ranking of 3 candidates" in html and "How robust is this?" in html and "<table>" in html
    from html import escape
    for note in res.notes:
        assert escape(note.split()[0]) in html
    assert "<script" not in html


def test_repr_html_escapes_names():
    res = rank_table({"<b>x</b>": {"a": 1.0, "b": 2.0}, "y&z": {"a": 2.0, "b": 1.0}}, ideals=IDL2)
    html = res._repr_html_()
    assert "<b>x</b>" not in html and "&lt;b&gt;x&lt;/b&gt;" in html and "y&amp;z" in html


def test_repr_without_stability_dominator_and_verdict():
    text = repr(_three())
    assert text == str(_three())
    assert ("'C' dominates every other candidate (at least as good on every metric, "
            "better on at least one against each)") in _line(text, "Dominance:")
    assert "Verdict: 'C' is the clear winner (it dominates every other candidate)" in text
    assert "How robust is this?" not in text and "Random metric weights" not in text
    assert "Notes (" in text and "see .notes" not in text


def test_repr_zero_weight_says_weighted_metric():
    table = {"A": {"a": 1.0, "b": 9.0}, "B": {"a": 2.0, "b": 1.0}, "C": {"a": 3.0, "b": 5.0}}
    res = rank_table(table, ideals=IDL2, weights={"a": 1, "b": 0})
    assert "on every weighted metric" in repr(res)


def test_repr_dominated_wording_and_ties_in_a_metric():
    table = {"A": {"a": 1.0, "b": 1.0}, "B": {"a": 1.0, "b": 2.0}, "C": {"a": 0.5, "b": 3.0}}
    text = repr(rank_table(table, ideals=IDL2))
    assert ("'B' is dominated by 'A' (no better on any metric, worse on at least one)"
            in _line(text, "Dominance:"))
    assert "beaten" not in text
    none = repr(rank_table(MIRROR, ideals=IDL2))
    assert "No candidate is dominated by another" in none


def test_repr_not_checked_verdict():
    text = repr(rank_table(MIRROR, ideals=IDL2))
    assert "Verdict: not checked (pass stability=True to see how firm this ranking is)" in text


def test_repr_verdict_no_clear_winner_lists_every_first():
    res = rank_table(MIRROR, ideals=IDL2, stability=True)
    assert "no clear winner between 'X' and 'Y'" in _line(repr(res), "Verdict:")


def test_repr_verdict_wins_consistently():
    # A is best on 8 metrics and weak (not worst) on the 9th, so it wins nearly every random weighting
    # and every method, including VIKOR, whose regret term looks at the worst metric of each candidate.
    keys = list("abcdefgh") + ["z"]
    table = {"A": {**{k: 1.0 for k in keys[:-1]}, "z": 3.0},
             "B": {**{k: 2.0 for k in keys[:-1]}, "z": 1.0},
             "C": {**{k: 3.0 for k in keys[:-1]}, "z": 5.0}}
    res = rank_table(table, ideals={k: 0.0 for k in keys}, stability=True, seed=0, n_draws=500)
    assert res.dominance["dominator"] is None
    assert res.stability["weights"]["p_rank1"]["A"] >= 0.9
    assert "'A' is best, and every check below agrees" in _line(repr(res), "Verdict:")


def test_repr_verdict_sees_a_method_that_disagrees():
    # Same table with A worst on the 9th metric: VIKOR (regret) picks B while the other methods pick A.
    keys = list("abcdefgh") + ["z"]
    table = {"A": {**{k: 1.0 for k in keys[:-1]}, "z": 9.0},
             "B": {**{k: 2.0 for k in keys[:-1]}, "z": 1.0},
             "C": {**{k: 3.0 for k in keys[:-1]}, "z": 5.0}}
    res = rank_table(table, ideals={k: 0.0 for k in keys}, stability=True, seed=0, n_draws=500)
    assert res.stability["method_agreement"]["first_by_method"]["vikor"] == ("B",)
    assert _line(repr(res), "Verdict:").endswith("'A' is best, but not firmly: 'B' is first under VIKOR")


def test_repr_verdict_names_only_challengers_above_the_reporting_threshold():
    # Challengers need 5% of the weightings or resamples (or to win under a method or a leave-out).
    res = rank_table(MIRROR, ideals=IDL2, stability=True, seed=0)
    st = dict(res.stability)
    base = ["X"]
    st["method_agreement"] = {"first_by_method": {"mean_rank": ("X",)}, "spearman": {}, "note": ""}
    st["leave_one_metric_out_first"] = None
    w = {"mode": "dirichlet", "n_draws": 100, "note": "", "median_rank": {}, "rank_5_95": {},
         "p_rank1": {"X": 0.85, "Y": 0.12, "Z": 0.03}}
    fake = RankResult(**{**res.__dict__, "stability": {**st, "weights": w}, "resampling": None,
                         "order": ("X", "Y", "Z"), "dominance": {"non_dominated": ("X", "Y", "Z"),
                                                                 "dominator": None, "dominated_by": {}}})
    text = fake._verdict(fake.stability, base)
    assert text == ("'X' is best, unless some metrics matter much more than others "
                    "('Y' is first in 12% of the random weightings)")
    assert "'Z'" not in text
    w["p_rank1"] = {"X": 0.85, "Y": 0.02, "Z": 0.03}
    fake2 = RankResult(**{**fake.__dict__, "stability": {**st, "weights": w}})
    assert fake2._verdict(fake2.stability, base) == ("'X' is best, unless some metrics matter much "
                                                    "more than others (it is first in only 85% of the random weightings)")


def test_repr_verdict_low_share_is_not_consistent():
    table = {"A": {"a": 1.0, "b": 1.0, "c": 9.0}, "B": {"a": 2.0, "b": 9.0, "c": 1.0},
             "C": {"a": 9.0, "b": 2.0, "c": 2.0}}
    res = rank_table(table, ideals=IDL3, stability=True, seed=0, n_draws=300)
    verdict = _line(repr(res), "Verdict:")
    assert verdict.endswith("is best, but not firmly: 'B' is first when a or b is left out and in 31% of the random "
                            "weightings; 'C' is first when a is left out")


def test_repr_verdict_sweep_consistent():
    table = {"A": {"a": 1.0, "b": 1.0}, "B": {"a": 2.0, "b": 2.0}, "C": {"a": 3.0, "b": 1.5}}
    res = rank_table(table, ideals=IDL2, weights={"a": 1, "b": 1}, stability=True)
    assert res.dominance["dominator"] == "A"  # dominator verdict wins over the sweep check
    table = {"A": {"a": 1.0, "b": 2.0}, "B": {"a": 2.0, "b": 1.0}}
    res = rank_table(table, ideals=IDL2, stability=True)
    assert "no clear winner" in repr(res)


def test_repr_dirichlet_never_and_tie_note():
    table = {"A": {"a": 3.0, "b": 3.0, "c": 1.0}, "B": {"a": 2.0, "b": 2.0, "c": 2.0},
             "C": {"a": 1.0, "b": 1.5, "c": 3.0}, "D": {"a": 4.0, "b": 4.0, "c": 4.0}}
    res = rank_table(table, ideals=IDL3, stability=True, seed=0, n_draws=100)
    line = _line(repr(res), "Random metric weights")
    assert "'D'" not in line and "(100 draws" in line
    ident = {"X": {"a": 1.0, "b": 2.0, "c": 3.0}, "Y": {"a": 1.0, "b": 2.0, "c": 3.0},
             "Z": {"a": 5.0, "b": 5.0, "c": 5.0}}
    res = rank_table(ident, ideals=IDL3, stability=True, seed=0, n_draws=20)
    assert "ties count for each tied candidate" in repr(res)
    assert "'Z'" not in _line(repr(res), "Random metric weights")


def test_repr_sweep_wording():
    text = repr(rank_table(MIRROR, ideals=IDL2, stability=True))
    assert ("'X' wins when a gets 50-100% of the weight; 'Y' when it gets 0-50%"
            in _line(text, "Metric weights"))
    assert "Dropping any one" not in text


def test_repr_one_metric_wording():
    text = repr(rank_table({"A": {"MAE": 1.0}, "B": {"MAE": 2.0}}, stability=True))
    assert "only one metric, nothing to vary" in text


def test_repr_methods_grouped_in_plain_words():
    res = rank_table(MIRROR, ideals=IDL2, stability=True)
    line = _line(repr(res), "All")
    assert "All 7 ranking methods pick 'X' and 'Y'" in line
    fake = _with_stability(res, method_agreement={
        "first_by_method": {"mean_rank": ("X",), "topsis": ("Y",), "distance_to_perfect": ("Y",)},
        "spearman": {}, "note": ""})
    line = _line(repr(fake), "mean rank picks")
    assert "mean rank picks 'X'; TOPSIS and distance to perfect pick 'Y'" in line


def test_pct_helper():
    from error_metrics.ranking import _pct
    assert _pct(0.004) == "<1%" and _pct(0.996) == ">99%"
    assert _pct(0.0) == "0%" and _pct(1.0) == "100%"
    assert _pct(0.005) == "1%" and _pct(0.995) == ">99%"
    assert _pct(0.125) == "13%" and _pct(0.025) == "3%"  # half rounds up


def test_repr_hidden_share_reported():
    names = [f"c{i}" for i in range(7)]
    table = {c: {"a": float(i + 1), "b": float(7 - i), "c": 1.0 + (i % 3)} for i, c in enumerate(names)}
    res = rank_table(table, ideals=IDL3, stability=True, seed=0, n_draws=10)
    p = {c: 0.0 for c in names}
    p.update({"c0": 0.5, "c1": 0.3, "c2": 0.1, "c3": 0.05, "c4": 0.03, "c5": 0.02, "c6": 0.004})
    fake = _with_stability(res, weights={**dict(res.stability["weights"]), "p_rank1": p})
    text = repr(fake)
    assert "and 2 more (up to 2%)" in text and "'c0' first in 50%" in text


def test_repr_names_with_and_are_quoted():
    table = {"x1 and x2": {"a": 1.0, "b": 2.0}, "all, 12": {"a": 2.0, "b": 1.0}}
    text = repr(rank_table(table, ideals=IDL2, stability=True))
    assert "'x1 and x2' wins when a gets" in text and "'all, 12' when it gets" in text


def test_repr_leave_one_metric_out_wording():
    table = {"X": {"a": 1.0, "b": 2.0, "c": 1.0}, "Y": {"a": 2.0, "b": 1.0, "c": 3.0},
             "Z": {"a": 4.0, "b": 4.0, "c": 4.0}}
    res = rank_table(table, ideals=IDL3, stability=True, seed=0)
    line = _line(repr(res), "Dropping any one metric")
    assert "leaving out a or c (each on its own) makes 'X' and 'Y' tie" in line
    one = _with_stability(res, leave_one_metric_out_first={"a": ("Y",), "b": ("X",), "c": ("X",)})
    assert "leaving out a makes 'Y' win" in _line(repr(one), "Dropping any one metric")
    same = _with_stability(res, leave_one_metric_out_first={"a": ("X",), "b": ("X",), "c": ("X",)})
    assert "'X' still first" in _line(repr(same), "Dropping any one metric")


def test_repr_leave_one_metric_out_all_none_and_skipped():
    res = _three(stability=True, seed=0)
    none = _with_stability(res, leave_one_metric_out_first={"a": None, "b": None})
    assert "could not be checked (too few non-constant metrics)" in repr(none)
    part = _with_stability(res, leave_one_metric_out_first={"a": None, "b": ("C",)})
    assert "not checked for a" in repr(part)


def test_repr_leave_one_metric_out_omitted_with_two_metrics():
    text = repr(rank_table(MIRROR, ideals=IDL2, stability=True))
    assert "Dropping any one metric" not in text


def test_repr_drop_candidate_wording():
    res = _three(stability=True, seed=0)
    assert "Dropping any one candidate: order of the others unchanged" in repr(res)
    fake = _with_stability(res, leave_one_candidate_out={
        "A": {"order": ("C", "B"), "reversal": True}, "B": {"order": ("C", "A"), "reversal": False}})
    assert "leaving out 'A' swaps the order of at least two others" in repr(fake)
    two = _with_stability(res, leave_one_candidate_out={
        "A": {"order": (), "reversal": True}, "B": {"order": (), "reversal": True}})
    assert "leaving out 'A' or 'B' (each on its own) swaps" in repr(two)


def test_verdict_does_not_call_a_tied_dominator_the_clear_winner():
    # With p=inf distance to perfect a dominator can tie with a candidate it dominates.
    scores = {"A": {"x": 1, "y": 5}, "B": {"x": 2, "y": 5}, "C": {"x": 10, "y": 9}}
    for stability in (False, True):
        r = rank_table(scores, ["x", "y"], method="distance_to_perfect", p=np.inf,
                       ideals={"x": 0, "y": 0}, stability=stability, seed=0)
        verdict = _line(str(r), "Verdict:")
        assert "clear winner" not in verdict
        assert "'A' dominates every other candidate, but this method ties it with 'B'" in verdict


def test_default_method_is_promethee_and_gives_the_mean_rank_order():
    res = rank_table(TABLE)
    mean = rank_table(TABLE, method="mean_rank")
    assert res.method == "promethee" and res.higher_is_better is True
    assert res.order == mean.order and res.ranks == mean.ranks
    n = len(TABLE)
    for c in TABLE:  # net flow = n + 1 - 2 x mean rank
        assert res.scores[c] == pytest.approx(n + 1 - 2 * mean.scores[c])
    obs = np.sin(np.arange(40) / 5.0) + 2.0
    cands = {"a": obs + 0.1, "b": obs * 1.2, "c": obs + np.cos(np.arange(40))}
    full = rank(cands, obs, ["MAE", "RMSE", "R"])
    assert full.method == "promethee"
    assert full.order == rank(cands, obs, ["MAE", "RMSE", "R"], method="mean_rank").order


_RNG_R = np.random.default_rng(7)
OBS_R = np.sin(np.arange(60) / 6.0) + 2.0 + _RNG_R.normal(0, 0.2, 60)
GOOD_R = OBS_R + _RNG_R.normal(0, 0.05, 60)
MID_R = OBS_R + _RNG_R.normal(0, 0.4, 60)
BAD_R = OBS_R + _RNG_R.normal(0, 1.5, 60)


def test_scores_share_decimals_and_sign_and_default_has_no_method_note():
    res = rank_table({"a": {"x": 1.0, "y": 2.0}, "b": {"x": 2.0, "y": 1.0}, "c": {"x": 3.0, "y": 10.0},
                      "d": {"x": 4.0, "y": 11.0}}, ideals={"x": 0.0, "y": 0.0})
    rows = [ln.split() for ln in repr(res).splitlines()[4:8]]
    assert all(len(r[2]) == len(rows[0][2]) for r in rows)
    assert all(r[2][0] in "+-" and len(r[2].split(".")[1]) == 2 for r in rows)
    assert all("exactly as mean rank" not in n for n in res.notes)
    from error_metrics.ranking import _format_scores
    assert _format_scores([1.5, 0.375, -0.5, -1.375], True) == ["+1.50", "+0.38", "-0.50", "-1.38"]
    assert _format_scores([0.001, 0.0012, 0.5], False) == ["0.0010", "0.0012", "0.5000"]  # 2 decimals would merge


def test_robustness_lines_list_only_candidates_that_were_first_at_least_once():
    res = rank({"good": GOOD_R, "bad": BAD_R, "mid": MID_R}, OBS_R, ["MAE", "RMSE", "R"], stability=True,
               n_resamples=40, seed=0)
    text = repr(res)
    assert "never" not in _line(text, "Resampled data") and "'bad'" not in _line(text, "Resampled data")
    assert "'bad'" not in _line(text, "Random metric weights")


def test_verdict_does_not_claim_every_check_agrees_when_a_candidate_drop_swaps_others():
    rng = np.random.default_rng(83)
    o = rng.normal(size=40)
    cands = {"A": o + rng.normal(0, .3, 40), "B": o + rng.normal(0, .5, 40) + .2,
             "C": o + rng.normal(0, .4, 40) + .5, "D": o + rng.normal(0, .8, 40)}
    res = rank(cands, o, ["RMSE", "MAE", "MB", "KendallTau"], stability=True, seed=0, n_draws=200)
    text = repr(res)
    assert any(ln.lstrip().startswith("~") and "Dropping any one candidate" in ln for ln in text.splitlines())
    verdict = _line(text, "Verdict:")
    assert "every check below agrees" not in verdict
    assert verdict.endswith("'A' is best; leaving out 'C' swaps the order of at least two others")
    marks = [ln.lstrip()[0] for ln in text.splitlines() if ln.startswith("  ") and ln.lstrip()[0] in "✓~·"]
    assert ("~" in marks) == ("every check below agrees" not in verdict)


def test_every_check_marked_agree_means_the_verdict_may_say_so():
    res = _three(stability=True, seed=0)
    text = repr(res)
    if "every check below agrees" in text:
        assert not any(ln.lstrip().startswith("~") for ln in text.splitlines())


def test_score_format_zero_and_huge_values():
    from error_metrics.ranking import _format_scores
    assert _format_scores([-0.001, 1.0], True) == ["+0.00", "+1.00"]
    assert _format_scores([-0.001, 1.0], False) == ["0.00", "1.00"]
    out = _format_scores([1e300, -1e300, 5.0], True)
    assert max(map(len, out)) < 12 and out[0].strip() == "+1e+300" and out[1].strip() == "-1e+300"
    assert max(map(len, _format_scores([2e6, 1.0], False))) < 12
    res = rank_table({"a": {"x": 1e300}, "b": {"x": 2e300}}, ideals={"x": 0.0}, method="distance_to_perfect")
    assert max(len(ln) for ln in repr(res).splitlines()[3:6]) < 40
