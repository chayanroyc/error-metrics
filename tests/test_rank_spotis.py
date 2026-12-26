"""SPOTIS (Dezert, Tchamova, Han and Tacnet 2020) in rank and rank_table."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from error_metrics import ErrorMetrics, rank, rank_table
from error_metrics.ranking import _FIXED_RANGES

ROOT = Path(__file__).parents[1]


def _table(S, names):
    return {a: {f"C{j + 1}": float(S[i][j]) for j in range(len(S[0]))} for i, a in enumerate(names)}


# Section IV, example 1: weights .2 .3 .5; C1 and C3 larger is better, C2 smaller is better.
EX1_BOUNDS = {"C1": (-5, 12), "C2": (-6, 10), "C3": (-8, 5)}
EX1_IDEALS = {"C1": 12, "C2": -6, "C3": 5}
EX1_W = {"C1": 0.2, "C2": 0.3, "C3": 0.5}
EX1_S = [[10.5, -3.1, 1.7], [-4.7, 0, 3.4], [8.1, 0.3, 1.3], [3.2, 7.3, -5.3]]


def ex1(S, names):
    return rank_table(_table(S, names), metrics=["C1", "C2", "C3"], method="spotis", ideals=EX1_IDEALS,
                      weights=EX1_W, spotis_bounds=EX1_BOUNDS)


def test_paper_example_1_distances_and_order():
    res = ex1(EX1_S, ["A1", "A2", "A3", "A4"])
    # The paper prints d(A2) = 0.3707. The formula, and the paper's own d_ij row for A2 (0.9824, 0.3750,
    # 0.1231) with weights .2 .3 .5, give 0.3705, so A2 is compared with a wider tolerance.
    paper_d = {"A1": 0.1989, "A3": 0.3063, "A4": 0.7491}
    assert {a: res.scores[a] for a in paper_d} == pytest.approx(paper_d, abs=6e-5)
    assert res.scores["A2"] == pytest.approx(0.3705, abs=6e-5)
    assert res.scores["A2"] == pytest.approx(0.2 * 0.9824 + 0.3 * 0.3750 + 0.5 * 0.1231, abs=1e-4)
    assert res.order == ("A1", "A3", "A2", "A4") and res.higher_is_better is False
    cells = res.method_details["distances"]
    paper_dij = {"A1": (0.0882, 0.1812, 0.2538), "A2": (0.9824, 0.3750, 0.1231),
                 "A3": (0.2294, 0.3937, 0.2846), "A4": (0.5176, 0.8313, 0.7923)}
    for a, row in paper_dij.items():
        assert [cells[a][c] for c in ("C1", "C2", "C3")] == pytest.approx(row, abs=6e-5)
    assert res.method_details["bounds"] == {k: tuple(map(float, v)) for k, v in EX1_BOUNDS.items()}


def test_paper_example_1_removing_or_adding_an_alternative_keeps_the_others():
    full = ex1(EX1_S, ["A1", "A2", "A3", "A4"])
    reduced = ex1([EX1_S[0], EX1_S[2], EX1_S[3]], ["A1", "A3", "A4"])
    assert reduced.order == ("A1", "A3", "A4")
    for a in ("A1", "A3", "A4"):
        assert reduced.scores[a] == full.scores[a]  # exactly the same number
    augmented = ex1(EX1_S + [[-3, 2, 4.2]], ["A1", "A2", "A3", "A4", "A5"])
    assert augmented.scores["A5"] == pytest.approx(0.3572, abs=6e-5)
    assert augmented.order == ("A1", "A3", "A5", "A2", "A4")
    for a in ("A1", "A2", "A3", "A4"):
        assert augmented.scores[a] == full.scores[a]


def test_paper_example_1_candidate_at_the_ideal_and_at_the_worst_point():
    best = ex1(EX1_S + [[12, -6, 5]], ["A1", "A2", "A3", "A4", "A5"])
    assert best.scores["A5"] == pytest.approx(0.0) and best.order[0] == "A5"
    worst = ex1(EX1_S + [[-5, 10, -8]], ["A1", "A2", "A3", "A4", "A5"])
    assert worst.scores["A5"] == pytest.approx(1.0) and worst.order[-1] == "A5"


def test_paper_example_2_car_selection():
    S = [[15000, 4.3, 99, 42, 737], [15290, 5.0, 116, 42, 892], [15350, 5.0, 114, 45, 952],
         [15490, 5.3, 123, 45, 1120]]  # rows as typeset in the paper (a text extraction of the PDF swaps A2, A3)
    bounds = {"C1": (14000, 16000), "C2": (3, 8), "C3": (80, 140), "C4": (35, 60), "C5": (650, 1300)}
    ideals = {"C1": 14000, "C2": 3, "C3": 80, "C4": 60, "C5": 1300}  # cheaper, thriftier, cleaner, bigger tanks
    weights = {f"C{j + 1}": imp / 17 for j, imp in enumerate([5, 4, 4, 1, 3])}
    res = rank_table(_table(S, ["A1", "A2", "A3", "A4"]), metrics=list(bounds), method="spotis", ideals=ideals,
                     weights=weights, spotis_bounds=bounds)
    assert res.scores == pytest.approx({"A1": 0.4779, "A2": 0.5781, "A3": 0.5558, "A4": 0.5801}, abs=6e-5)
    assert res.order == ("A1", "A3", "A2", "A4")
    paper_dij = {"A1": (0.5, 0.26, 0.3167, 0.72, 0.8662), "A2": (0.6450, 0.4, 0.6, 0.72, 0.6277),
                 "A3": (0.6750, 0.4, 0.5667, 0.6, 0.5354), "A4": (0.7450, 0.46, 0.7167, 0.6, 0.2769)}
    for a, row in paper_dij.items():
        assert [res.method_details["distances"][a][c] for c in bounds] == pytest.approx(row, abs=6e-5)


def test_rank_reversal_free_for_random_data():
    rng = np.random.default_rng(0)
    for _ in range(20):
        D = rng.uniform(0, 10, size=(6, 3))
        table = {f"c{i}": {f"m{j}": D[i, j] for j in range(3)} for i in range(6)}
        kw = dict(method="spotis", ideals={f"m{j}": 0.0 for j in range(3)},
                  spotis_bounds={f"m{j}": (0.0, 10.0) for j in range(3)},
                  weights={"m0": 2.0, "m1": 1.0, "m2": 3.0})
        full = rank_table(table, **kw)
        keep = sorted(rng.choice(6, size=4, replace=False))
        sub = rank_table({f"c{i}": table[f"c{i}"] for i in keep}, **kw)
        for i in keep:
            assert sub.scores[f"c{i}"] == full.scores[f"c{i}"]
        assert list(sub.order) == [c for c in full.order if c in sub.scores]


def test_topsis_reorders_when_a_candidate_is_added_but_spotis_does_not():
    # Found by search: adding c3 swaps c0 and c1 under TOPSIS (the pool sets its scale), never under SPOTIS.
    D = [[5.929533391932729, 3.5577592152214503], [6.14585028689712, 3.710156642317766],
         [4.220380505017531, 8.957606344045526], [2.6579971385671075, 6.420277874517403]]  # c3 = (x * 0.1, y * 5)
    base = {f"c{i}": {"x": D[i][0], "y": D[i][1]} for i in range(3)}
    extra = {**base, "c3": {"x": D[3][0] * 0.1, "y": D[3][1] * 5}}
    ideals = {"x": 0.0, "y": 0.0}
    bounds = {"x": (0.0, 50.0), "y": (0.0, 50.0)}

    def others(res):
        return [c for c in res.order if c != "c3"]

    t_a, t_b = (rank_table(t, method="topsis", ideals=ideals) for t in (base, extra))
    assert list(t_a.order) != others(t_b)
    s_a, s_b = (rank_table(t, method="spotis", ideals=ideals, spotis_bounds=bounds) for t in (base, extra))
    assert list(s_a.order) == others(s_b)
    assert all(s_a.scores[c] == s_b.scores[c] for c in base)


def test_constant_metric_keeps_its_term_in_the_score():
    # Eq. 4 sums over every criterion: y has the same distance 0.5 for all candidates, so the scores are
    # .5 * (x / 10) + .5 * 0.5 = .3, .35, .4 and not the .1, .2, .3 of x alone.
    table = {"A": {"x": 1.0, "y": 5.0}, "B": {"x": 2.0, "y": 5.0}, "C": {"x": 3.0, "y": 5.0}}
    res = rank_table(table, method="spotis", ideals={"x": 0.0, "y": 0.0},
                     spotis_bounds={"x": (0.0, 10.0), "y": (0.0, 10.0)})
    assert res.order == ("A", "B", "C")
    assert res.scores == pytest.approx({"A": 0.3, "B": 0.35, "C": 0.4})
    assert any("Metric 'y' was dropped" in n for n in res.notes)  # dropped for the other methods only
    assert "y" in res.method_details["distances"]["A"]


def test_all_equal_candidates_tie_instead_of_raising():
    table = {"A": {"x": 2.0, "y": 5.0}, "B": {"x": 2.0, "y": 5.0}, "C": {"x": 2.0, "y": 5.0}}
    res = rank_table(table, method="spotis", ideals={"x": 0.0, "y": 0.0},
                     spotis_bounds={"x": (0.0, 10.0), "y": (0.0, 10.0)}, stability=True)
    assert res.ranks == {"A": 1, "B": 1, "C": 1}
    assert res.scores == pytest.approx({c: 0.5 * 0.2 + 0.5 * 0.5 for c in "ABC"})
    assert res.stability is None and any("same SPOTIS score" in n for n in res.notes)
    with pytest.raises(ValueError, match="No metric is left"):
        rank_table(table, ideals={"x": 0.0, "y": 0.0})


@pytest.mark.parametrize("seed", range(8))
def test_a_third_candidate_never_changes_the_order_of_two_others(seed):
    rng = np.random.default_rng(seed)
    ideals = {f"m{j}": 0.0 for j in range(4)}
    bounds = {f"m{j}": (0.0, 10.0) for j in range(4)}
    for _ in range(25):
        a = rng.uniform(0, 10, 4)
        b = a + rng.normal(0, 1, 4)
        b[0] = a[0] + 1e-13 * rng.normal()  # nearly constant between a and b
        b[1] = a[1]  # constant between a and b
        b = np.clip(b, 0, 10)
        c = rng.uniform(0, 10, 4)
        c[2] = a[2] + 1e-14  # the third candidate separates a nearly constant criterion
        tab = lambda *rows: {f"c{i}": {f"m{j}": float(r[j]) for j in range(4)} for i, r in enumerate(rows)}
        two = rank_table(tab(a, b), method="spotis", ideals=ideals, spotis_bounds=bounds)
        three = rank_table(tab(a, b, c), method="spotis", ideals=ideals, spotis_bounds=bounds)
        assert [x for x in three.order if x != "c2"] == list(two.order) or two.scores["c0"] == two.scores["c1"]
        for name in ("c0", "c1"):
            assert three.scores[name] == two.scores[name]


def test_bounds_of_every_criterion_are_checked_even_when_another_has_none():
    table = {"a": {"MAE": 2.0, "X": 1.0}, "b": {"MAE": 3.0, "X": 2.0}}
    ideals = {"X": 0.0}
    with pytest.raises(ValueError, match="MAE = 3 for candidate 'b' exceeds the bound"):
        rank_table(table, ideals=ideals, spotis_bounds={"MAE": (0.0, 2.5)})  # X has no bounds
    with pytest.raises(ValueError, match="perfect value of MAE is 0, outside its bounds"):
        rank_table(table, ideals=ideals, spotis_bounds={"MAE": (1.0, 5.0)})
    res = rank_table(table, ideals=ideals, spotis_bounds={"MAE": (0.0, 5.0)})  # partial bounds: a note, no error
    assert "spotis" not in res.method_ranks and any("SPOTIS is not in method_ranks" in n for n in res.notes)


def test_out_of_bound_values_are_never_clamped():
    table = {"a": {"KendallTau": 1.0000001}, "b": {"KendallTau": 0.5}}  # 1e-7 over: not rounding noise
    with pytest.raises(ValueError, match="exceeds the bound"):
        rank_table(table, method="spotis")


def test_huge_bounds_do_not_overflow():
    table = {"a": {"MAE": 1.0}, "b": {"MAE": 2.0}}
    with pytest.raises(ValueError, match="too far apart"):
        rank_table(table, method="spotis", spotis_bounds={"MAE": (-1e308, 1e308)})
    ratio = {"a": {"GMB": 2.0}, "b": {"GMB": 0.5}}
    res = rank_table(ratio, method="spotis", spotis_bounds={"GMB": (1e-300, 1e300)})
    assert all(np.isfinite(list(res.scores.values())))


# ----------------------------------------------------------------- bounds from the registry

def test_registry_ranges_are_used_and_can_be_overridden():
    table = {"a": {"KendallTau": 0.9, "BM": 0.8}, "b": {"KendallTau": 0.5, "BM": 0.6}}
    res = rank_table(table, method="spotis")
    assert res.method_details["bounds"] == {"KendallTau": (-1.0, 1.0), "BM": (-1.0, 1.0)}
    assert set(res.method_details["bounds_from_registry"]) == {"KendallTau", "BM"}
    # |0.9 - 1| / 2 = 0.05 and |0.8 - 1| / 2 = 0.1, equal weights
    assert res.scores["a"] == pytest.approx(0.075)
    tight = rank_table(table, method="spotis", spotis_bounds={"KendallTau": (0.0, 1.0)})
    assert tight.method_details["bounds"]["KendallTau"] == (0.0, 1.0)
    assert tight.method_details["bounds_from_registry"] == ("BM",)
    assert tight.scores["a"] == pytest.approx((0.1 / 1.0 + 0.2 / 2.0) / 2)


def test_fixed_ranges_match_the_audit_inventory():
    metrics = json.loads((ROOT / "audit" / "metrics.yaml").read_text(encoding="utf-8"))["metrics"]
    for abbreviation, (lo, hi) in _FIXED_RANGES.items():
        text = metrics[abbreviation]["output"]["implemented_range"].replace("pi/2", f"{np.pi / 2:g}")
        # "(0, 1]" is a range that never reaches 0. The bounds of SPOTIS are 0 and 1 there too.
        assert text.startswith((f"[{lo:g}, {hi:g}]", f"({lo:g}, {hi:g}]")), (abbreviation, text)


def test_every_metric_with_a_fixed_range_in_the_audit_inventory_is_listed():
    metrics = json.loads((ROOT / "audit" / "metrics.yaml").read_text(encoding="utf-8"))["metrics"]
    bound = r"-?(?:[\d.]+|pi/2)"
    fixed = {abbreviation for abbreviation, record in metrics.items()
             if record["output"]["return_shape"] == "scalar"
             and re.match(rf"[\[(]{bound}, {bound}[\])]", record["output"]["implemented_range"])
             and "unbounded" not in record["output"]["implemented_range"]}  # FBCH is unbounded for negative values
    assert fixed == set(_FIXED_RANGES)


def test_maape_never_rounds_above_its_limit_so_spotis_accepts_it():
    for n in (364, 2995):  # the rounded mean of n values of pi/2 is above pi/2 for these sizes
        dry = np.zeros(n)
        always_wet = np.arange(1.0, n + 1)
        assert ErrorMetrics(always_wet, dry).get_metrics(["MAAPE"])["MAAPE"] <= np.pi / 2
        half = np.where(np.arange(n) < n // 2, 0.0, 1.0)
        res = rank({"wet": always_wet, "half": half}, dry, ["MAAPE"], method="spotis")
        assert res.scores["wet"] == pytest.approx(1.0) and res.scores["half"] == pytest.approx(0.5, abs=0.01)


def test_weighted_maape_never_rounds_above_its_limit():
    n = 126  # with these weights the rounded weighted mean is above pi/2
    obs = np.zeros(n)
    obs[0] = 1e-15  # one term just below pi/2, so the terms are not all equal
    weights = np.random.default_rng(2).uniform(0.5, 1.5, n)
    assert ErrorMetrics(np.ones(n), obs, point_weights=weights).get_metrics(["MAAPE"])["MAAPE"] <= np.pi / 2


def test_method_spotis_without_bounds_names_the_metrics():
    with pytest.raises(ValueError, match=r"for MAE and MB") as e:
        rank_table({"a": {"MAE": 1.0, "MB": 0.5, "BM": 0.9}, "b": {"MAE": 2.0, "MB": 0.1, "BM": 0.5}},
                   method="spotis")
    assert "spotis_bounds" in str(e.value) and "BM" not in str(e.value).split("for")[-1]


def test_other_methods_omit_the_spotis_column_and_note_it_only_for_partial_bounds():
    table = {"a": {"MAE": 1.0, "BM": 0.9, "MB": 0.1}, "b": {"MAE": 2.0, "BM": 0.5, "MB": 0.3}}
    res = rank_table(table, stability=True, seed=0)
    assert "spotis" not in res.method_ranks and "SPOTIS" not in res.rank_grid().columns
    assert "spotis" not in res.stability["method_agreement"]["first_by_method"]
    assert not any("SPOTIS is not in" in n for n in res.notes)  # an ordinary call carries no SPOTIS note
    partial = rank_table(table, spotis_bounds={"MB": (-1.0, 1.0)})
    assert any("SPOTIS is not in method_ranks" in n and "MAE" in n and "MB" not in n.split("because")[1].split("have")[0]
               for n in partial.notes)
    table = {"a": {"MAE": 1.0, "BM": 0.9}, "b": {"MAE": 2.0, "BM": 0.5}}
    full = rank_table(table, stability=True, seed=0, spotis_bounds={"MAE": (0.0, 5.0)})
    assert full.method_ranks["spotis"] == {"a": 1, "b": 2}
    assert full.rank_grid().columns[-1] == "SPOTIS"
    assert "spotis" in full.stability["method_agreement"]["first_by_method"]
    assert "SPOTIS" in repr(full) and not any("SPOTIS is not in" in n for n in full.notes)
    assert len(full.stability["method_agreement"]["spearman"]) == 28  # 8 methods


def test_spotis_in_stability_leave_outs_and_plot(tmp_path):
    table = {"a": {"KendallTau": 0.9, "BM": 0.8, "R": 0.95}, "b": {"KendallTau": 0.5, "BM": 0.6, "R": 0.7},
             "c": {"KendallTau": 0.2, "BM": 0.3, "R": 0.4}}
    res = rank_table(table, method="spotis", stability=True, seed=0)
    assert res.stability["leave_one_metric_out"] is not None
    assert res.stability["leave_one_candidate_out"]["a"]["order"] == ("b", "c")
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from error_metrics import plot_ranks
    ax = plot_ranks(res)
    assert "SPOTIS" in [t.get_text() for t in ax.get_xticklabels()]
    import matplotlib.pyplot as plt
    plt.close("all")


# ----------------------------------------------------------------------------- validation

@pytest.mark.parametrize("bad", [(1.0, 1.0), (2.0, 1.0), (np.nan, 1.0), (0.0, np.inf), (True, 3.0), (0.0,),
                                 (0.0, 1.0, 2.0), "ab", None, 5.0])
def test_bound_values_are_validated(bad):
    with pytest.raises(ValueError, match="bound"):
        rank_table({"a": {"MAE": 1.0}, "b": {"MAE": 2.0}}, method="spotis", spotis_bounds={"MAE": bad})


def test_bound_keys_and_container_are_validated():
    table = {"a": {"MAE": 1.0}, "b": {"MAE": 2.0}}
    with pytest.raises(ValueError, match="not in metrics"):
        rank_table(table, spotis_bounds={"RMSE": (0.0, 3.0)})
    with pytest.raises(ValueError, match="dict"):
        rank_table(table, spotis_bounds=[(0.0, 3.0)])


def test_perfect_value_must_lie_inside_the_bounds():
    table = {"a": {"MAE": 1.0}, "b": {"MAE": 2.0}}
    with pytest.raises(ValueError, match="perfect value of MAE is 0, outside its bounds \\(1, 5\\)"):
        rank_table(table, method="spotis", spotis_bounds={"MAE": (1.0, 5.0)})
    with pytest.raises(ValueError, match="perfect value of KendallTau is 1, outside its bounds"):
        rank_table({"a": {"KendallTau": 0.5}, "b": {"KendallTau": 0.2}}, spotis_bounds={"KendallTau": (-1.0, 0.5)})


def test_value_outside_its_bound_raises():
    table = {"x": {"MB": 8.0}, "y": {"MB": 1.0}}
    with pytest.raises(ValueError, match=r"MB = 8 for candidate 'x' exceeds the bound \(-5, 5\); widen the bound"):
        rank_table(table, method="spotis", ideals={"MB": 0.0}, spotis_bounds={"MB": (-5.0, 5.0)})
    # a bound the user passes is checked even when another method is chosen
    with pytest.raises(ValueError, match="exceeds the bound"):
        rank_table(table, ideals={"MB": 0.0}, spotis_bounds={"MB": (-5.0, 5.0)})
    with pytest.raises(ValueError, match=r"MB = -9 .* exceeds the bound"):
        rank_table({"x": {"MB": -9.0}, "y": {"MB": 1.0}}, method="spotis", ideals={"MB": 0.0},
                   spotis_bounds={"MB": (-5.0, 5.0)})


def test_value_on_the_bound_and_rounding_noise_are_accepted():
    table = {"a": {"KendallTau": 1.0 + 4.4e-16}, "b": {"KendallTau": -1.0}}  # 2 ulps over the bound
    res = rank_table(table, method="spotis")
    assert res.scores["a"] == pytest.approx(0.0, abs=1e-12) and res.scores["b"] == pytest.approx(1.0)


def test_ratio_metrics_are_scored_on_the_log_scale():
    table = {"a": {"GMB": 1.5}, "b": {"GMB": 0.5}}
    res = rank_table(table, method="spotis", spotis_bounds={"GMB": (0.25, 4.0)})
    span = np.log(4.0) - np.log(0.25)
    assert res.scores["a"] == pytest.approx(np.log(1.5) / span)
    assert res.scores["b"] == pytest.approx(np.log(2.0) / span)
    with pytest.raises(ValueError, match="above 0"):
        rank_table(table, method="spotis", spotis_bounds={"GMB": (0.0, 4.0)})


def test_dominator_is_first_under_spotis():
    rng = np.random.default_rng(1)
    for _ in range(20):
        base = rng.uniform(1, 5, size=(3, 3))
        base[0] = base[1:].min(axis=0) * rng.uniform(0.2, 0.9, 3)
        table = {f"c{i}": {f"m{j}": base[i, j] for j in range(3)} for i in range(3)}
        res = rank_table(table, method="spotis", ideals={f"m{j}": 0.0 for j in range(3)},
                         spotis_bounds={f"m{j}": (0.0, 6.0) for j in range(3)})
        assert res.dominance["dominator"] == "c0" and res.ranks["c0"] == 1


# ------------------------------------------------------------------------------- rank()

def _series():
    rng = np.random.default_rng(2)
    obs = np.sin(np.arange(80) / 7.0) + 2
    cands = {"a": obs + rng.normal(0, 0.1, 80), "b": obs + rng.normal(0, 0.4, 80), "c": obs * 0.8 + 0.3}
    return obs, cands


def test_rank_with_spotis_and_resampling():
    obs, cands = _series()
    bounds = {"MAE": (0.0, 3.0), "RMSE": (0.0, 3.0), "MB": (-3.0, 3.0)}
    res = rank(cands, obs, ["MAE", "RMSE", "MB", "R"], method="spotis", spotis_bounds=bounds, stability=True,
               n_resamples=30, blocks=8, seed=0)
    assert res.order[0] == "a" and res.resampling["n_ranked"] == 30
    assert res.method_details["bounds_from_registry"] == ("R",)
    assert res.method_ranks["spotis"] == dict(res.ranks)


def test_rank_resample_outside_the_bound_follows_nan_policy():
    obs, cands = _series()
    # The full-sample MAE of candidate b is inside the bound, but some resamples push it above.
    base = rank(cands, obs, ["MAE"], method="spotis", spotis_bounds={"MAE": (0.0, 100.0)})
    mae_b = base.raw["b"]["MAE"]
    tight = {"MAE": (0.0, mae_b * 1.0001)}
    res = rank(cands, obs, ["MAE", "RMSE"], method="spotis",
               spotis_bounds={**tight, "RMSE": (0.0, 100.0)}, n_resamples=200, seed=1)
    assert res.resampling["n_with_undefined"] > 0
    with pytest.raises(ValueError, match="Resample .*outside the SPOTIS bounds"):
        rank(cands, obs, ["MAE", "RMSE"], method="spotis", nan_policy="raise",
             spotis_bounds={**tight, "RMSE": (0.0, 100.0)}, n_resamples=200, seed=1)


def test_paper_section_v_expected_solution_point_inside_the_bounds():
    # Section V: the car problem again, scored against the expected point (15300, 4, 115, 50, 900) that lies
    # inside the bounds. The same formula (Eq. 3) gives the paper's distances.
    S = [[15000, 4.3, 99, 42, 737], [15290, 5.0, 116, 42, 892], [15350, 5.0, 114, 45, 952],
         [15490, 5.3, 123, 45, 1120]]
    bounds = {"C1": (14000, 16000), "C2": (3, 8), "C3": (80, 140), "C4": (35, 60), "C5": (650, 1300)}
    esp = dict(zip(bounds, [15300, 4, 115, 50, 900]))
    weights = dict(zip(bounds, [0.2941, 0.2353, 0.2353, 0.0588, 0.1765]))
    res = rank_table(_table(S, ["A1", "A2", "A3", "A4"]), metrics=list(bounds), method="spotis", ideals=esp,
                     weights=weights, spotis_bounds=bounds)
    assert res.scores == pytest.approx({"A1": 0.1841, "A2": 0.0734, "A3": 0.0842, "A4": 0.1920}, abs=6e-5)
    assert res.order == ("A2", "A3", "A1", "A4")
    assert res.method_details["distances"]["A1"]["C1"] == pytest.approx(0.15)


@pytest.mark.parametrize("seed", range(20))
def test_tie_status_of_two_candidates_depends_on_their_own_scores_only(seed):
    rng = np.random.default_rng(100 + seed)
    ideals, bounds = {"m": 0.0}, {"m": (0.0, 10.0)}
    a = rng.uniform(1, 9)
    for gap in (0.0, 3e-13, 1e-12, 4e-12, 1e-9):
        b = a + gap
        pair = lambda *vals: {f"c{i}": {"m": float(v)} for i, v in enumerate(vals)}
        two = rank_table(pair(a, b), method="spotis", ideals=ideals, spotis_bounds=bounds)
        for third in (0.0, 10.0, a, rng.uniform(0, 10)):
            three = rank_table(pair(a, b, third), method="spotis", ideals=ideals, spotis_bounds=bounds)
            assert (three.ranks["c0"] == three.ranks["c1"]) == (two.ranks["c0"] == two.ranks["c1"])
            assert (three.ranks["c0"] < three.ranks["c1"]) == (two.ranks["c0"] < two.ranks["c1"])


def test_bound_tolerance_is_four_epsilons_of_the_larger_bound():
    eps = float(np.finfo(float).eps)
    ok = {"a": {"MB": 5.0 + 3 * eps * 5.0}, "b": {"MB": 1.0}}
    rank_table(ok, method="spotis", ideals={"MB": 0.0}, spotis_bounds={"MB": (-5.0, 5.0)})
    bad = {"a": {"MB": 5.0 + 1e-9}, "b": {"MB": 1.0}}
    with pytest.raises(ValueError, match="exceeds the bound"):
        rank_table(bad, method="spotis", ideals={"MB": 0.0}, spotis_bounds={"MB": (-5.0, 5.0)})


def test_the_note_on_method_agreement_counts_the_methods_that_were_compared():
    bounded = {"A": {"KendallTau": 0.9, "BM": 0.8}, "B": {"KendallTau": 0.5, "BM": 0.9}, "C": {"KendallTau": 0.3, "BM": 0.2}}
    unbounded = {c: {**row, "RMSE": x} for (c, row), x in zip(bounded.items(), (1.0, 2.0, 3.0))}
    for scores, number, word in ((bounded, 8, "eight"), (unbounded, 7, "seven")):
        agreement = rank_table(scores, stability=True, n_draws=10, seed=0).stability["method_agreement"]
        assert len(agreement["first_by_method"]) == number
        assert agreement["note"].startswith(f"The {word} methods are related")
