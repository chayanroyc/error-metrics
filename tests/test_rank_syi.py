"""Tests for method="syi" in rank and rank_table (synthesis index, Chou et al. 2014, Eq. 18)."""

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricWarning, rank, rank_table

# Distances from perfect equal the values here: MAE [1, 2, 4], RMSE [2, 2.5, 3]. MB is 0 for every candidate.
TABLE = {
    "a": {"MAE": 1.0, "RMSE": 2.0, "MB": 0.0},
    "b": {"MAE": 2.0, "RMSE": 2.5, "MB": 0.0},
    "c": {"MAE": 4.0, "RMSE": 3.0, "MB": 0.0},
}


def test_hand_computed_scores_with_a_constant_metric():
    # Scaled MAE [0, 1/3, 1], scaled RMSE [0, 1/2, 1], scaled MB [0, 0, 0] (counts with weight 1/3).
    res = rank_table(TABLE, method="syi")
    assert res.scores["a"] == pytest.approx(0.0, abs=1e-15)
    assert res.scores["b"] == pytest.approx((1 / 3 + 1 / 2 + 0) / 3, rel=1e-12)
    assert res.scores["c"] == pytest.approx(2 / 3, rel=1e-12)
    assert res.order == ("a", "b", "c")
    assert res.higher_is_better is False
    assert res.normalization is None and res.p is None
    assert any("same distance for every candidate scores 0" in n for n in res.notes)
    assert any("'MB' was dropped" in n for n in res.notes)


def test_scores_without_a_constant_metric_and_with_weights():
    res = rank_table(TABLE, metrics=["MAE", "RMSE"], method="syi")
    assert res.scores["b"] == pytest.approx((1 / 3 + 1 / 2) / 2, rel=1e-12)
    weighted = rank_table(TABLE, metrics=["MAE", "RMSE"], method="syi", weights={"MAE": 3, "RMSE": 1})
    assert weighted.scores["b"] == pytest.approx(0.75 * (1 / 3) + 0.25 * (1 / 2), rel=1e-12)
    assert not any("scores 0 for all candidates" in n for n in res.notes)


def test_distance_from_a_nonzero_ideal():
    # R has ideal 1: distances 0.1, 0.2, 0.5 scale to 0, 0.25, 1.
    table = {"x": {"R": 0.9, "MAE": 1.0}, "y": {"R": 0.8, "MAE": 1.0}, "z": {"R": 0.5, "MAE": 2.0}}
    res = rank_table(table, method="syi")
    assert res.scores["x"] == pytest.approx(0.0, abs=1e-15)
    assert res.scores["y"] == pytest.approx((0.25 + 0.0) / 2, rel=1e-12)
    assert res.scores["z"] == pytest.approx((1.0 + 1.0) / 2, rel=1e-12)


def test_same_order_as_distance_to_perfect_p1_minmax():
    rng = np.random.default_rng(5)
    table = {f"m{i}": {"MAE": float(rng.uniform(1, 5)), "RMSE": float(rng.uniform(1, 5)),
                       "MB": float(rng.normal())} for i in range(6)}
    syi = rank_table(table, method="syi")
    dtp = rank_table(table, method="distance_to_perfect", normalization="minmax", p=1.0)
    assert syi.order == dtp.order
    for c in table:
        assert syi.scores[c] == pytest.approx(dtp.scores[c], rel=1e-12)


def test_ratio_with_cheng_ri():
    # RI of Cheng et al. (2014) is the mean of (max - x) / (max - min), which is 1 - SyI.
    res = rank_table(TABLE, metrics=["MAE", "RMSE"], method="syi")
    mae, rmse = np.array([1.0, 2.0, 4.0]), np.array([2.0, 2.5, 3.0])
    ri = ((mae.max() - mae) / (mae.max() - mae.min()) + (rmse.max() - rmse) / (rmse.max() - rmse.min())) / 2
    for c, value in zip("abc", ri):
        assert res.scores[c] == pytest.approx(1 - value, rel=1e-12)


def test_method_ranks_grid_and_stability_include_syi():
    res = rank_table(TABLE, method="syi", stability=True, seed=0)
    assert set(res.method_ranks) == {"mean_rank", "topsis", "topsis_kuo", "distance_to_perfect", "syi", "vikor", "promethee"}
    assert res.method_ranks["syi"] == dict(res.ranks)
    assert res.rank_grid().columns[-7:] == ("PROMETHEE II", "mean rank", "TOPSIS", "TOPSIS (Kuo)", "distance to perfect", "SyI", "VIKOR")
    agreement = res.stability["method_agreement"]
    assert set(agreement["first_by_method"]) == {"mean_rank", "topsis", "topsis_kuo", "distance_to_perfect", "syi", "vikor", "promethee"}
    assert "syi vs mean_rank" not in agreement["spearman"] and "mean_rank vs syi" in agreement["spearman"]


@pytest.mark.parametrize("method", ["mean_rank", "topsis", "distance_to_perfect"])
def test_every_method_carries_the_syi_column(method):
    res = rank_table(TABLE, method=method, stability=True, seed=0)
    assert set(res.method_ranks) == {"mean_rank", "topsis", "topsis_kuo", "distance_to_perfect", "syi", "vikor", "promethee"}
    assert res.method_ranks["syi"] == dict(rank_table(TABLE, method="syi").ranks)
    assert res.rank_grid().columns[-7:] == ("PROMETHEE II", "mean rank", "TOPSIS", "TOPSIS (Kuo)", "distance to perfect", "SyI", "VIKOR")
    assert set(res.stability["method_agreement"]["first_by_method"]) == set(res.method_ranks)
    assert "SyI" in repr(res)


def test_normalization_and_p_are_ignored():
    base = rank_table(TABLE, method="syi")
    other = rank_table(TABLE, method="syi", normalization="max", p=np.inf)
    assert other.scores == base.scores


def test_unknown_method_message_lists_syi():
    with pytest.raises(ValueError, match="'syi'"):
        rank_table(TABLE, method="sy")


def test_rank_with_syi_scores_candidates():
    rng = np.random.default_rng(1)
    obs = rng.normal(10, 2, 80)
    cands = {"good": obs + rng.normal(0, 0.3, 80), "mid": obs + rng.normal(0, 1.0, 80),
             "bad": obs + rng.normal(0.5, 2.0, 80)}
    res = rank(cands, obs, ["MAE", "RMSE", "R"], method="syi")
    assert res.order == ("good", "mid", "bad")
    assert res.scores["good"] == pytest.approx(0.0, abs=1e-12)
    assert res.scores["bad"] == pytest.approx(1.0, rel=1e-12)


def test_nan_candidate_is_dropped_before_scaling():
    table = dict(TABLE)
    table["d"] = {"MAE": float("nan"), "RMSE": 1.0, "MB": 0.0}
    with pytest.warns(MetricWarning):
        res = rank_table(table, method="syi")
    assert "d" not in res.scores
    assert res.scores["c"] == pytest.approx(2 / 3, rel=1e-12)
