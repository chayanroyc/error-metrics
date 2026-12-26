"""rank(..., groups=, summary=): the scores of every group, their summary, and the ranking of the summarised scores.

The reference for the values is ``rank_table`` on a table built by hand from ``grouped_metrics`` summaries, and
independent formulas (exp of the mean of ln, np.sum, scipy.stats.trim_mean). ``groups=None`` is checked against a
snapshot taken before ``groups`` existed.
"""
import json
import os
import warnings

import numpy as np
import pytest
from scipy import stats

import error_metrics.grouped as grouped_module
import error_metrics.ranking as ranking_module
from error_metrics import ErrorMetrics, MetricWarning, grouped_metrics, rank, rank_table
from error_metrics._perpoint import cut_per_point
from error_metrics._resample import _make_sampler, _resampling_rng
from _rank_snapshot import cases as snapshot_cases

HERE = os.path.dirname(os.path.abspath(__file__))
PLAIN = ["MAE", "RMSE", "MB", "R"]


def _data(n_groups=14, width=9, seed=0):
    rng = np.random.default_rng(seed)
    obs = rng.gamma(4.0, 2.0, (n_groups, width)) + 1
    cands = {"A": obs * rng.uniform(0.95, 1.05, (n_groups, 1)) + rng.normal(0, 0.6, (n_groups, width)),
             "B": obs * rng.uniform(0.8, 1.3, (n_groups, 1)) + rng.normal(0, 0.9, (n_groups, width)),
             "C": obs * rng.uniform(0.6, 1.6, (n_groups, 1)) + rng.normal(0, 1.5, (n_groups, width)) + 1}
    return cands, obs


def _quiet(func, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return func(*args, **kwargs)


def _table(cands, obs, metrics, groups, summary, **kwargs):
    """The scores table that rank must reproduce: the summary of every metric of every candidate by grouped_metrics."""
    params = kwargs.pop("params", None) or {}
    return {c: {m: _quiet(grouped_metrics, p, obs, [m], groups, summary, params={k: v for k, v in params.items() if k == m},
                          **kwargs)[m] for m in metrics}
            for c, p in cands.items()}


def _raw(result):
    return {c: dict(v) for c, v in result.raw.items()}


# ---- groups=None is unchanged ----------------------------------------------------------------------

def _assert_same(now, golden, where):
    """Text, whole numbers and structure exactly, floats to a relative 1e-9."""
    if isinstance(golden, dict):
        assert isinstance(now, dict) and now.keys() == golden.keys(), where
        for key in golden:
            _assert_same(now[key], golden[key], f"{where}/{key}")
    elif isinstance(golden, list):
        assert isinstance(now, list) and len(now) == len(golden), where
        for i, (x, y) in enumerate(zip(now, golden)):
            _assert_same(x, y, f"{where}[{i}]")
    elif isinstance(golden, float):
        assert now == pytest.approx(golden, rel=1e-9, abs=1e-12, nan_ok=True), where
    else:
        assert now == golden and type(now) is type(golden), where


def test_groups_none_gives_the_same_results_as_before_groups_existed():
    with open(os.path.join(HERE, "rank_groups_none_golden.json")) as handle:
        golden = json.load(handle)
    now = snapshot_cases(rank)
    assert now.keys() == golden.keys()
    for key in golden:
        _assert_same(now[key], golden[key], key)


def test_groups_none_equals_rank_table_of_the_metrics_on_the_kept_pairs():
    rng = np.random.default_rng(41)
    obs = rng.gamma(4.0, 2.0, 80) + 1
    cands = {"A": obs + rng.normal(0, 1, 80), "B": obs * 1.1 + rng.normal(0, 0.5, 80)}
    cands["A"][5] = np.nan
    obs[9] = np.nan
    keep = np.isfinite(obs) & np.isfinite(cands["A"]) & np.isfinite(cands["B"])
    metrics = ["MAE", "RMSE", "MB", "R"]
    table = {c: dict(ErrorMetrics(p[keep], obs[keep]).get_metrics(metrics)) for c, p in cands.items()}
    result = _quiet(rank, cands, obs, metrics)
    expected = rank_table(table, metrics=metrics)
    assert _raw(result) == _raw(expected) and dict(result.scores) == dict(expected.scores)


def test_summary_needs_groups():
    cands, obs = _data()
    for summary in ("mean", "median", ("quantile", 0.9)):
        with pytest.raises(ValueError, match="summary needs groups"):
            rank(cands, obs, PLAIN, summary=summary)


# ---- rank on groups equals rank_table on the grouped_metrics summaries -----------------------------

SUMMARIES = ["mean", "median", ("quantile", 0.9), ("quantile", 0.0), "worst", "best", ("trimmed_mean", 0.15),
             ("trimmed_mean", 0.0), ("share_within", 1.5), "rms"]


@pytest.mark.parametrize("summary", SUMMARIES)
@pytest.mark.parametrize("method", ["promethee", "mean_rank", "topsis"])
def test_rank_with_groups_equals_rank_table_of_the_grouped_summaries(summary, method):
    cands, obs = _data(15, 9, seed=3)
    metrics = ["MAE", "RMSE", "MB"] if summary == "rms" else PLAIN
    ideals = {m: 1.0 for m in metrics} if isinstance(summary, tuple) and summary[0] == "share_within" else None
    result = _quiet(rank, cands, obs, metrics, method=method, groups="rows", summary=summary)
    expected = rank_table(_table(cands, obs, metrics, "rows", summary), metrics=metrics, method=method, ideals=ideals)
    assert _raw(result) == _raw(expected)
    assert dict(result.scores) == dict(expected.scores)
    assert result.order == expected.order
    assert dict(result.distances["A"]) == dict(expected.distances["A"])


def test_default_summary_with_groups_is_the_mean():
    cands, obs = _data()
    assert _raw(_quiet(rank, cands, obs, PLAIN, groups="rows")) == _raw(
        _quiet(rank, cands, obs, PLAIN, groups="rows", summary="mean"))


def test_group_labels_in_any_input_kind_give_the_same_ranking_as_rows():
    cands, obs = _data(12, 6, seed=4)
    metrics = ["MAE", "RMSE", "MB"]
    base = _raw(_quiet(rank, cands, obs, metrics, groups="rows", summary=("quantile", 0.75)))
    labels = np.repeat(np.arange(12), 6)
    flat = {c: p.ravel() for c, p in cands.items()}
    assert _raw(_quiet(rank, flat, obs.ravel(), metrics, groups=labels, summary=("quantile", 0.75))) == base
    assert _raw(_quiet(rank, cands, obs, metrics, groups=labels.reshape(12, 6), summary=("quantile", 0.75))) == base
    strings = np.array([f"g{int(i):02d}" for i in labels])
    assert _raw(_quiet(rank, flat, obs.ravel(), metrics, groups=strings, summary=("quantile", 0.75))) == base
    # shuffled rows (the order of the pairs inside a group is kept, so no time-order metric is affected here)
    perm = np.random.default_rng(1).permutation(obs.size)
    shuffled = {c: p[perm] for c, p in flat.items()}
    got = _raw(_quiet(rank, shuffled, obs.ravel()[perm], metrics, groups=labels[perm], summary=("quantile", 0.75)))
    for c in base:
        for m in metrics:
            assert got[c][m] == pytest.approx(base[c][m], rel=1e-12)


def test_pandas_labels_with_the_index_of_the_data_are_accepted_and_a_mismatch_is_refused():
    pd = pytest.importorskip("pandas")
    cands, obs = _data(12, 6, seed=4)
    metrics = ["MAE", "RMSE", "MB"]
    base = _raw(_quiet(rank, cands, obs, metrics, groups="rows", summary=("quantile", 0.75)))
    labels = np.repeat(np.arange(12), 6)
    index = pd.Index(np.arange(obs.size) + 100)
    series = {c: pd.Series(p.ravel(), index=index) for c, p in cands.items()}
    y = pd.Series(obs.ravel(), index=index)
    aligned = pd.Series(labels, index=index)
    assert _raw(_quiet(rank, series, y, metrics, groups=aligned, summary=("quantile", 0.75))) == base
    reversed_labels = aligned[::-1]                      # same labels, index in the other order
    with pytest.raises(ValueError, match="indexes of the observations and groups differ"):
        rank(series, y, metrics, groups=reversed_labels)
    with pytest.raises(ValueError, match="indexes of the observations and groups differ"):
        grouped_metrics(series["A"], y, ["MAE"], reversed_labels)
    result = _quiet(grouped_metrics, series["A"], y, ["MAE"], aligned)
    assert result.group_labels.tolist() == list(range(12))
    # labels without an index, or data without one, pair by position as before
    assert _raw(_quiet(rank, series, y, metrics, groups=labels, summary=("quantile", 0.75))) == base
    assert _raw(_quiet(rank, {c: p.ravel() for c, p in cands.items()}, obs.ravel(), metrics, groups=reversed_labels[::-1],
                       summary=("quantile", 0.75))) == base


def test_xarray_input():
    xr = pytest.importorskip("xarray")
    cands, obs = _data(10, 6, seed=2)
    dims = ("g", "t")
    xc = {c: xr.DataArray(p, dims=dims) for c, p in cands.items()}
    base = _raw(_quiet(rank, cands, obs, ["MAE", "RMSE"], groups="rows"))
    assert _raw(_quiet(rank, xc, xr.DataArray(obs, dims=dims), ["MAE", "RMSE"], groups="rows")) == base


def test_tuple_metric_by_name_and_by_component():
    cands, obs = _data(12, 12, seed=5)
    metrics = ["KGE", "KGE[1]", "MAE"]
    result = _quiet(rank, cands, obs, metrics, groups="rows", summary="median")
    expected = rank_table(_table(cands, obs, ["KGE", "KGE[1]", "MAE"], "rows", "median"), metrics=metrics)
    assert _raw(result) == _raw(expected)


# ---- pairs removed, groups dropped ------------------------------------------------------------------

def test_pairs_removed_for_every_candidate_and_empty_groups_dropped():
    cands, obs = _data(14, 8, seed=6)
    cands["B"][2, 3] = np.nan                  # removes the pair for every candidate
    obs[5, 0] = np.inf
    cands["C"][7, :] = np.nan                  # group 7 loses every pair
    obs[9, :4] = np.nan
    cands["A"][9, 4:] = np.nan                 # group 9 loses every pair
    metrics = ["MAE", "RMSE", "MB"]
    with pytest.warns(MetricWarning, match=r"2 of 14 groups have no pair left"):
        result = rank(cands, obs, metrics, groups="rows", summary=("quantile", 0.8))
    joint = np.isfinite(obs) & np.all([np.isfinite(p) for p in cands.values()], axis=0)
    hand_c = {c: np.where(joint, p, np.nan) for c, p in cands.items()}
    hand_o = np.where(joint, obs, np.nan)
    expected = rank_table(_table(hand_c, hand_o, metrics, "rows", ("quantile", 0.8)), metrics=metrics)
    assert _raw(result) == _raw(expected)
    assert any("2 of 14 groups had no pair left" in note for note in result.notes)
    assert any("12 groups" in note for note in result.notes)


def test_zero_weight_pairs_are_removed_and_the_group_weight_is_the_mean_point_weight():
    cands, obs = _data(12, 8, seed=7)
    rng = np.random.default_rng(8)
    w = rng.uniform(0.5, 3.0, obs.shape)
    w[3, :] = 0.0                              # group 3 has no pair left
    w[6, :5] = 0.0
    metrics = ["MAE", "RMSE", "MB"]
    with pytest.warns(MetricWarning, match=r"1 of 12 groups have no pair left"):
        result = rank(cands, obs, metrics, groups="rows", summary="mean", point_weights=w)
    expected = rank_table(_table(cands, obs, metrics, "rows", "mean", point_weights=w), metrics=metrics)
    assert _raw(result) == _raw(expected)
    # by hand: the group weight is the mean point weight of the kept pairs, the metric uses the point weights
    keep = [g for g in range(12) if g != 3]
    for c, p in cands.items():
        scores, gw = [], []
        for g in keep:
            k = w[g] > 0
            scores.append(np.average(np.abs(p[g][k] - obs[g][k]), weights=w[g][k]))
            gw.append(w[g][k].mean())
        assert result.raw[c]["MAE"] == pytest.approx(np.average(scores, weights=gw), rel=1e-12)


def test_equal_point_weights_equal_no_weights():
    cands, obs = _data(12, 8, seed=9)
    metrics = ["MAE", "RMSE", "MB", "R"]
    plain = _quiet(rank, cands, obs, metrics, groups="rows", summary=("quantile", 0.7), n_resamples=30, seed=1)
    flat = _quiet(rank, cands, obs, metrics, groups="rows", summary=("quantile", 0.7), n_resamples=30, seed=1,
                  point_weights=np.full(obs.shape, 2.5))
    assert _raw(plain) == _raw(flat)
    assert dict(plain.scores) == dict(flat.scores)
    assert (plain.resampling["ranks"] == flat.resampling["ranks"]).all()


def test_a_metric_without_a_weighted_form_is_refused_for_unequal_weights_only():
    cands, obs = _data(12, 8, seed=10)
    from error_metrics.core import _spec
    from _weights_helpers import refused_metrics
    name = next(m for m in refused_metrics() if _spec(m).ideal is not None and not isinstance(_spec(m).ideal, tuple))
    w = np.random.default_rng(0).uniform(1, 2, obs.shape)
    with pytest.raises(ValueError, match="weight"):
        _quiet(rank, cands, obs, [name, "MAE"], groups="rows", point_weights=w)
    _quiet(rank, cands, obs, [name, "MAE"], groups="rows", point_weights=np.full(obs.shape, 3.0))


# ---- refusals ------------------------------------------------------------------------------------

@pytest.mark.parametrize("summary, reason", [
    ("min", "do not pick the worst group"),
    ("max", "do not pick the worst group"),
    ("std", "would get a spread of 0 and rank as perfect"),
    ("iqr", "would get a spread of 0 and rank as perfect"),
    (("quantile_range", 0.1, 0.9), "would get a spread of 0 and rank as perfect"),
])
def test_summaries_that_cannot_rank_are_refused_with_the_reason(summary, reason):
    cands, obs = _data()
    with pytest.raises(ValueError, match=reason):
        rank(cands, obs, PLAIN, groups="rows", summary=summary)


@pytest.mark.parametrize("summary", ["geometric", ("quantile", 2), ("quantile",), ("trimmed_mean", 0.5), 3, ("share_within", -1)])
def test_bad_summary_specs_are_refused(summary):
    cands, obs = _data()
    with pytest.raises(ValueError):
        rank(cands, obs, PLAIN, groups="rows", summary=summary)


def test_bad_groups_are_refused():
    cands, obs = _data()
    with pytest.raises(ValueError, match="rows"):
        rank(cands, obs, PLAIN, groups="columns")
    with pytest.raises(ValueError, match="2-D"):
        rank({c: p.ravel() for c, p in cands.items()}, obs.ravel(), PLAIN, groups="rows")
    with pytest.raises(ValueError, match="NaN"):
        rank(cands, obs, PLAIN, groups=np.where(np.arange(obs.size) == 3, np.nan, 1.0).reshape(obs.shape))
    with pytest.raises(ValueError):
        rank(cands, obs, PLAIN, groups=np.arange(5))
    with pytest.raises(ValueError):
        rank(cands, obs, PLAIN, groups=3)


def test_integer_blocks_are_refused_with_groups_even_without_resampling():
    cands, obs = _data()
    with pytest.raises(ValueError, match="block length"):
        rank(cands, obs, PLAIN, groups="rows", blocks=4)


def test_a_metric_that_is_unknown_or_cannot_be_ranked_is_refused_as_before():
    cands, obs = _data()
    with pytest.raises(ValueError, match="no fixed perfect value"):
        rank(cands, obs, ["MAE", "STD"], groups="rows")
    with pytest.raises(ValueError, match="not a library metric"):
        rank(cands, obs, ["MAE", "NOPE"], groups="rows")
    with pytest.raises(ValueError, match="Name one component"):
        rank(cands, obs, ["MAE", "SMAdecomposition"], groups="rows")


# ---- the ideal of the summarised score -----------------------------------------------------------

def test_rms_keeps_a_perfect_value_of_0_and_asks_for_ideals_otherwise():
    cands, obs = _data(12, 9, seed=11)
    result = _quiet(rank, cands, obs, ["MAE", "RMSE", "MB"], groups="rows", summary="rms")
    for c, p in cands.items():
        v = np.abs(p - obs).mean(axis=1)
        assert result.raw[c]["MAE"] == pytest.approx(np.sqrt(np.mean(v ** 2)), rel=1e-12)
    with pytest.raises(ValueError, match="rms.*R.*ideals"):
        rank(cands, obs, ["MAE", "R"], groups="rows", summary="rms")
    both = _quiet(rank, cands, obs, ["MAE", "R"], groups="rows", summary="rms", ideals={"R": 1.0})
    for c, p in cands.items():
        r = np.array([ErrorMetrics(p[g], obs[g]).get_metrics(["R"])["R"] for g in range(12)])
        assert both.raw[c]["R"] == pytest.approx(np.sqrt(np.mean(r ** 2)), rel=1e-12)
        assert both.distances[c]["R"] == pytest.approx(abs(both.raw[c]["R"] - 1.0), rel=1e-12)
    ratio = _quiet(rank, cands, obs, ["MAE", "GMB"], groups="rows", summary="rms", ideals={"GMB": 1.0})
    assert ratio.distances["A"]["GMB"] == pytest.approx(abs(ratio.raw["A"]["GMB"] - 1.0), rel=1e-12)
    with pytest.raises(ValueError, match="GMB"):
        rank(cands, obs, ["MAE", "GMB"], groups="rows", summary="rms")


def test_a_summary_function_needs_ideals_for_every_metric():
    cands, obs = _data(12, 9, seed=12)

    def top_two_mean(values, weights):
        return float(np.sort(values)[-2:].mean())

    with pytest.raises(ValueError, match="ideals.*MB"):
        rank(cands, obs, ["MAE", "MB"], groups="rows", summary=top_two_mean, ideals={"MAE": 0.0})
    result = _quiet(rank, cands, obs, ["MAE", "MB"], groups="rows", summary=top_two_mean, ideals={"MAE": 0.0, "MB": 0.0})
    for c, p in cands.items():
        mae = np.abs(p - obs).mean(axis=1)
        assert result.raw[c]["MAE"] == pytest.approx(np.sort(mae)[-2:].mean(), rel=1e-12)
        assert result.distances[c]["MAE"] == result.raw[c]["MAE"]
    seen = []

    def spy(values, weights):
        seen.append((values.copy(), weights.copy()))
        return float(values.mean())

    _quiet(rank, cands, obs, ["MAE"], groups="rows", summary=spy, ideals={"MAE": 0.0})
    assert len(seen) == 3 and all(abs(w.sum() - 1.0) < 1e-12 and w.size == 12 for _, w in seen)


def test_share_within_has_the_ideal_1_and_a_larger_share_ranks_better():
    cands, obs = _data(16, 9, seed=13)
    result = _quiet(rank, cands, obs, ["MAE", "MB"], groups="rows", summary=("share_within", 1.0))
    for c, p in cands.items():
        for m in ("MAE", "MB"):
            per_group = _quiet(grouped_metrics, p, obs, [m], "rows").per_group[m]
            share = float((np.abs(per_group) <= 1.0).mean())
            assert result.raw[c][m] == share
            assert result.distances[c][m] == pytest.approx(abs(share - 1.0))
    # candidate "good" is within the tolerance in every group, "bad" in none: the larger share ranks first
    good = {"good": obs + 0.1, "bad": obs + 50.0}
    ranked = _quiet(rank, good, obs, ["MAE", "MB"], groups="rows", summary=("share_within", 1.0))
    assert ranked.order == ("good", "bad") and ranked.raw["good"]["MAE"] == 1.0 and ranked.raw["bad"]["MAE"] == 0.0
    assert any("share" in note for note in ranked.notes)


def test_share_within_uses_the_bounds_of_a_share_for_spotis_not_the_range_of_the_metric():
    cands, obs = _data(16, 9, seed=13)
    metrics = ["R", "MAE"]
    result = _quiet(rank, cands, obs, metrics, groups="rows", summary=("share_within", 0.5), method="spotis")
    assert dict(result.method_details["bounds"]) == {"R": (0.0, 1.0), "MAE": (0.0, 1.0)}
    assert result.method_details["bounds_from_registry"] == ()
    assert "spotis" in result.method_ranks
    again = _quiet(rank, cands, obs, metrics, groups="rows", summary=("share_within", 0.5), method="spotis",
                   spotis_bounds={"R": (0.0, 2.0)})
    assert dict(again.method_details["bounds"]) == {"R": (0.0, 2.0), "MAE": (0.0, 1.0)}
    # without groups the registry range of R still applies
    plain = _quiet(rank, cands, obs, metrics, method="spotis", spotis_bounds={"MAE": (0.0, 50.0)})
    assert dict(plain.method_details["bounds"])["R"] == (-1.0, 1.0)


def test_share_within_refusals():
    cands, obs = _data()
    with pytest.raises(ValueError, match="ideals cannot be used"):
        rank(cands, obs, ["MAE"], groups="rows", summary=("share_within", 1.0), ideals={"MAE": 0.0})
    with pytest.raises(ValueError, match="perfect value, and MEAN"):
        rank(cands, obs, ["MAE", "MEAN[0]"], groups="rows", summary=("share_within", 1.0))
    with pytest.raises(ValueError, match="GMB is a ratio"):
        rank(cands, obs, ["MAE", "GMB"], groups="rows", summary=("share_within", 0.5))


def test_share_within_on_a_ratio_metric_counts_a_factor():
    cands, obs = _data(16, 9, seed=14)
    result = _quiet(rank, cands, obs, ["GMB", "MAE"], groups="rows", summary=("share_within", 1.1))
    expected = rank_table(_table(cands, obs, ["GMB", "MAE"], "rows", ("share_within", 1.1)), metrics=["GMB", "MAE"],
                          ideals={"GMB": 1.0, "MAE": 1.0})
    assert _raw(result) == _raw(expected)
    assert not any("geometric" in note for note in result.notes)


def test_worst_and_best_use_a_perfect_value_given_in_ideals():
    cands, obs = _data(12, 9, seed=15)
    result = _quiet(rank, cands, obs, ["MEAN[1]"], groups="rows", summary="worst", ideals={"MEAN[1]": 8.0})
    best = _quiet(rank, cands, obs, ["MEAN[1]"], groups="rows", summary="best", ideals={"MEAN[1]": 8.0})
    for c, p in cands.items():
        v = p.mean(axis=1)
        # Bottleneck and NumPy can each round the mean of a group one step to opposite sides of the exact value.
        worst, nearest = v[np.argmax(np.abs(v - 8.0))], v[np.argmin(np.abs(v - 8.0))]
        assert abs(result.raw[c]["MEAN[1]"] - worst) <= 2 * np.spacing(worst)
        assert abs(best.raw[c]["MEAN[1]"] - nearest) <= 2 * np.spacing(nearest)
        assert result.distances[c]["MEAN[1]"] == pytest.approx(np.abs(v - 8.0).max())
    with pytest.raises(ValueError, match="no fixed perfect value"):
        rank(cands, obs, ["MEAN[1]"], groups="rows", summary="worst")


# ---- ratio metrics: the geometric mean ------------------------------------------------------------

def test_the_mean_of_a_ratio_metric_is_the_geometric_mean_and_a_note_says_so():
    cands, obs = _data(14, 9, seed=16)
    result = _quiet(rank, cands, obs, ["GMB", "MAE"], groups="rows", summary="mean")
    for c, p in cands.items():
        gmb = _quiet(grouped_metrics, p, obs, ["GMB"], "rows").per_group["GMB"]
        assert result.raw[c]["GMB"] == pytest.approx(np.exp(np.mean(np.log(gmb))), rel=1e-12)
        mae = _quiet(grouped_metrics, p, obs, ["MAE"], "rows").per_group["MAE"]
        assert result.raw[c]["MAE"] == pytest.approx(np.mean(mae), rel=1e-12)  # not a ratio: arithmetic
    notes = [n for n in result.notes if "geometric mean" in n]
    assert len(notes) == 1 and "GMB" in notes[0] and "MAE" not in notes[0]
    # grouped_metrics itself keeps the arithmetic mean
    arithmetic = _quiet(grouped_metrics, cands["A"], obs, ["GMB"], "rows")["GMB"]
    assert arithmetic != result.raw["A"]["GMB"]


def test_the_trimmed_mean_of_a_ratio_metric_is_taken_on_ln_and_the_weighted_mean_uses_group_weights():
    cands, obs = _data(20, 9, seed=17)
    result = _quiet(rank, cands, obs, ["GMB"], groups="rows", summary=("trimmed_mean", 0.1), method="mean_rank")
    for c, p in cands.items():
        gmb = _quiet(grouped_metrics, p, obs, ["GMB"], "rows").per_group["GMB"]
        assert result.raw[c]["GMB"] == pytest.approx(np.exp(stats.trim_mean(np.log(gmb), 0.1)), rel=1e-12)
    assert any("geometric mean" in n and "trimmed" in n for n in result.notes)
    w = np.random.default_rng(3).uniform(0.5, 3.0, obs.shape)
    weighted = _quiet(rank, cands, obs, ["GMB"], groups="rows", summary="mean", point_weights=w)
    gw = w.mean(axis=1)
    for c, p in cands.items():
        gmb = np.array([ErrorMetrics(p[g], obs[g], w[g]).get_metrics(["GMB"])["GMB"] for g in range(20)])
        assert weighted.raw[c]["GMB"] == pytest.approx(np.exp(np.sum(gw * np.log(gmb)) / gw.sum()), rel=1e-12)


def test_median_and_other_summaries_of_a_ratio_metric_are_not_geometric():
    cands, obs = _data(14, 9, seed=18)
    for summary in ("median", ("quantile", 0.3), "worst"):
        result = _quiet(rank, cands, obs, ["GMB"], groups="rows", summary=summary)
        assert not any("geometric" in n for n in result.notes)
        expected = rank_table(_table(cands, obs, ["GMB"], "rows", summary), metrics=["GMB"])
        assert _raw(result) == _raw(expected)


def test_a_given_ideal_turns_the_ratio_handling_off():
    cands, obs = _data(14, 9, seed=19)
    result = _quiet(rank, cands, obs, ["GMB"], groups="rows", summary="mean", ideals={"GMB": 1.0})
    for c, p in cands.items():
        gmb = _quiet(grouped_metrics, p, obs, ["GMB"], "rows").per_group["GMB"]
        assert result.raw[c]["GMB"] == pytest.approx(np.mean(gmb), rel=1e-12)
        assert result.distances[c]["GMB"] == pytest.approx(abs(np.mean(gmb) - 1.0), rel=1e-12)
    assert not any("geometric" in n for n in result.notes)


def test_a_ratio_score_of_0_or_below_is_left_out_of_the_geometric_mean_and_counted():
    cands, obs = _data(14, 9, seed=20)
    cands["B"][4, :] = 3.0                      # constant prediction: alpha (KGE[2]) is 0
    cands["C"][4, :] = 3.0
    cands["C"][8, :] = 2.0
    per_group = _quiet(grouped_metrics, cands["B"], obs, ["KGE[2]"], "rows").per_group["KGE[2]"]
    assert per_group[4] == 0.0
    with pytest.warns(MetricWarning, match=r"KGE\[2\] is a ratio.*geometric mean.*1 of 14 for candidate 'B', 2 of 14 for candidate 'C'") as caught:
        result = rank(cands, obs, ["KGE[2]", "MAE"], groups="rows", summary="mean")
    assert len([w for w in caught if "geometric mean" in str(w.message)]) == 1
    for c, p in cands.items():
        v = _quiet(grouped_metrics, p, obs, ["KGE[2]"], "rows").per_group["KGE[2]"]
        v = v[v > 0]
        assert result.raw[c]["KGE[2]"] == pytest.approx(np.exp(np.mean(np.log(v))), rel=1e-12)
    assert any("Groups with a score of 0 or below are left out" in n for n in result.notes)


# ---- NaN group scores ----------------------------------------------------------------------------

@pytest.mark.filterwarnings("ignore:Candidate .*R is NaN:error_metrics.MetricWarning")
def test_a_group_score_that_is_nan_is_left_out_with_a_counted_warning():
    cands, obs = _data(14, 9, seed=21)
    obs[2, :] = 4.0                             # R is undefined where the observations are constant
    obs[6, :] = 4.0
    with pytest.warns(MetricWarning, match=r"R: groups with a NaN score.*2 of 14 for candidate 'A'") as caught:
        result = rank(cands, obs, ["MAE", "R"], groups="rows", summary="mean")
    assert len([w for w in caught if "groups with a NaN score" in str(w.message)]) == 1
    for c, p in cands.items():
        v = np.array([ErrorMetrics(p[g], obs[g]).get_metrics(["R"])["R"] if g not in (2, 6) else np.nan
                      for g in range(14)])
        assert result.raw[c]["R"] == pytest.approx(np.nanmean(v), rel=1e-12)
    assert any("groups with a NaN score" in n for n in result.notes)


@pytest.mark.filterwarnings("ignore:Candidate .*R is NaN:error_metrics.MetricWarning")
@pytest.mark.filterwarnings("ignore:R. groups with a NaN score:error_metrics.MetricWarning")
def test_a_candidate_that_is_nan_in_every_group_follows_nan_policy():
    cands, obs = _data(14, 9, seed=22)
    cands["C"] = np.full(obs.shape, 5.0)        # constant: R is NaN in every group
    with pytest.warns(MetricWarning, match="Candidate 'C' was dropped"):
        result = rank(cands, obs, ["MAE", "R"], groups="rows", summary="mean")
    assert result.order and "C" not in result.order
    with pytest.raises(ValueError, match="unusable value"):
        rank(cands, obs, ["MAE", "R"], groups="rows", summary="mean", nan_policy="raise")


# ---- per-point arguments (INE) ---------------------------------------------------------------------

def test_a_per_point_climatology_is_cut_into_the_groups_with_the_data():
    cands, obs = _data(14, 8, seed=23)
    clim = np.random.default_rng(5).normal(8, 1.5, obs.shape)
    cands["B"][1, 2] = np.nan
    obs[10, :] = np.nan                          # group 10 is empty
    params = {"INE": {"climatology": clim}}
    metrics = ["MAE", "INE"]
    with pytest.warns(MetricWarning, match="1 of 14 groups"):
        result = rank(cands, obs, metrics, groups="rows", summary=("quantile", 0.6), params=params)
    joint = np.isfinite(obs) & np.all([np.isfinite(p) for p in cands.values()], axis=0)
    hand_c = {c: np.where(joint, p, np.nan) for c, p in cands.items()}
    hand_o = np.where(joint, obs, np.nan)
    expected = rank_table(_table(hand_c, hand_o, metrics, "rows", ("quantile", 0.6), params=params), metrics=metrics)
    assert _raw(result) == _raw(expected)
    # in flat form, with labels in another order
    labels = np.repeat(np.arange(14), 8)
    perm = np.random.default_rng(2).permutation(obs.size)
    flat = {c: p.ravel()[perm] for c, p in cands.items()}
    shuffled = _quiet(rank, flat, obs.ravel()[perm], metrics, groups=labels[perm], summary=("quantile", 0.6),
                      params={"INE": {"climatology": clim.ravel()[perm]}})
    for c in cands:
        assert shuffled.raw[c]["INE"] == pytest.approx(result.raw[c]["INE"], rel=1e-12)


def test_a_bad_per_point_climatology_raises_before_any_group_is_scored():
    cands, obs = _data(12, 8, seed=24)
    clim = np.random.default_rng(5).normal(8, 1.5, obs.shape)
    bad = clim.copy()
    bad[3, 3] = np.nan
    with pytest.raises(ValueError, match="climatology is not finite"):
        rank(cands, obs, ["MAE", "INE"], groups="rows", params={"INE": {"climatology": bad}})
    with pytest.raises(ValueError, match="has 5 values but there are 96 observations"):
        rank(cands, obs, ["MAE", "INE"], groups="rows", params={"INE": {"climatology": clim.ravel()[:5]}})
    with pytest.raises(ValueError, match="shape"):
        rank(cands, obs, ["MAE", "INE"], groups="rows", params={"INE": {"climatology": clim.T}})


def test_the_per_point_cut_is_one_helper_for_rank_and_groups():
    obs_shape = (4, 3)
    clim = np.arange(12.0).reshape(obs_shape)
    mask = np.array([True, False] * 6)
    params = {"INE": {"climatology": clim, "other": 1}}
    cut = ranking_module._align_per_point(params, mask, ["INE"], obs_shape)
    assert (cut["INE"]["climatology"] == np.arange(12.0)[mask]).all() and cut["INE"]["other"] == 1
    index = np.array([5, 1, 7])
    again = cut_per_point(params, ["INE"], obs_shape, index, 12)
    assert (again["INE"]["climatology"] == np.array([5.0, 1.0, 7.0])).all()
    listed = grouped_module._per_point_params(params, ["INE"], obs_shape, 12, index)
    assert len(listed) == 1 and listed[0][:2] == ("INE", "climatology") and (listed[0][2] == [5.0, 1.0, 7.0]).all()
    assert params["INE"]["climatology"] is clim


# ---- resampling ------------------------------------------------------------------------------------

class _Spy:
    """Records the group draws of one rank call and the calls that score groups."""

    def __init__(self, monkeypatch):
        self.draws, self.scored = [], []
        real_draw = ranking_module._GroupRun.draw
        real_score = ranking_module._score_groups

        def draw(run, idx, names, specs):
            self.draws.append((np.array(idx), tuple(names)))
            return real_draw(run, idx, names, specs)

        def score(*args, **kwargs):
            self.scored.append(kwargs.get("who"))
            return real_score(*args, **kwargs)

        monkeypatch.setattr(ranking_module._GroupRun, "draw", draw)
        monkeypatch.setattr(ranking_module, "_score_groups", score)


def test_resampling_draws_whole_groups_with_the_same_draws_for_every_candidate(monkeypatch):
    cands, obs = _data(20, 9, seed=25)
    metrics = ["MAE", "RMSE", "MB"]
    spy = _Spy(monkeypatch)
    result = _quiet(rank, cands, obs, metrics, groups="rows", summary="mean", n_resamples=40, seed=7)
    rs = result.resampling
    assert rs["mode"] == "groups" and rs["n_groups"] == 20 and rs["n_resamples"] == 40
    assert rs["summary"] == "mean" and rs["n_blocks"] is None and rs["n_points"] == obs.size
    assert "computed once" in rs["note"]
    assert len(spy.scored) == 3                       # every candidate is scored by group once, not once per draw
    assert len(spy.draws) == 40
    for idx, names in spy.draws:
        assert idx.size == 20 and idx.min() >= 0 and idx.max() < 20     # whole groups, k of them
        assert names == ("A", "B", "C")                                # one draw serves every candidate
    assert any(len(set(idx.tolist())) < 20 for idx, _ in spy.draws)    # with replacement: some group is drawn twice
    # an independent replication: the same stream of draws, the scores of the groups by grouped_metrics, rank_table
    per_group = {c: _quiet(grouped_metrics, p, obs, metrics, "rows").per_group for c, p in cands.items()}
    rng, sampler = _resampling_rng(7), _make_sampler("points", 20, None)
    for b in range(40):
        idx = sampler(rng)
        assert (idx == spy.draws[b][0]).all()
        table = {c: {m: float(np.mean(per_group[c][m][idx])) for m in metrics} for c in cands}
        again = rank_table(table, metrics=metrics)
        assert [again.ranks[c] for c in "ABC"] == rs["ranks"][b].tolist()


def test_resampling_with_groups_is_reproducible_and_depends_on_the_seed():
    cands, obs = _data(24, 9, seed=26)
    cands["B"] = cands["A"] + np.random.default_rng(1).normal(0, 0.3, obs.shape)  # close candidates: the draws matter
    kwargs = dict(groups="rows", summary=("quantile", 0.9), n_resamples=60)
    first = _quiet(rank, cands, obs, PLAIN, seed=3, **kwargs).resampling
    again = _quiet(rank, cands, obs, PLAIN, seed=3, **kwargs).resampling
    other = _quiet(rank, cands, obs, PLAIN, seed=4, **kwargs).resampling
    assert (first["ranks"] == again["ranks"]).all() and first["p_rank1"] == again["p_rank1"]
    assert not (first["ranks"] == other["ranks"]).all()


def test_resampling_with_groups_gives_the_same_ranks_for_a_generator_and_its_seed():
    cands, obs = _data(24, 9, seed=26)
    a = _quiet(rank, cands, obs, PLAIN, groups="rows", n_resamples=30, seed=5).resampling["ranks"]
    b = _quiet(rank, cands, obs, PLAIN, groups="rows", n_resamples=30, seed=np.random.default_rng(
        np.random.SeedSequence(5, spawn_key=(1,)))).resampling["ranks"]
    assert (a == b).all()


def test_block_labels_draw_whole_blocks_of_groups(monkeypatch):
    cands, obs = _data(24, 6, seed=27)
    blocks = np.repeat(np.arange(24) // 4, 6).reshape(obs.shape)   # 6 days of 4 groups each
    spy = _Spy(monkeypatch)
    result = _quiet(rank, cands, obs, ["MAE", "RMSE", "MB"], groups="rows", blocks=blocks, n_resamples=30, seed=2)
    assert result.resampling["n_blocks"] == 6 and result.resampling["n_groups"] == 24
    for idx, _ in spy.draws:
        counts = np.bincount(idx, minlength=24).reshape(6, 4)
        assert (counts == counts[:, :1]).all()                         # every group of a drawn block comes along, equally often
        assert idx.size % 4 == 0 and idx.size == 4 * (counts[:, 0].sum())
    flat = {c: p.ravel() for c, p in cands.items()}
    labels = np.repeat(np.arange(24), 6)
    day = blocks.ravel()
    again = _quiet(rank, flat, obs.ravel(), ["MAE", "RMSE", "MB"], groups=labels, blocks=day, n_resamples=30, seed=2)
    assert (again.resampling["ranks"] == result.resampling["ranks"]).all()


def test_block_labels_that_split_a_group_are_refused():
    cands, obs = _data(24, 6, seed=28)
    blocks = np.tile(np.arange(6), 24).reshape(obs.shape)           # every group spans six blocks
    with pytest.raises(ValueError, match="keep every group inside one block"):
        rank(cands, obs, ["MAE", "RMSE"], groups="rows", blocks=blocks, n_resamples=10, seed=1)
    one = np.zeros(obs.shape)
    with pytest.raises(ValueError, match="fewer than 2 distinct labels"):
        rank(cands, obs, ["MAE", "RMSE"], groups="rows", blocks=one, n_resamples=10, seed=1)


def test_block_labels_that_split_a_group_are_refused_before_scoring_even_without_resampling(monkeypatch):
    cands, obs = _data(24, 6, seed=28)
    blocks = np.tile(np.arange(6), 24).reshape(obs.shape)
    monkeypatch.setattr(ranking_module, "_score_groups",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("scored")))
    for kwargs in ({}, {"n_resamples": 0}, {"n_resamples": 10, "seed": 1}):
        with pytest.raises(ValueError, match="keep every group inside one block"):
            rank(cands, obs, ["MAE", "RMSE"], groups="rows", blocks=blocks, **kwargs)
    monkeypatch.undo()
    # labels that keep every group inside one block are accepted without resampling, as blocks without groups are
    good = np.repeat(np.arange(24) // 4, 6).reshape(obs.shape)
    result = _quiet(rank, cands, obs, ["MAE", "RMSE"], groups="rows", blocks=good)
    assert result.resampling is None


def test_blocks_without_groups_and_without_resampling_stay_silently_accepted():
    cands, obs = _data(24, 6, seed=28)
    flat = {c: p.ravel() for c, p in cands.items()}
    result = _quiet(rank, flat, obs.ravel(), ["MAE", "RMSE"], blocks=np.tile(np.arange(6), 24))
    assert result.resampling is None


def test_resampling_summary_is_the_summary_spec_of_grouped_metrics():
    cands, obs = _data(14, 9, seed=31)
    for spec in ("mean", ("quantile", 0.9), ["share_within", 3.0]):
        result = _quiet(rank, cands, obs, ["MAE", "RMSE"], groups="rows", summary=spec, n_resamples=10, seed=1)
        grouped = _quiet(grouped_metrics, cands["A"], obs, ["MAE"], "rows", spec)
        assert result.resampling["summary"] == grouped.summary
        assert type(result.resampling["summary"]) is type(grouped.summary)

    def lowest(values, weights):
        return float(values.min())

    result = _quiet(rank, cands, obs, ["MAE", "RMSE"], groups="rows", summary=lowest,
                    ideals={"MAE": 0.0, "RMSE": 0.0}, n_resamples=10, seed=1)
    assert result.resampling["summary"] is lowest


def test_a_ratio_metric_mean_in_rank_is_the_geometric_mean_and_not_the_grouped_metrics_mean():
    cands, obs = _data(14, 9, seed=32)
    ranked = _quiet(rank, cands, obs, ["GMB", "MAE"], groups="rows", summary="mean")
    per_group = _quiet(grouped_metrics, cands["B"], obs, ["GMB"], "rows").per_group["GMB"]
    arithmetic = _quiet(grouped_metrics, cands["B"], obs, ["GMB"], "rows", "mean")["GMB"]
    assert ranked.raw["B"]["GMB"] == pytest.approx(float(np.exp(np.mean(np.log(per_group)))), rel=1e-12)
    assert ranked.raw["B"]["GMB"] != pytest.approx(arithmetic, rel=1e-9)
    median = _quiet(rank, cands, obs, ["GMB"], groups="rows", summary="median").raw["B"]["GMB"]
    assert median == _quiet(grouped_metrics, cands["B"], obs, ["GMB"], "rows", "median")["GMB"]


def test_resampling_needs_at_least_10_groups():
    cands, obs = _data(6, 9, seed=29)
    with pytest.raises(ValueError, match="at least 10 groups and there are 6"):
        rank(cands, obs, PLAIN, groups="rows", n_resamples=20, seed=1)
    result = _quiet(rank, cands, obs, PLAIN, groups="rows", stability=True, seed=1)
    assert result.resampling is None
    assert any("at least 10 groups and there are 6" in n and "skipped" in n for n in result.notes)


def test_resampling_does_not_warn_about_time_order_because_a_group_keeps_its_own_order():
    cands, obs = _data(12, 20, seed=30)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = rank(cands, obs, ["MAE", "MASE"], groups="rows", n_resamples=15, seed=1)
    assert result.resampling["n_resamples"] == 15


def test_a_draw_where_every_score_is_nan_is_undefined_not_an_error():
    cands, obs = _data(12, 9, seed=31)
    obs[:6, :] = 4.0                             # R is NaN in half of the groups
    result = _quiet(rank, cands, obs, ["MAE", "R"], groups="rows", n_resamples=40, seed=2, nan_policy="drop_metric")
    assert result.resampling["n_resamples"] == 40
    assert result.resampling["n_ranked"] + result.resampling["n_not_ranked"] == 40


# ---- stability -------------------------------------------------------------------------------------

def test_stability_works_on_the_summarised_scores():
    cands, obs = _data(16, 9, seed=32)
    cands["D"] = cands["A"] * 1.05 + 0.2
    metrics = ["MAE", "RMSE", "MB", "R"]
    result = _quiet(rank, cands, obs, metrics, groups="rows", summary=("trimmed_mean", 0.1), stability=True,
                    n_resamples=0, n_draws=300, seed=4)
    table = _table(cands, obs, metrics, "rows", ("trimmed_mean", 0.1))
    expected = rank_table(table, metrics=metrics, stability=True, n_draws=300, seed=4)
    assert repr(result.stability) == repr(expected.stability)
    assert result.stability["leave_one_metric_out"] is not None
    assert result.stability["leave_one_candidate_out"] is not None
    assert result.resampling is None
    full = _quiet(rank, cands, obs, metrics, groups="rows", summary=("trimmed_mean", 0.1), stability=True, n_draws=300,
                  seed=4)
    assert full.resampling["mode"] == "groups"
    assert repr(full.stability) == repr(expected.stability)
    assert "resampled" in repr(full).lower()


# ---- the fast path of grouped_metrics also serves rank --------------------------------------------

def test_many_groups_use_the_fast_path_and_give_the_same_ranking(monkeypatch):
    rng = np.random.default_rng(33)
    n_groups, width = 700, 5
    labels = np.repeat(rng.permutation(n_groups), width)
    obs = rng.gamma(4.0, 2.0, labels.size) + 1
    cands = {"A": obs + rng.normal(0, 1, obs.size), "B": obs * 1.1 + rng.normal(0, 0.7, obs.size)}
    cands["B"][11] = np.nan
    metrics = ["MAE", "RMSE", "MSE", "MB", "R"]
    calls, plans = [], []
    real, real_plan = grouped_module._fast_values, grouped_module._fast_plan
    monkeypatch.setattr(grouped_module, "_fast_values",
                        lambda bases, pred, obs, weights, sizes: (calls.append(sizes.size), real(bases, pred, obs, weights, sizes))[1])
    monkeypatch.setattr(grouped_module, "_fast_plan", lambda bases: (plans.append(1), real_plan(bases))[1])
    fast = _quiet(rank, cands, obs, metrics, groups=labels, summary=("quantile", 0.9))
    assert calls.count(n_groups) == 2                  # all groups at once, once per candidate
    assert len(plans) == 1                             # the check of the fast path is made once for all candidates
    monkeypatch.setattr(grouped_module, "_FAST", False)
    calls.clear()
    slow = _quiet(rank, cands, obs, metrics, groups=labels, summary=("quantile", 0.9))
    assert n_groups not in calls
    assert _raw(fast) == _raw(slow) and dict(fast.scores) == dict(slow.scores)
    assert len(fast.notes) == len(slow.notes) and any("700 groups" in n for n in fast.notes)


# ---- what the result records ------------------------------------------------------------------------

def test_the_result_records_the_summary_and_the_number_of_groups_in_its_notes():
    cands, obs = _data(14, 9, seed=34)
    result = _quiet(rank, cands, obs, PLAIN, groups="rows", summary=("quantile", 0.9))
    note = result.notes[0]
    assert '("quantile", 0.9)' in note and "14 groups" in note and "126 pairs" in note
    assert 'summary ("quantile", 0.9)' in repr(result)
    plain = _quiet(rank, cands, obs, PLAIN)
    assert not any("groups" in n for n in plain.notes)


def test_the_printout_names_the_blocks_that_were_drawn():
    rng = np.random.default_rng(0)
    obs = rng.lognormal(size=200)
    candidates = {"a": 1.1 * obs + rng.normal(0, 0.3, 200), "b": 0.8 * obs + rng.normal(0, 0.3, 200)}
    profile, day = np.repeat(np.arange(40), 5), np.repeat(np.arange(4), 50)

    def line(**kwargs):
        text = repr(rank(candidates, obs, ["MAE"], n_resamples=20, seed=0, **kwargs))
        return next(row for row in text.splitlines() if "Resampled data" in row)

    assert "(4 blocks of 40 groups" in line(groups=profile, blocks=day)
    assert "(40 groups" in line(groups=profile)
    assert "(4 groups" in line(blocks=day)


@pytest.mark.parametrize("days, warned", [(4, True), (5, False)])
def test_few_blocks_from_labels_give_a_note(days, warned):
    rng = np.random.default_rng(0)
    obs = rng.lognormal(size=200)
    candidates = {"a": 1.1 * obs + rng.normal(0, 0.3, 200), "b": 0.8 * obs + rng.normal(0, 0.3, 200)}
    profile, day = np.repeat(np.arange(40), 5), np.repeat(np.arange(days), 200 // days)
    draws = dict(n_boot=20, seed=0, blocks=day)
    notes = {
        "get_metrics": ErrorMetrics(candidates["a"], obs).get_metrics(["MAE"], ci=0.9, **draws).interval_notes,
        "grouped_metrics": grouped_metrics(candidates["a"], obs, ["MAE"], profile, ci=0.9, **draws).interval_notes,
        "rank": rank(candidates, obs, ["MAE"], blocks=day, n_resamples=20, seed=0).notes,
        "rank with groups": rank(candidates, obs, ["MAE"], groups=profile, blocks=day, n_resamples=20, seed=0).notes,
    }
    for name, texts in notes.items():
        assert any("Only 4 blocks" in text for text in texts) == warned, name
