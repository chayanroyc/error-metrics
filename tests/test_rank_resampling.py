"""The data-resampling (bootstrap) check of rank()."""

import warnings
from dataclasses import replace
from decimal import Decimal

import numpy as np
import pytest

from error_metrics import CORE_SET, MetricWarning, rank, rank_table
from error_metrics.ranking import _make_sampler

N = 60
RNG = np.random.default_rng(7)
OBS = np.sin(np.arange(N) / 6.0) + 2.0 + RNG.normal(0, 0.2, N)
GOOD = OBS + RNG.normal(0, 0.05, N)
MID = OBS + RNG.normal(0, 0.4, N)
BAD = OBS + RNG.normal(0, 1.5, N)
CANDS = {"good": GOOD, "mid": MID, "bad": BAD}
METRICS = ["MAE", "RMSE", "R"]


def test_reproducible_with_seed():
    cands = {"a": MID, "b": OBS + np.random.default_rng(9).normal(0, 0.4, N)}  # close, so the winner varies
    a = rank(cands, OBS, METRICS, n_resamples=100, seed=3)
    b = rank(cands, OBS, METRICS, n_resamples=100, seed=3)
    c = rank(cands, OBS, METRICS, n_resamples=100, seed=4)
    assert np.array_equal(a.resampling["ranks"], b.resampling["ranks"])
    assert not np.array_equal(a.resampling["ranks"], c.resampling["ranks"])
    g1 = rank(cands, OBS, METRICS, n_resamples=100, seed=np.random.default_rng(3))
    g2 = rank(cands, OBS, METRICS, n_resamples=100, seed=np.random.default_rng(3))
    assert np.array_equal(g1.resampling["ranks"], g2.resampling["ranks"])


def test_weight_results_do_not_move_when_resampling_is_added():
    off = rank(CANDS, OBS, METRICS, stability=True, n_resamples=0, seed=5)
    on = rank(CANDS, OBS, METRICS, stability=True, n_resamples=200, seed=5)
    assert off.resampling is None
    assert on.stability["weights"]["p_rank1"] == off.stability["weights"]["p_rank1"]


def test_clearly_better_candidate_wins_every_resample():
    res = rank(CANDS, OBS, METRICS, n_resamples=300, seed=0)
    assert res.resampling["p_rank1"]["good"] == 1.0
    assert res.resampling["p_rank1"]["bad"] == 0.0
    assert res.resampling["median_rank"]["bad"] == 3.0
    assert res.resampling["ranks"].shape == (300, 3)


def test_identical_candidates_tie_and_each_counts_as_first():
    res = rank({"a": MID, "b": MID.copy(), "bad": BAD}, OBS, METRICS, n_resamples=100, seed=0)
    p = res.resampling["p_rank1"]
    assert p["a"] == p["b"] == 1.0 and p["bad"] == 0.0
    assert "ties count for each tied candidate" in repr(res)


def test_equally_good_candidates_share_the_wins():
    rng = np.random.default_rng(11)
    n = 200
    obs = rng.normal(size=n)
    cands = {"a": obs + rng.normal(0, 0.5, n), "b": obs + rng.normal(0, 0.5, n)}
    p = rank(cands, obs, ["MAE", "RMSE"], method="distance_to_perfect", n_resamples=400,
             seed=1).resampling["p_rank1"]
    assert 0.2 < p["a"] < 0.8 and 0.2 < p["b"] < 0.8
    assert 0.99 <= p["a"] + p["b"] <= 1.1


def test_same_indices_for_observations_and_every_candidate():
    # A perfect candidate stays perfect in every resample only if the same pairs are drawn for it.
    res = rank({"perfect": OBS.copy(), "off": OBS + 1.0}, OBS, ["MAE", "RMSE"], n_resamples=100, seed=0)
    assert res.resampling["p_rank1"] == {"perfect": 1.0, "off": 0.0}
    for kw in ({"blocks": 7}, {"blocks": np.repeat(np.arange(6), 10)}):
        res = rank({"perfect": OBS.copy(), "off": OBS + 1.0}, OBS, ["MAE", "RMSE"], n_resamples=50, seed=0, **kw)
        assert res.resampling["p_rank1"] == {"perfect": 1.0, "off": 0.0}


def test_moving_blocks_are_contiguous():
    n, length = 53, 8
    draw = _make_sampler("blocks", n, length)
    rng = np.random.default_rng(0)
    for _ in range(50):
        idx = draw(rng)
        assert idx.size == n and idx.min() >= 0 and idx.max() < n
        for start in range(0, n, length):
            chunk = idx[start:start + length]
            assert np.array_equal(chunk, np.arange(chunk[0], chunk[0] + chunk.size))


def test_group_labels_are_resampled_whole_and_in_order():
    sizes = [3, 5, 2, 4, 1, 6]
    labels = np.repeat(np.array(list("abcdef")), sizes)
    starts = dict(zip("abcdef", np.cumsum([0] + sizes[:-1])))
    size = dict(zip("abcdef", sizes))
    draw = _make_sampler("groups", labels.size, labels)
    rng = np.random.default_rng(1)
    for _ in range(50):
        idx = draw(rng)
        pos, n_groups = 0, 0
        while pos < idx.size:
            lab = labels[idx[pos]]
            assert idx[pos] == starts[lab]
            assert np.array_equal(idx[pos:pos + size[lab]], np.arange(starts[lab], starts[lab] + size[lab]))
            pos += size[lab]
            n_groups += 1
        assert n_groups == len(sizes)


def test_group_labels_need_not_be_sorted_in_the_input():
    labels = np.array([2, 1, 2, 1, 3, 3, 3, 1])
    draw = _make_sampler("groups", labels.size, labels)
    idx = draw(np.random.default_rng(0))
    for lab in (1, 2, 3):
        members = np.flatnonzero(labels == lab)
        got = idx[labels[idx] == lab]
        assert got.size % members.size == 0
        assert np.array_equal(got, np.tile(members, got.size // members.size))


def test_label_modes_through_rank_and_printout():
    labels = np.repeat(np.arange(6), 10)
    res = rank(CANDS, OBS, METRICS, n_resamples=40, seed=0, blocks=labels)
    assert res.resampling["mode"] == "groups" and res.resampling["n_groups"] == 6
    assert "6 groups" in repr(res)
    named = rank(CANDS, OBS, METRICS, n_resamples=40, seed=0, blocks=np.repeat(list("abcdef"), 10))
    assert np.array_equal(named.resampling["ranks"], res.resampling["ranks"])


def test_printout_lines():
    pts = rank(CANDS, OBS, METRICS, n_resamples=50, seed=0)
    assert "Resampled data:" in repr(pts) and "individual points" in repr(pts)
    assert "'good' first in 100% of 50 resamples" in repr(pts)
    blk = rank(CANDS, OBS, METRICS, n_resamples=50, seed=0, blocks=10)
    assert "blocks of 10 points" in repr(blk)
    assert blk.resampling["mode"] == "blocks" and blk.resampling["block_length"] == 10
    assert "Resampled data" not in repr(rank(CANDS, OBS, METRICS, n_resamples=0))
    assert "Resampled data" not in repr(rank(CANDS, OBS, METRICS))


def test_default_is_1000_with_stability_and_off_without():
    assert rank(CANDS, OBS, METRICS).resampling is None
    assert rank(CANDS, OBS, METRICS, stability=True, seed=0).resampling["n_resamples"] == 1000
    assert rank(CANDS, OBS, METRICS, stability=True, n_resamples=0).resampling is None
    assert rank(CANDS, OBS, METRICS, n_resamples=Decimal("20"), seed=0).resampling["n_resamples"] == 20
    assert rank_table({"a": {"MAE": 1.0}, "b": {"MAE": 2.0}}).resampling is None


@pytest.mark.parametrize("bad", [-1, 2.5, True, "5", np.nan, np.inf, Decimal("1e400"), Decimal("NaN"), 1j, [3]])
def test_bad_n_resamples(bad):
    with pytest.raises(ValueError, match="n_resamples"):
        rank(CANDS, OBS, METRICS, n_resamples=bad)


@pytest.mark.parametrize("bad", [0, -3, 2.5, True, "ab", np.arange(5), [1, 2], np.full(N, np.nan),
                                 np.array([None] * N, dtype=object), np.ones((2, 3))])
def test_bad_blocks(bad):
    with pytest.raises(ValueError, match="blocks"):
        rank(CANDS, OBS, METRICS, n_resamples=10, blocks=bad)


def test_blocks_needs_two_blocks_and_two_groups():
    with pytest.raises(ValueError, match="at least 2 blocks"):
        rank(CANDS, OBS, METRICS, n_resamples=10, blocks=N)
    with pytest.raises(ValueError, match="at least 2 blocks"):
        rank(CANDS, OBS, METRICS, n_resamples=10, blocks=5 * N)
    with pytest.raises(ValueError, match="fewer than 2"):
        rank(CANDS, OBS, METRICS, n_resamples=10, blocks=np.zeros(N, dtype=int))
    res = rank(CANDS, OBS, METRICS, n_resamples=10, blocks=N // 2, seed=0)  # exactly 2 blocks
    assert any("Only 2 blocks" in n for n in res.notes)


def test_small_n():
    obs = OBS[:8]
    cands = {k: v[:8] for k, v in CANDS.items()}
    res = rank(cands, obs, METRICS, stability=True, seed=0)  # default: a note, not an error
    assert res.resampling is None
    assert any("needs at least 10 finite pairs" in n for n in res.notes)
    with pytest.raises(ValueError, match="at least 10"):
        rank(cands, obs, METRICS, n_resamples=20)


def test_non_finite_pairs_are_removed_before_blocks_and_labels():
    obs = OBS.copy()
    obs[[3, 4]] = np.nan
    labels = np.repeat(np.arange(6), 10)
    res = rank(CANDS, obs, METRICS, n_resamples=20, seed=0, blocks=labels)
    assert res.resampling["n_points"] == N - 2 and res.resampling["n_groups"] == 6
    res = rank(CANDS, obs, METRICS, n_resamples=20, seed=0, blocks=5)
    assert any("span a removed gap" in n for n in res.notes)


def _flat_candidate():
    # Constant except at the first point: R is undefined in every resample that misses that point.
    flat = np.full(N, 2.0)
    flat[0] = 3.0
    return {"good": GOOD, "mid": MID, "flat": flat}


@pytest.mark.parametrize("policy", ["drop_candidate", "drop_metric"])
def test_undefined_metric_in_a_resample_follows_nan_policy(policy):
    with warnings.catch_warnings():
        warnings.simplefilter("error", MetricWarning)  # no per-draw warning may escape
        res = rank(_flat_candidate(), OBS, ["MAE", "R"], nan_policy=policy, n_resamples=200, seed=1)
    rs = res.resampling
    assert 0 < rs["n_with_undefined"] < 200
    assert any("undefined for some candidate" in n for n in res.notes)
    if policy == "drop_candidate":
        assert rs["n_dropped"]["flat"] == rs["n_with_undefined"]
        assert (rs["ranks"][:, 2] == 0).sum() == rs["n_dropped"]["flat"]
    else:
        assert rs["n_dropped"]["flat"] == 0 and (rs["ranks"] > 0).all()


def test_undefined_metric_with_raise_names_the_resample():
    with pytest.raises(ValueError, match=r"Resample \d+: candidate 'flat'.*'R'"):
        rank(_flat_candidate(), OBS, ["MAE", "R"], nan_policy="raise", n_resamples=200, seed=1)


def test_time_order_metrics_warn_with_single_points_only():
    with pytest.warns(MetricWarning, match="time order"):
        res = rank(CANDS, OBS, ["MAE", "U2"], n_resamples=10, seed=0)
    assert any("time order" in n for n in res.notes)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MetricWarning)
        res = rank(CANDS, OBS, ["MAE", "U2"], n_resamples=10, seed=0, blocks=10)
    assert any("U2" in n and "joins between blocks" in n for n in res.notes)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MetricWarning)
        rank(CANDS, OBS, ["MAE", "RMSE"], n_resamples=10, seed=0)


def test_per_point_params_follow_the_resample():
    # With weights that are 0 on all points but one, INE changes only when that point is drawn;
    # the call must not fail on length mismatches and must use weights of the drawn points.
    rng = np.random.default_rng(2)
    wts = rng.uniform(1, 2, N)
    clim = np.full(N, 2.0)
    params = {"INE": {"weights": wts, "climatology": clim}}
    res = rank(CANDS, OBS, ["INE", "MAE"], params=params, n_resamples=30, seed=0)
    assert res.resampling["p_rank1"]["good"] == 1.0
    res = rank(CANDS, OBS, ["INE", "MAE"], params=params, n_resamples=30, seed=0,
               blocks=np.repeat(np.arange(6), 10))
    assert res.resampling["p_rank1"]["good"] == 1.0


def test_verdict_uses_the_resampling_share_like_the_weight_rule():
    res = rank_table({"A": {"a": 1.0, "b": 2.0}, "B": {"a": 2.0, "b": 1.0}}, ideals={"a": 0, "b": 0})
    st = {"method_agreement": {"first_by_method": {"mean_rank": ("A",)}},
          "leave_one_metric_out_first": None, "weights": {"mode": "none"}}
    base = ["A"]

    def fake(share):
        return {"n_ranked": 100, "p_rank1": {"A": share, "B": 1 - share}}

    assert "is best, and every check below agrees" in replace(res, resampling=fake(0.95))._verdict(st, base)
    assert (replace(res, resampling=fake(0.6))._verdict(st, base)
            == "'A' is best, but not firmly: 'B' is first in 40% of the resamples")
    assert "is best, and every check below agrees" in res._verdict(st, base)


def test_core_set_with_blocks_runs():
    res = rank(CANDS, OBS, list(CORE_SET), stability=True, n_resamples=30, blocks=12, seed=0)
    assert res.resampling["n_ranked"] == 30


def test_resamples_where_candidates_tie_count_for_each_tied_candidate():
    # b equals a except at the first point, so every resample that misses that point ties a and b exactly.
    a = OBS + 0.5
    b = a.copy()
    b[0] += 1.0
    res = rank({"a": a, "b": b}, OBS, ["MAE", "RMSE"], n_resamples=300, seed=0)
    rs = res.resampling
    assert rs["n_not_ranked"] == 0 and rs["n_ranked"] == 300
    tied = (rs["ranks"] == 1).all(axis=1).sum()
    assert 0.2 * 300 < tied < 0.55 * 300  # (59/60) ** 60 = 0.36 of the draws miss the point
    assert rs["p_rank1"]["a"] == 1.0 and rs["p_rank1"]["b"] == pytest.approx(tied / 300)


def test_missing_labels_are_rejected_whatever_the_array_type():
    pd = pytest.importorskip("pandas")
    base = list(np.repeat(np.arange(6), 10))
    for bad in (np.array(base[:-1] + [float("nan")], dtype=object), np.array(base[:-1] + [None], dtype=object),
                pd.Series(base[:-1] + [pd.NA], dtype="object"), np.array([float("nan")] * N),
                np.array(["2020-01-01"] * (N - 1) + ["NaT"], dtype="datetime64[D]")):
        with pytest.raises(ValueError, match="NaN, NaT or None"):
            rank(CANDS, OBS, METRICS, n_resamples=10, blocks=bad)


def test_clear_winner_verdict_carries_a_qualifier_when_resamples_disagree():
    rng = np.random.default_rng(3)
    obs = rng.normal(size=40)
    cands = {"a": obs + rng.normal(0, 0.5, 40), "b": obs + rng.normal(0, 0.55, 40)}
    res = rank(cands, obs, ["MAE", "RMSE"], n_resamples=300, seed=0)
    assert res.dominance["dominator"] == "a" and res.resampling["p_rank1"]["a"] < 0.9
    verdict = [ln for ln in repr(res).splitlines() if ln.startswith("Verdict:")][0]
    assert "'a' is the clear winner (it dominates every other candidate), but it is first in only 87% of 300" in verdict
    firm = rank({"good": GOOD, "bad": BAD}, OBS, ["MAE", "RMSE"], n_resamples=100, seed=0)
    firm_verdict = [ln for ln in repr(firm).splitlines() if ln.startswith("Verdict:")][0]
    assert firm_verdict.endswith("(it dominates every other candidate)")


def test_labels_may_be_any_array_like():
    pd = pytest.importorskip("pandas")
    kw = dict(n_resamples=10, seed=0)
    from_list = rank(CANDS, OBS, METRICS, blocks=list(np.repeat(np.arange(6), 10)), **kw)
    from_series = rank(CANDS, OBS, METRICS, blocks=pd.Series(np.repeat(np.arange(6), 10)), **kw)
    assert np.array_equal(from_list.resampling["ranks"], from_series.resampling["ranks"])
    assert rank(CANDS, OBS, METRICS, blocks=range(N), **kw).resampling["n_groups"] == N


def _verdict_line(res):
    return [ln for ln in repr(res).splitlines() if ln.startswith("Verdict:")][0]


def test_draws_where_every_metric_is_undefined_are_left_out_and_counted():
    flat = np.full(N, 2.0)
    flat[0] = 3.0  # R is undefined for every draw that misses point 0
    res = rank({"good": GOOD, "flat": flat}, OBS, ["R"], nan_policy="drop_metric", n_resamples=200, seed=1)
    rs = res.resampling
    assert rs["n_every_metric_undefined"] > 0
    assert rs["n_ranked"] + rs["n_every_metric_undefined"] == 200 == rs["n_ranked"] + rs["n_not_ranked"]
    assert rs["p_rank1"] == {"good": 1.0, "flat": 0.0}  # shares are over the ranked draws only
    assert f"{rs['n_every_metric_undefined']} resamples could not be ranked and are left out" in repr(res)
    clean = rank(CANDS, OBS, METRICS, n_resamples=50, seed=1)
    assert clean.resampling["n_every_metric_undefined"] == 0 and "could not be ranked" not in repr(clean)


def test_resampling_alone_never_gives_a_verdict():
    res = rank({"a": OBS + 0.3, "b": OBS + np.where(np.arange(N) % 2, 0.45, -0.45)}, OBS,
               ["MB", "MAE"], stability=False, n_resamples=100, seed=0)
    assert res.resampling is not None and res.dominance["dominator"] is None
    assert _verdict_line(res).split("Verdict:")[1].strip().startswith("not checked")
    assert "every check below agrees" not in repr(res)


def test_dominator_verdict_names_challengers_with_at_least_five_percent():
    rng = np.random.default_rng(3)
    obs = rng.normal(size=40)
    cands = {"a": obs + rng.normal(0, 0.5, 40), "b": obs + rng.normal(0, 0.55, 40)}
    res = rank(cands, obs, ["MAE", "RMSE"], n_resamples=300, seed=0)
    share_b = res.resampling["p_rank1"]["b"]
    assert share_b >= 0.05
    assert f"; 'b' is first in {round(100 * share_b)}%" in _verdict_line(res)


# ---- blocks labels must have the index of the observations --------------------------------------------

def _labelled_rank_data():
    pd = pytest.importorskip("pandas")
    index = pd.date_range("2024-01-01", periods=N, freq="h")
    cands = {name: pd.Series(values, index=index) for name, values in CANDS.items()}
    return pd, cands, pd.Series(OBS, index=index), np.repeat(np.arange(6), 10)


def _ranks(cands, obs, blocks):
    return rank(cands, obs, METRICS, n_resamples=50, seed=0, blocks=blocks).resampling["ranks"]


def test_rank_blocks_series_with_the_index_of_the_observations_is_accepted():
    pd, cands, obs, labels = _labelled_rank_data()
    same = _ranks(cands, obs, pd.Series(labels, index=obs.index))
    assert np.array_equal(same, _ranks(CANDS, OBS, labels))


def test_rank_blocks_series_in_another_order_is_refused():
    pd, cands, obs, labels = _labelled_rank_data()
    with pytest.raises(ValueError, match="indexes of the observations and blocks differ"):
        _ranks(cands, obs, pd.Series(labels, index=obs.index).iloc[::-1])


def test_rank_blocks_series_with_another_index_is_refused_and_the_message_names_to_numpy():
    pd, cands, obs, labels = _labelled_rank_data()
    with pytest.raises(ValueError, match=r"blocks\.reindex\(obs\.index\), or, to pair by position, pass blocks\.to_numpy\(\)"):
        _ranks(cands, obs, pd.Series(labels))
    assert np.array_equal(_ranks(cands, obs, pd.Series(labels).to_numpy()), _ranks(CANDS, OBS, labels))


@pytest.mark.parametrize("make", [list, np.asarray, lambda labels: 5, lambda labels: None], ids=["list", "ndarray", "int", "None"])
def test_rank_blocks_without_an_index_are_unchanged_for_labelled_observations(make):
    pd, cands, obs, labels = _labelled_rank_data()
    blocks = make(labels)
    assert np.array_equal(_ranks(cands, obs, blocks), _ranks(CANDS, OBS, blocks))
