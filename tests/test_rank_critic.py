import warnings

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricWarning, rank, rank_table
from error_metrics.ranking import _METHODS, _critic_weights, _make_sampler, _resampling_rng


def _table(X, names):
    """{candidate: {metric: value}} from a candidates x metrics array, all metrics with perfect value 0."""
    return {f"c{i}": {n: float(X[i, j]) for j, n in enumerate(names)} for i in range(X.shape[0])}


def _random_distances(seed, m=6, k=4):
    return np.random.default_rng(seed).uniform(0.1, 5.0, size=(m, k))


NAMES = ["m0", "m1", "m2", "m3"]
IDEALS = {n: 0.0 for n in NAMES}


def test_weights_sum_to_one_and_are_used():
    X = _random_distances(1)
    res = rank_table(_table(X, NAMES), metrics=NAMES, weights="critic", ideals=IDEALS)
    assert sum(res.weights.values()) == pytest.approx(1.0, abs=1e-12)
    assert res.weights_source == "critic"
    assert set(res.weights) == set(NAMES)
    assert all(v > 0 for v in res.weights.values())


def test_default_weights_have_no_critic_source():
    X = _random_distances(1)
    res = rank_table(_table(X, NAMES), metrics=NAMES, ideals=IDEALS)
    assert res.weights_source is None
    assert all(v == pytest.approx(0.25) for v in res.weights.values())


def test_constant_metric_gets_zero_weight_and_is_dropped():
    X = _random_distances(2)
    X[:, 2] = 1.7  # every candidate has the same distance on m2
    res = rank_table(_table(X, NAMES), metrics=NAMES, weights="critic", ideals=IDEALS)
    assert "m2" not in res.weights
    assert any("'m2' was dropped" in note for note in res.notes)
    assert sum(res.weights.values()) == pytest.approx(1.0, abs=1e-12)
    w_private, status = _critic_weights(X)
    assert status == "ok"
    assert w_private[2] == 0.0
    assert w_private.sum() == pytest.approx(1.0, abs=1e-12)


def test_duplicated_metric_gets_half_the_weight_ratio_of_an_independent_metric():
    # With a metric A, its copy A2 and an independent metric B, C_A = s_A (1 - r) and C_B = 2 s_B (1 - r),
    # so the ratio of one copy to B is half the ratio of A to B when A is present once.
    rng = np.random.default_rng(3)
    A = rng.uniform(0.1, 5.0, size=6)
    B = rng.uniform(0.1, 5.0, size=6)
    once = np.column_stack([A, B])
    twice = np.column_stack([A, A, B])
    w_once, _ = _critic_weights(once)
    w_twice, _ = _critic_weights(twice)
    assert w_twice[0] == pytest.approx(w_twice[1], abs=1e-15)
    ratio_once = w_once[0] / w_once[1]
    ratio_twice = w_twice[0] / w_twice[2]
    assert ratio_twice == pytest.approx(ratio_once / 2, rel=1e-10)
    # Each copy gets less weight than the metric gets when it is entered once.
    assert w_twice[0] < w_once[0]
    assert w_twice[1] < w_once[0]


def test_two_candidates_raise_in_rank_table_and_rank():
    X = _random_distances(4, m=2)
    with pytest.raises(ValueError, match="at least 3 candidates"):
        rank_table(_table(X, NAMES), metrics=NAMES, weights="critic", ideals=IDEALS)
    obs = np.arange(10, dtype=float)
    cands = {"a": obs + 1.0, "b": obs * 2.0}
    with pytest.raises(ValueError, match="at least 3 candidates"):
        rank(cands, obs, ["MAE", "RMSE"], weights="critic")


def test_fallback_to_equal_weights_when_every_correlation_is_one():
    # Two identical metrics: every r is 1, so every C is 0. Equal weights over the metrics that vary.
    rng = np.random.default_rng(5)
    a = rng.uniform(0.1, 5.0, size=5)
    X = np.column_stack([a, a])
    res = rank_table(_table(X, ["x", "y"]), metrics=["x", "y"], weights="critic", ideals={"x": 0.0, "y": 0.0})
    assert res.weights == pytest.approx({"x": 0.5, "y": 0.5})
    assert any("perfectly correlated" in note for note in res.notes)


def test_fallback_with_one_varying_metric():
    rng = np.random.default_rng(6)
    X = np.column_stack([rng.uniform(0.1, 5.0, size=5), np.full(5, 2.0)])
    res = rank_table(_table(X, ["x", "y"]), metrics=["x", "y"], weights="critic", ideals={"x": 0.0, "y": 0.0})
    assert res.weights == pytest.approx({"x": 1.0})
    assert any("perfectly correlated" in note for note in res.notes)


def test_every_method_matches_the_same_weights_given_explicitly():
    X = _random_distances(7, m=6, k=4)
    table = _table(X, NAMES)
    bounds = {n: (0.0, 10.0) for n in NAMES}
    for method in _METHODS:
        kwargs = dict(metrics=NAMES, ideals=IDEALS, method=method, spotis_bounds=bounds)
        by_critic = rank_table(table, weights="critic", **kwargs)
        explicit = rank_table(table, weights=dict(by_critic.weights), **kwargs)
        assert by_critic.order == explicit.order, method
        assert by_critic.ranks == explicit.ranks, method
        assert by_critic.weights == pytest.approx(explicit.weights, abs=1e-12)


def test_critic_is_case_sensitive_and_other_strings_raise():
    X = _random_distances(8)
    with pytest.raises(ValueError, match="'critic'"):
        rank_table(_table(X, NAMES), metrics=NAMES, weights="equal", ideals=IDEALS)
    with pytest.raises(ValueError, match="'critic'"):
        rank_table(_table(X, NAMES), metrics=NAMES, weights="Critic", ideals=IDEALS)


def test_leave_one_metric_out_recomputes_critic_on_reduced_table():
    X = _random_distances(9, m=6, k=4)
    table = _table(X, NAMES)
    res = rank_table(table, metrics=NAMES, weights="critic", ideals=IDEALS, stability=True, seed=1)
    loo = res.stability["leave_one_metric_out"]
    for dropped in NAMES:
        kept = [n for n in NAMES if n != dropped]
        reduced = rank_table(table, metrics=kept, weights="critic", ideals={n: 0.0 for n in kept})
        assert loo[dropped] == reduced.order


def test_leave_one_candidate_out_recomputes_critic_and_is_skipped_for_three_candidates():
    X = _random_distances(10, m=5, k=4)
    res = rank_table(_table(X, NAMES), metrics=NAMES, weights="critic", ideals=IDEALS, stability=True, seed=1)
    loc = res.stability["leave_one_candidate_out"]
    assert loc is not None
    for cname, case in loc.items():
        full = _table(X, NAMES)
        sub = {c: full[c] for c in full if c != cname}
        reduced = rank_table(sub, metrics=NAMES, weights="critic", ideals=IDEALS)
        assert case["order"] == reduced.order
    three = rank_table(_table(_random_distances(11, m=3), NAMES), metrics=NAMES, weights="critic",
                       ideals=IDEALS, stability=True, seed=1)
    assert three.stability["leave_one_candidate_out"] is None
    assert any("not checked with weights='critic'" in note for note in three.notes)


def test_nan_policy_drops_candidate_and_weights_follow_the_remaining_table():
    X = _random_distances(12, m=5, k=4)
    table = _table(X, NAMES)
    table["c2"]["m1"] = float("nan")
    with pytest.warns(MetricWarning):
        res = rank_table(table, metrics=NAMES, weights="critic", ideals=IDEALS)
    assert "c2" not in res.order
    without = {c: v for c, v in table.items() if c != "c2"}
    expected = rank_table(without, metrics=NAMES, weights="critic", ideals=IDEALS)
    assert res.weights == pytest.approx(expected.weights, abs=1e-12)
    assert res.order == expected.order


def test_pymcdm_reference_matrix():
    # Source: pymcdm 1.4.1, critic_weights(-X) (cost orientation), X = np.round(default_rng(7).uniform(1, 9,
    # size=(6, 5)), 1), run in a Python 3.11 environment outside this project. pymcdm divides by n - 1,
    # which cancels in the weights.
    X = np.array([
        [6.0, 8.2, 7.2, 2.8, 3.4],
        [8.0, 1.0, 7.6, 7.4, 4.7],
        [3.4, 3.2, 3.0, 4.6, 5.0],
        [5.4, 9.0, 7.3, 6.0, 8.9],
        [2.7, 2.3, 5.9, 1.4, 1.3],
        [5.1, 4.7, 8.3, 6.0, 5.1],
    ])
    expected = [0.17509199511947202, 0.2787468667446411, 0.19819215424840783,
                0.18824834042977284, 0.15972064345770623]
    names = [f"m{j}" for j in range(5)]
    res = rank_table(_table(X, names), metrics=names, weights="critic", ideals={n: 0.0 for n in names})
    assert [res.weights[n] for n in names] == pytest.approx(expected, abs=1e-12)
    w, status = _critic_weights(X)
    assert w == pytest.approx(expected, abs=1e-12) and status == "ok"


def test_paper_example_table_1_and_3():
    # Diakoulaki, Mavrotas and Papayannakis (1995), Table 1 (performances of 8 firms on profitability, market
    # share and productivity, all benefit criteria) and Table 3 (CRITIC weights 0.202, 0.481, 0.317; sigma
    # 0.263, 0.321, 0.358 in Section 5). The paper prints 3 decimals, so the tolerance is 5e-4.
    F = np.array([
        [61.0, 1.08, 4.33],
        [20.7, 0.26, 4.34],
        [16.3, 1.98, 2.53],
        [9.0, 3.29, 1.65],
        [5.4, 2.77, 2.33],
        [4.0, 4.12, 1.21],
        [-6.1, 3.52, 2.10],
        [-34.6, 3.31, 0.98],
    ])
    names = ["profitability", "market_share", "productivity"]
    ideals = {n: float(F[:, j].max()) for j, n in enumerate(names)}  # distance from the best value = max - value
    res = rank_table(_table(F, names), metrics=names, weights="critic", ideals=ideals)
    assert [res.weights[n] for n in names] == pytest.approx([0.202, 0.481, 0.317], abs=5e-4)
    scaled_sigma = np.std((F.max(axis=0) - F) / (F.max(axis=0) - F.min(axis=0)), axis=0)
    assert scaled_sigma == pytest.approx([0.263, 0.321, 0.358], abs=5e-4)


def test_printout_shows_critic_weights_line():
    X = _random_distances(13)
    res = rank_table(_table(X, NAMES), metrics=NAMES, weights="critic", ideals=IDEALS)
    text = repr(res)
    line = [ln for ln in text.splitlines() if ln.startswith("CRITIC weights: ")]
    assert len(line) == 1
    parts = line[0][len("CRITIC weights: "):].split(", ")
    assert [p.rsplit(" ", 1)[0] for p in parts] == NAMES
    plain = repr(rank_table(_table(X, NAMES), metrics=NAMES, ideals=IDEALS))
    assert "CRITIC weights" not in plain


def test_resamples_recompute_critic_on_each_resample():
    # Replay the draws of the resampling check and rank each one with weights="critic".
    rng_obs = np.random.default_rng(21)
    obs = rng_obs.normal(size=30)
    cands = {f"c{i}": obs + rng_obs.normal(scale=0.5 + i, size=30) for i in range(3)}
    metrics = ["MAE", "RMSE"]
    seed, n_res = 4, 25
    res = rank(cands, obs, metrics, weights="critic", n_resamples=n_res, seed=seed)
    grid = res.resampling["ranks"]
    names = list(res.raw)
    sampler = _make_sampler("points", obs.size, None)
    rng = _resampling_rng(seed)
    for b in range(n_res):
        idx = sampler(rng)
        table = {c: ErrorMetrics(cands[c][idx], obs[idx]).get_metrics(metrics) for c in names}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", MetricWarning)
            draw = rank_table(table, metrics=metrics, weights="critic")
        assert [draw.ranks[c] for c in names] == list(grid[b]), b


def test_rank_with_critic_matches_rank_table_on_the_same_values():
    rng = np.random.default_rng(31)
    obs = rng.normal(size=40)
    cands = {f"c{i}": obs + rng.normal(scale=0.3 + 0.4 * i, size=40) for i in range(4)}
    metrics = ["MAE", "RMSE", "R"]
    res = rank(cands, obs, metrics, weights="critic")
    table = {c: ErrorMetrics(cands[c], obs).get_metrics(metrics) for c in cands}
    direct = rank_table(table, metrics=metrics, weights="critic")
    assert res.order == direct.order
    assert res.weights == pytest.approx(direct.weights, abs=1e-12)
    assert res.weights_source == "critic"


def test_resample_note_claims_critic_only_when_critic_gave_the_weights():
    # Every candidate is identical, so no metric varies and the main path uses equal weights (SPOTIS tie path).
    # The resampling note must not say that CRITIC weights are recomputed.
    obs = np.random.default_rng(0).normal(size=12)
    same = obs + 0.5
    cands = {"a": same.copy(), "b": same.copy(), "c": same.copy()}
    res = rank(cands, obs, ["MAE", "RMSE"], method="spotis", weights="critic",
               spotis_bounds={"MAE": (0, 10), "RMSE": (0, 10)}, n_resamples=20, seed=1)
    assert res.weights_source is None
    assert res.resampling["n_resamples"] == 20
    assert "CRITIC" not in res.resampling["note"]
    # With CRITIC weights the note does say so.
    cands2 = {f"c{i}": obs + np.random.default_rng(40 + i).normal(scale=0.3 + i, size=12) for i in range(3)}
    res2 = rank(cands2, obs, ["MAE", "RMSE"], weights="critic", n_resamples=20, seed=1)
    assert res2.weights_source == "critic"
    assert "recomputed on each resample" in res2.resampling["note"]
