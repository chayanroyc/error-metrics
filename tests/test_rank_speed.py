"""The fast paths of rank and rank_table give what the plain definitions give."""

import tracemalloc
import warnings

import numpy as np
import pytest

from error_metrics import rank
from error_metrics import ranking
from error_metrics.ranking import (_Opts, _PointwiseTable, _evaluate, _promethee_metric_flows, _rank_min, _snap,
                                   _stability)


def _promethee_by_pairs(D, q, p):
    """The definition: P[a, b, j] for every pair, then the sums over b and over a."""
    m, k = D.shape
    S = np.column_stack([_snap(D[:, j]) for j in range(k)])
    x = S[None, :, :] - S[:, None, :]
    width = p - q
    linear = np.clip((x - q) / np.where(width > 0, width, 1.0), 0.0, 1.0)
    P = np.where(width > 0, linear, (x > q).astype(float))
    return P.sum(axis=1), P.sum(axis=0)


def _rank_min_by_isclose(score, higher):
    good = score if higher else -score
    order = np.argsort(-good, kind="stable")
    ranks = np.empty(len(score), dtype=int)
    for pos, i in enumerate(order):
        if pos and np.isclose(good[i], good[order[pos - 1]], rtol=ranking._TIE_REL, atol=0):
            ranks[i] = ranks[order[pos - 1]]
        else:
            ranks[i] = pos + 1
    return ranks


def _tied_matrix(rng, m, k, levels):
    D = rng.uniform(0, 10, (m, k))
    return D if levels is None else np.round(D * levels) / levels


@pytest.mark.parametrize("seed", range(12))
def test_promethee_counts_equal_the_pairwise_definition(seed):
    rng = np.random.default_rng(seed)
    m, k = int(rng.integers(2, 40)), int(rng.integers(1, 6))
    D = _tied_matrix(rng, m, k, [None, 2, 5][seed % 3])
    if seed % 4 == 0:
        D[:, 0] = D[:, 0] + 1e-15 * rng.random(m)  # rounding noise counts as equal
    q = np.zeros(k)
    p = np.zeros(k)
    if seed % 2:
        q[0], p[0] = 0.5, 3.0   # linear
        p[-1] = q[-1] = 1.0     # step at q
        q[k // 2], p[k // 2] = 0.0, 2.0
    plus, minus = _promethee_metric_flows(D, _Opts(0.5, 0.5, q, p))
    ref_plus, ref_minus = _promethee_by_pairs(D, q, p)
    assert np.allclose(plus, ref_plus, rtol=0, atol=1e-12)
    assert np.allclose(minus, ref_minus, rtol=0, atol=1e-12)
    if not seed % 2:  # the usual criterion counts exactly
        assert np.array_equal(plus, ref_plus) and np.array_equal(minus, ref_minus)
    plus0, minus0 = _promethee_metric_flows(D, None)
    ref_plus0, ref_minus0 = _promethee_by_pairs(D, np.zeros(k), np.zeros(k))
    assert np.array_equal(plus0, ref_plus0) and np.array_equal(minus0, ref_minus0)


def test_promethee_threshold_path_works_in_blocks(monkeypatch):
    rng = np.random.default_rng(3)
    D = _tied_matrix(rng, 23, 3, 4)
    q, p = np.array([0.5, 0.0, 1.0]), np.array([2.0, 1.5, 1.0])
    whole = _promethee_metric_flows(D, _Opts(0.5, 0.5, q, p))
    monkeypatch.setattr(ranking, "_PROMETHEE_CHUNK", 7)  # a block of one candidate
    blocked = _promethee_metric_flows(D, _Opts(0.5, 0.5, q, p))
    for a, b in zip(whole, blocked):
        assert np.allclose(a, b, rtol=0, atol=1e-12)


def test_promethee_does_not_hold_a_candidates_by_candidates_by_metrics_array():
    rng = np.random.default_rng(0)
    m, k = 800, 8
    D = rng.uniform(0, 10, (m, k))
    q, p = np.full(k, 0.5), np.full(k, 3.0)
    full_array = m * m * k * 8
    for opts in (None, _Opts(0.5, 0.5, q, p)):
        tracemalloc.start()
        _promethee_metric_flows(D, opts)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert peak < full_array / 4


@pytest.mark.parametrize("higher", [True, False])
def test_rank_min_equals_the_isclose_version(higher):
    rng = np.random.default_rng(5)
    for _ in range(200):
        n = int(rng.integers(1, 30))
        x = np.round(rng.normal(0, 1, n) * 3) / 3
        x = x + 1e-16 * rng.integers(-3, 4, n)
        if rng.random() < 0.3:
            x[int(rng.integers(0, n))] = np.inf
        assert np.array_equal(_rank_min(x, higher), _rank_min_by_isclose(x, higher))
    assert np.array_equal(_rank_min(np.zeros(4), higher), [1, 1, 1, 1])


def _loc_by_triples(D, w, names, method, normalization, p, scores, higher):
    base_good = scores if higher else -scores
    out = {}
    for i, cname in enumerate(names):
        keep = [r for r in range(len(names)) if r != i]
        s, h = _evaluate(D[keep], w, method, normalization, p, None)
        if s is None:
            out[cname] = None
            continue
        g = s if h else -s
        reversal = False
        for x in range(len(keep)):
            for y in range(x + 1, len(keep)):
                old = base_good[keep[x]] - base_good[keep[y]]
                new = g[x] - g[y]
                old_tie = np.isclose(base_good[keep[x]], base_good[keep[y]], rtol=ranking._TIE_REL, atol=0)
                new_tie = np.isclose(g[x], g[y], rtol=ranking._TIE_REL, atol=0)
                if not old_tie and not new_tie and old * new < 0:
                    reversal = True
        out[cname] = {"order": tuple(names[keep[r]] for r in np.argsort(-g, kind="stable")), "reversal": reversal}
    return out


@pytest.mark.parametrize("method", ["promethee", "topsis", "vikor", "mean_rank", "syi"])
@pytest.mark.parametrize("seed", range(6))
def test_leave_one_candidate_out_equals_the_triple_scan(method, seed):
    rng = np.random.default_rng(seed)
    m, k = int(rng.integers(3, 14)), 3
    D = _tied_matrix(rng, m, k, [None, 3][seed % 2])
    if seed % 3 == 0:
        D[1] = D[0]  # an exact tie in the full ranking
    names = [f"c{i}" for i in range(m)]
    w = np.array([1.0, 2.0, 0.0]) / 3.0 if seed % 2 else np.full(k, 1 / 3)
    scores, higher = _evaluate(D, w, method, "vector", 2.0, None)
    out = _stability(D, w, names, ["a", "b", "c"], method, "vector", 2.0, 5, np.random.default_rng(0),
                     scores, higher, None)
    assert out["leave_one_candidate_out"] == _loc_by_triples(D, w, names, method, "vector", 2.0, scores, higher)


def test_leave_one_candidate_out_blocks_agree(monkeypatch):
    rng = np.random.default_rng(2)
    D = _tied_matrix(rng, 12, 3, None)
    names = [f"c{i}" for i in range(12)]
    w = np.full(3, 1 / 3)
    scores, higher = _evaluate(D, w, "promethee", "vector", 2.0, None)
    args = (D, w, names, ["a", "b", "c"], "promethee", "vector", 2.0, 5, np.random.default_rng(0), scores, higher)
    whole = _stability(*args)["leave_one_candidate_out"]
    monkeypatch.setattr(ranking, "_REVERSAL_BLOCK", 5)
    assert _stability(*args)["leave_one_candidate_out"] == whole


# ----------------------------------------------------------------------------- bootstrap shortcut

def _data(seed, n=80, extra=()):
    rng = np.random.default_rng(seed)
    obs = rng.gamma(3, 2, n) + 1
    cands = {f"c{i}": obs * rng.uniform(0.8, 1.2) + rng.normal(0, 0.3 + 0.2 * i, n) for i in range(4)}
    for kind in extra:
        if kind == "perfect":
            cands["perfect"] = obs.copy()
        if kind == "dup":
            cands["dup"] = cands["c0"].copy()
        if kind == "const":
            cands["const"] = np.full(n, obs.mean())
    return obs, cands


@pytest.mark.parametrize("metrics", [["MB", "MAE", "RMSE"], ["MSE", "MAE"], ["RMSE"], ["MB", "MSE", "RMSE", "MAE"]])
@pytest.mark.parametrize("extra", [(), ("perfect",), ("dup", "const")])
@pytest.mark.parametrize("blocks", [None, 5])
def test_pointwise_shortcut_gives_the_same_resamples(monkeypatch, metrics, extra, blocks):
    obs, cands = _data(len(extra) + len(metrics), extra=extra)
    kw = dict(n_resamples=60, seed=11, blocks=blocks, stability=True, n_draws=10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fast = rank(obs, cands, metrics, **kw)
        monkeypatch.setattr(_PointwiseTable, "plan", classmethod(lambda cls, *a, **k: None))
        slow = rank(obs, cands, metrics, **kw)
    assert np.array_equal(fast.resampling["ranks"], slow.resampling["ranks"])
    assert fast.resampling["p_rank1"] == slow.resampling["p_rank1"]
    assert fast.order == slow.order and fast.scores == slow.scores
    assert fast.notes == slow.notes
    assert fast.stability == slow.stability


def test_pointwise_shortcut_values_are_the_metric_values():
    from error_metrics import ErrorMetrics
    obs, cands = _data(1)
    specs = [ranking._resolve_metric(n, {}, {}) for n in ("MB", "MAE", "MSE", "RMSE")]
    names = list(cands)
    table = _PointwiseTable.plan(obs, cands, names, specs, None, [])
    assert table is not None
    rng = np.random.default_rng(0)
    for _ in range(20):
        idx = rng.integers(0, obs.size, obs.size)
        for c in names:
            fast = table.values(c, idx, obs[idx])
            slow = ErrorMetrics(cands[c][idx], obs[idx]).get_metrics(["MB", "MAE", "MSE", "RMSE"])
            assert fast == dict(slow) and all(type(v) is float for v in fast.values())


def test_pointwise_shortcut_is_used_only_where_it_applies():
    obs, cands = _data(1)
    names = list(cands)

    def specs(*metrics):
        return [ranking._resolve_metric(n, {}, {}) for n in metrics]

    assert _PointwiseTable.plan(obs, cands, names, specs("MB", "MAE"), None, []) is not None
    assert _PointwiseTable.plan(obs, cands, names, specs("MB", "R"), None, []) is None
    assert _PointwiseTable.plan(obs, cands, names, specs("MAE"), {"MAE": {"x": 1}}, []) is None
    assert _PointwiseTable.plan(obs, cands, names, specs("MAE"), None, [("MAE", "w", obs)]) is None


def test_pointwise_shortcut_defers_to_the_metric_on_zero_and_non_finite_values():
    obs, cands = _data(1)
    cands["perfect"] = obs.copy()
    names = list(cands)
    specs = [ranking._resolve_metric(n, {}, {}) for n in ("MB", "MAE")]
    table = _PointwiseTable.plan(obs, cands, names, specs, None, [])
    idx = np.arange(obs.size)
    assert table.values("perfect", idx, obs[idx]) is None
    assert table.values("c0", idx[:1], obs[idx[:1]]) is None
    assert table.values("c0", idx, obs[idx]) is not None
