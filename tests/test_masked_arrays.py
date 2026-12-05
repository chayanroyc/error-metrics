"""NumPy masked arrays: a masked entry counts as missing, exactly like NaN."""
import dataclasses
import warnings
from collections.abc import Mapping

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry, error_sources, rank
from error_metrics.core import _spec
from tests._metric_probe_kwargs import required_kwargs

ALL_METRICS = sorted(MetricRegistry.get_all_metrics())


def _same(a, b):
    """Exact equality, with NaN equal to NaN, through tuples and lists."""
    if isinstance(a, (tuple, list)):
        return isinstance(b, (tuple, list)) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, float) and isinstance(b, float):
        return (a != a and b != b) or a == b
    return a == b


def _thaw(x):
    if isinstance(x, Mapping):
        return {k: _thaw(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [_thaw(v) for v in x]
    return x


def _fields(result):
    return _thaw({f.name: getattr(result, f.name) for f in dataclasses.fields(result)})


def _data(n=60, seed=1):
    rng = np.random.default_rng(seed)
    obs = 10 + 3 * np.sin(np.arange(n) / 4) + rng.normal(0, 0.3, n)
    pred = 0.9 * obs + 1 + rng.normal(0, 0.5, n)
    return pred, obs


def _masked_and_nan(values, positions, dtype=float):
    """The same series as a masked array (junk under the mask) and with NaN in those places."""
    mask = np.zeros(len(values), dtype=bool)
    mask[list(positions)] = True
    data = np.array(values, dtype=dtype)
    data[mask] = 12345
    return np.ma.array(data, mask=mask), np.where(mask, np.nan, np.array(values, dtype=float))


def test_reproducer():
    p = np.ma.array([1, 999, 3], mask=[0, 1, 0])
    assert ErrorMetrics(p, [1, 2, 3]).get_metrics(["MAE"])["MAE"] == 0.0


@pytest.mark.parametrize("where", ["pred", "obs", "both"])
def test_mask_on_either_side_drops_the_pair(where):
    pred, obs = _data()
    mp, np_ = _masked_and_nan(pred, [3, 10, 11])
    mo, no = _masked_and_nan(obs, [10, 20] if where != "pred" else [])
    if where == "obs":
        mp, np_ = pred, pred
    if where == "pred":
        mo, no = obs, obs
    em = ErrorMetrics(mp, mo)
    en = ErrorMetrics(np_, no)
    assert em.N == en.N < len(pred)
    assert em._n_dropped == en._n_dropped
    assert em.get_metrics(["MAE", "RMSE", "R"]) == en.get_metrics(["MAE", "RMSE", "R"])


def test_integer_masked_arrays():
    p = np.ma.array([1, 999, 3, 4], mask=[0, 1, 0, 0])
    o = np.ma.array([1, 2, 3, 9], mask=[0, 0, 0, 1])
    assert p.dtype.kind == "i"
    em = ErrorMetrics(p, o)
    assert em.N == 2
    assert em.get_metrics(["MAE"])["MAE"] == 0.0


def test_nomask_and_false_mask_change_nothing():
    pred, obs = _data()
    ref = ErrorMetrics(pred, obs).get_metrics(["MAE", "RMSE", "KGE"])
    assert ErrorMetrics(np.ma.array(pred), np.ma.array(obs)).get_metrics(["MAE", "RMSE", "KGE"]) == ref
    false = np.ma.array(pred, mask=np.zeros(len(pred), dtype=bool))
    assert ErrorMetrics(false, obs).get_metrics(["MAE", "RMSE", "KGE"]) == ref
    assert ErrorMetrics(np.ma.array([1, 2, 3]), [1, 2, 4]).N == 3


@pytest.mark.parametrize("side", ["pred", "obs", "both"])
def test_fully_masked_behaves_like_all_nan(side):
    full = np.ma.array([1.0, 2.0, 3.0], mask=True)
    ok = [1.0, 2.0, 3.0]
    nan = [np.nan] * 3
    args_m = {"pred": (full, ok), "obs": (ok, full), "both": (full, full)}[side]
    args_n = {"pred": (nan, ok), "obs": (ok, nan), "both": (nan, nan)}[side]
    with pytest.raises(ValueError) as em:
        ErrorMetrics(*args_m)
    with pytest.raises(ValueError) as en:
        ErrorMetrics(*args_n)
    assert str(em.value) == str(en.value)


def test_masked_2d_maps():
    p = np.ma.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], mask=[[0, 1, 0], [0, 0, 0]])
    o = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 9.0]])
    pn = np.where(p.mask, np.nan, p.data)
    assert ErrorMetrics(p, o).get_metrics(["MAE", "SPAEF"]) == ErrorMetrics(pn, o).get_metrics(["MAE", "SPAEF"])


ORDER_METRICS = sorted(MetricRegistry.filter(requires_time_order=True))


def test_order_dependent_metrics_exist():
    assert ORDER_METRICS


@pytest.mark.parametrize("name", ORDER_METRICS)
def test_masked_interior_point_is_a_gap_like_nan(name):
    pred, obs = _data(80, seed=3)
    mp, np_ = _masked_and_nan(pred, [30])
    em = ErrorMetrics(mp, obs)
    en = ErrorMetrics(np_, obs)
    assert em._inner_gap and en._inner_gap
    kw = {name: required_kwargs(name)} if required_kwargs(name) else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert _same(em.get_metrics([name], params=kw)[name], en.get_metrics([name], params=kw)[name])


def test_error_sources_masked_interior_equals_nan():
    pred, obs = _data(200, seed=4)
    pred = np.roll(pred, 2)
    mp, np_ = _masked_and_nan(pred, [50, 51, 120])
    mo, no = _masked_and_nan(obs, [70])
    kw = dict(max_lag=6, n_boot=50, seed=0)
    rm = error_sources(mo, mp, **kw)
    rn = error_sources(no, np_, **kw)
    assert _same(_fields(rm), _fields(rn))
    assert rm.n_used == rn.n_used < rm.n_input


def test_error_sources_integer_masked_and_nomask():
    pred, obs = _data(100, seed=5)
    ref = error_sources(obs, pred, seed=0, n_boot=0)
    assert _same(_fields(error_sources(np.ma.array(obs), np.ma.array(pred), seed=0, n_boot=0)),
                 _fields(ref))
    pi = np.ma.array(np.round(pred * 10).astype(int), mask=np.arange(100) == 5)
    pf = np.where(np.arange(100) == 5, np.nan, np.round(pred * 10))
    oi = np.round(obs * 10)
    assert _same(_fields(error_sources(oi, pi, seed=0, n_boot=0)),
                 _fields(error_sources(oi, pf, seed=0, n_boot=0)))


def test_error_sources_fully_masked_like_all_nan():
    obs = np.arange(30.0)
    with pytest.raises(ValueError) as em:
        error_sources(obs, np.ma.array(obs, mask=True))
    with pytest.raises(ValueError) as en:
        error_sources(obs, np.full(30, np.nan))
    assert str(em.value) == str(en.value)


def _rank_pair():
    pred, obs = _data(50, seed=6)
    cands_nan = {"a": pred, "b": pred + np.random.default_rng(7).normal(0, 1, 50), "c": 1.1 * pred}
    return obs, cands_nan


def test_rank_masked_candidate_equals_nan():
    obs, cands = _rank_pair()
    mb, nb = _masked_and_nan(cands["b"], [4, 9])
    mo, no = _masked_and_nan(obs, [20])
    kw = dict(metrics=["MAE", "RMSE", "R"], seed=0)
    rm = rank(mo, {**cands, "b": mb}, **kw)
    rn = rank(no, {**cands, "b": nb}, **kw)
    assert rm.ranks == rn.ranks
    assert rm.raw == rn.raw
    assert rm.notes == rn.notes
    assert str(rm) == str(rn)


def test_rank_integer_masked_and_nomask():
    obs, cands = _rank_pair()
    kw = dict(metrics=["MAE", "RMSE"], seed=0)
    ref = rank(obs, cands, **kw)
    wrapped = rank(np.ma.array(obs), {k: np.ma.array(v) for k, v in cands.items()}, **kw)
    assert str(wrapped) == str(ref)
    o = np.round(obs * 10).astype(int)
    c = {"a": np.ma.array(np.round(cands["a"] * 10).astype(int), mask=np.arange(50) == 2),
         "b": np.round(cands["b"] * 10).astype(int)}
    cn = {"a": np.where(np.arange(50) == 2, np.nan, np.round(cands["a"] * 10)),
          "b": np.round(cands["b"] * 10)}
    assert str(rank(o, c, **kw)) == str(rank(o.astype(float), cn, **kw))


def test_rank_fully_masked_like_all_nan():
    obs, cands = _rank_pair()
    with pytest.raises(ValueError) as em:
        rank(obs, {**cands, "b": np.ma.array(cands["b"], mask=True)}, metrics=["MAE"])
    with pytest.raises(ValueError) as en:
        rank(obs, {**cands, "b": np.full(50, np.nan)}, metrics=["MAE"])
    assert str(em.value) == str(en.value)


def test_rank_masked_blocks_labels_are_missing_labels():
    obs, cands = _rank_pair()
    labels = np.ma.array(np.repeat(np.arange(10), 5), mask=np.arange(50) == 3)
    with pytest.raises(ValueError, match="blocks labels"):
        rank(obs, cands, metrics=["MAE"], blocks=labels, n_resamples=20)


def test_masked_per_point_argument_is_missing_like_nan():
    pred, obs = _data(40, seed=8)
    w = np.linspace(1, 2, 40)
    mw = np.ma.array(w, mask=np.arange(40) == 5)
    nw = np.where(np.arange(40) == 5, np.nan, w)
    for weights in (mw, nw):
        with pytest.raises(ValueError, match="finite, non-negative"):
            ErrorMetrics(pred, obs).get_metrics(["INE"], params={"INE": {"weights": weights}})
    # masked at a dropped point: ignored, as NaN is
    mp, np_ = _masked_and_nan(pred, [5])
    a = ErrorMetrics(mp, obs).get_metrics(["INE"], params={"INE": {"weights": mw}})
    b = ErrorMetrics(np_, obs).get_metrics(["INE"], params={"INE": {"weights": nw}})
    assert _same(a["INE"], b["INE"])


def _all_metric_kwargs():
    return {m: required_kwargs(m) for m in ALL_METRICS if _spec(m).requires}


def test_every_metric_matches_the_nan_equivalent():
    assert len(ALL_METRICS) == 113
    pred, obs = _data(70, seed=9)
    mp, np_ = _masked_and_nan(pred, [8, 30, 31])
    mo, no = _masked_and_nan(obs, [30, 55])
    params = _all_metric_kwargs()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rm = ErrorMetrics(mp, mo).get_metrics(ALL_METRICS, params=params)
        rn = ErrorMetrics(np_, no).get_metrics(ALL_METRICS, params=params)
    bad = [m for m in ALL_METRICS if not _same(rm[m], rn[m])]
    assert not bad


def test_masked_object_array_counts_as_missing():
    from error_metrics._pairs import unmask
    arr = np.ma.array(np.array([1.0, 999.0, 3.0], dtype=object), mask=[0, 1, 0])
    out = unmask(arr)
    assert np.isnan(out[1]) and out[0] == 1.0 and out[2] == 3.0


def test_masked_bool_array_with_masked_entries_raises():
    from error_metrics._pairs import unmask
    with pytest.raises(ValueError, match="masked entries"):
        unmask(np.ma.array([True, False], mask=[0, 1]))


def test_masked_bool_array_without_masked_entries_passes():
    from error_metrics._pairs import unmask
    out = unmask(np.ma.array([True, False], mask=[0, 0]))
    assert out.tolist() == [True, False]
