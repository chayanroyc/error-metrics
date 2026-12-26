"""Observations and predictions must pair by what they are: same shape, and equal labels when both have them."""
import itertools

import numpy as np
import pytest

from error_metrics import ErrorMetrics, error_sources, grouped_metrics, rank


def _cands():
    return {"x": np.array([1.1, 2.1, 2.9, 4.2, 5.1, 5.8]), "y": np.array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5])}


# ---- shapes -------------------------------------------------------------------------------------
def test_rank_rejects_transposed_candidate():
    a23 = np.arange(6.0).reshape(2, 3)
    with pytest.raises(ValueError, match=r"candidate 'x' has shape \(3, 2\) but the observations have shape \(2, 3\)"):
        rank({"x": a23.T, "y": a23}, a23, ["MAE", "RMSE"])


def test_rank_rejects_1d_candidate_for_2d_observations():
    o2d = np.arange(6.0).reshape(2, 3) + np.arange(6.0).reshape(2, 3) ** 2
    with pytest.raises(ValueError, match=r"candidate 'x' has shape \(6,\) but the observations have shape \(2, 3\)"):
        rank({"x": o2d.ravel() + 0.1, "y": o2d.T.ravel()}, o2d, ["MAE", "RMSE"])


def test_rank_n_versus_n_by_1_raises_like_error_metrics():
    obs = np.arange(1.0, 7.0)
    with pytest.raises(ValueError, match=r"has shape \(6, 1\) but the observations have shape \(6,\)"):
        rank({"x": (obs + 0.1).reshape(-1, 1), "y": obs + 0.2}, obs, ["MAE", "RMSE"])
    with pytest.raises(ValueError, match="same shape"):
        ErrorMetrics(obs.reshape(-1, 1), obs)


def test_rank_same_shape_2d_and_plain_lists_still_work():
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(4, 5))
    res = rank({"x": obs + 0.1, "y": obs + rng.normal(size=(4, 5))}, obs, ["MAE", "RMSE"])
    assert res.order[0] == "x"
    res = rank({"x": [1.1, 2.1, 3.1, 4.1], "y": [2, 3, 4, 5]}, [1, 2, 3, 4], ["MAE"])
    assert res.order[0] == "x"


def test_rank_per_point_and_blocks_shape():
    from error_metrics import MetricRegistry

    @MetricRegistry.register("Shape probe", "ShapeProbeZ", best=0.0, per_point=("w",))
    def probe(self, w=None):
        return float(np.mean(np.abs(self.predictions - self.observations) * np.asarray(w)))

    try:
        obs = np.arange(1.0, 7.0).reshape(2, 3)
        cands = {"a": obs + 0.5, "b": obs + 1.0}
        w = np.arange(1.0, 7.0)
        for ok in (w.reshape(2, 3), w):  # shape of the observations, or 1-D with one value per observation
            rank(cands, obs, ["ShapeProbeZ"], params={"ShapeProbeZ": {"w": ok}})
        with pytest.raises(ValueError, match=r"ShapeProbeZ w has shape \(3, 2\) but the observations have shape \(2, 3\)"):
            rank(cands, obs, ["ShapeProbeZ"], params={"ShapeProbeZ": {"w": w.reshape(3, 2)}})
        with pytest.raises(ValueError, match=r"ShapeProbeZ w has shape \(6, 1\) but the observations have shape \(6,\)"):
            rank({"a": w + 0.5, "b": w + 1.0}, w, ["ShapeProbeZ"], params={"ShapeProbeZ": {"w": w.reshape(-1, 1)}})
    finally:
        MetricRegistry._unregister("ShapeProbeZ")


def test_rank_blocks_labels_shape():
    rng = np.random.default_rng(1)
    obs = rng.normal(size=(4, 5))
    cands = {"a": obs + 0.1 * rng.normal(size=(4, 5)), "b": obs + 0.5 * rng.normal(size=(4, 5))}
    labels = np.repeat(np.arange(4), 5)
    rank(cands, obs, ["MAE"], blocks=labels, n_resamples=20, seed=0)
    rank(cands, obs, ["MAE"], blocks=labels.reshape(4, 5), n_resamples=20, seed=0)
    with pytest.raises(ValueError, match=r"blocks has shape \(5, 4\) but the observations have shape \(4, 5\)"):
        rank(cands, obs, ["MAE"], blocks=labels.reshape(5, 4), n_resamples=20, seed=0)


# ---- pandas -------------------------------------------------------------------------------------
def test_error_metrics_rejects_reordered_pandas_index():
    pd = pytest.importorskip("pandas")
    obs = pd.Series([1.0, 2, 3], index=[0, 1, 2])
    pred = pd.Series([3.0, 2, 1], index=[2, 1, 0])
    with pytest.raises(ValueError, match=r"indexes of the observations and the predictions differ; align them first, e\.g\. pred = pred\.reindex\(obs\.index\)"):
        ErrorMetrics(pred, obs)
    assert ErrorMetrics(pred.reindex(obs.index), obs).get_metrics(["MAE"])["MAE"] == 0.0


def test_error_metrics_rejects_disjoint_pandas_index():
    pd = pytest.importorskip("pandas")
    with pytest.raises(ValueError, match="indexes of the observations and the predictions differ"):
        ErrorMetrics(pd.Series([1.0, 2, 3], index=list("xyz")), pd.Series([1.0, 2, 3], index=list("abc")))


def test_rank_rejects_mismatched_pandas_index():
    pd = pytest.importorskip("pandas")
    obs = pd.Series(np.arange(1.0, 7.0), index=list("abcdef"))
    good = obs + 0.1
    bad = pd.Series(good.to_numpy(), index=list("fedcba"))
    with pytest.raises(ValueError, match=r"indexes of the observations and candidate 'y' differ"):
        rank({"x": good, "y": bad}, obs, ["MAE", "RMSE"])
    assert rank({"x": good, "y": bad.reindex(obs.index) + 1}, obs, ["MAE", "RMSE"]).order[0] == "x"


def test_equal_pandas_index_and_one_sided_index_work():
    pd = pytest.importorskip("pandas")
    idx = pd.date_range("2020-01-01", periods=4)
    obs = pd.Series([1.0, 2, 3, 4], index=idx)
    pred = pd.Series([1.5, 2, 3, 5], index=idx)
    assert ErrorMetrics(pred, obs).get_metrics(["MAE"])["MAE"] == pytest.approx(0.375)
    # Only one input has an index: values pair by position.
    assert ErrorMetrics(pred.to_numpy(), obs).get_metrics(["MAE"])["MAE"] == pytest.approx(0.375)
    assert ErrorMetrics(pred, obs.to_numpy().tolist()).get_metrics(["MAE"])["MAE"] == pytest.approx(0.375)
    # A list has an ``index`` method, which is not an index.
    assert ErrorMetrics([1.5, 2, 3, 5], [1.0, 2, 3, 4]).get_metrics(["MAE"])["MAE"] == pytest.approx(0.375)


def test_pandas_dataframe_columns_must_match():
    pd = pytest.importorskip("pandas")
    obs = pd.DataFrame({"a": [1.0, 2], "b": [3.0, 4]})
    with pytest.raises(ValueError, match="columns of the observations and the predictions differ"):
        ErrorMetrics(obs.rename(columns={"a": "z"}), obs)
    ErrorMetrics(obs + 0.5, obs)


def test_error_sources_rejects_mismatched_pandas_index():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    o = rng.normal(size=60)
    p = o + 0.3 * rng.normal(size=60)
    obs = pd.Series(o, index=range(60))
    with pytest.raises(ValueError, match="indexes of the observations and the predictions differ"):
        error_sources(pd.Series(p, index=range(1, 61)), obs)
    error_sources(pd.Series(p, index=range(60)), obs)


# ---- xarray, by duck typing (xarray is not a dependency) ------------------------------------------
class _FakeDataArray:
    """The attributes the check reads from an xarray DataArray: dims, coords, and an array view."""

    def __init__(self, values, dims, coords):
        self._values = np.asarray(values, dtype=float)
        self.dims = tuple(dims)
        self.coords = {k: np.asarray(v) for k, v in coords.items()}
        self.shape = self._values.shape

    def __array__(self, dtype=None, copy=None):
        return self._values if dtype is None else self._values.astype(dtype)


def test_fake_dataarray_dims_and_coords_must_match():
    v = np.arange(1.0, 7.0).reshape(2, 3)
    coords = {"y": [0, 1], "x": [10, 20, 30]}
    obs = _FakeDataArray(v, ("y", "x"), coords)
    ErrorMetrics(_FakeDataArray(v + 1, ("y", "x"), coords), obs)
    with pytest.raises(ValueError, match="dimensions"):
        ErrorMetrics(_FakeDataArray(v, ("x", "y"), coords), obs)
    with pytest.raises(ValueError, match=r"coordinate 'x' differs between the observations and the predictions"):
        ErrorMetrics(_FakeDataArray(v + 1, ("y", "x"), {"y": [0, 1], "x": [10, 20, 31]}), obs)
    with pytest.raises(ValueError, match=r"coordinate 'y' differs between the observations and candidate 'b'"):
        rank({"a": _FakeDataArray(v + 1, ("y", "x"), coords),
                   "b": _FakeDataArray(v + 2, ("y", "x"), {"y": [1, 0], "x": [10, 20, 30]})}, obs, ["MAE"])
    # One side without coordinates pairs by position.
    ErrorMetrics(_FakeDataArray(v + 1, ("y", "x"), {}), obs)


def test_real_dataarray_when_xarray_is_installed():
    xr = pytest.importorskip("xarray")
    v = np.arange(1.0, 7.0).reshape(2, 3)
    obs = xr.DataArray(v, dims=("y", "x"), coords={"y": [0, 1], "x": [10, 20, 30]})
    ErrorMetrics(obs + 1, obs)
    sq = xr.DataArray(np.arange(9.0).reshape(3, 3), dims=("y", "x"))
    with pytest.raises(ValueError, match="dimensions"):
        ErrorMetrics(sq.rename(y="x", x="y"), sq)
    with pytest.raises(ValueError, match="coordinate 'x' differs"):
        ErrorMetrics(obs.assign_coords(x=[10, 20, 31]), obs)
    with pytest.raises(ValueError, match="coordinate 'y' differs"):
        rank({"a": obs + 1, "b": obs.assign_coords(y=[1, 0])}, obs, ["MAE"])
    ErrorMetrics(obs.reindex_like(obs), obs)
    ErrorMetrics(xr.DataArray(v + 1, dims=("y", "x")), obs)  # no coordinates on one side: by position


# ---- xarray dimensions: the advice in the message must work ----------------------------------------
def _grid(xr, dims=("a", "b"), shape=(6, 6), seed=0):
    return xr.DataArray(np.random.default_rng(seed).normal(size=shape), dims=dims)


def _advice(call, start="e.g. "):
    """(message, the code that the message suggests) of the ValueError that ``call`` raises."""
    with pytest.raises(ValueError, match="have dimensions") as info:
        call()
    text = str(info.value)
    return text, (text.split(start, 1)[1].split(" = ", 1)[1].split(", or, to pair")[0].rstrip(".") if start in text else None)


def _calls(obs):
    """name: a function that uses its argument in that place, next to observations ``obs``."""
    pred = obs + 0.1
    return {
        "pred": lambda x: ErrorMetrics(x, obs).get_metrics(["RMSE"]),
        "candidate": lambda x: rank({"x": x, "y": pred}, obs, ["RMSE"], n_resamples=0),
        "blocks": lambda x: rank({"x": pred, "y": obs + 0.2}, obs, ["RMSE"], blocks=x, n_resamples=20, seed=0),
        "point_weights": lambda x: ErrorMetrics(pred, obs, point_weights=x),
    }


def _values(xr, name, dims, shape):
    if name == "blocks":
        size = int(np.prod(shape))
        return xr.DataArray((np.arange(size) * 6 // size).reshape(shape), dims=dims)
    return abs(_grid(xr, dims, shape, seed=1))


@pytest.mark.parametrize("name", ["pred", "candidate", "blocks", "point_weights"])
def test_transposed_dataarray_gets_the_advice_to_transpose_and_it_works(name):
    xr = pytest.importorskip("xarray")
    obs = _grid(xr)
    call, turned = _calls(obs)[name], _values(xr, name, ("b", "a"), (6, 6))
    text, code = _advice(lambda: call(turned))
    assert ".transpose(" in text
    assert "to_numpy" not in text   # on a square grid that would pair the wrong points without an error
    call(eval(code, {"obs": obs, "pred": turned, "blocks": turned, "point_weights": turned}))


@pytest.mark.parametrize("name", ["pred", "candidate", "blocks", "point_weights"])
def test_dataarray_with_another_dimension_name_gets_the_advice_to_rename_and_it_works(name):
    xr = pytest.importorskip("xarray")
    obs = _grid(xr)
    call, other = _calls(obs)[name], _values(xr, name, ("a", "q"), (6, 6))
    text, code = _advice(lambda: call(other))
    assert ".rename(" in text and "transpose" not in text
    call(eval(code, {"obs": obs, "pred": other, "blocks": other, "point_weights": other}))


def test_near_with_another_dimension_name_gets_the_advice_to_rename_and_it_works():
    xr = pytest.importorskip("xarray")
    obs = _grid(xr, ("t",), (60,))
    pred = obs + _grid(xr, ("t",), (60,), seed=2)
    for near in ({"x": _grid(xr, ("u",), (60,), seed=3)}, {"x": _grid(xr, ("u", "axis"), (60, 2), seed=3)}):
        text, code = _advice(lambda: error_sources(pred, obs, near=near))
        assert ".rename(" in text and "transpose" not in text
        error_sources(pred, obs, near={"x": eval(code, {"near": near})})


def test_no_advice_that_cannot_work_when_the_number_of_dimensions_differs():
    xr = pytest.importorskip("xarray")
    obs = _grid(xr, ("t",), (60,))
    pred = obs + 0.1
    blocks = _values(xr, "blocks", ("t", "m"), (60, 2))
    lat = _grid(xr, ("axis", "t"), (2, 60))
    for call in (lambda: rank({"x": pred, "y": obs + 0.2}, obs, ["RMSE"], blocks=blocks),
                 lambda: ErrorMetrics(pred, obs).get_metrics(["RMSE"], ci=0.9, blocks=blocks),
                 lambda: error_sources(pred, obs, near={"x": _grid(xr, ("t", "axis", "z"), (60, 2, 2))}),
                 lambda: error_sources(pred, obs, near={"x": {"lat": lat, "lon": obs}}),
                 lambda: error_sources(pred, obs, near={"x": (lat, obs)})):
        text, code = _advice(call)
        assert code is None
        assert not any(word in text for word in ("transpose", "rename", "to_numpy"))


def test_flat_blocks_for_a_grid_get_the_advice_to_pair_by_position_and_it_works():
    xr = pytest.importorskip("xarray")
    obs = _grid(xr)
    call, flat = _calls(obs)["blocks"], _values(xr, "blocks", ("p",), (36,))
    text, code = _advice(lambda: call(flat))
    assert code is None and "pass blocks.to_numpy()" in text
    call(flat.to_numpy())


def test_the_message_on_dimensions_uses_the_right_verb():
    xr = pytest.importorskip("xarray")
    obs = _grid(xr)
    assert "but the predictions have dimensions ('b', 'a')" in _advice(lambda: ErrorMetrics(_grid(xr, ("b", "a")), obs))[0]
    assert "but candidate 'x' has dimensions ('b', 'a')" in _advice(lambda: _calls(obs)["candidate"](_grid(xr, ("b", "a"))))[0]


@pytest.mark.parametrize("dims", list(itertools.permutations(("a", "b", "c"))))
@pytest.mark.parametrize("renamed", [None, "a", "b", "c"])
def test_advice_never_pairs_the_wrong_points(dims, renamed):
    """Every order of three equally long dimensions, with one of them renamed or none: the advice gives the right pairs."""
    xr = pytest.importorskip("xarray")
    obs = xr.DataArray(np.arange(64.0).reshape(4, 4, 4), dims=("a", "b", "c"))
    other = obs.transpose(*dims)
    if renamed:
        other = other.rename({renamed: "q"})
    if other.dims == obs.dims:
        return
    for name, call in {"pred": lambda x: ErrorMetrics(x, obs), "blocks": lambda x: ErrorMetrics(obs, obs).get_metrics(["RMSE"], ci=0.9, blocks=x)}.items():
        text, code = _advice(lambda: call(other))
        fixed = eval(code, {"obs": obs, "pred": other, "blocks": other})
        np.testing.assert_array_equal(fixed.to_numpy(), obs.to_numpy())
        call(fixed)
        if "to_numpy" in text:
            np.testing.assert_array_equal(other.to_numpy(), obs.to_numpy())


def test_no_code_is_suggested_when_two_names_differ():
    """Which of the two is which cannot be known, and a wrong guess would pair the wrong points on a square grid."""
    xr = pytest.importorskip("xarray")
    obs = _grid(xr)
    for name in ("pred", "candidate", "blocks", "point_weights"):
        text, code = _advice(lambda: _calls(obs)[name](_values(xr, name, ("lon", "lat"), (6, 6))))
        assert code is None and "to_numpy" not in text


def test_advice_works_when_the_other_input_already_has_a_coordinate_of_that_name():
    xr = pytest.importorskip("xarray")
    t = np.arange(60)
    obs = _grid(xr, ("t",), (60,)).assign_coords(t=t)
    pred = xr.DataArray(obs.to_numpy() + 0.5, dims="s", coords={"s": t + 100, "t": ("s", t)})
    text, code = _advice(lambda: ErrorMetrics(pred, obs))
    assert ErrorMetrics(eval(code, {"pred": pred}), obs).get_metrics(["MB"])["MB"] == pytest.approx(0.5)
    text, code = _advice(lambda: ErrorMetrics(pred.drop_vars("t").assign_coords(t=3), obs))   # one value: no code can work
    assert code is None


def test_advice_for_columns_finds_the_dimension_of_the_points():
    xr = pytest.importorskip("xarray")
    obs = _grid(xr, ("t",), (60,))
    pred = obs + _grid(xr, ("t",), (60,), seed=2)
    xy = _grid(xr, ("t", "axis"), (60, 2), seed=3)
    want = error_sources(pred, obs, seed=0, near={"x": xy}).correlations
    near = {"x": xy.rename(t="u").T}
    text, code = _advice(lambda: error_sources(pred, obs, near=near))
    assert "to_numpy" not in text
    assert error_sources(pred, obs, seed=0, near={"x": eval(code, {"near": near, "obs": obs})}).correlations == want
    text, code = _advice(lambda: error_sources(pred, obs, near={"x": _grid(xr, ("u", "axis"), (60, 60))}))   # cannot be known
    assert code is None and "to_numpy" not in text


# ---- the climatology and the weights of INE ----------------------------------------------------------
def _ine_calls(obs, pred):
    """The ways to INE with per-observation arguments."""
    site = np.repeat(np.arange(12), 5)
    return {
        "method": lambda **k: ErrorMetrics(pred, obs).information_noise(**k),
        "get_metrics": lambda **k: ErrorMetrics(pred, obs).get_metrics(["INE"], params={"INE": k}),
        "intervals": lambda **k: ErrorMetrics(pred, obs).get_metrics(["INE"], params={"INE": k}, ci=0.9, n_boot=10, seed=0),
        "rank": lambda **k: rank({"x": pred, "y": obs + 1}, obs, ["INE"], params={"INE": k}, n_resamples=0),
        "rank with groups": lambda **k: rank({"x": pred, "y": obs + 1}, obs, ["INE[0]"], params={"INE": k}, groups=site, n_resamples=0),
        "grouped_metrics": lambda **k: grouped_metrics(pred, obs, ["INE"], site, params={"INE": k}),
    }


@pytest.mark.parametrize("key", ["climatology", "weights"])
@pytest.mark.parametrize("library", ["pandas", "xarray"])
def test_ine_arguments_in_another_order_are_refused_and_never_paired_by_position(library, key):
    module = pytest.importorskip(library)
    rng = np.random.default_rng(4)
    values = rng.gamma(4, 2, 60)
    make = module.Series if library == "pandas" else (lambda v: module.DataArray(v, dims="t", coords={"t": np.arange(60)}))
    obs, pred, extra = make(values), make(values + rng.normal(size=60)), make(np.linspace(1, 9, 60))
    plain = _ine_calls(obs.to_numpy(), pred.to_numpy())
    for name, call in _ine_calls(obs, pred).items():
        with pytest.raises(ValueError, match=f"INE {key}.*align them first") as info:
            call(**{key: extra[::-1]})
        fixed = eval(str(info.value).split("e.g. ", 1)[1].split(" = ", 1)[1].rstrip("."), {key: extra[::-1], "obs": obs})
        assert str(call(**{key: fixed})) == str(plain[name](**{key: extra.to_numpy()})), name
        call(**{key: extra.to_numpy()[::-1]})   # without labels the values pair by position
    ErrorMetrics(pred, obs).get_metrics(["INE"], params={"INE": {"climatology": make(values).mean()}})   # one number
