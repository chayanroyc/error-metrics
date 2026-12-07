"""Observations and predictions must pair by what they are: same shape, and equal labels when both have them."""
import numpy as np
import pytest

from error_metrics import ErrorMetrics, error_sources, rank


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
            rank(cands, obs, ["ShapeProbeZ"], metric_params={"ShapeProbeZ": {"w": ok}})
        with pytest.raises(ValueError, match=r"ShapeProbeZ w has shape \(3, 2\) but the observations have shape \(2, 3\)"):
            rank(cands, obs, ["ShapeProbeZ"], metric_params={"ShapeProbeZ": {"w": w.reshape(3, 2)}})
        with pytest.raises(ValueError, match=r"ShapeProbeZ w has shape \(6, 1\) but the observations have shape \(6,\)"):
            rank({"a": w + 0.5, "b": w + 1.0}, w, ["ShapeProbeZ"], metric_params={"ShapeProbeZ": {"w": w.reshape(-1, 1)}})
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
