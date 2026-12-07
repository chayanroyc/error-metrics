"""finite_mask and cut_by_mask, and per-point cutting in rank for any metric that declares it."""
import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry, rank
from error_metrics._pairs import cut_by_mask, finite_mask


def test_finite_mask_flags_nan_and_both_infinities():
    mask = finite_mask(np.array([1.0, np.nan, np.inf, -np.inf, 2.0]))
    assert mask.tolist() == [True, False, False, False, True]


def test_finite_mask_combines_arrays():
    a = np.array([1.0, np.nan, 3.0, 4.0])
    b = np.array([1.0, 2.0, np.inf, 4.0])
    c = np.array([1.0, 2.0, 3.0, -np.inf])
    assert finite_mask(a, b, c).tolist() == [True, False, False, False]
    assert finite_mask(a, b).tolist() == [True, False, False, True]


def test_finite_mask_keeps_2d_shape():
    mask = finite_mask(np.array([[1.0, np.nan], [np.inf, 4.0]]), np.ones((2, 2)))
    assert mask.shape == (2, 2)
    assert mask.tolist() == [[True, False], [False, True]]


def test_cut_by_mask_ravels_and_keeps_dtype():
    mask = np.array([True, False, True, True])
    assert cut_by_mask([1, 2, 3, 4], mask).tolist() == [1, 3, 4]
    assert cut_by_mask(np.array([[1, 2], [3, 4]]), mask).dtype.kind == "i"
    assert cut_by_mask(np.array(["a", "b", "c", "d"]), mask).tolist() == ["a", "c", "d"]


def test_cut_by_mask_accepts_2d_mask():
    mask = np.array([[True, False], [False, True]])
    assert cut_by_mask(np.array([1.0, 2.0, 3.0, 4.0]), mask).tolist() == [1.0, 4.0]


def test_cut_by_mask_size_mismatch():
    mask = np.array([True, False, True])
    with pytest.raises(ValueError, match="expected 3 values but got 2"):
        cut_by_mask([1, 2], mask)
    with pytest.raises(KeyError):
        cut_by_mask([1, 2], mask, lambda size: KeyError(size))


def test_rank_cuts_a_custom_per_point_argument():
    seen = {}

    @MetricRegistry.register("Custom per-point probe", "PerPointProbeZ", best=0.0, per_point=("w",))
    def probe(self, w=None):
        seen.setdefault("w", []).append(np.asarray(w).copy())
        return float(np.mean(np.abs(self.predictions - self.observations) * w))

    try:
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        cands = {"a": np.array([1.5, np.nan, 3.5, 4.5, 5.5]), "b": np.array([1.0, 2.0, 3.0, np.inf, 6.0])}
        w = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        rank(cands, obs, metrics=["PerPointProbeZ"], metric_params={"PerPointProbeZ": {"w": w}})
        for got in seen["w"]:
            assert got.tolist() == [1.0, 3.0, 5.0]
        with pytest.raises(ValueError, match="PerPointProbeZ w has 3 values but there are 5 observations"):
            rank(cands, obs, metrics=["PerPointProbeZ"], metric_params={"PerPointProbeZ": {"w": w[:3]}})
    finally:
        MetricRegistry._unregister("PerPointProbeZ")
