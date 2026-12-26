import warnings

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning


def test_rejects_same_size_arrays_with_different_shapes():
    with pytest.raises(
        ValueError,
        match=r"same shape; got \(2, 2\) and \(4,\)",
    ):
        ErrorMetrics(np.ones((2, 2)), np.ones(4))


def test_rejects_input_with_no_valid_pairs():
    with pytest.raises(ValueError, match="No valid data points"):
        ErrorMetrics([np.nan, np.inf], [1.0, 2.0])


def test_duplicate_abbreviations_use_documented_scalar_methods():
    assert MetricRegistry.get_metric("NMBF").function.__name__ == "nmbf"


def test_linear_regression_is_undefined_for_constant_predictions():
    metrics = ErrorMetrics([2.0, 2.0, 2.0], [1.0, 2.0, 3.0])

    slope, r2 = metrics.linear_regression()

    assert np.isnan(slope)
    assert np.isnan(r2)
    assert np.isnan(metrics.lc())


def test_registry_rejects_different_function_for_existing_abbreviation():
    abbreviation = "__test_conflict__"
    try:
        @MetricRegistry.register("First", abbreviation)
        def first(self):
            return 1.0

        with pytest.raises(ValueError, match="already registered"):

            @MetricRegistry.register("Second", abbreviation)
            def second(self):
                return 2.0
    finally:
        MetricRegistry._unregister(abbreviation)


def test_registry_allows_same_qualified_method_to_reregister():
    abbreviation = "__test_reload__"
    try:
        def original(self):
            return 1.0

        replacement = lambda self: 2.0
        replacement.__qualname__ = original.__qualname__
        MetricRegistry.register("Original", abbreviation)(original)
        MetricRegistry.register("Replacement", abbreviation)(replacement)
        assert MetricRegistry.get_metric(abbreviation).function.__wrapped__ is replacement
    finally:
        MetricRegistry._unregister(abbreviation)


def _refused(name, function, match, **facts):
    """register refuses the metric and leaves the registry as it was."""
    before = dict(MetricRegistry._metrics), dict(MetricRegistry._facts)
    try:
        with pytest.raises(ValueError, match=match):
            MetricRegistry.register("Custom", name, **facts)(function)
        assert (MetricRegistry._metrics, MetricRegistry._facts) == before
    finally:
        if name not in before[0]:
            MetricRegistry._unregister(name)


def test_register_refuses_a_removed_name():
    _refused("SMA", lambda self: 1.0, "SMA was renamed in 0.2.0")


def test_register_refuses_the_name_of_a_component():
    _refused("KGE[2]", lambda self: 1.0, "names a component")


@pytest.mark.parametrize("facts", [{}, {"best": 0.0}, {"best": 0.0, "requires": ("a",)}])
def test_register_refuses_an_undeclared_required_argument(facts):
    _refused("__test_needs__", lambda self, a, k, scale=1.0: k, r"needs .*'k'.*requires=\('a', 'k'\)", **facts)


def test_all_metrics_skips_a_custom_metric_with_a_declared_argument():
    observations = np.random.default_rng(0).lognormal(size=100)
    em = ErrorMetrics(1.1 * observations + 0.1, observations)
    try:
        MetricRegistry.register("Custom", "__test_needs__", best=0.0, requires=("k",))(lambda self, k: float(k))
        assert "__test_needs__" not in em.all_metrics()
        assert em.all_metrics(params={"__test_needs__": {"k": 3}})["__test_needs__"] == 3.0
    finally:
        MetricRegistry._unregister("__test_needs__")


@pytest.mark.parametrize("facts, value", [
    ({"best": 0.0}, (1.0, 2.0)),
    ({"best": 0.0}, (np.nan, 2.0)),
    ({"best": (0.0, 0.0), "overall_first": True}, 1.0),
    ({"best": (0.0, 0.0), "overall_first": True}, (1.0, 2.0, 3.0)),
])
@pytest.mark.parametrize("predictions", [[1.0, 2.5, 3.0], [1.0, 2.0, 4.0]], ids=["ordinary", "perfect"])
def test_a_result_that_does_not_match_the_declared_best_raises(facts, value, predictions):
    try:
        MetricRegistry.register("Custom", "__test_shape__", **facts)(lambda self: value)
        with pytest.raises(ValueError, match="__test_shape__ returned .* but its best value is"):
            ErrorMetrics(predictions, [1.0, 2.0, 4.0]).get_metrics(["__test_shape__"])
    finally:
        MetricRegistry._unregister("__test_shape__")


def test_an_undefined_tuple_metric_may_return_a_single_nan():
    try:
        MetricRegistry.register("Custom", "__test_shape__", best=(0.0, 0.0), overall_first=True)(lambda self: np.nan)
        with pytest.warns(MetricWarning, match="__test_shape__ is NaN"):
            out = ErrorMetrics([1.0, 2.5, 3.0], [1.0, 2.0, 4.0]).get_metrics(["__test_shape__"])
        assert np.isnan(out["__test_shape__"]).tolist() == [True, True]
    finally:
        MetricRegistry._unregister("__test_shape__")


def test_pearson_calculation_is_cached(monkeypatch):
    calls = 0
    original = np.corrcoef

    def counting_corrcoef(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(np, "corrcoef", counting_corrcoef)
    metrics = ErrorMetrics([1.1, 2.0, 3.2], [1.0, 2.0, 3.0])
    metrics.correlation_coefficient()
    metrics.lccc()
    assert calls == 1


@pytest.mark.parametrize(
    "method_name",
    ["mean_absolute_scaled_error", "theils_u2"],
)
def test_time_ordered_metric_warns_after_pairs_are_dropped(method_name):
    metrics = ErrorMetrics([1.0, np.nan, 3.0, 4.0], [1.0, 2.0, 2.5, 4.2])
    with pytest.warns(RuntimeWarning, match="uneven"):
        getattr(metrics, method_name)()


def test_safe_divide_returns_nan_for_zero_denominator():
    from error_metrics.core import _safe_divide

    with np.errstate(all="raise"):
        assert np.isnan(_safe_divide(1.0, 0.0))


def test_zero_denominator_metrics_return_nan():
    metrics = ErrorMetrics([1.0, 2.0], [0.0, 0.0])
    # LCCC uses population moments, so flat observations give 0 rather than NaN.
    assert metrics.lccc() == 0.0
    for method, abbr in (("ev", "EV"), ("nmse", "NMSE"), ("coefficient_of_residual_mass", "CRM"),
                         ("efficiency_coefficient", "EC"), ("coefficient_of_determination", "R2")):
        with pytest.warns(MetricWarning, match=rf"^{abbr} is NaN"):
            assert np.isnan(getattr(metrics, method)())
