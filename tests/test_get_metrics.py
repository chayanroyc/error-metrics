"""get_metrics and all_metrics: validation, rounding, params, no swallowing, NAE removal."""
import re

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning
from error_metrics.core import _spec

PRED = [1.2, 1.8, 3.2, 3.9, 5.1]
OBS = [1.0, 2.0, 3.0, 4.0, 5.0]
# Five points and the default 10 bins: both histogram metrics warn.
PHI_NOTE = "PHI has 5 points but 10 bins, so at least 5 bins are empty."
SUSE_NOTE = "SUSE has 5 points but 10 bins, so at least 5 bins are empty."


@pytest.fixture
def em():
    return ErrorMetrics(PRED, OBS)


def test_default_is_full_precision(em):
    result = em.get_metrics(["MAE", "RMSE"])
    assert result["MAE"] == float(em.mean_absolute_error())
    assert result["RMSE"] == float(em.root_mean_squared_error())
    assert result["RMSE"] != round(result["RMSE"], 2)


def test_int_round_factor_rounds_floats_and_tuples(em):
    result = em.get_metrics(["RMSE", "KGE", "MEAN"], round_factor=3)
    assert result["RMSE"] == round(em.root_mean_squared_error(), 3)
    assert all(v == round(v, 3) for v in result["KGE"])
    assert isinstance(result["KGE"], tuple)
    assert result["MEAN"] == tuple(round(v, 3) for v in em.meann())
    assert em.get_metrics(["RMSE"], round_factor=0)["RMSE"] == 0.0


@pytest.mark.parametrize("bad", [-1, 1.5, "2", True, np.nan])
def test_bad_round_factor_raises(em, bad):
    with pytest.raises(ValueError, match="round_factor"):
        em.get_metrics(["MAE"], round_factor=bad)


def test_unknown_name_raises_with_close_matches(em):
    with pytest.raises(ValueError, match="Unknown metric 'MAEE'.*MAE"):
        em.get_metrics(["MAEE"])
    with pytest.raises(ValueError, match="Unknown metric"):
        em.get_metrics(["ZZZZZZ"])


def test_names_are_validated_before_computing(em, monkeypatch):
    calls = []
    original = MetricRegistry._metrics["MAE"].function
    monkeypatch.setitem(
        MetricRegistry._metrics, "MAE",
        MetricRegistry._metrics["MAE"].__class__(
            name="MAE", function=lambda self: calls.append(1) or original(self),
            description="", abbreviation="MAE"),
    )
    with pytest.raises(ValueError):
        em.get_metrics(["MAE", "NOPE"])
    with pytest.raises(ValueError):
        em.get_metrics(["MAE"], round_factor=-1)
    with pytest.raises(ValueError):
        em.get_metrics(["MAE"], params={"RMSE": {}})
    assert calls == []


def test_string_instead_of_list_raises(em):
    with pytest.raises(ValueError, match="list of abbreviations"):
        em.get_metrics("MAE")


def test_nae_is_removed(em):
    message = "NAE was removed in 0.2.0. Use FAE, which computes the same formula."
    with pytest.raises(ValueError) as info:
        em.get_metrics(["MAE", "NAE"])
    assert str(info.value) == message
    with pytest.raises(ValueError) as info:
        MetricRegistry.get_metric("NAE")
    assert str(info.value) == message


@pytest.mark.parametrize("old, new", [("MSDdec", "MSDdecomposition"), ("SMA", "SMAdecomposition")])
def test_renamed_metrics_point_to_the_new_name(em, old, new):
    message = f"{old} was renamed in 0.2.0. Use {new}."
    with pytest.raises(ValueError) as info:
        em.get_metrics([old])
    assert str(info.value) == message
    with pytest.raises(ValueError) as info:
        MetricRegistry.get_metric(old)
    assert str(info.value) == message
    assert "NAE" not in MetricRegistry.get_all_metrics()
    assert not hasattr(ErrorMetrics, "normalized_absolute_error")
    with pytest.warns(MetricWarning, match=re.escape(PHI_NOTE)):
        with pytest.warns(MetricWarning, match=re.escape(SUSE_NOTE)):
            assert "NAE" not in em.all_metrics()


def test_params_are_passed_as_keywords(em):
    result = em.get_metrics(["NMAEp", "PHI", "MASE"], params={
        "NMAEp": {"p": 2.0}, "PHI": {"n_bins": 5}, "MASE": {"m": 2}})
    assert result["NMAEp"] == em.nmaep(p=2.0)
    assert result["PHI"] == em.phi(n_bins=5)
    assert result["MASE"] == em.mean_absolute_scaled_error(m=2)
    assert result["NMAEp"] != em.get_metrics(["NMAEp"])["NMAEp"]


def test_all_metrics_accepts_params_and_round_factor(em):
    with pytest.warns(MetricWarning, match=re.escape(PHI_NOTE)):
        with pytest.warns(MetricWarning, match=re.escape(SUSE_NOTE)):
            result = em.all_metrics(round_factor=2, params={"NMAEp": {"p": 2.0}})
    assert result["NMAEp"] == round(em.nmaep(p=2.0), 2)
    # Metrics that declare requires need an argument, so all_metrics() skips them without an entry.
    needs_argument = {a for a in MetricRegistry.get_all_metrics() if _spec(a).requires}
    assert needs_argument == {"EventScores", "PinballLoss"}
    assert set(result) == set(MetricRegistry.get_all_metrics()) - needs_argument


def test_bad_params_raise(em):
    with pytest.raises(ValueError, match="not in metric_names"):
        em.get_metrics(["MAE"], params={"RMSE": {}})
    with pytest.raises(ValueError, match="must be a dict"):
        em.get_metrics(["MAE"], params={"MAE": [1]})
    with pytest.raises(ValueError, match="params must be"):
        em.get_metrics(["MAE"], params=[("MAE", {})])
    with pytest.raises(ValueError) as info:
        em.get_metrics(["MASE"], params={"MASE": {"n": 1}})
    assert str(info.value) == "MASE does not accept 'n'. Accepted: m."
    with pytest.raises(ValueError) as info:
        em.get_metrics(["MAE"], params={"MAE": {"bogus": 1}})
    assert str(info.value) == "MAE does not accept 'bogus'. Accepted: none."


def test_results_are_plain_python_values(em):
    result = em.get_metrics(["MAE", "KGE", "MEAN", "R"])
    assert type(result["MAE"]) is float
    assert all(type(v) is float for v in result["KGE"] + result["MEAN"])
    nan = ErrorMetrics([1.0, 2.0, 3.0], [2.0, 2.0, 2.0])
    with pytest.warns(MetricWarning):
        value = nan.get_metrics(["R"])["R"]
    assert type(value) is float and np.isnan(value)
    with pytest.warns(MetricWarning, match=re.escape(PHI_NOTE)):
        with pytest.warns(MetricWarning, match=re.escape(SUSE_NOTE)):
            values = em.all_metrics().values()
    assert all(type(v) in (float, tuple, int, bool) for v in values)


def test_argument_errors_propagate(em):
    with pytest.raises(ValueError, match="m must be an integer >= 1"):
        em.get_metrics(["MASE"], params={"MASE": {"m": 0}})


def test_unexpected_exceptions_propagate(em):
    name = "__get_metrics_boom__"
    MetricRegistry.register("Boom", name)(lambda self: (_ for _ in ()).throw(KeyError("k")))
    try:
        with pytest.raises(KeyError):
            em.get_metrics([name])
    finally:
        MetricRegistry._unregister(name)


def test_data_problems_still_give_nan_and_warning():
    flat = ErrorMetrics([1.0, 2.0, 3.0], [2.0, 2.0, 2.0])
    with pytest.warns(MetricWarning, match="R is NaN"):
        result = flat.get_metrics(["R", "MAE"])
    assert np.isnan(result["R"])
    assert result["MAE"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("complex_value", [1j, 1 + 0j, np.complex128(1)])
@pytest.mark.parametrize("call", [
    lambda em, v: em.nmaep(p=v),
    lambda em, v: em.mean_absolute_scaled_error(m=v),
    lambda em, v: em.residual_standard_error(p=v),
    lambda em, v: em.phi(n_bins=v),
    lambda em, v: em.suse(n_bins=v),
    lambda em, v: em.ksi(normed=v),
    lambda em, v: em.over_metric(normed=v),
])
def test_complex_arguments_raise_argument_error(em, call, complex_value):
    from error_metrics.core import _ArgumentError
    with pytest.raises(_ArgumentError, match="real number"):
        call(em, complex_value)


def test_complex_through_params_raises(em):
    with pytest.raises(ValueError, match="real number"):
        em.get_metrics(["NMAEp"], params={"NMAEp": {"p": 1j}})


def test_non_string_names_raise_value_error(em):
    with pytest.raises(ValueError, match="Metric names must be strings, got list."):
        em.get_metrics(["MAE", ["x"]])
    with pytest.raises(ValueError, match="got int"):
        em.get_metrics([1])
