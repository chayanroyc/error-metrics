"""get_metrics and all_metrics: validation, rounding, params, no swallowing, NAE removal."""
import re

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning, rank, rank_table
from error_metrics._helpers import _REMOVED_METRICS
from _registry_helpers import NEEDS_ARGUMENT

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


@pytest.mark.parametrize("old, new", [("MSDdec", "MSDdecomposition"), ("SMA", "SMAdecomposition"), ("FBmean", "FBCH")])
@pytest.mark.filterwarnings("ignore::error_metrics.MetricWarning")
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


@pytest.mark.parametrize("name", sorted(_REMOVED_METRICS))
@pytest.mark.parametrize("suffix", ["", "[0]"])
def test_rank_gives_the_registry_message_for_every_removed_name(name, suffix):
    candidates = {"a": PRED, "b": [1.5, 2.5, 3.5, 4.5, 5.5]}
    with pytest.raises(ValueError) as info:
        rank(candidates, OBS, ["MAE", name + suffix])
    assert str(info.value) == _REMOVED_METRICS[name]
    with pytest.raises(ValueError) as info:
        rank(candidates, OBS, [name + suffix], ideals={name + suffix: 0.0})
    assert str(info.value) == _REMOVED_METRICS[name]


@pytest.mark.parametrize("name", sorted(_REMOVED_METRICS))
def test_rank_table_accepts_a_user_column_named_like_a_removed_metric(name):
    scores = {"a": {name: 0.1, "MAE": 1.0}, "b": {name: 0.2, "MAE": 2.0}}
    assert rank_table(scores, [name, "MAE"], ideals={name: 0.0}).ranks == {"a": 1, "b": 2}
    with pytest.raises(ValueError) as info:
        rank_table(scores, [name, "MAE"])
    assert str(info.value) == _REMOVED_METRICS[name]


def test_fbmean_is_not_registered_and_fbch_is():
    registry = MetricRegistry.get_all_metrics()
    assert "FBmean" not in registry and "FBCH" in registry
    assert registry["FBCH"].name == "Fractional Bias of the Means"
    assert not hasattr(ErrorMetrics, "fbmean") and hasattr(ErrorMetrics, "fractional_bias_of_means")


def test_params_are_passed_as_keywords(em):
    result = em.get_metrics(["NMAEp", "PHI", "MASE"], params={
        "NMAEp": {"p": 2.0}, "PHI": {"n_bins": 5}, "MASE": {"m": 2}})
    assert result["NMAEp"] == em.nmaep(p=2.0)
    assert result["PHI"] == em.phi(n_bins=5)
    assert result["MASE"] == em.mean_absolute_scaled_error(m=2)
    assert result["NMAEp"] != em.get_metrics(["NMAEp"])["NMAEp"]


@pytest.mark.filterwarnings("ignore::error_metrics.MetricWarning")
def test_all_metrics_accepts_params_and_round_factor(em):
    with pytest.warns(MetricWarning, match=re.escape(PHI_NOTE)):
        with pytest.warns(MetricWarning, match=re.escape(SUSE_NOTE)):
            result = em.all_metrics(round_factor=2, params={"NMAEp": {"p": 2.0}})
    assert result["NMAEp"] == round(em.nmaep(p=2.0), 2)
    # Metrics that declare requires need an argument, so all_metrics() skips them without an entry.
    assert NEEDS_ARGUMENT
    assert set(result) == set(MetricRegistry.get_all_metrics()) - NEEDS_ARGUMENT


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


@pytest.mark.filterwarnings("ignore::error_metrics.MetricWarning")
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


def test_component_name_returns_one_scalar_under_its_own_key(em):
    full = em.get_metrics(["KGE"])["KGE"]
    out = em.get_metrics(["KGE[2]", "KGE[0]"])
    assert list(out) == ["KGE[2]", "KGE[0]"]
    assert out["KGE[2]"] == full[2] and out["KGE[0]"] == full[0]
    assert isinstance(out["KGE[2]"], float)


def test_base_and_component_compute_the_base_once(em, monkeypatch):
    calls = []
    original = MetricRegistry.get_all_metrics()["KGE"].function

    def counted(self, **kwargs):
        calls.append(1)
        return original(self, **kwargs)

    monkeypatch.setattr(MetricRegistry.get_all_metrics()["KGE"], "function", counted)
    out = em.get_metrics(["KGE", "KGE[1]", "KGE[3]"])
    assert len(calls) == 1
    assert out["KGE[1]"] == out["KGE"][1] and out["KGE[3]"] == out["KGE"][3]


def test_component_rounding_and_params_use_the_base_name(em):
    out = em.get_metrics(["MSPAEF[0]"], round_factor=2)
    assert out["MSPAEF[0]"] == round(em.get_metrics(["MSPAEF"])["MSPAEF"][0], 2)
    rng = np.random.default_rng(0)
    obs = rng.normal(size=40)
    big = ErrorMetrics(obs + rng.normal(size=40), obs)
    out = big.get_metrics(["SPAEF[3]", "SPAEF"], params={"SPAEF": {"n_bins": 8}})
    default = big.get_metrics(["SPAEF[3]"])
    assert out["SPAEF[3]"] == out["SPAEF"][3]
    assert out["SPAEF[3]"] != default["SPAEF[3]"]


def test_params_keyed_by_a_component_name_raise(em):
    with pytest.raises(ValueError, match="base abbreviation"):
        em.get_metrics(["KGE[2]"], params={"KGE[2]": {}})
    with pytest.raises(ValueError, match="base abbreviation"):
        em.get_metrics(["MAE"], params={"RMSE": {}})


def test_component_index_out_of_range_raises(em):
    with pytest.raises(ValueError, match=r"'KGE\[9\]': KGE has components 0 to 3"):
        em.get_metrics(["KGE[9]"])


def test_component_of_a_scalar_metric_raises(em):
    with pytest.raises(ValueError, match=r"MB returns one number, so 'MB\[0\]'"):
        em.get_metrics(["MB[0]"])


def test_component_of_unknown_metric_raises_with_matches(em):
    with pytest.raises(ValueError, match="Unknown metric 'NOPE"):
        em.get_metrics(["NOPE[1]"])
