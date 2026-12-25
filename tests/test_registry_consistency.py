"""Consistency between the metric tables in error_metrics/_metrics/, core.py (`_ORDER`), ranking.py and audit/metrics.yaml."""
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry, ranking
from error_metrics import core
from _metric_probe_kwargs import ARGUMENT_VALUES, required_kwargs
from _registry_helpers import EXEMPT
from _scripts import audit_script
from error_metrics.core import (
    _BEST_THEN_COUNT, _BEST_VALUES, _BEST_ZEROS_PER_BIN, _DOMAIN_NOTES, _EXEMPT_TUPLE_LENGTHS, NO_IDEAL,
    REQUIRED_PARAMS, _MetricFacts, _spec, _validate_facts)
from error_metrics.ranking import _NO_OVERALL, _OVERALL_FIRST, _RATIO_COMPONENTS, _RATIO_SCALARS

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = json.loads((ROOT / "audit" / "metrics.yaml").read_text())["metrics"]
AUDIT = audit_script()
TUPLE_METRICS = sorted(k for k, v in _BEST_VALUES.items() if isinstance(v, tuple))


def test_every_tuple_metric_is_overall_first_or_no_overall_exactly_once():
    for abbr in TUPLE_METRICS:
        assert (abbr in _OVERALL_FIRST) != (abbr in _NO_OVERALL), abbr
    assert not _OVERALL_FIRST & _NO_OVERALL
    assert (_OVERALL_FIRST | _NO_OVERALL) == set(TUPLE_METRICS)


@pytest.mark.parametrize("abbr", sorted(_NO_OVERALL))
def test_no_overall_metrics_cannot_be_ranked_without_an_index(abbr):
    with pytest.raises(ValueError, match="none is an overall score"):
        ranking._resolve_metric(abbr, None)


@pytest.mark.parametrize("abbr", sorted(_OVERALL_FIRST))
def test_overall_first_metrics_resolve_without_an_index(abbr):
    assert ranking._resolve_metric(abbr, None).index is None


def test_ratio_components_are_inside_the_tuple_with_ideal_exactly_one():
    for abbr, indices in _RATIO_COMPONENTS.items():
        best = _BEST_VALUES[abbr]
        assert isinstance(best, tuple), abbr
        for i in indices:
            assert 0 <= i < len(best), (abbr, i)
            assert best[i] == 1.0, (abbr, i)


def test_ratio_scalars_are_scalar_with_ideal_exactly_one():
    for abbr in _RATIO_SCALARS:
        assert abbr in _BEST_VALUES, abbr
        assert not isinstance(_BEST_VALUES[abbr], tuple), abbr
        assert _BEST_VALUES[abbr] == 1.0, abbr


_RNG = np.random.default_rng(11)
_OBS = _RNG.uniform(2, 10, 60)
_PRED = _OBS * _RNG.uniform(0.8, 1.2, 60) + _RNG.normal(0, 0.4, 60)
# Pairs the docstrings state: NSEdecomposition "SS equals nash_sutcliffe_efficiency()";
# "(MAE, ...)" for MAEdecomposition; "(MSE, ...)" or "MSD = mean((pred - obs)^2)" for the
# others, whose standalone is RMSE (so element 0 is RMSE squared).
_TOTAL_PAIRS = [
    ("NSEdecomposition", "NSE", False),
    ("MAEdecomposition", "MAE", False),
    ("BVdecomposition", "RMSE", True),
    ("BDSdecomposition", "RMSE", True),
    ("QuantileDecomposition", "RMSE", True),
    ("MSEsystematic", "RMSE", True),
    ("MSDdecomposition", "RMSE", True),
    ("KSdecomposition", "RMSE", True),
]


@pytest.mark.parametrize("abbr, standalone, squared", _TOTAL_PAIRS)
def test_total_first_decomposition_element_zero_equals_standalone_metric(abbr, standalone, squared):
    em = ErrorMetrics(_PRED, _OBS)
    total = MetricRegistry.get_metric(abbr).function(em)[0]
    other = MetricRegistry.get_metric(standalone).function(em)
    assert total == pytest.approx(other ** 2 if squared else other, rel=1e-9)


def test_total_pairs_are_all_overall_first_metrics():
    assert {a for a, _, _ in _TOTAL_PAIRS} <= _OVERALL_FIRST


def test_audit_ideal_value_is_the_canonical_text_of_the_registry_facts():
    assert set(INVENTORY) == set(MetricRegistry.get_all_metrics())
    for abbr, record in INVENTORY.items():
        assert record["output"]["ideal_value"] == AUDIT.canonical_ideal(abbr), abbr


def test_every_number_in_an_ideal_note_is_in_the_canonical_text():
    import re
    for abbr, record in INVENTORY.items():
        note = record["output"].get("ideal_note")
        if note:
            canonical = AUDIT.canonical_ideal(abbr)
            for number in re.findall(r"\d+(?:\.\d+)?", note):
                assert number in re.findall(r"\d+(?:\.\d+)?", canonical), (abbr, number)


def test_canonical_ideal_forms():
    ideal = AUDIT.canonical_ideal
    assert ideal("MAE") == "0" and ideal("R") == "1" and ideal("VAF") == "100"
    assert ideal("KGE") == "(1, 1, 1, 1)"
    assert ideal("QuantileDecomposition") == "All zeros (length `n_bins + 1`)"
    assert ideal("PeakTiming") == "0 and the peak count"
    assert ideal("Gini") == "No fixed ideal"


@pytest.mark.parametrize("abbr", sorted(EXEMPT))
def test_exempt_metrics_have_no_fixed_ideal_in_the_audit(abbr):
    assert abbr not in _BEST_VALUES
    assert INVENTORY[abbr]["output"]["ideal_value"] == "No fixed ideal"


@pytest.mark.parametrize("abbr, default", sorted(_BEST_ZEROS_PER_BIN.items()))
def test_per_bin_default_equals_the_n_bins_default_of_the_method(abbr, default):
    function = MetricRegistry.get_metric(abbr).function
    assert inspect.signature(function).parameters["n_bins"].default == default
    assert len(_BEST_VALUES[abbr]) == default + 1
    assert core._best_value_for(abbr, (), {}) == _BEST_VALUES[abbr]


# ---- one record per metric: the views are built from the facts ----
FACTS = MetricRegistry._facts


def test_every_registered_metric_has_facts_and_exempt_set_is_the_documented_one():
    assert set(FACTS) == set(MetricRegistry.get_all_metrics())
    no_ideal_in_audit = {a for a, r in INVENTORY.items() if r["output"]["ideal_value"] == "No fixed ideal"}
    assert EXEMPT and EXEMPT == no_ideal_in_audit


def test_every_registered_metric_has_a_name_and_a_description():
    empty = [a for a, info in MetricRegistry.get_all_metrics().items()
             if not info.name.strip() or not info.description.strip()]
    assert empty == []


def test_views_round_trip_from_the_facts():
    assert REQUIRED_PARAMS == {a: f.requires for a, f in FACTS.items() if f.requires}
    assert _BEST_VALUES == {a: f.best for a, f in FACTS.items() if f.best is not NO_IDEAL}
    assert _BEST_ZEROS_PER_BIN == {a: f.per_bin_default for a, f in FACTS.items() if f.per_bin_default is not None}
    assert _BEST_THEN_COUNT == {a for a, f in FACTS.items() if f.trailing_count}
    assert _EXEMPT_TUPLE_LENGTHS == {a: f.nan_length for a, f in FACTS.items() if f.nan_length is not None}
    assert _DOMAIN_NOTES == {a: f.domain_note for a, f in FACTS.items() if f.domain_note is not None}
    assert _RATIO_SCALARS == {a for a, f in FACTS.items() if f.ratio is True}
    assert _RATIO_COMPONENTS == {a: f.ratio for a, f in FACTS.items() if isinstance(f.ratio, frozenset)}
    assert _OVERALL_FIRST == {a for a, f in FACTS.items() if f.overall_first is True}
    assert _NO_OVERALL == {a for a, f in FACTS.items() if f.overall_first is False}


def test_every_required_argument_has_an_example_value_in_the_test_helper():
    for abbr, names in REQUIRED_PARAMS.items():
        assert set(required_kwargs(abbr)) == set(names)
        assert set(names) <= set(ARGUMENT_VALUES)
    with pytest.raises(AssertionError, match="example values"):
        required_kwargs.__globals__["_spec"] = lambda abbr: _MetricFacts(requires=("no_such_argument",))
        try:
            required_kwargs("MAE")
        finally:
            required_kwargs.__globals__["_spec"] = _spec


def test_metric_without_facts_is_legal_and_has_no_fixed_ideal():
    @MetricRegistry.register("Custom probe", "CustomProbeZ")
    def custom(self):
        return 1.0

    try:
        facts = _spec("CustomProbeZ")
        assert facts.ideal is None and not facts.requires and facts.overall_first is None
        with pytest.raises(ValueError, match="no fixed perfect value"):
            ranking._resolve_metric("CustomProbeZ", None)
    finally:
        MetricRegistry._unregister("CustomProbeZ")


def test_registered_facts_validate():
    _validate_facts(FACTS)


def _info(function):
    return type("Info", (), {"function": function})


def _broken(**changes):
    return {"BROKEN": _MetricFacts(**changes)}


def _fn_with_bins(self, n_bins: int = 4):
    return None


@pytest.mark.parametrize("changes, match", [
    ({}, "best is not declared"),
    ({"best": ()}, "empty tuple"),
    ({"best": "x"}, "best must be a number"),
    ({"best": (0.0, 0.0)}, "overall_first must be True or False"),
    ({"best": 0.0, "overall_first": True}, "overall_first must be True or False"),
    ({"best": NO_IDEAL, "overall_first": False}, "overall_first must be True or False"),
    ({"best": 0.0, "nan_length": 2}, "nan_length only applies"),
    ({"best": 0.0, "trailing_count": True}, "trailing_count needs a tuple"),
    ({"best": 0.0, "ratio": True}, "ratio=True needs a scalar best of 1.0"),
    ({"best": (1.0, 1.0), "overall_first": True, "ratio": frozenset({2})}, "outside 0..1"),
    ({"best": (1.0, 0.0), "overall_first": True, "ratio": frozenset({1})}, "not 1.0"),
    ({"best": 1.0, "ratio": frozenset({0})}, "ratio indices need a tuple"),
    ({"best": (0.0,) * 4, "overall_first": True, "per_bin_default": 4}, "needs best to be 5 zeros"),
    ({"best": (0.0,) * 6, "overall_first": True, "per_bin_default": 5}, "method is 4"),
    ({"best": 0.0, "requires": ("nope",)}, "not an argument"),
    ({"best": 0.0, "domain_note": "text"}, "domain_note must be callable"),
])
def test_validation_rejects_a_broken_fact(changes, match):
    with pytest.raises(ValueError, match=match):
        _validate_facts(_broken(**changes), {"BROKEN": _info(_fn_with_bins)})


def test_validation_accepts_a_consistent_per_bin_fact():
    _validate_facts(_broken(best=(0.0,) * 5, overall_first=True, per_bin_default=4), {"BROKEN": _info(_fn_with_bins)})


def test_views_are_read_only():
    from types import MappingProxyType
    for view in (REQUIRED_PARAMS, _BEST_VALUES, _BEST_ZEROS_PER_BIN, _EXEMPT_TUPLE_LENGTHS, _DOMAIN_NOTES, _RATIO_COMPONENTS):
        assert isinstance(view, MappingProxyType)
        with pytest.raises(TypeError):
            view["X"] = 0.0
    for view in (_BEST_THEN_COUNT, _RATIO_SCALARS, _OVERALL_FIRST, _NO_OVERALL):
        assert isinstance(view, frozenset)


def test_register_rejects_inconsistent_facts_but_allows_none():
    def custom(self):
        return 1.0

    with pytest.raises(ValueError, match="overall_first must be True or False"):
        MetricRegistry.register("Bad", "BadFactsZ", best=NO_IDEAL, overall_first=True)(custom)
    assert "BadFactsZ" not in MetricRegistry._facts and "BadFactsZ" not in MetricRegistry._metrics
    with pytest.raises(ValueError, match="not an argument"):
        MetricRegistry.register("Bad", "BadFactsZ", best=0.0, requires=("nope",))(custom)
    MetricRegistry.register("Ok", "OkFactsZ", best=0.0)(custom)
    MetricRegistry._unregister("OkFactsZ")
