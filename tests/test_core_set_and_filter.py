"""CORE_SET and the runtime taxonomy filter."""

import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from error_metrics import CORE_SET, ErrorMetrics, MetricRegistry
from error_metrics._taxonomy import TAXONOMY

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = json.loads((ROOT / "audit" / "metrics.yaml").read_text(encoding="utf-8"))


def _script():
    spec = importlib.util.spec_from_file_location("audit_metrics", ROOT / "scripts" / "audit_metrics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_taxonomy_module_matches_yaml():
    expected = {a: r["taxonomy"] for a, r in INVENTORY["metrics"].items() if "taxonomy" in r}
    assert TAXONOMY == expected
    rendered = _script().render_taxonomy_module(INVENTORY)
    assert (ROOT / "error_metrics" / "_taxonomy.py").read_text(encoding="utf-8") == rendered


def test_every_registered_metric_has_a_taxonomy():
    assert set(MetricRegistry.get_all_metrics()) == set(TAXONOMY)


def test_taxonomy_returns_a_copy():
    record = MetricRegistry.taxonomy("MB")
    assert record["aspect"] == "bias"
    record["aspect"] = "changed"
    assert MetricRegistry.taxonomy("MB")["aspect"] == "bias"
    with pytest.raises(KeyError):
        MetricRegistry.taxonomy("NOPE")


def test_filter_examples():
    assert "MB" in MetricRegistry.filter(aspect="bias")
    assert MetricRegistry.filter(coupling="sequential") == ["MASE", "PCD", "PeakTiming", "RelAE", "U2"]
    result = MetricRegistry.filter(aspect="bias", swap_invariant=True)
    assert result == sorted(result) and set(result) <= set(MetricRegistry.filter(aspect="bias"))
    assert set(MetricRegistry.filter(requires_time_order=True)) == {
        a for a, r in TAXONOMY.items() if r["properties"]["requires_time_order"]}
    assert MetricRegistry.filter() == sorted(TAXONOMY)
    both = MetricRegistry.filter(aspect="bias", requires_positive=False)
    assert set(both) == set(MetricRegistry.filter(aspect="bias")) & set(
        MetricRegistry.filter(requires_positive=False))


@pytest.mark.parametrize("criteria, text", [
    ({"nonsense": 1}, "Allowed: coupling"),
    ({"aspect": "nonsense"}, "Allowed values: 'accuracy'"),
    ({"swap_invariant": "yes"}, "Allowed values"),
    ({"min_n": True}, "Allowed values"),
])
def test_filter_rejects_unknown_keys_and_values(criteria, text):
    with pytest.raises(ValueError, match=text):
        MetricRegistry.filter(**criteria)


def _flatten(value):
    if isinstance(value, dict):
        return [x for v in value.values() for x in _flatten(v)]
    if isinstance(value, (tuple, list, np.ndarray)):
        return [x for v in value for x in _flatten(v)]
    return [float(value)]


def test_core_set_is_defined_and_runs_on_zero_mean_data():
    assert CORE_SET == ("KGEdp", "KendallTau")
    assert all(name in MetricRegistry.get_all_metrics() for name in CORE_SET)
    rng = np.random.default_rng(3)
    obs = rng.normal(size=300)
    obs -= obs.mean()
    pred = 0.8 * obs + rng.normal(scale=0.5, size=300)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for names in (list(CORE_SET), CORE_SET):
            out = ErrorMetrics(pred, obs).get_metrics(names)
            assert list(out) == list(CORE_SET)
            assert all(np.isfinite(_flatten(v)).all() for v in out.values())


def test_filter_rejects_unhashable_value_with_value_error():
    import pytest
    from error_metrics import MetricRegistry
    with pytest.raises(ValueError):
        MetricRegistry.filter(aspect=["bias"])
