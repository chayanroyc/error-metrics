"""CORE_SET and the runtime taxonomy filter."""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from error_metrics import CORE_SET, ErrorMetrics, MetricRegistry
from error_metrics._taxonomy import TAXONOMY
from _scripts import audit_script

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = json.loads((ROOT / "audit" / "metrics.yaml").read_text(encoding="utf-8"))


def test_taxonomy_module_matches_yaml():
    expected = {a: r["taxonomy"] for a, r in INVENTORY["metrics"].items() if "taxonomy" in r}
    assert TAXONOMY == expected
    rendered = audit_script().render_taxonomy_module(INVENTORY)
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
    assert MetricRegistry.filter(coupling="sequential") == ["MASE", "PCD", "PeakTiming", "U2"]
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
    assert CORE_SET == ("MB", "MAE", "MRAE", "KGE[2]", "SBF", "KendallTau", "KSI", "BM")
    registry = MetricRegistry.get_all_metrics()
    assert all(name.split("[")[0] in registry for name in CORE_SET)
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


def test_core_set_spread_pick_has_no_correlation_sign():
    rng = np.random.default_rng(5)
    obs = rng.normal(10, 2, 200)
    spread = CORE_SET[3]
    for slope in (0.85, -0.85):
        pred = 10 + slope * (obs - 10) + rng.normal(0, 0.2, 200)
        out = ErrorMetrics(pred, obs).get_metrics([spread, "SMAdecomposition[0]"])
        assert out[spread] == pytest.approx(np.std(pred) / np.std(obs), rel=1e-9)
        assert out["SMAdecomposition[0]"] == pytest.approx(np.sign(slope) * out[spread], rel=1e-9)


def test_filter_rejects_unhashable_value_with_value_error():
    import pytest
    from error_metrics import MetricRegistry
    with pytest.raises(ValueError):
        MetricRegistry.filter(aspect=["bias"])


def test_rank_accepts_the_whole_core_set():
    from error_metrics import rank
    obs = [1, 2, 3, 5]
    candidates = {"close": [1.5, 2, 2.5, 4], "closer": [1, 2, 3, 4.5], "flat": [2, 2, 2, 2.5]}
    result = rank(candidates, obs, metrics=list(CORE_SET))
    assert result.order[0] == "closer" and result.order[-1] == "flat"
    assert list(result.weights) == list(CORE_SET)
    assert all(list(row) == list(CORE_SET) for row in result.raw.values())


def test_rank_table_takes_get_metrics_output_with_component_keys():
    from error_metrics import rank, rank_table
    obs = np.array([1.0, 2.0, 3.0, 5.0, 4.0, 6.0])
    candidates = {"a": obs + np.array([.5, -.2, .1, -.4, .3, .2]), "b": obs * 0.5 + 1, "c": obs + 2}
    names = ["KGE[2]", "SMAdecomposition[0]", "MB"]
    table = {k: ErrorMetrics(v, obs).get_metrics(names) for k, v in candidates.items()}
    direct = rank(candidates, obs, metrics=names)
    from_table = rank_table(table, metrics=names)
    assert direct.order == from_table.order
    assert dict(direct.scores) == dict(from_table.scores)
    assert {k: dict(v) for k, v in direct.raw.items()} == {k: dict(v) for k, v in from_table.raw.items()}


def test_filter_weighted_gives_the_metrics_that_accept_unequal_weights():
    pairs = ErrorMetrics([1.1, 2.3, 2.9, 4.2, 5.6, 5.9], [1.0, 2.0, 3.0, 4.0, 5.0, 6.5],
                         point_weights=[1, 2, 1, 3, 1, 2])
    needs = {"EventScores": {"threshold": 3.0}, "ClassScores": {"threshold": 3.0},
             "DiagRatios": {"threshold": 3.0}, "PinballLoss": {"alpha": 0.9}}
    accepted, refused = [], []
    for name in MetricRegistry.get_all_metrics():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                pairs.get_metrics([name], params={name: needs[name]} if name in needs else None)
                accepted.append(name)
            except ValueError as error:
                assert "weight" in str(error)
                refused.append(name)
    assert MetricRegistry.filter(weighted=True) == sorted(accepted)
    assert MetricRegistry.filter(weighted=False) == sorted(refused)


def test_filter_weighted_combines_with_labels_and_rejects_other_values():
    both = MetricRegistry.filter(aspect="bias", weighted=True)
    assert both == [a for a in MetricRegistry.filter(aspect="bias") if a in MetricRegistry.filter(weighted=True)]
    assert "MB" in both
    with pytest.raises(ValueError, match="No metric has weighted='yes'. Allowed values: False, True"):
        MetricRegistry.filter(weighted="yes")
    with pytest.raises(ValueError, match="Allowed: .*weighted"):
        MetricRegistry.filter(weight=True)
