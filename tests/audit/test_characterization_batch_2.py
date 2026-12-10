import re
import warnings
import json
from pathlib import Path

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricWarning


ROOT = Path(__file__).resolve().parents[2]
BATCH = ("CRM", "RE", "EC", "MASE", "MAAPE", "A10", "CI", "ME", "R2", "MNB")


def test_batch_2_inventory_records_are_complete():
    inventory = json.loads((ROOT / "audit" / "metrics.yaml").read_text())
    completed = [
        abbreviation
        for abbreviation, record in inventory["metrics"].items()
        if record["status"] == "complete"
    ]
    assert completed[:20] == ["MB", "MAE", "MedAE", "RMSE", "R", "SpearmanR", "KendallTau", "LCCC", "EV", "NMSE", *BATCH]


def test_batch_2_metrics_match_hand_calculations_and_return_scalars():
    metrics = ErrorMetrics([2.0, 4.0, 3.0], [1.0, 2.0, 4.0])
    expected = {
        "coefficient_of_residual_mass": 2.0 / 7.0,
        "relative_error": 0.75,
        "efficiency_coefficient": -2.0 / 7.0,
        "mean_absolute_scaled_error": 8.0 / 9.0,
        "mean_arctangent_absolute_percentage_error": (
            np.pi / 4 + np.pi / 4 + np.arctan(0.25)
        ) / 3,
        "a10_index": 0.0,
        "confidence_index": np.sqrt(3.0 / 28.0) * (28.0 / 55.0),
        "max_error": 2.0,
        # R2 is the squared Pearson correlation (Moriasi et al. 2007); it was 1 - SSE/SST = -2/7.
        "coefficient_of_determination": 3.0 / 28.0,
        "mean_normalized_bias": 7.0 / 12.0,
    }
    for method, value in expected.items():
        result = getattr(metrics, method)()
        assert np.isscalar(result)
        assert not isinstance(result, np.ndarray)
        assert result == pytest.approx(value)


def test_perfect_varying_predictions_reach_implemented_ideals():
    metrics = ErrorMetrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    for method in ("coefficient_of_residual_mass", "relative_error", "mean_absolute_scaled_error", "mean_arctangent_absolute_percentage_error", "max_error", "mean_normalized_bias"):
        assert getattr(metrics, method)() == pytest.approx(0.0)
    for method in ("efficiency_coefficient", "a10_index", "confidence_index", "coefficient_of_determination"):
        assert getattr(metrics, method)() == pytest.approx(1.0)


def test_maape_uses_canonical_zero_actual_contributions():
    mixed = ErrorMetrics([5.0, 2.0], [0.0, 1.0])
    assert mixed.coefficient_of_residual_mass() == pytest.approx(6.0)
    with pytest.warns(MetricWarning, match=re.escape("RE skipped 1 point where the observation is 0.")):
        assert mixed.relative_error() == pytest.approx(1.0)
    assert mixed.mean_arctangent_absolute_percentage_error() == pytest.approx(
        (np.pi / 2 + np.pi / 4) / 2
    )
    with pytest.warns(MetricWarning, match=re.escape("MNB skipped 1 point where the observation is 0.")):
        assert mixed.mean_normalized_bias() == pytest.approx(1.0)
    assert mixed.a10_index() == pytest.approx(0.0)

    zeros = ErrorMetrics([0.0, 0.0], [0.0, 0.0])
    # A perfect all-zero forecast takes each metric's best value by rule.
    expected = {
        "coefficient_of_residual_mass": 0.0, "relative_error": 0.0,
        "mean_absolute_scaled_error": 0.0, "efficiency_coefficient": 1.0,
        "coefficient_of_determination": 1.0, "mean_normalized_bias": 0.0,
        "confidence_index": 1.0,
    }
    for method, value in expected.items():
        with pytest.warns(MetricWarning, match="predictions equal the observations"):
            assert getattr(zeros, method)() == value
    # A (0, 0) pair is an A10 hit, so the formula already gives 1.0 and no warning is needed.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert zeros.a10_index() == 1.0
    assert zeros.mean_arctangent_absolute_percentage_error() == pytest.approx(0.0)
    assert zeros.max_error() == pytest.approx(0.0)

    zero_observations = ErrorMetrics([1.0, 2.0], [0.0, 0.0])
    for method in ("coefficient_of_residual_mass", "relative_error", "mean_normalized_bias"):
        with pytest.warns(MetricWarning, match="all observations are 0"):
            assert np.isnan(getattr(zero_observations, method)())


def test_maape_is_bounded_for_large_errors():
    metrics = ErrorMetrics([1_000_000.0], [1.0])
    result = metrics.mean_arctangent_absolute_percentage_error()
    assert 0.0 < result < np.pi / 2
    assert result == pytest.approx(np.arctan(999_999.0))


def test_constant_observations_make_scaled_and_efficiency_denominators_undefined():
    metrics = ErrorMetrics([1.0, 3.0, 5.0], [2.0, 2.0, 2.0])
    with np.errstate(all="ignore"):
        with pytest.warns(MetricWarning, match=re.escape("MASE is NaN because each observation equals the observation 1 step before.")):
            assert np.isnan(metrics.mean_absolute_scaled_error())
        with pytest.warns(MetricWarning, match=re.escape("EC is NaN. Possible cause: all observations are equal.")):
            assert np.isnan(metrics.efficiency_coefficient())
        with pytest.warns(MetricWarning, match=re.escape("R2 is NaN. Possible cause: all observations are equal.")):
            assert np.isnan(metrics.coefficient_of_determination())
        with pytest.warns(MetricWarning, match=re.escape("CI is NaN. Possible cause: all observations are equal.")):
            assert np.isnan(metrics.confidence_index())


def test_mase_seasonality_parameter_sets_the_lag():
    # m sets the lag (Hyndman and Koehler 2006): the m = 2 scale is (3 + 7) / 2 = 5.
    metrics = ErrorMetrics([1.0, 2.0, 5.0, 8.0], [1.0, 3.0, 4.0, 10.0])
    assert metrics.mean_absolute_scaled_error() == pytest.approx(1.0 / 3.0)
    assert metrics.mean_absolute_scaled_error(m=2) == pytest.approx(1.0 / 5.0)
    for invalid in (0, "ignored"):
        with pytest.raises(ValueError, match="m must be an integer >= 1"):
            metrics.mean_absolute_scaled_error(m=invalid)


def test_r2_is_squared_correlation_and_ec_is_nse():
    metrics = ErrorMetrics([2.0, 4.0, 6.0], [1.0, 2.0, 3.0])
    assert metrics.efficiency_coefficient() == pytest.approx(-6.0)
    # R2 is now the squared Pearson correlation (Moriasi et al. 2007), not 1 - SSE/SST.
    assert metrics.coefficient_of_determination() == pytest.approx(1.0)
    slope, fitted_r2 = metrics.linear_regression()
    assert slope == pytest.approx(0.5)
    assert fitted_r2 == pytest.approx(1.0)


def test_nonfinite_pairs_are_removed_and_mase_warns_about_broken_spacing():
    filtered = ErrorMetrics([2.0, np.nan, 4.0, np.inf], [1.0, 3.0, 2.0, 8.0])
    direct = ErrorMetrics([2.0, 4.0], [1.0, 2.0])
    methods = ("coefficient_of_residual_mass", "relative_error", "efficiency_coefficient", "mean_arctangent_absolute_percentage_error", "a10_index", "confidence_index", "max_error", "coefficient_of_determination", "mean_normalized_bias")
    with np.errstate(all="ignore"):
        for method in methods:
            assert getattr(filtered, method)() == pytest.approx(getattr(direct, method)(), nan_ok=True)
    with pytest.warns(RuntimeWarning, match="uneven"):
        assert filtered.mean_absolute_scaled_error() == pytest.approx(direct.mean_absolute_scaled_error())


def test_no_finite_pairs_are_rejected_before_batch_2_evaluation():
    with pytest.raises(ValueError, match="No valid data points after preprocessing"):
        ErrorMetrics([np.nan, np.inf], [1.0, 2.0])


def test_a10_source_scope_and_ci_range_are_recorded_precisely():
    inventory = json.loads((ROOT / "audit" / "metrics.yaml").read_text())
    a10 = inventory["metrics"]["A10"]
    ci = inventory["metrics"]["CI"]

    # A10 now has published sources (a-index, tolerance 0.10); it was "unknown:" before.
    assert a10["scientific_basis"]["canonical_definition"].startswith("The a-index is the share")
    assert "doi.org/10.1016/j.mtcomm.2026.115277" in a10["scientific_basis"]["references"][0]["url_or_doi"]
    assert "[-1, 1]" in ci["output"]["implemented_range"]
    assert "NaN" in ci["output"]["implemented_range"]
    assert "ZeroDivisionError" not in ci["output"]["implemented_range"]
