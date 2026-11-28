import json
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricWarning


ROOT = Path(__file__).resolve().parents[2]
BATCH = ("PHI", "SUSE", "OVER", "IQR", "STD", "nESkew", "nEKurt", "MBF", "RMBF", "NMBF")


def test_batch_6_inventory_records_are_complete():
    inventory = json.loads((ROOT / "audit" / "metrics.yaml").read_text())
    completed = [key for key, record in inventory["metrics"].items() if record["status"] == "complete"]
    first_sixty = list(inventory["metrics"].items())[:60]
    assert completed[50:60] == list(BATCH)
    assert [key for key, _ in first_sixty] == completed[:60]
    assert all(record["status"] == "complete" for _, record in first_sixty)


def test_histogram_metrics_match_hand_calculation_and_validate_bins():
    metrics = ErrorMetrics([0, 0, 0, 3], [0, 1, 2, 3])
    assert metrics.phi(4) == pytest.approx(1 / 2)
    assert metrics.suse(4) == pytest.approx(np.log(4) - (np.log(4) - 3 / 4 * np.log(3)))
    for invalid in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="integer >= 1"):
            metrics.phi(invalid)
        with pytest.raises(ValueError, match="integer >= 1"):
            metrics.suse(invalid)


def test_histogram_entropy_distinguishes_common_and_separate_edges():
    metrics = ErrorMetrics([0, 0, 10, 10], [4, 5, 5, 6])
    common = np.histogram_bin_edges(np.r_[metrics.predictions, metrics.observations], bins=4)
    pred_edges = np.histogram_bin_edges(metrics.predictions, bins=4)
    obs_edges = np.histogram_bin_edges(metrics.observations, bins=4)
    scaled = abs(metrics._shannon_entropy(metrics.predictions, common) - metrics._shannon_entropy(metrics.observations, common))
    unscaled = abs(metrics._shannon_entropy(metrics.predictions, pred_edges) - metrics._shannon_entropy(metrics.observations, obs_edges))
    assert scaled != pytest.approx(unscaled)
    assert metrics.suse(4) == pytest.approx(max(scaled, unscaled))


def test_distribution_summary_and_moments_match_hand_calculations():
    summaries = ErrorMetrics([9, 9, 9, 9], [1, 2, 3, 4])
    assert summaries.IQR() == pytest.approx(3 / 2)
    assert summaries.STD() == pytest.approx(np.sqrt(5 / 4))

    moments = ErrorMetrics([1, 2, 3, 5], [1, 2, 3, 1])
    assert moments.normalized_error_skewness() == pytest.approx(2)
    assert moments.normalized_error_kurtosis() == pytest.approx(4)


def test_normalized_moments_follow_the_errors_and_use_unbiased_fisher_conventions():
    metrics = ErrorMetrics([-5, -4, -3, -1], [-5, -4, -3, -5])
    assert metrics.normalized_error_skewness() == pytest.approx(2)  # was -2, signed max(pred)
    assert metrics.normalized_error_kurtosis() == pytest.approx(4)
    assert np.isnan(ErrorMetrics([1, 2], [1, 1]).normalized_error_skewness())
    assert np.isnan(ErrorMetrics([1, 2, 3], [1, 1, 1]).normalized_error_kurtosis())
    assert ErrorMetrics([0, 0, 0, 0], [1, 2, 3, 4]).normalized_error_skewness() == pytest.approx(0.0, abs=1e-12)


def test_over_integrates_gap_above_critical_value_and_normalizes_by_critical_area():
    # Gueymard 2014 eq 15. Old values (directional, no cutoff): raw 0.0 and normalized 0.0.
    metrics = ErrorMetrics([11, 12, 13, 14], [1, 2, 3, 4])
    assert metrics.over_metric(normed=False) == pytest.approx(1.295)
    assert metrics.over_metric() == pytest.approx(100 * 1.295 / (1.63 / 2 * 13))
    with pytest.raises(ValueError, match="normed must be a bool"):
        metrics.over_metric(normed="normalized")


def test_over_is_zero_when_every_gap_is_below_the_critical_value():
    # Old values (directional): 1.0 for this orientation, 0.0 when swapped.
    predictions = np.array([0.0, 2.0, 4.0])
    observations = np.array([1.0, 3.0, 5.0])
    assert ErrorMetrics(predictions, observations).over_metric(normed=False) == pytest.approx(0)
    assert ErrorMetrics(observations, predictions).over_metric(normed=False) == pytest.approx(0)

    pooled = np.unique(np.r_[predictions, observations])
    pred_ecdf = np.searchsorted(np.sort(predictions), pooled, side="right") / 3
    obs_ecdf = np.searchsorted(np.sort(observations), pooled, side="right") / 3
    critical_gap = 1.63 / np.sqrt(3)
    assert np.max(np.abs(pred_ecdf - obs_ecdf)) == pytest.approx(1 / 3)
    assert critical_gap > np.max(np.abs(pred_ecdf - obs_ecdf))
    canonical_over = np.sum(
        np.maximum(np.abs(pred_ecdf - obs_ecdf)[:-1] - critical_gap, 0) * np.diff(pooled)
    )
    assert canonical_over == pytest.approx(0)


def test_constant_distributions_expose_metric_specific_behavior():
    identical = ErrorMetrics([2, 2, 2, 2], [2, 2, 2, 2])
    assert identical.phi() == pytest.approx(1)
    assert identical.suse() == pytest.approx(0)
    assert identical.IQR() == pytest.approx(0)
    assert identical.STD() == pytest.approx(0)
    # Perfect forecast: best values by rule (0 for the error-shape scores and OVER).
    with pytest.warns(MetricWarning, match="predictions equal the observations"):
        assert identical.normalized_error_skewness() == 0.0
    with pytest.warns(MetricWarning, match="predictions equal the observations"):
        assert identical.normalized_error_kurtosis() == 0.0
    with pytest.warns(MetricWarning, match="predictions equal the observations"):
        assert identical.over_metric() == 0.0
    assert identical.over_metric(normed=False) == pytest.approx(0)


def test_bias_factors_distinguish_positive_domain_from_unrestricted_ratio():
    metrics = ErrorMetrics([2, 4], [1, 2])
    assert metrics.mean_bias_factor() == pytest.approx(2)
    assert metrics.relative_mean_bias_factor() == pytest.approx(1)
    assert metrics.nmbf() == pytest.approx(1)  # Gustafson and Yu 2012 eq 4: |M| / |O| - 1; was 2

    negative = ErrorMetrics([-2, -4], [1, 2])
    with pytest.warns(MetricWarning, match="mean is 0 or negative"):
        assert np.isnan(negative.mean_bias_factor())
    with pytest.warns(MetricWarning, match="mean is 0 or negative"):
        assert np.isnan(negative.relative_mean_bias_factor())
    with pytest.warns(MetricWarning, match="means have different signs"):
        assert np.isnan(negative.nmbf())  # was -2

    zero_observation_mean = ErrorMetrics([1, 3], [-1, 1])
    with pytest.warns(MetricWarning, match="mean is 0 or negative"):
        assert np.isnan(zero_observation_mean.mean_bias_factor())
    with pytest.warns(MetricWarning, match="observation mean is 0"):
        assert np.isnan(zero_observation_mean.nmbf())


def test_bias_factors_pin_reciprocal_underprediction_and_same_sign_negative_means():
    underprediction = ErrorMetrics([1, 2], [2, 4])
    assert underprediction.mean_bias_factor() == pytest.approx(1 / 2)
    assert underprediction.relative_mean_bias_factor() == pytest.approx(1 / 2)
    assert underprediction.nmbf() == pytest.approx(-1)  # 1 - |O| / |M|; was 1/2

    both_negative = ErrorMetrics([-1, -2], [-2, -4])
    with pytest.warns(MetricWarning, match="mean is 0 or negative"):
        assert np.isnan(both_negative.mean_bias_factor())
    with pytest.warns(MetricWarning, match="mean is 0 or negative"):
        assert np.isnan(both_negative.relative_mean_bias_factor())
    assert both_negative.nmbf() == pytest.approx(-1)  # was 1/2


def test_review_characterizations_are_linked_from_inventory_records():
    inventory = json.loads((ROOT / "audit" / "metrics.yaml").read_text())["metrics"]
    over_test = "tests/audit/test_characterization_batch_6.py::test_over_is_zero_when_every_gap_is_below_the_critical_value"
    bias_test = "tests/audit/test_characterization_batch_6.py::test_bias_factors_pin_reciprocal_underprediction_and_same_sign_negative_means"
    assert over_test in inventory["OVER"]["verification"]["characterization_tests"]
    for abbreviation in ("MBF", "RMBF", "NMBF"):
        assert bias_test in inventory[abbreviation]["verification"]["characterization_tests"]


def test_nonfinite_pairs_are_removed_and_empty_filtered_data_is_rejected():
    filtered = ErrorMetrics([1, np.nan, 2, 3, np.inf, 5], [1, 9, 2, 3, 8, 1])
    direct = ErrorMetrics([1, 2, 3, 5], [1, 2, 3, 1])
    for method in ("phi", "suse", "over_metric", "IQR", "STD", "normalized_error_skewness", "normalized_error_kurtosis", "mean_bias_factor", "relative_mean_bias_factor", "nmbf"):
        if method in ("phi", "suse"):
            abbr = method.upper()
            with pytest.warns(MetricWarning, match=re.escape(f"{abbr} has 4 points but 10 bins, so at least 6 bins are empty.")):
                assert getattr(filtered, method)() == pytest.approx(getattr(direct, method)())
            continue
        assert getattr(filtered, method)() == pytest.approx(getattr(direct, method)())
    with pytest.raises(ValueError, match="No valid data points after preprocessing"):
        ErrorMetrics([np.nan, np.inf], [1, 2])
