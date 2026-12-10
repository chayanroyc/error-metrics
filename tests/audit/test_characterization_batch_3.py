import json
import re
from pathlib import Path

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricWarning


ROOT = Path(__file__).resolve().parents[2]
BATCH = ("MNAE", "FB", "FAE", "MFB", "MFE", "MAGE", "GMB", "FAC2", "MBD", "RMSD")


def test_batch_3_inventory_records_are_complete():
    inventory = json.loads((ROOT / "audit" / "metrics.yaml").read_text())
    completed = [key for key, record in inventory["metrics"].items() if record["status"] == "complete"]
    assert completed[:30][-len(BATCH):] == list(BATCH)


def test_batch_3_metrics_match_ordinary_hand_calculations():
    metrics = ErrorMetrics([2.0, 4.0, 3.0], [1.0, 2.0, 4.0])
    expected = {
        "mean_normalized_absolute_error": 3.0 / 4.0,
        "fb": 22.0 / 63.0,
        "fae": 34.0 / 63.0,
        "mean_fractional_bias": 22.0 / 63.0,
        "mean_fractional_error": 34.0 / 63.0,
        # MAGE is mean(|pred - obs|) (Yu et al. 2006); it was a normalized 3/4.
        "mean_absolute_gross_error": 4.0 / 3.0,
        "geometric_mean_bias": np.cbrt(3.0),
        "factor_of_observations2": 1.0,
        "mean_bias_difference": 200.0 / 7.0,
        "root_mean_square_difference": 300.0 * np.sqrt(2.0) / 7.0,
    }
    for method, expected_value in expected.items():
        result = getattr(metrics, method)()
        assert np.isscalar(result)
        assert result == pytest.approx(expected_value)


def test_perfect_positive_predictions_reach_implemented_ideals():
    metrics = ErrorMetrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    for method in ("mean_normalized_absolute_error", "fb", "fae", "mean_fractional_bias", "mean_fractional_error", "mean_absolute_gross_error", "mean_bias_difference", "root_mean_square_difference"):
        assert getattr(metrics, method)() == pytest.approx(0.0)
    assert metrics.geometric_mean_bias() == pytest.approx(1.0)
    assert metrics.factor_of_observations2() == pytest.approx(1.0)


def test_fractional_metrics_distinguish_zero_pair_and_negative_policies():
    zeros = ErrorMetrics([0.0, 2.0], [0.0, 1.0])
    with np.errstate(all="ignore"):
        assert zeros.fb() == pytest.approx(2.0 / 3.0)
        assert zeros.fae() == pytest.approx(2.0 / 3.0)
    assert zeros.mean_fractional_bias() == pytest.approx(1.0 / 3.0)
    assert zeros.mean_fractional_error() == pytest.approx(1.0 / 3.0)

    negative = ErrorMetrics([-0.5, 2.0], [1.0, 1.0])
    with pytest.warns(MetricWarning, match=re.escape("FB got negative values.")):
        assert negative.fb() == pytest.approx(-8.0 / 3.0)
    with pytest.warns(MetricWarning, match=re.escape("FAE got negative values.")):
        assert negative.fae() == pytest.approx(10.0 / 3.0)
    with pytest.warns(MetricWarning, match="some values are negative"):
        assert np.isnan(negative.mean_fractional_bias())
    with pytest.warns(MetricWarning, match="some values are negative"):
        assert np.isnan(negative.mean_fractional_error())


def test_fb_and_fae_retain_nonzero_cancellation_infinities():
    positive = ErrorMetrics([1.0], [-1.0])
    negative = ErrorMetrics([-1.0], [1.0])
    mixed = ErrorMetrics([1.0, 2.0], [-1.0, 1.0])
    # Zero pair sums used to give signed infinities; infinities are never returned now.
    for metrics in (positive, negative, mixed):
        for method in ("fb", "fae"):
            with pytest.warns(MetricWarning, match=rf"^{method.upper()} is NaN"):
                assert np.isnan(getattr(metrics, method)())

    inventory = json.loads((ROOT / "audit" / "metrics.yaml").read_text())
    test_id = (
        "tests/audit/test_characterization_batch_3.py::"
        "test_fb_and_fae_retain_nonzero_cancellation_infinities"
    )
    for abbreviation in ("FB", "FAE"):
        assert test_id in inventory["metrics"][abbreviation]["verification"]["characterization_tests"]


def test_observation_normalized_metrics_omit_zeros_and_accept_negative_denominators():
    mixed = ErrorMetrics([5.0, -1.0, 2.0], [0.0, -2.0, 1.0])
    # |(-1) - (-2)| / |-2| = 0.5 and |2 - 1| / |1| = 1, so the mean is 0.75 (it was 0.25).
    with pytest.warns(MetricWarning, match=re.escape("MNAE skipped 1 point where the observation is 0.")):
        assert mixed.mean_normalized_absolute_error() == pytest.approx(0.75)

    zeros = ErrorMetrics([1.0, 0.0], [0.0, 0.0])
    with np.errstate(all="ignore"):
        with pytest.warns(MetricWarning, match=re.escape("MNAE is NaN. Possible cause: all observations are 0.")):
            assert np.isnan(zeros.mean_normalized_absolute_error())


def test_mage_is_mean_absolute_error_including_zero_observations():
    # MAGE = mean(|pred - obs|) (Yu et al. 2006); it no longer divides by observations.
    mixed = ErrorMetrics([5.0, -1.0, 2.0], [0.0, -2.0, 1.0])
    assert mixed.mean_absolute_gross_error() == pytest.approx(7.0 / 3.0)  # was 0.25
    zeros = ErrorMetrics([1.0, 0.0], [0.0, 0.0])
    assert zeros.mean_absolute_gross_error() == pytest.approx(0.5)  # was NaN


def test_gmb_omits_nonpositive_pairs_and_requires_one_positive_pair():
    mixed = ErrorMetrics([2.0, 0.0, -3.0], [1.0, 4.0, 2.0])
    with pytest.warns(MetricWarning, match="GMB skipped 2 points with a value of 0 or less"):
        assert mixed.geometric_mean_bias() == pytest.approx(2.0)
    nonpositive = ErrorMetrics([0.0, -1.0], [1.0, 2.0])
    with pytest.warns(MetricWarning, match="no point has both values above 0") as record:
        assert np.isnan(nonpositive.geometric_mean_bias())
    assert len(record) == 1


def test_fac2_includes_boundaries_and_treats_one_sided_zeros_as_misses():
    boundaries = ErrorMetrics([0.5, 2.0, 0.49, 2.01], [1.0, 1.0, 1.0, 1.0])
    assert boundaries.factor_of_observations2() == pytest.approx(0.5)
    zeros = ErrorMetrics([0.0, 1.0, 0.0], [1.0, 0.0, 1.0])
    assert zeros.factor_of_observations2() == pytest.approx(0.0)
    # A (0, 0) pair is a hit.
    assert ErrorMetrics([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]).factor_of_observations2() == pytest.approx(1 / 3)


def test_percent_normalized_differences_follow_signed_observation_mean():
    metrics = ErrorMetrics([2.0, 4.0], [-1.0, -3.0])
    assert metrics.mean_bias_difference() == pytest.approx(-250.0)
    with pytest.warns(MetricWarning, match=re.escape("RMSD is negative because the observation mean is negative.")):
        assert metrics.root_mean_square_difference() == pytest.approx(-50.0 * np.sqrt(29.0))
    zero_mean = ErrorMetrics([2.0, 2.0], [-1.0, 1.0])
    with pytest.warns(MetricWarning, match=re.escape("MBD is NaN. Possible causes: all predictions are equal, the observation mean is 0, some values are negative.")):
        assert np.isnan(zero_mean.mean_bias_difference())
    with pytest.warns(MetricWarning, match=re.escape("RMSD is NaN. Possible causes: all predictions are equal, the observation mean is 0, some values are negative.")):
        assert np.isnan(zero_mean.root_mean_square_difference())


def test_nonfinite_pairs_are_removed_and_empty_filtered_data_is_rejected():
    filtered = ErrorMetrics([2.0, np.nan, 4.0, np.inf], [1.0, 3.0, 2.0, 8.0])
    direct = ErrorMetrics([2.0, 4.0], [1.0, 2.0])
    methods = ("mean_normalized_absolute_error", "fb", "fae", "mean_fractional_bias", "mean_fractional_error", "mean_absolute_gross_error", "geometric_mean_bias", "factor_of_observations2", "mean_bias_difference", "root_mean_square_difference")
    for method in methods:
        assert getattr(filtered, method)() == pytest.approx(getattr(direct, method)())
    with pytest.raises(ValueError, match="No valid data points after preprocessing"):
        ErrorMetrics([np.nan, np.inf], [1.0, 2.0])
