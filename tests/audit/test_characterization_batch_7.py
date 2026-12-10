import json
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricWarning


ROOT = Path(__file__).resolve().parents[2]
BATCH = ("CPI", "RED", "FoM", "MSDdecomposition", "SS", "AD", "KLD", "MPE", "MAPE")


def test_batch_7_inventory_records_are_complete():
    inventory = json.loads((ROOT / "audit" / "metrics.yaml").read_text())
    metrics = list(inventory["metrics"].items())
    completed = [key for key, record in metrics if record["status"] == "complete"]
    assert [(key, record["status"]) for key, record in metrics[:66]] == [
        (key, "complete") for key, _ in metrics[:66]
    ]
    assert completed[57:66] == list(BATCH)


def test_bias_distance_overlap_and_percentage_metrics_match_hand_calculations():
    metrics = ErrorMetrics([2, 6], [1, 3])
    assert metrics.red() == pytest.approx(np.sqrt(2))
    assert metrics.mean_percentage_error() == pytest.approx(100)
    assert metrics.mean_absolute_percentage_error() == pytest.approx(100)

    overlap = ErrorMetrics([1, 1, 4], [1, 3, 2])
    assert overlap.figure_of_merit() == pytest.approx(50)


def test_cpi_is_unscaled_average_of_ksi_over_and_double_rmse(monkeypatch):
    metrics = ErrorMetrics([1, 2], [1, 3])
    calls = []

    def ksi(normed=True):
        calls.append(("ksi", normed))
        return 2.0

    def over(normed=True):
        calls.append(("over", normed))
        return 4.0

    monkeypatch.setattr(metrics, "ksi", ksi)
    monkeypatch.setattr(metrics, "over_metric", over)
    monkeypatch.setattr(metrics, "root_mean_squared_error", lambda: 3.0)
    assert metrics.cpi() == pytest.approx(3.0)
    assert calls == [("ksi", False), ("over", False)]


def test_msd_decomposition_returns_runtime_components_in_documented_tuple_order():
    metrics = ErrorMetrics([1, 3, 5], [2, 3, 4])
    total, systematic_bias, nonuniformity, lack_of_correlation = metrics.msd_decomposition()
    assert total == pytest.approx(2 / 3)
    assert systematic_bias == pytest.approx(0)
    assert nonuniformity == pytest.approx(2 / 3)
    assert lack_of_correlation == pytest.approx(0)
    assert total == pytest.approx(systematic_bias + nonuniformity + lack_of_correlation)


def test_skill_score_uses_observation_mean_climatology_and_squared_error():
    metrics = ErrorMetrics([1, 2, 6], [1, 3, 5])
    assert metrics.skill_score_against_climatology() == pytest.approx(1 - 2 / 8)
    perfect = ErrorMetrics([1, 3, 5], [1, 3, 5])
    assert perfect.skill_score_against_climatology() == pytest.approx(1)


def test_ad_is_the_symmetric_two_sample_rank_statistic():
    # Scholz and Stephens 1987 eq 7 with k = 2. Old values: forward 1.0, reverse above 1e8 (directional).
    predictions = [0, 1, 3]
    observations = [0, 2, 4]
    forward = ErrorMetrics(predictions, observations).anderson_darling_distance()
    reverse = ErrorMetrics(observations, predictions).anderson_darling_distance()
    assert forward == pytest.approx(0.2638204707170224)
    assert reverse == pytest.approx(forward)


def test_kld_normalizes_absolute_magnitudes_and_orders_observations_first():
    metrics = ErrorMetrics([-1, -3], [2, 2])
    expected = 0.5 * np.log(0.5 / 0.25) + 0.5 * np.log(0.5 / 0.75)
    with pytest.warns(MetricWarning, match=re.escape("KLD got negative values.")):
        reverse = ErrorMetrics([2, 2], [-1, -3]).kullback_leibler_divergence()
    with pytest.warns(MetricWarning, match=re.escape("KLD got negative values.")):
        assert metrics.kullback_leibler_divergence() == pytest.approx(expected)
    assert reverse != pytest.approx(expected)


def test_red_is_the_relative_euclidean_distance_and_keeps_zero_observations():
    # pred [1, 2], obs [0, 1]: mean term (1.5 - 0.5) / 0.5 = 2, std terms 0, r = 1, so D = 2.
    assert ErrorMetrics([1, 2], [0, 1]).red() == pytest.approx(2.0)
    # pred [2, 6], obs [1, 3]: mean term 1, std term 1, r = 1, so D = sqrt(2).
    assert ErrorMetrics([2, 6], [1, 3]).red() == pytest.approx(np.sqrt(2))
    with pytest.warns(MetricWarning, match="the observation mean is 0"):
        assert np.isnan(ErrorMetrics([3, -3], [-2, 2]).red())
    with pytest.warns(MetricWarning, match="all observations are 0"):
        assert np.isnan(ErrorMetrics([1, 2], [0, 0]).red())


def test_zero_observations_are_omitted_from_mpe_and_mape():
    metrics = ErrorMetrics([100, 4, 1], [0, 2, 2])
    with pytest.warns(MetricWarning, match=re.escape("MPE skipped 1 point where the observation is 0.")):
        assert metrics.mean_percentage_error() == pytest.approx(25)
    with pytest.warns(MetricWarning, match=re.escape("MAPE skipped 1 point where the observation is 0.")):
        assert metrics.mean_absolute_percentage_error() == pytest.approx(75)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        all_zero = ErrorMetrics([1, 2], [0, 0])
        assert np.isnan(all_zero.mean_percentage_error())
        assert np.isnan(all_zero.mean_absolute_percentage_error())


def test_constant_and_zero_denominators_expose_metric_specific_behavior():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        constant = ErrorMetrics([2, 2, 2], [1, 1, 1])
        assert np.isnan(constant.skill_score_against_climatology())
        assert ErrorMetrics([0, 0], [1, 1]).figure_of_merit() == pytest.approx(0)
        # A perfect all-zero forecast takes the best value by rule.
        with pytest.warns(MetricWarning, match="predictions equal the observations"):
            assert ErrorMetrics([0, 0], [0, 0]).figure_of_merit() == 100.0
        with pytest.warns(MetricWarning, match="predictions equal the observations"):
            assert ErrorMetrics([0, 0], [0, 0]).kullback_leibler_divergence() == 0.0


def test_reviewed_edge_behaviors_are_executable():
    assert ErrorMetrics([0, 0], [0, 0]).cpi() == pytest.approx(0)
    assert ErrorMetrics([2, 2], [2, 2]).cpi() == pytest.approx(0)

    with pytest.warns(MetricWarning, match=re.escape("FoM got negative values.")):
        signed_fom = ErrorMetrics([-3, -3], [-3, -2]).figure_of_merit()
    assert signed_fom == pytest.approx(120)
    assert not 0 <= signed_fom <= 100

    with pytest.warns(MetricWarning, match=re.escape("MSDdecomposition is NaN. Possible cause: all predictions are equal.")):
        total, bias, nonuniformity, lack_of_correlation = ErrorMetrics([2, 2, 2], [1, 2, 3]).msd_decomposition()
    assert total == pytest.approx(2 / 3)
    assert bias == pytest.approx(0)
    assert np.isnan(nonuniformity)
    assert np.isnan(lack_of_correlation)

    # Old value 1e10 (the 1e-10 stabilizer); the rank statistic of two separated constants is 3.
    separated = ErrorMetrics([1, 1], [0, 0]).anderson_darling_distance()
    assert separated == pytest.approx(3.0)
    with pytest.warns(MetricWarning, match=r"^KLD is NaN"):
        assert np.isnan(ErrorMetrics([0, 1], [1, 1]).kullback_leibler_divergence())


def test_reviewed_edge_characterizations_are_linked_from_inventory():
    inventory = json.loads((ROOT / "audit" / "metrics.yaml").read_text())["metrics"]
    edge_test = "tests/audit/test_characterization_batch_7.py::test_reviewed_edge_behaviors_are_executable"
    for abbreviation in ("CPI", "FoM", "MSDdecomposition", "AD", "KLD"):
        assert edge_test in inventory[abbreviation]["verification"]["characterization_tests"]


def test_nonfinite_pairs_are_removed_and_empty_filtered_data_is_rejected():
    filtered = ErrorMetrics([1, np.nan, 3, 5, np.inf], [2, 9, 3, 4, 8])
    direct = ErrorMetrics([1, 3, 5], [2, 3, 4])
    methods = ("cpi", "red", "figure_of_merit", "skill_score_against_climatology", "anderson_darling_distance", "kullback_leibler_divergence", "mean_percentage_error", "mean_absolute_percentage_error")
    for method in methods:
        assert getattr(filtered, method)() == pytest.approx(getattr(direct, method)(), nan_ok=True)
    assert filtered.msd_decomposition() == pytest.approx(direct.msd_decomposition(), nan_ok=True)
    with pytest.raises(ValueError, match="No valid data points after preprocessing"):
        ErrorMetrics([np.nan, np.inf], [1, 2])
