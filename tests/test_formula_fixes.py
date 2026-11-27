"""Examples for the published-formula fixes (VAF, MAGE, NMBF, R2, MASE, WIAr, A10, CRM)."""
import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricWarning


def test_vaf_is_100_times_explained_variance():
    # VAF = 100 * (1 - Var(obs - pred) / Var(obs)); the old code gave 200.0 here.
    metrics = ErrorMetrics([2, 4, 6, 8, 10], [1, 2, 3, 4, 5])
    assert metrics.variance_accounted_for() == pytest.approx(0.0, abs=1e-9)
    assert metrics.variance_accounted_for() == pytest.approx(100 * metrics.ev())
    assert ErrorMetrics([1, 2, 3, 4, 6], [1, 2, 3, 4, 5]).variance_accounted_for() < 100


def test_mage_is_mean_absolute_error():
    # Yu et al. 2006 Table I; the old code gave 0.5 here.
    metrics = ErrorMetrics([2, 2, 2], [1, 2, 4])
    assert metrics.mean_absolute_gross_error() == pytest.approx(1.0)
    assert metrics.mean_absolute_gross_error() == pytest.approx(metrics.mean_absolute_error())


@pytest.mark.parametrize(
    "pred_mean, obs_mean, expected",
    [(5, 1, 4), (-5, -1, 4), (1, 5, -4), (-1, -5, -4)],
)
def test_nmbf_follows_gustafson_and_yu_eq4(pred_mean, obs_mean, expected):
    metrics = ErrorMetrics([pred_mean] * 2, [obs_mean] * 2)
    assert metrics.nmbf() == pytest.approx(expected)


def test_nmbf_is_undefined_for_means_with_different_signs():
    with pytest.warns(MetricWarning, match="NMBF is NaN because the prediction and observation means have different signs"):
        assert np.isnan(ErrorMetrics([1, 1], [-5, -5]).nmbf())


def test_nmbf_is_undefined_when_the_divisor_mean_is_zero():
    with pytest.warns(MetricWarning, match="NMBF is NaN because the observation mean is 0"):
        assert np.isnan(ErrorMetrics([1, 3], [-1, 1]).nmbf())
    with pytest.warns(MetricWarning, match="NMBF is NaN because the prediction mean is 0"):
        assert np.isnan(ErrorMetrics([-1, 1], [1, 3]).nmbf())


def test_rnmbf_keeps_its_value_as_absolute_ratio_distance_from_one():
    assert ErrorMetrics([5, 5], [1, 1]).rnmbf() == pytest.approx(4)
    assert ErrorMetrics([1, 1], [5, 5]).rnmbf() == pytest.approx(0.8)
    assert ErrorMetrics([1, 1], [-5, -5]).rnmbf() == pytest.approx(1.2)


def test_revised_nmbf_uses_eq4_and_eq5():
    nmbf, nmaef = ErrorMetrics([3, 5], [1, 2]).revised_nmbf()
    assert nmbf == pytest.approx(4 / 1.5 - 1)
    assert nmaef == pytest.approx(5 / 3)  # sum|M_i - O_i| / |sum O_i|
    nmbf, nmaef = ErrorMetrics([1, 2], [3, 5]).revised_nmbf()
    assert nmbf == pytest.approx(1 - 4 / 1.5)
    assert nmaef == pytest.approx(5 / 3)  # sum|M_i - O_i| / |sum M_i| = 5 / 3
    nmbf, nmaef = ErrorMetrics([1, 1], [-5, -5]).revised_nmbf()
    assert np.isnan(nmbf) and np.isnan(nmaef)


def test_r2_is_squared_pearson_correlation():
    # Moriasi et al. 2007; the old 1 - SSE/SST gave -4.5 here (that value is NSE).
    metrics = ErrorMetrics([2, 4, 6, 8, 10], [1, 2, 3, 4, 5])
    assert metrics.coefficient_of_determination() == pytest.approx(1.0)
    assert metrics.nash_sutcliffe_efficiency() == pytest.approx(-4.5)
    with pytest.warns(MetricWarning, match="R2 is NaN"):
        assert np.isnan(ErrorMetrics([1, 3, 5], [2, 2, 2]).coefficient_of_determination())


def test_mase_honors_m():
    obs = [1, 3, 2, 4, 3, 5]
    metrics = ErrorMetrics([x + 1 for x in obs], obs)
    assert metrics.mean_absolute_scaled_error(m=1) == pytest.approx(0.625)
    assert metrics.mean_absolute_scaled_error(m=2) == pytest.approx(1.0)


def test_mase_is_undefined_for_too_few_points_or_zero_scale():
    with pytest.warns(MetricWarning, match="MASE is NaN because 2 points are too few for m = 2"):
        assert np.isnan(ErrorMetrics([1, 2], [2, 3]).mean_absolute_scaled_error(m=2))
    with pytest.warns(MetricWarning, match="MASE is NaN because 1 point is too few for m = 1"):
        assert np.isnan(ErrorMetrics([1], [2]).mean_absolute_scaled_error())
    with pytest.warns(MetricWarning, match="equals the observation 1 step before"):
        assert np.isnan(ErrorMetrics([1, 3, 5], [2, 2, 2]).mean_absolute_scaled_error())
    with pytest.warns(MetricWarning, match="equals the observation 2 steps before"):
        assert np.isnan(ErrorMetrics([1, 3, 5, 6], [2, 4, 2, 4]).mean_absolute_scaled_error(m=2))


def test_wiar_poor_fit_branch_is_negative():
    # Willmott et al. 2012: B / A - 1 when A > B; A = 6, B = 4 here. The old code gave +1/3.
    assert ErrorMetrics([3, 0, 5], [1, 2, 3]).refined_index_of_agreement() == pytest.approx(-1 / 3)


def test_a10_uses_the_observation_over_prediction_ratio_band():
    assert ErrorMetrics([111], [100]).a10_index() == 1.0  # 100 / 111 = 0.901, inside [0.9, 1.1]
    assert ErrorMetrics([90.5], [100]).a10_index() == 0.0  # 100 / 90.5 = 1.105, outside
    # Zero handling: (0, 0) hit, zero on one side only is a miss.
    metrics = ErrorMetrics([0, 5, 0, 100], [0, 0, 5, 100])
    assert metrics.a10_index() == pytest.approx(0.5)
    assert metrics._a_index(0.10) == pytest.approx(0.5)
    assert metrics._a_index(0.0) == pytest.approx(0.5)


def test_crm_is_undefined_for_means_with_different_signs():
    assert ErrorMetrics([2, 3], [1, 2]).coefficient_of_residual_mass() == pytest.approx(2 / 3)
    with pytest.warns(MetricWarning, match="CRM is NaN because the prediction and observation means have different signs"):
        assert np.isnan(ErrorMetrics([1, 1], [-2, -3]).coefficient_of_residual_mass())


def test_de_is_the_euclidean_distance_with_zero_ideal():
    # Schwemmle et al. 2021: DE = sqrt(B_rel_mean^2 + B_area^2 + (r - 1)^2). Old value (1 - DE): 0.6302.
    obs = [1, 2, 3, 4, 10]
    pred = [2, 2, 4, 3, 12]
    de, r, b_area, b_rel_mean = ErrorMetrics(pred, obs).diagnostic_efficiency()
    assert de == pytest.approx(np.sqrt(b_rel_mean**2 + b_area**2 + (r - 1) ** 2))
    assert de == pytest.approx(0.36983699528054986)
    assert ErrorMetrics(obs, obs).diagnostic_efficiency() == (0.0, 1.0, 0.0, 0.0)


def test_rae_is_sum_abs_error_over_sum_abs_deviation():
    # mlr3measures definition. Old value (relative L2): 0.2320.
    obs = [1, 2, 3, 4, 10]
    pred = [2, 2, 4, 3, 12]
    assert ErrorMetrics(pred, obs).relative_absolute_error() == pytest.approx(5 / 12)
    with pytest.warns(MetricWarning, match="RAE is NaN"):
        assert np.isnan(ErrorMetrics([1, 3, 5], [2, 2, 2]).relative_absolute_error())


def test_nmbf_zero_mean_up_to_rounding_reports_the_zero_mean_reason():
    # Observation mean is 0 up to rounding but slightly negative; prediction mean is positive.
    obs = [0.1, 0.2, -0.3 - 1e-17]
    with pytest.warns(MetricWarning, match="NMBF is NaN because the observation mean is 0"):
        assert np.isnan(ErrorMetrics([1.0, 2.0, 3.0], obs).nmbf())
    with pytest.warns(MetricWarning, match="NMBF is NaN because the prediction mean is 0"):
        assert np.isnan(ErrorMetrics([0.1, 0.2, -0.3], [1.0, 2.0, 3.0]).nmbf())
