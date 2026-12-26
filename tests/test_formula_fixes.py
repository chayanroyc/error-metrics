"""Examples for the published-formula fixes (VAF, MAGE, NMBF, R2, MASE, WIAr, AIndex, CRM, RED)."""
import itertools
import re
import warnings

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning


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


@pytest.mark.parametrize(
    "pred_mean, obs_mean, expected",
    [(5, 1, 4), (1, 5, 4), (-1, -5, 4), (-5, -1, 4)],
)
def test_nmaef_follows_gustafson_and_yu_eq5(pred_mean, obs_mean, expected):
    # Table I of Gustafson and Yu (2012), one point each: the error is divided by the smaller mean in magnitude.
    metrics = ErrorMetrics([pred_mean], [obs_mean])
    assert metrics.nmaef() == pytest.approx(expected)


def test_nmaef_divides_by_the_smaller_mean_for_several_points():
    # |M| = 2 < |O| = 3, MAGE = 7 / 3, so NMAEF = (7 / 3) / 2.
    assert ErrorMetrics([1, -3, -4], [-2, -1, -6]).nmaef() == pytest.approx(7 / 6)
    # |M| = 5.75 < |O| = 6.25, MAGE = 1.5.
    assert ErrorMetrics([2, 5, 9, 7], [3, 4, 8, 10]).nmaef() == pytest.approx(1.5 / 5.75)
    # |M| = 3 >= |O| = 8 / 3, MAGE = (2 + 3 + 4) / 3 = 3, divided by |O|.
    assert ErrorMetrics([3, 5, 1], [1, 2, 5]).nmaef() == pytest.approx(3 / (8 / 3))


def test_nmaef_is_undefined_for_means_with_different_signs():
    with pytest.warns(MetricWarning, match="NMAEF is NaN because the prediction and observation means have different signs"):
        assert np.isnan(ErrorMetrics([5], [-1]).nmaef())


def test_nmbf_and_nmaef_are_undefined_for_tiny_means_with_different_signs():
    # The product of these two means underflows to 0, so the sign test compares signs, not the product.
    metrics = ErrorMetrics([2e-200, 2e-200], [-1e-200, -1e-200])
    with pytest.warns(MetricWarning, match="different signs"):
        assert np.isnan(metrics.nmbf())
    with pytest.warns(MetricWarning, match="different signs"):
        assert np.isnan(metrics.nmaef())


def test_nmaef_is_undefined_when_the_divisor_mean_is_zero():
    with pytest.warns(MetricWarning, match="NMAEF is NaN because the observation mean is 0"):
        assert np.isnan(ErrorMetrics([1, 3], [-1, 1]).nmaef())
    with pytest.warns(MetricWarning, match="NMAEF is NaN because the prediction mean is 0"):
        assert np.isnan(ErrorMetrics([-1, 1], [1, 3]).nmaef())


def test_nmaef_is_undefined_exactly_where_nmbf_is_undefined():
    cases = [([5], [-1]), ([1, 3], [-1, 1]), ([-1, 1], [1, 3]), ([5], [1]), ([-1], [-5])]
    for pred, obs in cases:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", MetricWarning)
            metrics = ErrorMetrics(pred, obs)
            assert np.isnan(metrics.nmaef()) == np.isnan(metrics.nmbf())


def test_nmaef_perfect_forecast_gives_zero():
    assert ErrorMetrics([2, -3], [2, -3]).nmaef() == 0.0


@pytest.mark.parametrize("name", ["normed_mean_bias_factor", "revised_nmbf"])
def test_retired_nmbf_nmaef_pair_methods_raise_and_name_the_replacements(name):
    with pytest.raises(ValueError) as info:
        getattr(ErrorMetrics([3, 5], [1, 2]), name)()
    message = str(info.value)
    assert message.startswith(f"{name}() was removed in 0.2.0.")
    for replacement in ('get_metrics(["NMBF", "NMAEF"])', "nmbf()", "nmaef()"):
        assert replacement in message


@pytest.mark.parametrize("name, tolerance", [("A10", 0.1), ("A20", 0.2)])
def test_a10_and_a20_are_removed_and_the_message_gives_the_call_that_replaces_them(name, tolerance):
    metrics = ErrorMetrics([10, 11, 13, 8.5, 9.5], [10, 10, 10, 10, 10])
    with pytest.raises(ValueError) as by_name:
        metrics.get_metrics([name])
    with pytest.raises(ValueError) as by_method:
        getattr(metrics, f"{name.lower()}_index")()
    call = f'get_metrics(["AIndex"], params={{"AIndex": {{"tolerance": {tolerance}}}}})'
    assert str(by_name.value) == f"{name} was removed in 0.2.0. Use {call}."
    assert str(by_method.value) == f"{name.lower()}_index() was removed in 0.2.0. Use a_index({tolerance})."
    params = {"AIndex": {"tolerance": tolerance}}
    assert metrics.get_metrics(["AIndex"], params=params)["AIndex"] == {0.1: 0.6, 0.2: 0.8}[tolerance]
    assert name not in MetricRegistry.get_all_metrics()


def test_r2_is_squared_pearson_correlation():
    # Moriasi et al. 2007; the old 1 - SSE/SST gave -4.5 here (that value is NSE).
    metrics = ErrorMetrics([2, 4, 6, 8, 10], [1, 2, 3, 4, 5])
    assert metrics.coefficient_of_determination() == pytest.approx(1.0)
    assert metrics.nash_sutcliffe_efficiency() == pytest.approx(-4.5)
    with pytest.warns(MetricWarning, match="R2 is NaN"):
        assert np.isnan(ErrorMetrics([1, 3, 5], [2, 2, 2]).coefficient_of_determination())


@pytest.mark.parametrize("weights", [None, [1.0, 2.0, 3.0]], ids=["unweighted", "weighted"])
@pytest.mark.parametrize(
    "pred, obs",
    [([0.1, 0.1, 0.1], [0, 1, 2.5]), ([0, 1, 2.5], [0.1, 0.1, 0.1])],
    ids=["constant_predictions", "constant_observations"],
)
def test_r_r2_and_kge_are_nan_for_exactly_constant_data(pred, obs, weights):
    # The mean of [0.1, 0.1, 0.1] is 0.10000000000000002, so the deviations are about 1e-17 and np.corrcoef
    # used to return 7e-17 (R), 5e-33 (R2) and -0.68 (KGE) instead of NaN. 0.5 has an exact mean.
    metrics = ErrorMetrics(pred, obs, point_weights=weights)
    with pytest.warns(MetricWarning):
        results = metrics.get_metrics(["R", "R2", "KGE"])
    assert np.isnan(results["R"])
    assert np.isnan(results["R2"])
    assert np.isnan(results["KGE"][0]) and np.isnan(results["KGE"][1])


def test_r_is_still_defined_for_varying_data_with_equal_ties():
    metrics = ErrorMetrics([0.1, 0.1, 0.2], [0, 1, 2.5])
    assert metrics.get_metrics(["R"])["R"] == pytest.approx(np.corrcoef([0.1, 0.1, 0.2], [0, 1, 2.5])[0, 1])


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


def test_a_index_uses_the_observation_over_prediction_ratio_band():
    assert ErrorMetrics([111], [100]).a_index(0.10) == 1.0  # 100 / 111 = 0.901, inside [0.9, 1.1]
    assert ErrorMetrics([90.5], [100]).a_index(0.10) == 0.0  # 100 / 90.5 = 1.105, outside
    # Zero handling: (0, 0) hit, zero on one side only is a miss.
    metrics = ErrorMetrics([0, 5, 0, 100], [0, 0, 5, 100])
    assert metrics.a_index(0.10) == pytest.approx(0.5)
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


def test_over_integrates_ecdf_gap_above_critical_value():
    # Gueymard 2014 eq 15. Old values (one-sided, no cutoff): raw 0.0, normalized 0.0, CPI 7.5.
    obs = [1, 2, 3, 4]
    metrics = ErrorMetrics([o + 10 for o in obs], obs)
    assert metrics.over_metric(normed=False) == pytest.approx(1.295)
    assert metrics.over_metric() == pytest.approx(12.222746578574803)
    assert metrics.ksi(normed=False) == pytest.approx(10.0)
    assert metrics.root_mean_squared_error() == pytest.approx(10.0)


def test_cpi_includes_the_over_area():
    # CPI = (KSI raw + OVER raw + 2 RMSE) / 4 = (10 + 1.295 + 20) / 4. Old value: 7.5.
    obs = [1, 2, 3, 4]
    assert ErrorMetrics([o + 10 for o in obs], obs).cpi() == pytest.approx(7.82375)


def test_over_is_two_sided():
    # Under-prediction gives the same area as over-prediction: OVER is not an over-estimation score.
    obs = [1, 2, 3, 4]
    assert ErrorMetrics([o - 10 for o in obs], obs).over_metric(normed=False) == pytest.approx(1.295)


def _sfa_over(obs, fx):
    """Independent version of Solar Forecast Arbiter core 1.0.1 over() (MIT license).

    The ECDF here is k / n. statsmodels and _ecdf can differ from it in the last bit, so compare with a tolerance.
    """
    obs = np.asarray(obs, dtype=float)
    fx = np.asarray(fx, dtype=float)
    x = np.unique(np.concatenate((obs, fx)))
    ecdf_obs = np.searchsorted(np.sort(obs), x, side="right") / len(obs)
    ecdf_fx = np.searchsorted(np.sort(fx), x, side="right") / len(fx)
    D = np.abs(ecdf_obs - ecdf_fx)
    Vc = 1.63 / np.sqrt(len(obs))
    Dstar = D - Vc
    Dstar[D <= Vc] = 0
    return np.sum(Dstar[:-1] * np.diff(x))


def test_over_raw_matches_solar_forecast_arbiter_reference():
    rng = np.random.default_rng(20260101)
    cases = []
    for shift in (8.0, -8.0, 0.0):  # over-prediction, under-prediction, no shift
        for n in (5, 20, 60):
            obs = rng.normal(10, 3, n)
            cases.append((obs + shift + rng.normal(0, 0.5, n), obs))
    for n in (10, 40):  # mixed: some points high, some low
        obs = rng.normal(10, 3, n)
        sign = rng.choice([-1.0, 1.0], n)
        cases.append((obs + sign * 6 + rng.normal(0, 0.5, n), obs))
    assert any(_sfa_over(f, o) > 0 for f, o in cases)
    for pred, obs in cases:
        assert ErrorMetrics(pred, obs).over_metric(normed=False) == pytest.approx(_sfa_over(obs, pred), rel=1e-9, abs=1e-12)


_TABLE_4 = (
    [38.7, 41.5, 43.8, 44.5, 45.5, 46.0, 47.7, 58.0],
    [39.2, 39.3, 39.7, 41.4, 41.8, 42.9, 43.3, 45.8],
    [34.0, 35.0, 39.0, 40.0, 43.0, 43.0, 44.0, 45.0],
    [34.0, 34.8, 34.8, 35.4, 37.2, 37.8, 41.2, 42.8],
)


def test_ad_ksamp_reproduces_scholz_stephens_table_4():
    # Scholz and Stephens 1987, Section 7, Table 4: A2kN = 8.3559 (eq 6), A2akN = 8.3926 (eq 7).
    from error_metrics.core import _ad_ksamp

    assert _ad_ksamp(_TABLE_4, midrank=False) == pytest.approx(8.3559, abs=5e-5)
    assert _ad_ksamp(_TABLE_4, midrank=True) == pytest.approx(8.3926, abs=5e-5)


def _eq7_direct(a, b):
    """Direct transcription of Scholz and Stephens 1987 eq 7 for k = 2, one term per distinct value."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    z = np.concatenate((a, b))
    big_n = z.size
    total = 0.0
    for s in (a, b):
        acc = 0.0
        for v in np.unique(z):
            l = np.sum(z == v)
            bj = np.sum(z < v) + l / 2
            mij = np.sum(s < v) + np.sum(s == v) / 2
            acc += (l / big_n) * (big_n * mij - s.size * bj) ** 2 / (bj * (big_n - bj) - big_n * l / 4)
        total += acc / s.size
    return (big_n - 1) / big_n * total


def test_ad_matches_scipy_midrank_for_two_samples():
    # Old formula gave 400000000.25 on the first case below.
    rng = np.random.default_rng(7)
    cases = [([2, 2, 4, 3, 12], [1, 2, 3, 4, 10]), ([0, 1, 3], [0, 2, 4])]
    cases += [(rng.normal(0, 1, 30), rng.normal(0.5, 2, 30)) for _ in range(3)]
    cases += [(rng.integers(0, 5, 20).astype(float), rng.integers(0, 6, 20).astype(float))]  # heavy ties
    try:
        from scipy.stats._morestats import _anderson_ksamp_midrank as scipy_midrank
    except ImportError:
        scipy_midrank = None
    for pred, obs in cases:
        value = ErrorMetrics(pred, obs).anderson_darling_distance()
        assert value == pytest.approx(_eq7_direct(obs, pred), rel=1e-10)
        assert value == pytest.approx(_eq7_direct(pred, obs), rel=1e-10)
        if scipy_midrank is not None:
            samples = [np.asarray(obs, float), np.asarray(pred, float)]
            z = np.sort(np.concatenate(samples))
            n = np.array([s.size for s in samples])
            assert value == pytest.approx(scipy_midrank(samples, z, np.unique(z), 2, n, z.size), rel=1e-10)


def test_ad_identical_samples_give_zero():
    assert ErrorMetrics([3, 1, 2, 2], [1, 2, 3, 2]).anderson_darling_distance() == pytest.approx(0.0, abs=1e-12)
    assert ErrorMetrics([1.5, 2.5, 9.0], [1.5, 2.5, 9.0]).anderson_darling_distance() == 0.0


def test_ad_edge_case_values():
    with pytest.warns(MetricWarning, match="AD is set to 0.0 because the predictions equal the observations"):
        assert ErrorMetrics([2, 2], [2, 2]).anderson_darling_distance() == 0.0
    assert ErrorMetrics([1], [2]).anderson_darling_distance() == pytest.approx(1.0)
    assert ErrorMetrics([1, 1], [0, 0]).anderson_darling_distance() == pytest.approx(3.0)
    from error_metrics.core import _Undefined, _ad_ksamp

    with pytest.raises(_Undefined, match="all values are equal"):
        _ad_ksamp([[2.0, 2.0], [2.0]])


def test_fac2_is_a_fraction_with_observation_over_prediction_ratio():
    # obs [1, 2, 4, 0], pred [2, 5, 4, 0]: ratios 0.5, 0.4, 1 and a (0, 0) hit. Old value 50.0.
    metrics = ErrorMetrics([2, 5, 4, 0], [1, 2, 4, 0])
    assert metrics.factor_of_observations2() == pytest.approx(0.75)
    assert metrics._ratio_share(0.5, 2.0) == pytest.approx(0.75)
    assert ErrorMetrics([1, 2], [1, 2]).get_metrics(["FAC2"])["FAC2"] == 1.0


def test_a_index_examples():
    metrics = ErrorMetrics([85], [100])  # ratio 100 / 85 = 1.176
    assert metrics.a_index(0.20) == 1.0
    assert metrics.a_index() == 1.0
    assert metrics.a_index(tolerance=0.10) == 0.0
    assert metrics.get_metrics(["AIndex"], params={"AIndex": {"tolerance": 0.3}})["AIndex"] == 1.0
    assert ErrorMetrics([70], [100]).get_metrics(["AIndex"], params={"AIndex": {"tolerance": 0.3}})["AIndex"] == 0.0
    assert ErrorMetrics([70], [100]).a_index() == 0.0  # ratio 1.43 > 1.2


def test_a_index_tolerance_validation():
    metrics = ErrorMetrics([1.0, 2.0], [1.0, 3.0])
    for bad in (0, 1, -0.1, 1.5, np.nan, np.inf, True, "0.2", None, [0.2]):
        with pytest.raises(ValueError, match="tolerance must be a finite number"):
            metrics.a_index(tolerance=bad)
    with pytest.raises(ValueError, match="real number"):
        metrics.a_index(tolerance=0.2j)
    from decimal import Decimal
    from fractions import Fraction
    for bad in (b"x", Decimal("NaN"), Decimal("Infinity"), Decimal("1.5"), Fraction(3, 2)):
        with pytest.raises(ValueError, match="tolerance must be a finite number"):
            metrics.a_index(tolerance=bad)
    for ok in (Decimal("0.2"), Fraction(1, 5)):
        assert metrics.a_index(tolerance=ok) == metrics.a_index(tolerance=0.2)
    assert metrics.a_index(tolerance=0.5) == metrics.a_index(tolerance=np.float64(0.5))


def test_ratio_share_zero_pair_rules():
    # (0, 0) hit; one-sided zeros miss; a negative ratio misses.
    metrics = ErrorMetrics([0, 5, 0, 100, -100], [0, 0, 5, 100, 100])
    assert metrics._ratio_share(0.5, 2.0) == pytest.approx(2 / 5)
    assert metrics.a_index(0.2) == pytest.approx(2 / 5)
    assert ErrorMetrics([0, 0], [0, 0]).a_index() == 1.0


def test_lambda_adds_kappa_and_is_zero_for_negative_covariance():
    # Obs [1, 2, 3], pred [3, 2, 1]: covariance -2/3, kappa 4/3, MSE = denominator = 8/3, so lambda is 0.
    metrics = ErrorMetrics([3, 2, 1], [1, 2, 3])
    assert metrics.duveiller_agreement_coefficient() == 0.0
    assert metrics.lccc() == pytest.approx(-1.0)  # LCCC is unchanged
    rng = np.random.default_rng(3)
    for _ in range(50):
        obs = rng.normal(size=8)
        pred = -obs + rng.normal(scale=0.3, size=8) + rng.normal()
        em = ErrorMetrics(pred, obs)
        if np.cov(obs, pred, bias=True)[0, 1] < 0:
            assert em.duveiller_agreement_coefficient() == 0.0
            assert em.lccc() < 0


def test_lambda_equals_lccc_for_nonnegative_covariance():
    assert ErrorMetrics([1, 3, 5], [2, 3, 4]).duveiller_agreement_coefficient() == pytest.approx(0.8)
    rng = np.random.default_rng(4)
    for _ in range(50):
        obs = rng.normal(size=10)
        pred = obs + rng.normal(scale=0.5, size=10) + 0.3
        em = ErrorMetrics(pred, obs)
        assert em.duveiller_agreement_coefficient() == pytest.approx(em.lccc())
        assert 0.0 <= em.duveiller_agreement_coefficient() <= 1.0
    # Covariance exactly 0 (constant prediction): kappa is 0, lambda equals LCCC.
    flat = ErrorMetrics([2, 2, 2], [1, 2, 3])
    assert flat.duveiller_agreement_coefficient() == pytest.approx(flat.lccc())


def test_lambda_constant_series():
    assert ErrorMetrics([2, 2, 2], [1, 1, 1]).duveiller_agreement_coefficient() == pytest.approx(0.0)
    assert ErrorMetrics([1, 1], [1, 1]).duveiller_agreement_coefficient() == 1.0


def test_red_keeps_zero_observations_and_matches_the_sfa_docstring_example():
    # pred [1, 2], obs [0, 1]: mean term (1.5 - 0.5) / 0.5 = 2, std terms 0, r = 1, so D = 2.
    # The old code dropped the obs = 0 pair and gave 1.0.
    assert ErrorMetrics([1, 2], [0, 1]).red() == pytest.approx(2.0)


def test_red_is_the_relative_euclidean_distance():
    # pred [2, 6], obs [1, 3]: mean term 1, std term 1, r = 1, so D = sqrt(2). The old code gave 1.0.
    assert ErrorMetrics([2, 6], [1, 3]).red() == pytest.approx(np.sqrt(2))


def test_red_is_nan_when_the_observation_mean_is_zero():
    # Solar Forecast Arbiter gives 2.0616 here by setting the mean term to 0. This library gives NaN.
    with pytest.warns(MetricWarning, match="the observation mean is 0"):
        assert np.isnan(ErrorMetrics([3, -3], [-2, 2]).red())


def test_red_equals_one_minus_kge():
    rng = np.random.default_rng(6)
    for _ in range(5):
        obs = rng.uniform(1, 10, 30)
        pred = obs + rng.normal(0, 2, 30) + 1
        metrics = ErrorMetrics(pred, obs)
        assert metrics.red() == pytest.approx(1 - metrics.kling_gupta_efficiency()[0], rel=1e-12)


def test_red_matches_an_independent_numpy_reference():
    rng = np.random.default_rng(7)
    for _ in range(5):
        obs = rng.uniform(1, 10, 40)
        pred = 0.8 * obs + rng.normal(0, 1.5, 40) + 2
        mean_term = (pred.mean() - obs.mean()) / obs.mean()
        std_term = (np.std(pred) - np.std(obs)) / np.std(obs)
        r_term = np.corrcoef(pred, obs)[0, 1] - 1
        expected = np.sqrt(mean_term ** 2 + std_term ** 2 + r_term ** 2)
        assert ErrorMetrics(pred, obs).red() == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("method", ["phi", "suse"])
def test_histogram_metrics_accept_numpy_integer_bins(method):
    em = ErrorMetrics([0.0, 0.0, 1.0, 3.0], [0.0, 1.0, 2.0, 3.0])
    expected = getattr(em, method)(n_bins=4)
    for n_bins in (np.int64(4), np.int32(4), np.uint8(4)):
        assert getattr(em, method)(n_bins=n_bins) == expected
    abbr = {"phi": "PHI", "suse": "SUSE"}[method]
    result = em.get_metrics([abbr], params={abbr: {"n_bins": np.int64(4)}})
    assert result[abbr] == expected
    # The largest uint8 bin count gives the same result as the plain int.
    with pytest.warns(MetricWarning, match=re.escape(f"{abbr} has 4 points but 255 bins, so at least 251 bins are empty.")):
        assert getattr(em, method)(n_bins=np.uint8(255)) == getattr(em, method)(n_bins=255)


def test_numpy_ecdf_matches_statsmodels_exactly():
    # statsmodels is no longer a dependency. Where it is installed, the NumPy ECDF must give identical floats.
    empirical = pytest.importorskip("statsmodels.distributions.empirical_distribution")
    from error_metrics.core import _ecdf

    rng = np.random.default_rng(7)
    samples = [rng.normal(0, 1, n) for n in (1, 2, 3, 7, 49, 1000)]
    samples.append(np.array([2.0, 2.0, 2.0, 5.0, 5.0]))
    samples.append(np.round(rng.normal(0, 3, 500)))
    for sample in samples:
        x = np.unique(np.concatenate((sample, rng.normal(0, 2, 50))))
        np.testing.assert_array_equal(_ecdf(sample, x), empirical.ECDF(sample)(x))


def test_numpy_ecdf_counts_values_at_or_below_each_point():
    from error_metrics.core import _ecdf

    sample = np.array([3.0, 1.0, 2.0, 2.0])
    x = np.array([0.0, 1.0, 1.5, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(_ecdf(sample, x), [0.0, 0.25, 0.25, 0.75, 1.0, 1.0])
    # The steps are np.linspace(1/n, 1, n), as in statsmodels, not k / n. For n = 49 the two differ in the last bit.
    ordered = np.arange(49.0)
    np.testing.assert_array_equal(_ecdf(ordered, ordered), np.linspace(1 / 49, 1, 49))
    assert not np.array_equal(np.linspace(1 / 49, 1, 49), np.arange(1, 50) / 49)


def _u2_reference(pred, obs):
    pred, obs = np.asarray(pred, float), np.asarray(obs, float)
    return np.sqrt(np.sum((pred[1:] - obs[1:]) ** 2)) / np.sqrt(np.sum(np.diff(obs) ** 2))


def test_u2_theil_form_on_changes():
    # A forecast that repeats the previous observation scores 1; the old code gave 0.074.
    assert ErrorMetrics([10, 10, 11], [10, 11, 12]).theils_u2() == pytest.approx(1.0, rel=1e-12)
    # Errors over points 2..4 are 1, 1, 1 (sum 3); observed changes are 2, -1, 2 (sum 9).
    value = ErrorMetrics([1, 2, 3, 3], [1, 3, 2, 4]).theils_u2()
    assert value == pytest.approx(np.sqrt(3 / 9), rel=1e-12)
    assert value == pytest.approx(0.5773502692, rel=1e-9)
    # pred == obs gives the best value, 0.
    assert ErrorMetrics([1, 3, 2, 4], [1, 3, 2, 4]).theils_u2() == 0.0


def test_u2_matches_numpy_reference_on_random_data():
    rng = np.random.default_rng(8)
    for n in (2, 3, 10, 200):
        obs = rng.normal(0, 5, n)
        pred = obs + rng.normal(0, 2, n)
        assert ErrorMetrics(pred, obs).theils_u2() == pytest.approx(_u2_reference(pred, obs), rel=1e-12)


def test_u2_depends_on_time_order():
    rng = np.random.default_rng(3)
    obs = rng.normal(0, 5, 12)
    pred = obs + rng.normal(0, 2, 12)
    perm = rng.permutation(12)
    shuffled = ErrorMetrics(pred[perm], obs[perm]).theils_u2()
    assert shuffled == pytest.approx(_u2_reference(pred[perm], obs[perm]), rel=1e-12)
    assert shuffled != pytest.approx(ErrorMetrics(pred, obs).theils_u2(), rel=1e-6)


def test_u2_ignores_a_mismatch_at_point_1_only():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ErrorMetrics([9, 3, 2, 4], [1, 3, 2, 4]).theils_u2() == 0.0


def test_u2_undefined_cases_give_nan_with_a_named_cause():
    with pytest.warns(MetricWarning, match="fewer than 2 points"):
        assert np.isnan(ErrorMetrics([1.0], [2.0]).theils_u2())
    with pytest.warns(MetricWarning, match="observations are constant"):
        assert np.isnan(ErrorMetrics([5, 6, 5], [5, 5, 5]).theils_u2())
    with pytest.warns(MetricWarning, match="observations are constant"):
        assert np.isnan(ErrorMetrics([1, 2, 3], [4, 4, 4]).theils_u2())


def test_u2_warns_when_nan_pairs_were_dropped():
    em = ErrorMetrics([1, np.nan, 3, 5], [1, 9, 2, 4])
    with pytest.warns(MetricWarning, match="U2 skipped 1 point with NaN or infinite values"):
        assert em.theils_u2() == pytest.approx(_u2_reference([1, 3, 5], [1, 2, 4]), rel=1e-12)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_u2_is_scale_free_for_tiny_and_huge_values(scale):
    pred = np.array([1, 2, 3, 3]) * scale
    obs = np.array([1, 3, 2, 4]) * scale
    value = ErrorMetrics(pred, obs).theils_u2()
    assert value == pytest.approx(np.sqrt(3 / 9), rel=1e-12)


def test_u2_overflowing_difference_gives_nan_with_warning():
    with pytest.warns(MetricWarning, match="overflows"):
        assert np.isnan(ErrorMetrics([1e308, -1e308, 0], [-1e308, 1e308, 1]).theils_u2())


def test_u2_opposite_scales_stay_finite():
    from fractions import Fraction
    from decimal import Decimal, getcontext
    getcontext().prec = 60
    assert ErrorMetrics([0, 1.0], [0, 1e-170]).theils_u2() == pytest.approx(1 / 1e-170, rel=1e-12)

    pred = [0, 1e200, 1e200 + 1e185]
    obs = [0, 1e-100, 2e-100]
    err = [Fraction(pred[i]) - Fraction(obs[i]) for i in (1, 2)]
    chg = [Fraction(obs[i]) - Fraction(obs[i - 1]) for i in (1, 2)]
    ratio = (sum(e * e for e in err) / sum(c * c for c in chg))
    expected = float((Decimal(ratio.numerator) / Decimal(ratio.denominator)).sqrt())
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        value = ErrorMetrics(pred, obs).theils_u2()
    assert np.isfinite(value)
    assert value == pytest.approx(expected, rel=1e-12)


def test_u2_result_beyond_float_range_is_nan_with_reason():
    with pytest.warns(MetricWarning, match="result overflows") as record:
        value = ErrorMetrics([0, 1e200], [0, 1e-200]).theils_u2()
    assert np.isnan(value)
    assert not any("observations are 0" in str(w.message) for w in record)


OVERFLOW_NAN_CASES = [
    # (metric, predictions, observations, reason the MetricWarning must give)
    ("FB", [1.5e308, 1], [1e308, 1], "a sum overflows"),
    ("FAE", [1.5e308, 1], [1e308, 1], "a sum overflows"),
    ("MFE", [1.5e308, 1], [1e308, 1], "a sum overflows"),
    ("MFB", [1.5e308, 1], [1e308, 1], "a sum overflows"),
    ("MAAPE", [1e308, -1e308, 0], [-1e308, 1e308, 1], "a difference overflows"),
    ("LCE", [1e308, 1.2e308, 0.5e308], [0.9e308, 1.1e308, 1e308], "a sum overflows"),
    ("RAE", [1e308, 1.2e308, 0.5e308], [0.9e308, 1.1e308, 1e308], "a sum overflows"),
    ("MRAE", [1.5e308, -1e308, 1], [1e308, 1.5e308, 1], "a difference overflows"),
    ("MASE", [1, 2, 3, 4], [1e308, -1e308, 1, 2], "a difference overflows"),
    ("RD", [1.5e308, 2, 3], [1e308, 2, 3], "a sum overflows"),
    ("WIAr", [1.5e308, 1], [1e308, 1], "a sum overflows"),
    ("sMAPE", [1.5e308, 1], [1e308, 1], "a sum overflows"),
    ("sMAPE", [1e308, -1e308, 0], [-1e308, 1e308, 1], "a difference overflows"),
    ("MRAE", [1.6e308, -1.7e308, -1.6e308], [1.7e308, -1.7e308, -1.6e308], "a difference overflows"),
    ("MASE", [1e308, -1e308, 1, 2], [0.9e308, -0.9e308, 1, 2], "a difference overflows"),
]


@pytest.mark.parametrize("abbr, pred, obs, reason", OVERFLOW_NAN_CASES,
                         ids=[f"{a}-{i}" for i, (a, *_rest) in enumerate(OVERFLOW_NAN_CASES)])
def test_overflowing_sum_or_difference_gives_nan_with_reason(abbr, pred, obs, reason):
    with pytest.warns(MetricWarning, match=reason) as record:
        value = ErrorMetrics(pred, obs).get_metrics([abbr])[abbr]
    assert np.all(np.isnan(np.asarray(value, dtype=float)))
    texts = [str(w.message) for w in record if issubclass(w.category, MetricWarning)]
    assert texts == [f"{abbr} is NaN because {reason}."]


# Cases whose sum, sum of squares or sum of products overflows while every pair's difference and sum fits.
# The true value is finite, and the metric gives it (see tests/test_overflow_retry.py). Exact values:
# Fraction on the float inputs, rounded to the nearest float (hard-coded).
FINITE_AFTER_AGGREGATE_OVERFLOW = [
    # (metric, predictions, observations, exact value)
    ("FoM", [1e308, 0, 0.5e308], [0, 1e308, 0.5e308], 20.0),
    ("MRAE", [1, 2, 3], [1e308, 1e308, 1], 2.0),
    ("RD", [1, 2, 3], [1e308, 1e308, 1], 0.29411764705882354),
    ("WIAr", [1e308, 1e308, 1e308], [0, 0, 0.5e308], -0.4666666666666667),
    ("WIA", [1.3e154, 1e154, 0.2e154], [0, 1e154, 0.5e154], 0.3597122302158274),
    ("CI", [1.3e154, 1e154, 0.2e154], [0, 1e154, 0.5e154], -0.09489016970944139),
    ("LCCC", [0.4e154, -0.4e154], [1.4e154, -1.4e154], 0.5283018867924528),
    ("lambda", [0.4e154, -0.4e154], [1.4e154, -1.4e154], 0.5283018867924528),
    ("R", [0.4e154, -0.4e154], [1.4e154, -1.4e154], 1.0),
    ("EV", [0.8e154, -0.8e154, 0.1e154], [1.4e154, -1.4e154, 0.2e154], 0.8158783783783784),
    ("SBF", [0.8e154, -0.8e154, 0.1e154], [1.4e154, -1.4e154, 0.2e154], 0.5709459459459459),
    ("KGE", [0.8e154, -0.8e154, 0.1e154], [1.4e154, -1.4e154, 0.2e154],
     (0.34116644382638694, 0.9999474849675357, 0.5709759307654864, 0.5)),
]


@pytest.mark.parametrize("abbr, pred, obs, expected", FINITE_AFTER_AGGREGATE_OVERFLOW,
                         ids=[f"{a}-{i}" for i, (a, *_rest) in enumerate(FINITE_AFTER_AGGREGATE_OVERFLOW)])
def test_aggregate_overflow_that_is_not_in_the_result_gives_the_finite_value(abbr, pred, obs, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        value = ErrorMetrics(pred, obs).get_metrics([abbr])[abbr]
    assert value == pytest.approx(expected, rel=1e-12, abs=0)


# Exact values: Fraction on the float inputs, rounded to the nearest float (hard-coded).
FINITE_AFTER_OVERFLOW_FIX = [
    # (metric, predictions, observations, exact value)
    ("MFE", [1e308, 1e308, 1], [1, 2, 3], 1.6666666666666667),
    ("MFB", [1e308, 1e308, 1], [1, 2, 3], 1.0),
    ("MFE", [1e308, 0, 0.5e308], [0, 1e308, 0.5e308], 1.3333333333333333),
    ("MFB", [1, 2, 3], [1e308, 1e308, 1], -1.0),
    ("MASE", [1e308, 1e308, 1], [1, 2, 3], 6.666666666666666e307),
    ("MASE", [1e308, 0, 0.5e308], [0, 1e308, 0.5e308], 0.8888888888888888),
    ("MASE", [1, 2, 3], [1e308, 1e308, 1], 1.3333333333333333),
    ("MASE", [-1e308, 1e308, 1e308], [-1e308, 0, 1e308], 0.3333333333333333),
]
_METHOD_BY_ABBR = {
    "MFE": "mean_fractional_error",
    "MFB": "mean_fractional_bias",
    "MASE": "mean_absolute_scaled_error",
}


@pytest.mark.parametrize("abbr, pred, obs, expected", FINITE_AFTER_OVERFLOW_FIX,
                         ids=[f"{a}-{i}" for i, (a, *_rest) in enumerate(FINITE_AFTER_OVERFLOW_FIX)])
def test_intermediate_overflow_that_is_not_in_the_result_gives_the_finite_value(abbr, pred, obs, expected):
    # Direct method calls, so a NumPy RuntimeWarning would show up here as well.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        value = getattr(ErrorMetrics(pred, obs), _METHOD_BY_ABBR[abbr])()
    assert value == pytest.approx(expected, rel=1e-15, abs=0)
    assert not record


def test_mase_ratio_beyond_float_range_is_nan_with_reason():
    with pytest.warns(MetricWarning, match="the result overflows") as record:
        value = ErrorMetrics([1e308, 1e308, 1], [1e-300, 2e-300, 3e-300]).get_metrics(["MASE"])["MASE"]
    assert np.isnan(value)
    texts = [str(w.message) for w in record if issubclass(w.category, MetricWarning)]
    assert texts == ["MASE is NaN because the result overflows."]


@pytest.mark.parametrize("abbr", ["LCE", "sMAPE"])
@pytest.mark.parametrize("position", [0, 5, 10])
def test_overflow_pair_among_ordinary_pairs_gives_nan(abbr, position):
    ordinary_pred = [2.157, 6.413, 2.331, 1.634, 9.535, 4.321, 6.966, 2.242, 7.033, 8.351]
    ordinary_obs = [5.494, 1.258, 9.354, 2.168, 6.597, 5.603, 3.478, 8.092, 5.611, 5.942]
    pred = ordinary_pred[:position] + [1.5e308] + ordinary_pred[position:]
    obs = ordinary_obs[:position] + [1e308] + ordinary_obs[position:]
    with pytest.warns(MetricWarning, match="a sum overflows") as record:
        value = ErrorMetrics(pred, obs).get_metrics([abbr])[abbr]
    assert np.isnan(value)
    assert [str(w.message) for w in record if issubclass(w.category, MetricWarning)] == [
        f"{abbr} is NaN because a sum overflows."]


def test_fractional_bias_below_overflow_is_still_computed():
    # The largest sum is 1.7e308, below the float limit, so nothing overflows.
    # FB = 2 * mean((1e308 - 0.7e308) / 1.7e308, 0) = 2 * (0.3 / 1.7) / 2 = 3 / 17.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ErrorMetrics([1e308, 1], [0.7e308, 1]).fb() == pytest.approx(3 / 17, rel=1e-12)


def test_bm_has_no_factor_two_in_mu():
    # Kyriakidis et al. (2015) eq 4-6: BM = 1 - delta / mu. The old code (c = 2) gave 0.0 here.
    assert ErrorMetrics([2, 1], [1, 2]).berry_mielke_score() == pytest.approx(-1.0)
    # delta = 2/3, mu = 8/9, BM = 0.25 (old 0.625).
    assert ErrorMetrics([1, 3, 2], [1, 2, 3]).berry_mielke_score() == pytest.approx(0.25)
    assert ErrorMetrics([4.0, 5.5, 7.0], [4.0, 5.5, 7.0]).berry_mielke_score() == 1.0


def test_bm_mu_is_the_average_over_all_pairings():
    import itertools
    rng = np.random.default_rng(7)
    pred = rng.normal(size=5)
    obs = rng.normal(size=5)
    deltas = [np.mean(np.abs(pred[list(perm)] - obs)) for perm in itertools.permutations(range(5))]
    assert len(deltas) == 120
    mu = np.abs(np.subtract.outer(pred, obs)).sum() / 25
    assert np.mean(deltas) == pytest.approx(mu, rel=1e-12)
    delta = np.abs(pred - obs).mean()
    assert ErrorMetrics(pred, obs).berry_mielke_score() == pytest.approx(1 - delta / mu, rel=1e-12)


def test_bm_lower_bound_is_minus_one():
    # delta = 1, mu = 0.5.
    assert ErrorMetrics([1, 1, 0, 0], [0, 0, 1, 1]).berry_mielke_score() == pytest.approx(-1.0)
    rng = np.random.default_rng(3)
    for _ in range(200):
        pred = rng.integers(0, 4, size=6).astype(float)
        obs = rng.integers(0, 4, size=6).astype(float)
        if np.array_equal(pred, obs) or len(set(np.concatenate((pred, obs)))) == 1:
            continue
        assert -1.0 - 1e-12 <= ErrorMetrics(pred, obs).berry_mielke_score() <= 1.0


def test_bm_unequal_constants_give_zero():
    assert ErrorMetrics([2, 2, 2], [1, 1, 1]).berry_mielke_score() == pytest.approx(0.0)


def test_bm_huge_and_tiny_values_do_not_overflow():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # delta = 6e307, mu = 6e307, so BM is 0. The unscaled mu overflowed to inf and gave 1.
        assert ErrorMetrics([0, 0], [-6e307, 6e307]).berry_mielke_score() == pytest.approx(0.0, abs=1e-12)
        big = ErrorMetrics([1e200, -1e200, 3e200], [2e200, 1e200, -1e200]).berry_mielke_score()
    base = ErrorMetrics([1, -1, 3], [2, 1, -1]).berry_mielke_score()
    assert np.isfinite(big)
    assert big == pytest.approx(base, rel=1e-12)
    tiny = ErrorMetrics([1e-200, -1e-200, 3e-200], [2e-200, 1e-200, -1e-200]).berry_mielke_score()
    assert tiny == pytest.approx(base, rel=1e-12)


def test_bm_argument_c_is_removed():
    em = ErrorMetrics([2, 1], [1, 2])
    with pytest.raises(TypeError):
        em.berry_mielke_score(c=2.0)
    with pytest.raises(ValueError, match="BM does not accept 'c'. Accepted: none."):
        em.get_metrics(["BM"], params={"BM": {"c": 2.0}})


def test_crmse_rmse_mb_identity():
    # Taylor 2001: RMSE^2 = CRMSE^2 + MB^2.
    rng = np.random.default_rng(11)
    obs = rng.normal(5.0, 2.0, 200)
    pred = obs + rng.normal(1.5, 1.0, 200)
    em = ErrorMetrics(pred, obs)
    rmse_squared = np.mean((pred - obs) ** 2)
    centered_squared = np.mean(((pred - pred.mean()) - (obs - obs.mean())) ** 2)
    bias_squared = (pred.mean() - obs.mean()) ** 2
    assert rmse_squared == pytest.approx(centered_squared + bias_squared, rel=1e-12)
    assert em.centered_root_mean_square() ** 2 + em.mean_bias() ** 2 == pytest.approx(rmse_squared, rel=1e-12)


def test_sbf_offset_still_slope_one():
    # A constant offset leaves the slope at 1, so SBF alone does not show agreement.
    obs = np.array([1.0, 3.0, 4.0, 8.0, 11.0])
    pred = obs + 10
    slope = np.polyfit(obs, pred, 1)[0]
    assert slope == pytest.approx(1.0, rel=1e-12)
    assert ErrorMetrics(pred, obs).slope_of_best_fit_line() == pytest.approx(1.0, rel=1e-12)


def test_u95_counts_spread_twice():
    # RMSD^2 = SD^2 + MBD^2, so U95 = 1.96 * sqrt(2 * SD^2 + MBD^2) (Gueymard 2014 eq 7).
    rng = np.random.default_rng(5)
    obs = rng.normal(10.0, 2.0, 300)
    pred = obs + rng.normal(0.7, 1.2, 300)
    diff = pred - obs
    sd = 100 * np.std(diff) / obs.mean()
    mbd = 100 * diff.mean() / obs.mean()
    expected = 1.96 * np.sqrt(2 * sd ** 2 + mbd ** 2)
    assert ErrorMetrics(pred, obs).uncertainty_95() == pytest.approx(expected, rel=1e-12)


def test_mnae_divides_by_absolute_observation():
    # Zheng et al. (2026) section 4.1.1: mean(|pred - obs| / |obs|). Obs -2, 4 gave -0.125 before.
    metrics = ErrorMetrics([-1.0, 5.0], [-2.0, 4.0])
    expected = np.mean([abs(-1.0 - -2.0) / abs(-2.0), abs(5.0 - 4.0) / abs(4.0)])
    assert expected == 0.375
    assert metrics.mean_normalized_absolute_error() == pytest.approx(0.375, rel=1e-12)


def test_mnae_equals_re_and_the_numpy_reference():
    rng = np.random.default_rng(12)
    obs = rng.normal(0.0, 5.0, 200)
    obs[::17] = 0.0
    pred = rng.normal(0.0, 5.0, 200)
    keep = obs != 0
    expected = np.mean(np.abs(pred[keep] - obs[keep]) / np.abs(obs[keep]))
    metrics = ErrorMetrics(pred, obs)
    skipped = int((obs == 0).sum())
    values = {}
    for abbr, call in (("MNAE", metrics.mean_normalized_absolute_error), ("RE", metrics.relative_error),
                       ("MAPE", metrics.mean_absolute_percentage_error)):
        with pytest.warns(MetricWarning, match=re.escape(f"{abbr} skipped {skipped} points where the observation is 0.")):
            values[abbr] = call()
    assert values["MNAE"] == pytest.approx(expected, rel=1e-12)
    assert values["MNAE"] == values["RE"]
    assert 100 * values["MNAE"] == pytest.approx(values["MAPE"], rel=1e-12)


def test_mnae_is_never_negative():
    rng = np.random.default_rng(13)
    for _ in range(50):
        obs = rng.normal(0.0, 5.0, 20)
        pred = rng.normal(0.0, 5.0, 20)
        assert ErrorMetrics(pred, obs).mean_normalized_absolute_error() >= 0.0


def test_mnae_all_zero_observations_is_nan_with_warning():
    with pytest.warns(MetricWarning, match="MNAE is NaN. Possible cause: all observations are 0"):
        assert np.isnan(ErrorMetrics([1.0, 2.0], [0.0, 0.0]).mean_normalized_absolute_error())




def _bm_brute_force(pred, obs):
    scale = np.max(np.abs(np.concatenate((pred, obs))))
    pred, obs = pred / scale, obs / scale
    delta = np.mean(np.abs(pred - obs))
    mu = np.mean(np.abs(np.subtract.outer(pred, obs)))
    return 1 - delta / mu


@pytest.mark.parametrize("n", [2, 3, 10, 100, 1000])
@pytest.mark.parametrize("kind", ["normal", "ties", "negative", "offset"])
def test_bm_sorted_formula_matches_brute_force(n, kind):
    rng = np.random.default_rng(n)
    obs, pred = rng.normal(size=n), rng.normal(size=n)
    if kind == "ties":
        obs, pred = np.round(obs), np.round(pred)
    elif kind == "negative":
        obs, pred = -np.abs(obs) - 1, -np.abs(pred) - 1
    elif kind == "offset":
        obs, pred = obs * 1e-3 + 1e4, pred * 1e-3 + 1e4
    got = ErrorMetrics(pred, obs).get_metrics(["BM"])["BM"]
    assert got == pytest.approx(_bm_brute_force(pred, obs), rel=1e-12)


def test_bm_constant_and_single_point():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert ErrorMetrics([2.0, 2.0, 2.0], [2.0, 2.0, 2.0]).get_metrics(["BM"])["BM"] == 1.0
        assert ErrorMetrics([3.0], [3.0]).get_metrics(["BM"])["BM"] == 1.0


def test_bm_large_sample_needs_no_n_by_n_array():
    import time
    rng = np.random.default_rng(0)
    obs = rng.normal(size=200_000)
    pred = obs + rng.normal(size=200_000)
    start = time.perf_counter()
    value = ErrorMetrics(pred, obs).get_metrics(["BM"])["BM"]
    assert time.perf_counter() - start < 5
    assert 0 < value < 1


_NOISE_OBS = [0, 1, 2, 3, 4, 5, 7]
_NOISE_WEIGHTS = [1.0, 2.0, 3.0, 1.5, 0.5, 2.5, 1.0]
_NOISE_CASES = {
    # (predictions, observations, {metric: exact value}); the metrics without a weighted form are listed under "unweighted".
    "constant_predictions": ([0.1] * 7, _NOISE_OBS, {
        "EV": 0.0, "VAF": 0.0, "lambda": 0.0, "MAEdecomposition[3]": 0.0, "MSEsystematic[2]": 0.0, "GTcriteria[3]": 0.0,
    }, {"BM": 0.0}),
    "constant_observations": ([0.5, 1, 2.5, 3, 4, 5.5, 7], [0.1] * 7, {
        "EV": np.nan, "VAF": np.nan, "lambda": 0.0, "MAEdecomposition[3]": np.nan, "MSEsystematic[2]": np.nan,
        "GTcriteria[4]": 0.0,
    }, {"BM": 0.0, "Gini": 0.0}),
}


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
@pytest.mark.parametrize("case", sorted(_NOISE_CASES))
def test_constant_data_gives_exact_values_not_rounding_noise(case, weighted):
    # The mean of [0.1] * 7 is 0.10000000000000002, so these metrics returned values such as EV -4.4e-16,
    # VAF -4.4e-14 and lambda -2.2e-16 where the formula gives 0. The check is == 0.0, not approx.
    pred, obs, expected, unweighted_only = _NOISE_CASES[case]
    expected = dict(expected)
    if not weighted:
        expected.update(unweighted_only)
    metrics = ErrorMetrics(pred, obs, point_weights=_NOISE_WEIGHTS if weighted else None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MetricWarning)
        results = metrics.get_metrics(list(expected))
    for name, value in expected.items():
        if np.isnan(value):
            assert np.isnan(results[name]), name
        else:
            assert results[name] == value, (name, results[name])


# ---- fixes found by the Hypothesis property tests (tests/test_metric_properties_hypothesis.py) ----

def _value(pred, obs, name, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MetricWarning)
        return ErrorMetrics(pred, obs, **kwargs).get_metrics([name])[name]


def _crm_in_every_order(pred, obs):
    return {repr(_value([pred[i] for i in order], [obs[i] for i in order], "CRM"))
            for order in itertools.permutations(range(len(pred)))}


def test_crm_gives_one_value_in_every_row_order_when_the_prediction_sum_is_zero_up_to_rounding():
    # 0.1 + 0.2 - 0.1 - 0.2 is exactly 0 for these values, but the float sum leaves -5.5e-17 in the order [-0.1, -0.2, 0.1, 0.2],
    # so CRM was NaN there and -1 in other orders.
    assert _crm_in_every_order([0.1, 0.2, -0.1, -0.2], [1.0] * 4) == {"-1.0"}
    # The floats of these values sum to exactly -2.8e-17 (not 0): the prediction sum is negative, the observations positive,
    # so the published rule (means of the same sign) gives NaN in every order.
    assert _crm_in_every_order([-0.1, -0.2, 0.3, 0.7, -0.7], [1.0] * 5) == {"nan"}


def test_crm_uses_the_exact_prediction_sum_for_the_value_too():
    # The float sum of [1e16, 1, 1, -1e16] is 0, 1 or 2 by order (CRM -1, -0.75, -0.5); the exact sum is 2, so CRM is -0.5.
    assert _crm_in_every_order([1e16, 1.0, 1.0, -1e16], [1.0] * 4) == {"-0.5"}
    # The exact sum is 2, the observation sum 6: CRM is -2/3 in every order (it was -1.5 or -0.17 by order, below -1 included).
    pred = [2.0, 1.8014398509481984e16, 1.0, 2.0, -1.8014398509481984e16, -3.0]
    values = {_value([pred[i] for i in order], [1.0] * 6, "CRM") for order in itertools.permutations(range(6))}
    assert all(abs(value + 2 / 3) <= 2 * np.spacing(2 / 3) for value in values), values


def test_crm_in_the_rounding_band_keeps_a_small_real_prediction_sum():
    # sum(pred) = 1e-9 is real (exact for these floats), so it is neither zero nor of another sign than the observations.
    assert _value([1e6, -1e6, 1e-9], [1e-10] * 3, "CRM") == pytest.approx(7 / 3, rel=4e-16)
    assert np.isnan(_value([1e6, -1e6, -1e-9], [1e-10] * 3, "CRM"))  # the sums differ in sign: NaN, as before


def test_crm_band_covers_the_worst_case_rounding_of_a_long_float_sum():
    # n = 100002: the exact prediction sum is +2.2e-12, but a left-to-right float sum gives -4.4e-12 (4 times the typical
    # 4 sqrt(n) eps sum|p| band), so CRM was NaN in this order and -1 in another. The exact sum is positive: CRM is -1.
    eps = np.finfo(float).eps
    pred = np.array([1.0] + [0.3 * eps] * 100000 + [-(1 + 2 * 10000 * eps)])
    obs = np.ones(pred.size)
    for order in (np.arange(pred.size), np.arange(pred.size)[::-1], np.random.default_rng(1).permutation(pred.size)):
        assert abs(_value(pred[order], obs[order], "CRM") + 1.0) <= 2 * np.spacing(1.0)


def test_crm_ordinary_data_and_overflow_are_unchanged():
    assert _value([2, 5, 9, 7], [3, 4, 8, 10], "CRM") == -0.08
    assert _value([1e308, 1e308, 1], [1, 2, 3], "CRM") == pytest.approx(3.333e307, rel=1e-3)
    assert np.isnan(_value([-1.0, -2.0], [1.0, 2.0], "CRM"))


def test_de_b_area_is_exactly_0_for_two_constant_series():
    # b_rel is the same number at every point, but b_rel - mean(b_rel) was 1.1e-16 for 0.025 and 0.05625.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MetricWarning)
        results = ErrorMetrics([0.025] * 6, [0.05625] * 6).get_metrics(["DE[2]", "DE[3]"])
    assert results["DE[2]"] == 0.0
    assert results["DE[3]"] == pytest.approx(0.025 / 0.05625 - 1, rel=1e-12)


def test_kld_is_exactly_0_for_two_constant_nonzero_series():
    # obs / sum(obs) and pred / sum(pred) differed in the last bit, which gave 1.7e-16.
    assert _value([0.025] * 3, [0.075] * 3, "KLD") == 0.0


def test_bds_sequence_is_exactly_0_for_constant_observations_and_for_constant_predictions():
    # Var(e) - Var(w) is 2.7e-20 by rounding, where the exact value is 0: e and w hold the same values.
    sequence = "BDSdecomposition[3]"
    assert _value([0.05, 0.025, 0.025, 0.025], [0.025] * 4, sequence) == 0.0
    assert _value([0.025] * 4, [0.05, 0.025, 0.025, 0.025], sequence) == 0.0
    # Two constant series: every sorted error is the same number, so the Distribution component is 0 too.
    assert _value([0.025] * 10, [0.0625] * 10, "BDSdecomposition[2]") == 0.0
    assert _value([0.025] * 10, [0.0625] * 10, sequence) == 0.0
    assert _value([3.0, 1.0, 2.0], [1.0, 3.0, 2.0], sequence) > 0  # varying data keep their sequence error


def test_phi_does_not_exceed_1():
    # The probabilities of a complete overlap added to 1.0000000000000002.
    pred = [0.0, 0.25, 0.25, -0.25, -0.25, -0.25, -0.25, 0.5, 0.5, -0.5, -0.75]
    obs = [0.0, 0.25, 0.25, -0.25, -0.25, -0.25, -0.25, 0.5, -0.5, -0.75, 0.5]
    assert _value(pred, obs, "PHI") == 1.0


def test_wia_does_not_go_below_0():
    # 1 - SSE / denominator with SSE equal to the denominator gave -2.2e-16.
    pred = [1 / 12, 1 / 12, 1 / 6, 0.5]
    obs = [0.5, 0.5, 2 / 3, 1 / 12]
    assert _value(pred, obs, "WIA") == 0.0


def test_lambda_does_not_go_below_0():
    # The covariance is 0 up to rounding (3.5e-18), so lambda took the 1 - MSE / D branch and gave -2.2e-16.
    pred = [1 / 6, 1 / 3, 0.5, 1 / 12]
    obs = [0.75, 0.25, 0.75, 0.5833333333333333]
    assert _value(pred, obs, "lambda") == 0.0


def test_range_clip_leaves_inner_values_alone():
    pred, obs = [1, 2, 3, 5], [1, 3, 2, 4]
    assert _value(pred, obs, "WIA") == pytest.approx(0.8889, abs=1e-4)
    assert _value(pred, obs, "lambda") == pytest.approx(0.7857, abs=1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MetricWarning)
        phi = ErrorMetrics([1, 2, 3, 10], [1, 2, 3, 4]).get_metrics(["PHI"], params={"PHI": {"n_bins": 2}})["PHI"]
    assert phi == 0.75


def test_sma_on_perfect_data_of_size_1e4_gives_no_formula_alone_warning():
    # MLP (units of the data squared) is 5.6e-9 by rounding at this size, above the absolute 1e-9 the registry allowed.
    data = [4096.0, 4096.0, 8192.0, 16384.0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = ErrorMetrics(data, data).get_metrics(["SMAdecomposition[4]"])
    assert [str(w.message) for w in caught if "formula alone" in str(w.message)] == []
    assert result["SMAdecomposition[4]"] == 0.0


def test_matches_best_tolerance_follows_the_data_scale_of_each_component():
    from error_metrics._registry import _matches_best
    best = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    value = (1.0, 0.0, 0.0, 0.0, 5.6e-9, 0.0, 0.0)
    large = [None, 16384.0, 16384.0 ** 2, 16384.0 ** 2, 16384.0 ** 2, None, None]
    small = [None, 1.0, 1.0, 1.0, 1.0, None, None]
    assert _matches_best(value, best, large)       # 5.6e-9 is noise next to 16384 ** 2 = 2.7e8
    assert not _matches_best(value, best, small)   # the same number is a real difference for data of size 1
    assert not _matches_best(value, best)          # no floors: the absolute 1e-9 of before
