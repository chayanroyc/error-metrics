"""Bias metrics: signed, fractional and factor-based bias."""

import numpy as np
import warnings
from typing import Tuple

from .._helpers import MetricWarning, _Undefined, _points, _safe_divide, bn
from .._registry import MetricRegistry, _negative_values_note, _skipped_zero_note


class _BiasMetrics:
    """Bias metrics: signed, fractional and factor-based bias."""

    @MetricRegistry.register("Mean Bias", "MB", "Mean Bias", best=0.0)
    def mean_bias(self) -> float:
        """Mean Bias (MB).

        Average signed difference between the predictions and the observations.

        Formula: mean(pred - obs), which equals mean(pred) - mean(obs).
        Range: (-inf, +inf). Best value: 0. Units: same as data.
        Sign: positive means predictions are higher than observations. Some fields subtract the other way (obs - pred), which flips the sign.
        Undefined (NaN with a warning) when: no case. Inputs with no finite pair raise ValueError.

        References:
            U.S. Environmental Protection Agency (2009). Reassessment of the Interagency Workgroup on Air Quality Modeling Phase 2 Summary Report. https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=P1004TD4.TXT
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/MBE.html (same formula and sign; permetrics calls it MBE).
        """
        return self.pred_mean - self.obs_mean

    @MetricRegistry.register("Coefficient of Residual Mass", "CRM", "Coefficient of Residual Mass", best=0.0)
    def coefficient_of_residual_mass(self) -> float:
        """Coefficient of Residual Mass (CRM).

        Total prediction error as a fraction of the total observations.

        Formula: (sum(pred) - sum(obs)) / sum(obs)
        Range: [-1, +inf). The means must have the same sign, so sum(pred) / sum(obs) is at least 0. Best value: 0. Units: fraction.
        Sign: positive means over-prediction. Loague and Green (1991) subtract the other way (obs - pred), so their sign is opposite.
        Undefined (NaN with a warning) when: the observation mean is 0, or the prediction and observation means have different signs (Gustafson and Yu 2012).
        Shares its engine with MBD (same formula; differs only in scale, 1 versus 100, and the different-sign rule).

        References:
            Loague, K. and Green, R. E. (1991). Statistical and graphical methods for evaluating solute transport models: Overview and application. J. Contam. Hydrol. 7:51-73. https://doi.org/10.1016/0169-7722(91)90038-3
            Yu and coauthors (2006). New unbiased symmetric metrics for evaluation of air quality models. Atmos. Sci. Lett. 7:26-34, Table I (NMB = sum(M - O)/sum(O), which CRM computes). https://doi.org/10.1002/asl.125
            Gustafson and Yu (2012). Generalized approach for using unbiased symmetric metrics with negative values. Atmos. Sci. Lett. 13:262-267. https://doi.org/10.1002/asl.393
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/CRM.html (same formula; both have the opposite sign to Loague and Green).
        """
        return self._bias_over_obs_mean(scale=1, same_sign_means=True)

    @MetricRegistry.register(
        "Mean Normalized Bias", "MNB", "Mean Normalized Bias",
        best=0.0,
        domain_note=_skipped_zero_note,
    )
    def mean_normalized_bias(self) -> float:
        """Mean Normalized Bias (MNB).

        Average signed error as a fraction of each observation.

        Formula: mean((pred - obs) / obs), skipping pairs where obs = 0.
        Range: (-inf, +inf). Best value: 0. Units: fraction (multiply by 100 for percent).
        Sign: positive means predictions are higher than observations.
        Undefined (NaN with a warning) when: every observation is 0.
        Pairs with obs = 0 are skipped with a warning, unless every observation is 0.
        Shares its engine with MPE (same formula; differs only in scale, 1 versus 100).

        References:
            U.S. EPA (2009). Reassessment of the Interagency Workgroup on Air Quality Modeling Phase 2 Summary Report. https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=P1004TD4.TXT
        """
        return self._mean_percentage_error(scale=1)

    @MetricRegistry.register(
        "Fractional Bias", "FB", "Measure of relative bias",
        best=0.0,
        domain_note=_negative_values_note(
        "FB is meant for values of 0 or more, where it lies in [-2, 2]."),
    )
    def fb(self) -> float:
        """Fractional Bias (FB).

        Average of the per-point fractional difference, scaled to lie in [-2, 2] for nonnegative data.

        Formula: 2 * mean((pred - obs) / (pred + obs)), a mean over points. A (0, 0) pair is dropped from the mean.
        Range: [-2, 2] for nonnegative inputs. Unbounded with negative inputs, which also give a warning. Best value: 0. Units: none.
        Sign: positive means predictions are higher than observations.
        Undefined (NaN with a warning) when: a pair has pred + obs = 0 with nonzero values, or every pair is (0, 0).
        Variant: Chang and Hanna (2004) eq 1 uses a ratio of means and obs - pred. This function follows Yu et al. (2006) Table I.

        References:
            Chang and Hanna (2004). Air quality model performance evaluation. Meteorol. Atmos. Phys. 87:167-196. https://doi.org/10.1007/s00703-003-0070-7
            Yu and coauthors (2006). New unbiased symmetric metrics for evaluation of air quality models. Atmos. Sci. Lett. 7:26-34. https://doi.org/10.1002/asl.125
        """
        return 2 * bn.nanmean(self.diff / self.sum_)

    @MetricRegistry.register("Mean Fractional Bias", "MFB", "Pointwise mean fractional bias", best=0.0)
    def mean_fractional_bias(self) -> float:
        """Mean Fractional Bias (MFB).

        Average of the per-point fractional difference for nonnegative data.

        Formula: mean(2 * (pred - obs) / (pred + obs)). A (0, 0) pair contributes 0 and stays in the count, unlike FB, which drops it.
        Range: [-2, 2]. Best value: 0. Units: none.
        Sign: positive means predictions are higher than observations.
        Undefined (NaN with a warning) when: any value is negative.

        References:
            Boylan and Russell (2006). PM and light extinction model performance metrics, goals, and criteria for three-dimensional air quality models. https://doi.org/10.1016/j.atmosenv.2005.09.087
        """
        if np.any(self.predictions < 0) or np.any(self.observations < 0):
            raise _Undefined("some values are negative")
        denominator = self.predictions + self.observations
        ratio = np.divide(2.0 * self.diff, denominator, out=np.zeros_like(self.diff), where=denominator != 0)
        return float(bn.nanmean(ratio))

    @MetricRegistry.register(
        "Mean Fractional Error", "MFE", "Pointwise mean fractional absolute error",
        best=0.0,
    )
    def mean_fractional_error(self) -> float:
        """Mean Fractional Error (MFE).

        Average of the per-point absolute fractional difference for nonnegative data.

        Formula: mean(2 * |pred - obs| / (pred + obs)). A (0, 0) pair contributes 0 and stays in the count, unlike FAE, which drops it.
        Range: [0, 2]. Best value: 0. Units: none.
        Undefined (NaN with a warning) when: any value is negative.
        Shares its engine with FAE (same formula; differs only in zero handling and negative values: MFE counts a (0, 0) pair as 0 and rejects negative values).
        Other names: FE. NAE (removed in 0.2.0) was the same formula, apart from the (0, 0) rule.

        References:
            Boylan and Russell (2006). PM and light extinction model performance metrics, goals, and criteria for three-dimensional air quality models. https://doi.org/10.1016/j.atmosenv.2005.09.087
        """
        return self._mean_fractional_absolute_error("reject", "as_zero")

    @MetricRegistry.register(
        "Geometric Mean Bias", "GMB", "Geometric Mean Bias",
        best=1.0,
        ratio=True,
    )
    def geometric_mean_bias(self) -> float:
        """Geometric Mean Bias (GMB).

        Typical multiplicative bias, as the geometric mean of the ratio of prediction to observation.

        Formula: exp(mean(ln(pred / obs))), over pairs where both values are above 0.
        Range: (0, +inf). Best value: 1. Units: none.
        Sign: above 1 means over-prediction. Below 1 means under-prediction. Some air-dispersion sources reverse the ratio.
        Undefined (NaN with a warning) when: no pair has both values above 0. Pairs with a value of 0 or less are skipped with a warning.

        References:
            International Atomic Energy Agency (2014). Atmospheric Dispersion in Nuclear Power Plant Siting and Emergency Planning. https://www-pub.iaea.org/MTCD/Publications/PDF/TE-1738_web.pdf
        """
        # Check for non-positive values
        nonpositive = (self.predictions <= 0) | (self.observations <= 0)
        if np.all(nonpositive):
            raise _Undefined("no point has both values above 0")
        if np.any(nonpositive):
            warnings.warn(
                f"GMB skipped {_points(int(nonpositive.sum()))} with a value of 0 or less.",
                MetricWarning,
                stacklevel=2,
            )
        
        # Calculate ratio, handling non-positive values
        ratio = self.predictions / self.observations
        ratio = np.where((self.predictions <= 0) | (self.observations <= 0), np.nan, ratio)
        
        # Calculate geometric mean bias
        log_ratio = np.log(ratio)
        return np.exp(bn.nanmean(log_ratio))

    @MetricRegistry.register("Mean Bias Difference", "MBD", "Mean Bias Difference", best=0.0)
    def mean_bias_difference(self) -> float:
        """Mean Bias Difference (MBD).

        Mean signed error as a percentage of the observation mean. Unqualified MBD in the literature is often in data units. This one is relative.

        Formula: 100 * mean(pred - obs) / mean(obs)
        Range: (-inf, +inf). Best value: 0. Units: percent of the observation mean.
        Sign: positive means predictions are higher when the observation mean is positive. A negative observation mean reverses it. Some sources use obs - pred.
        Undefined (NaN with a warning) when: the observation mean is 0 (up to rounding).
        Shares its engine with CRM (same formula; differs only in scale, 100 versus 1, and the different-sign rule: MBD has none).
        Gueymard (2014) eq 1 prints no 1/N, which looks like a typo in the paper. This library uses the mean.

        References:
            Riihelä and coauthors (2018). Validation of the SARAH-E Satellite-Based Surface Solar Radiation Estimates over India. Remote Sensing 10:392. https://doi.org/10.3390/rs10030392
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 1. https://doi.org/10.1016/j.rser.2014.07.117
        """
        return self._bias_over_obs_mean(scale=100, same_sign_means=False)

    @MetricRegistry.register(
        "Mean Bias Factor", "MBF", "Ratio of mean prediction to mean observation",
        best=1.0,
        ratio=True,
    )
    def mean_bias_factor(self) -> float:
        """Mean Bias Factor (MBF).

        Ratio of the mean prediction to the mean observation.

        Formula: mean(pred) / mean(obs)
        Range: (0, +inf). Best value: 1. Units: none.
        Sign: above 1 means predictions are higher on average. Chang and Hanna (2004) eq 10 gives the ratio of means. The cited precipitation paper uses the reciprocal, obs / pred.
        Undefined (NaN with a warning) when: either mean is 0 or negative.

        References:
            Bartuska and Beighley (2024). Assessing precipitation event characteristics throughout North Carolina derived from GPM IMERG data products. https://doi.org/10.3389/frwa.2024.1296586
            Chang and Hanna (2004). Air quality model performance evaluation. Meteorol. Atmos. Phys. 87:167-196, eq 10. https://doi.org/10.1007/s00703-003-0070-7
        """
        return self._mean_bias_factor_value()

    def _nmbf_value(self) -> float:
        """Return NMBF by Gustafson and Yu (2012) eq 4 from the two means."""
        m, o = self.pred_mean, self.obs_mean
        if self._obs_mean_is_zero:
            raise _Undefined("the observation mean is 0")
        if self._pred_mean_is_zero:
            raise _Undefined("the prediction mean is 0")
        if m * o < 0:
            raise _Undefined("the prediction and observation means have different signs")
        if abs(m) >= abs(o):
            return abs(m) / abs(o) - 1
        return 1 - abs(o) / abs(m)

    @MetricRegistry.register("Normalized Mean Bias Factor", "NMBF", "Measure of bias factor", best=0.0)
    def nmbf(self) -> float:
        """Normalized Mean Bias Factor (NMBF).

        Bias factor made symmetric: an over-prediction by a factor of 2 and an under-prediction by a factor of 2 give values of equal size and opposite sign.

        Formula: with M = mean(pred) and O = mean(obs), NMBF = |M| / |O| - 1 if |M| >= |O|, and 1 - |O| / |M| if |M| < |O| (Gustafson and Yu 2012, eq 4). For positive means this is Yu et al. (2006) eq 3.
        Related metric: MBF = M / O. For positive means, NMBF = MBF - 1 when MBF >= 1, and 1 - 1 / MBF otherwise.
        Range: (-inf, +inf). Best value: 0. Units: none.
        Sign: positive means the mean prediction is larger in magnitude than the mean observation.
        Undefined (NaN with a warning) when: either mean is 0, or the two means have different signs.

        References:
            Yu and coauthors (2006). New unbiased symmetric metrics for evaluation of air quality models. Atmos. Sci. Lett. 7:26-34. https://doi.org/10.1002/asl.125
            Gustafson and Yu (2012). Generalized approach for using unbiased symmetric metrics with negative values. Atmos. Sci. Lett. 13:262-267. https://doi.org/10.1002/asl.393
        """
        return self._nmbf_value()

    def normed_mean_bias_factor(self) -> Tuple[float, float]:
        """Calculate Normed Mean Bias Factor and Normalized Mean Absolute Error Factor."""
        mage = self.mean_absolute_gross_error()
        if self.pred_mean >= self.obs_mean:
            nmbf = _safe_divide(bn.nansum(self.predictions), bn.nansum(self.observations)) - 1
            nmaef = _safe_divide(mage, self.obs_mean)
        else:
            nmbf = 1 - _safe_divide(bn.nansum(self.observations), bn.nansum(self.predictions))
            nmaef = _safe_divide(mage, self.pred_mean)
        return nmbf, nmaef

    def revised_nmbf(self) -> Tuple[float, float]:
        """Return NMBF and NMAEF from Gustafson and Yu (2012) eq 4 and eq 5.

        NMAEF = sum|M_i - O_i| / |sum O_i| if |M| >= |O|,
        sum|M_i - O_i| / |sum M_i| if |M| < |O|. NaN when the means differ in sign.
        """
        try:
            nmbf = self._nmbf_value()
        except _Undefined:
            return np.nan, np.nan
        sum_abs_error = bn.nansum(np.abs(self.diff))
        if abs(self.pred_mean) >= abs(self.obs_mean):
            divisor = abs(bn.nansum(self.observations))
        else:
            divisor = abs(bn.nansum(self.predictions))
        return nmbf, _safe_divide(sum_abs_error, divisor)
