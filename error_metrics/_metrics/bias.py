"""Bias metrics: signed, fractional and factor-based bias."""

import numpy as np
import warnings
from typing import Tuple

from .._helpers import (
    MetricWarning, _EPS, _REMOVED_METHODS, _Undefined, _exact_mean_difference, _mb_needs_exact_sum, _mean, _points,
    _sum_is_zero, _sum_overflows, bn,
)
from .._registry import MetricRegistry, _negative_values_note, _skipped_zero_note


class _BiasMetrics:
    """Bias metrics: signed, fractional and factor-based bias."""

    @MetricRegistry.register("Mean Bias", "MB", "Mean Bias", best=0.0, scale_degree=1, weighted=True)
    def mean_bias(self) -> float:
        """Mean Bias (MB).

        Average signed difference between the predictions and the observations.

        Formula: mean(pred - obs), which equals mean(pred) - mean(obs). MB averages the differences of the pairs, so two huge and nearly equal means do not cancel and leave their rounding error.
        Range: any real number. Best value: 0. Units: same as the data.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Large values give the true value whenever it fits in a float. When a pair's difference, or the sum of the differences, overflows, MB is taken from the two means. When a sum, a sum of squares or a product of two sums overflows, MB is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1, 2, 3] and pred [1e308, 1e308, 1], MB is 6.667e307. NaN can remain when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
        Notes: Positive means predictions are higher than observations. Some fields subtract the other way (obs - pred), which flips the sign. MB divides math.fsum of the predictions and the negated observations, a sum rounded once, by n in two cases. In the first, the largest |pred - obs| is more than 2^20 (about 1e6) times |mean(pred - obs)|, so the rounding error of that difference is a large share of the mean. Predictions [1e16, 42, -1e16] against observations [0, 1, 0] give 13.666666666666666, where the float mean is 13.333333333333334. Predictions [1.125899906842624e16, 24, -1.125899906842624e16] against observations [1, 1, 1] give 7.0, where the float mean is 8.0. In the second case, |sum(pred - obs)| <= (n + 1) eps sum|pred - obs| (eps = 2.2e-16), so the float sum of the differences can be pure rounding error. Predictions [1e16, 1, 1, -1e16] against observations [1, 1, 1, 1] give -0.5, where the float sum is 0. Both cases apply without point_weights and with equal weights. With unequal point_weights the products of weight and difference round, so MB stays the weighted float mean.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives -0.5.

        References:
            U.S. Environmental Protection Agency (2009). Reassessment of the Interagency Workgroup on Air Quality Modeling Phase 2 Summary Report. https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=P1004TD4.TXT
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/MBE.html (same formula and sign; permetrics calls it MBE).
        """
        value = self._data_mean(self.diff)
        if np.isfinite(value):
            if self._w is None and self._needs_exact_sum(value):
                exact = _exact_mean_difference(self.predictions, self.observations)
                if exact is not None:
                    return exact
            return value
        # A pair's difference, or the sum of the differences, overflows. The two means can still fit in a float.
        return self.pred_mean - self.obs_mean

    def _needs_exact_sum(self, value: float) -> bool:
        """True when ``mean_bias`` takes the exactly rounded sum (the rule of ``_mb_needs_exact_sum``).

        ``value`` is the float mean of pred - obs. The largest |pred - obs| comes from the max and min that the
        rule needs anyway, and the mean of |pred - obs| is computed only when the rule needs it.
        """
        largest = max(self.diff.max(), -self.diff.min())
        return bool(_mb_needs_exact_sum(value, largest, self.N, lambda: _mean(np.abs(self.diff))))

    @MetricRegistry.register("Coefficient of Residual Mass", "CRM", "Coefficient of Residual Mass", best=0.0, scale_degree=0, weighted=True)
    def coefficient_of_residual_mass(self) -> float:
        """Coefficient of Residual Mass (CRM).

        Total prediction error as a fraction of the total observations.

        Formula: (sum(pred) - sum(obs)) / sum(obs)
        Range: -1 and above, because the prediction and observation means must have the same sign. Best value: 0. Units: fraction.
        Needs: an observation mean that is not 0, and prediction and observation means with the same sign.
        Undefined (NaN with a MetricWarning) when: the observation mean is 0, or the prediction and observation means have different signs (Gustafson and Yu 2012). When the prediction sum is zero up to rounding ((n + 1) eps sum(|pred|) or less, the worst-case rounding error of a float sum), CRM decides the sign and the value from the exactly rounded sums (math.fsum): an exact prediction sum of 0 gives -1, and the result does not depend on the row order for unweighted data. With point_weights it can still depend on the order, because the normalised weights are rounded in an order-dependent way. If the predictions equal the observations, the result is 0, also when every value is 0. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, CRM is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1, 2, 3] and pred [1e308, 1e308, 1], CRM is 3.333e307. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
        Notes: Positive means over-prediction. Loague and Green (1991) subtract the other way (obs - pred), so their sign is opposite. MBD gives this value times 100 when the means have the same sign.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives -0.08.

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
        weighted=True,
    )
    def mean_normalized_bias(self) -> float:
        """Mean Normalized Bias (MNB).

        Average signed error as a fraction of each observation.

        Formula: mean((pred - obs) / obs), over the pairs where obs is not 0.
        Range: any real number. Best value: 0. Units: fraction (multiply by 100 for percent).
        Needs: observations that are not 0. A pair with obs = 0 is skipped, and a MetricWarning says how many were skipped.
        Undefined (NaN with a MetricWarning) when: every observation is 0. If the predictions are also all 0, the result is 0. Extreme values also give NaN: sums overflow near 1e308. With point_weights the weighted mean of the ratios is used and does not overflow there.
        Notes: Positive means predictions are higher than observations when the observations are positive. MPE gives this value times 100. With point_weights the weights of the skipped pairs are left out and the others are scaled to sum to 1.
        Example: obs [0, 2, 4], pred [1, 2, 3] gives -0.125, and the pair with obs = 0 is skipped.

        References:
            U.S. EPA (2009). Reassessment of the Interagency Workgroup on Air Quality Modeling Phase 2 Summary Report. https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=P1004TD4.TXT
        """
        return self._mean_percentage_error(scale=1)

    @MetricRegistry.register(
        "Fractional Bias", "FB", "Measure of relative bias",
        best=0.0,
        domain_note=_negative_values_note(
        "FB is meant for values of 0 or more, where it lies in [-2, 2]."),
        weighted=True,
    )
    def fb(self) -> float:
        """Fractional Bias (FB).

        Average of the per-point fractional difference, scaled to lie from -2 to 2 for values of 0 or more.

        Formula: 2 * mean((pred - obs) / (pred + obs)), over the pairs that are not (0, 0).
        Range: -2 to 2 for values of 0 or more. No bound with negative values, which also trigger a MetricWarning. Best value: 0. Units: none.
        Needs: values of 0 or more.
        Undefined (NaN with a MetricWarning) when: a pair has pred + obs = 0 with a nonzero difference, or every pair is (0, 0). If every pair is (0, 0), the predictions equal the observations and the result is 0. Extreme values also give NaN: sums or differences overflow near 1e308. With point_weights a pair's sum or difference still overflows there, but the weighted mean of the ratios does not.
        Notes: Positive means predictions are higher than observations. Chang and Hanna (2004) eq 1 uses a ratio of means and obs - pred. This function follows Yu et al. (2006) Table I. With point_weights the (0, 0) pairs are left out and the weights of the others are scaled to sum to 1.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives -0.103.

        References:
            Chang and Hanna (2004). Air quality model performance evaluation. Meteorol. Atmos. Phys. 87:167-196. https://doi.org/10.1007/s00703-003-0070-7
            Yu and coauthors (2006). New unbiased symmetric metrics for evaluation of air quality models. Atmos. Sci. Lett. 7:26-34. https://doi.org/10.1002/asl.125
        """
        if self._diff_overflows:
            raise _Undefined("a difference overflows")
        if self._sum_overflows:
            raise _Undefined("a sum overflows")
        return 2 * self._nan_mean(self.diff / self.sum_)

    @MetricRegistry.register("Mean Fractional Bias", "MFB", "Pointwise mean fractional bias", best=0.0, weighted=True)
    def mean_fractional_bias(self) -> float:
        """Mean Fractional Bias (MFB).

        Average of the per-point fractional difference for values of 0 or more.

        Formula: mean(2 * (pred - obs) / (pred + obs)). A (0, 0) pair contributes 0 and stays in the count, unlike FB, which drops it.
        Range: -2 to 2. Best value: 0. Units: none.
        Needs: values of 0 or more.
        Undefined (NaN with a MetricWarning) when: any value is negative. If the predictions equal the observations, the result is 0 even in that case. Extreme values also give NaN when a pair's sum overflows near 1e308, for example pred 1.5e308 with obs 1e308. The factor 2 does not cause overflow.
        Notes: Positive means predictions are higher than observations.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives -0.103.

        References:
            Boylan and Russell (2006). PM and light extinction model performance metrics, goals, and criteria for three-dimensional air quality models. https://doi.org/10.1016/j.atmosenv.2005.09.087
        """
        if np.any(self.predictions < 0) or np.any(self.observations < 0):
            raise _Undefined("some values are negative")
        if self._diff_overflows:
            raise _Undefined("a difference overflows")
        if self._sum_overflows:
            raise _Undefined("a sum overflows")
        denominator = self.sum_
        # Divide before doubling: 2 * diff overflows near 1e308, and diff / sum is at most 1 here.
        ratio = 2.0 * np.divide(self.diff, denominator, out=np.zeros_like(self.diff), where=denominator != 0)
        return float(self._nan_mean(ratio))

    @MetricRegistry.register(
        "Mean Fractional Error", "MFE", "Pointwise mean fractional absolute error",
        best=0.0,
        weighted=True,
    )
    def mean_fractional_error(self) -> float:
        """Mean Fractional Error (MFE).

        Average of the per-point absolute fractional difference for values of 0 or more.

        Formula: mean(2 * |pred - obs| / (pred + obs)). A (0, 0) pair contributes 0 and stays in the count, unlike FAE, which drops it.
        Range: 0 to 2. Best value: 0. Units: none.
        Needs: values of 0 or more.
        Undefined (NaN with a MetricWarning) when: any value is negative. If the predictions equal the observations, the result is 0 even in that case. Extreme values also give NaN when a pair's sum overflows near 1e308, for example pred 1.5e308 with obs 1e308. The factor 2 does not cause overflow.
        Names: FE.
        Notes: FAE uses the same formula, but it drops a (0, 0) pair and accepts negative values.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 0.273.

        References:
            Boylan and Russell (2006). PM and light extinction model performance metrics, goals, and criteria for three-dimensional air quality models. https://doi.org/10.1016/j.atmosenv.2005.09.087
        """
        return self._mean_fractional_absolute_error("reject", "as_zero")

    @MetricRegistry.register(
        "Geometric Mean Bias", "GMB", "Geometric Mean Bias",
        best=1.0,
        ratio=True,
        weighted=True,
    )
    def geometric_mean_bias(self) -> float:
        """Geometric Mean Bias (GMB).

        Typical multiplicative bias, as the geometric mean of the ratio of prediction to observation.

        Formula: exp(mean(ln(pred / obs))), over the pairs where both values are above 0.
        Range: above 0, with no upper limit. Best value: 1. Units: none.
        Needs: pairs where both values are above 0. A pair with a value of 0 or less is skipped, and a MetricWarning says how many were skipped.
        Undefined (NaN with a MetricWarning) when: no pair has both values above 0, or the ratio of a pair is too large to store. If the predictions equal the observations, the result is 1, also when no pair has both values above 0.
        Notes: Above 1 means over-prediction. Below 1 means under-prediction. Some air-dispersion sources reverse the ratio. With point_weights the weights of the skipped pairs are left out and the others are scaled to sum to 1.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 0.9.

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
        return np.exp(self._nan_mean(log_ratio))

    @MetricRegistry.register(
        "Symmetric Signed Percentage Bias", "SSPB", "Symmetric signed percentage bias",
        best=0.0,
        weighted=False,
    )
    def symmetric_signed_percentage_bias(self) -> float:
        """Symmetric Signed Percentage Bias (SSPB).

        Typical bias as a percent, where too high by a factor and too low by the same factor give values of equal size and opposite sign.

        Formula: With M = median(ln(pred / obs)) over the pairs where both values are above 0, SSPB = 100 * sign(M) * (exp(|M|) - 1). For an even number of pairs, the median is the mean of the two middle values.
        Range: any real number. Best value: 0. Units: percent.
        Needs: pairs where both values are above 0. A pair with a value of 0 or less is skipped, and a MetricWarning says how many were skipped.
        Undefined (NaN with a MetricWarning) when: no pair has both values above 0. If the predictions equal the observations, the result is 0, also when no pair has both values above 0. Also NaN when the result is beyond the float range, that is when |M| is above about 705. A pair whose ratio pred / obs overflows or underflows still counts, with ln(pred) - ln(obs).
        Notes: Positive means predictions are higher than observations. A prediction twice the observation gives 100, and a prediction half the observation gives -100. Swapping the predictions and the observations changes only the sign. MSA gives the size of the typical error on the same scale. SSPB is eq 14 in section 4.2 of the accepted manuscript LA-UR-17-24737; the published version may number it differently.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives -12.7.

        References:
            Morley, Brito and Welling (2018). Measures of model performance based on the log accuracy ratio. Space Weather 16:69-88. https://doi.org/10.1002/2017SW001669
            Accepted manuscript LA-UR-17-24737. https://www.osti.gov/servlets/purl/1416283
        """
        median_log = bn.nanmedian(self._log_accuracy_ratios("SSPB"))
        with np.errstate(over="ignore"):
            value = 100 * np.sign(median_log) * np.expm1(np.abs(median_log))
        if not np.isfinite(value):
            raise _Undefined("the result overflows")
        return value

    @MetricRegistry.register("Mean Bias Difference", "MBD", "Mean Bias Difference", best=0.0, scale_degree=0, weighted=True)
    def mean_bias_difference(self) -> float:
        """Mean Bias Difference (MBD).

        Mean signed error as a percent of the observation mean. Unqualified MBD in the literature is often in data units. This metric is relative.

        Formula: 100 * mean(pred - obs) / mean(obs)
        Range: any real number. Best value: 0. Units: percent of the observation mean.
        Needs: an observation mean that is not 0.
        Undefined (NaN with a MetricWarning) when: the observation mean is 0 (up to rounding). If the predictions equal the observations, the result is 0, also when the mean is 0. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MBD is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e308, 1e308, 1] and pred [1, 2, 3], MBD is -100. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
        Notes: Positive means predictions are higher when the observation mean is positive. A negative observation mean reverses the sign. Some sources use obs - pred. CRM gives this value divided by 100 when the means have the same sign. Gueymard (2014) eq 1 prints no 1/N. This library uses the mean. Without point_weights, and with equal weights, the mean of pred - obs follows the rule of MB: when the float mean of the differences is poor (see MB), MBD takes the exactly rounded sum. Predictions [1.125899906842624e16, 24, -1.125899906842624e16] against observations [1, 1, 1] give 700, where the float mean gives 800. With unequal point_weights it stays the weighted float mean.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives -8.

        References:
            Riihelä and coauthors (2018). Validation of the SARAH-E Satellite-Based Surface Solar Radiation Estimates over India. Remote Sensing 10:392. https://doi.org/10.3390/rs10030392
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 1. https://doi.org/10.1016/j.rser.2014.07.117
        """
        return self._bias_over_obs_mean(scale=100, same_sign_means=False)

    @MetricRegistry.register(
        "Mean Bias Factor", "MBF", "Ratio of mean prediction to mean observation",
        best=1.0,
        ratio=True,
        scale_degree=0,
        weighted=True,
    )
    def mean_bias_factor(self) -> float:
        """Mean Bias Factor (MBF).

        Ratio of the mean prediction to the mean observation.

        Formula: mean(pred) / mean(obs)
        Range: above 0, with no upper limit. Best value: 1. Units: none.
        Needs: prediction and observation means above 0.
        Undefined (NaN with a MetricWarning) when: either mean is 0 or negative. If the predictions equal the observations, the result is 1, also in those cases. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MBF is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1, 2, 3] and pred [1e308, 1e308, 1], MBF is 3.333e307. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
        Notes: Above 1 means predictions are higher on average. Chang and Hanna (2004) eq 10 gives the ratio of means. The precipitation paper cited below uses the reciprocal, obs / pred.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 0.92.

        References:
            Bartuska and Beighley (2024). Assessing precipitation event characteristics throughout North Carolina derived from GPM IMERG data products. https://doi.org/10.3389/frwa.2024.1296586
            Chang and Hanna (2004). Air quality model performance evaluation. Meteorol. Atmos. Phys. 87:167-196, eq 10. https://doi.org/10.1007/s00703-003-0070-7
        """
        return self._mean_bias_factor_value()

    def _nmbf_value(self) -> float:
        """Return NMBF by Gustafson and Yu (2012) eq 4 from the two means."""
        m, o = self._factor_means()
        if abs(m) >= abs(o):
            return abs(m) / abs(o) - 1
        return 1 - abs(o) / abs(m)

    @MetricRegistry.register("Normalized Mean Bias Factor", "NMBF", "Measure of bias factor", best=0.0, scale_degree=0, weighted=True)
    def nmbf(self) -> float:
        """Normalized Mean Bias Factor (NMBF).

        Bias factor made symmetric. An over-prediction by a factor of 2 and an under-prediction by a factor of 2 give values of equal size and opposite sign.

        Formula: With M = mean(pred) and O = mean(obs), NMBF = |M| / |O| - 1 if |M| >= |O|, and 1 - |O| / |M| if |M| < |O| (Gustafson and Yu 2012, eq 4). For positive means this is Yu et al. (2006) eq 3. For positive means, NMBF = MBF - 1 when MBF >= 1, and 1 - 1 / MBF otherwise, with MBF = M / O.
        Range: any real number. Best value: 0. Units: none.
        Needs: prediction and observation means that are not 0 and have the same sign.
        Undefined (NaN with a MetricWarning) when: either mean is 0 or the two means have different signs. If the predictions equal the observations, the result is 0 even in those cases. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, NMBF is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1, 2, 3] and pred [1e308, 1e308, 1], NMBF is 3.333e307. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
        Notes: Positive means the mean prediction is larger in magnitude than the mean observation.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives -0.087.

        References:
            Yu and coauthors (2006). New unbiased symmetric metrics for evaluation of air quality models. Atmos. Sci. Lett. 7:26-34. https://doi.org/10.1002/asl.125
            Gustafson and Yu (2012). Generalized approach for using unbiased symmetric metrics with negative values. Atmos. Sci. Lett. 13:262-267. https://doi.org/10.1002/asl.393
        """
        return self._nmbf_value()

    def _factor_means(self) -> Tuple[float, float]:
        """Return (mean(pred), mean(obs)) for NMBF and NMAEF, or raise _Undefined.

        The means must be nonzero (up to rounding), have the same sign, and not come from an overflowing sum.
        """
        m, o = self.pred_mean, self.obs_mean
        if _sum_overflows(self.observations, self._w) or _sum_overflows(self.predictions, self._w):
            raise _Undefined("a sum of the values overflows")
        if self._obs_mean_is_zero:
            raise _Undefined("the observation mean is 0")
        if self._pred_mean_is_zero:
            raise _Undefined("the prediction mean is 0")
        if (m > 0) != (o > 0):  # a product of two tiny means can underflow to 0
            raise _Undefined("the prediction and observation means have different signs")
        return m, o

    @MetricRegistry.register(
        "Normalized Mean Absolute Error Factor", "NMAEF", "Mean absolute error as a factor of the smaller mean",
        best=0.0,
        scale_degree=0,
        weighted=True,
    )
    def nmaef(self) -> float:
        """Normalized Mean Absolute Error Factor (NMAEF).

        Mean absolute error divided by the smaller of the two means in magnitude. The value is the error as a multiple of that mean.

        Formula: With M = mean(pred), O = mean(obs) and MAGE = mean(|pred - obs|), NMAEF = MAGE / |O| if |M| >= |O|, and MAGE / |M| if |M| < |O| (Gustafson and Yu 2012, eq 5). For positive means this is the NMAEF of Yu et al. (2006).
        Range: 0 and above. Best value: 0. Units: none.
        Needs: prediction and observation means that are not 0 and have the same sign.
        Undefined (NaN with a MetricWarning) when: either mean is 0 or the two means have different signs, the same cases as NMBF. If the predictions equal the observations, the result is 0 even in those cases. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, NMAEF is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1, 2, 3] and pred [1e308, 1e308, 1], NMAEF is 3.333e307. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
        Notes: NMAEF pairs with NMBF, which uses the same means and the same undefined cases. NMAEF of 4 means the mean absolute error is 4 times the smaller mean. A mean of 5 against a mean of 1 gives 4, and so does a mean of 1 against a mean of 5.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 0.261 (MAGE 1.5, divided by mean(pred) 5.75).

        References:
            Yu and coauthors (2006). New unbiased symmetric metrics for evaluation of air quality models. Atmos. Sci. Lett. 7:26-34, eq 4 (positive means). https://doi.org/10.1002/asl.125
            Gustafson and Yu (2012). Generalized approach for using unbiased symmetric metrics with negative values. Atmos. Sci. Lett. 13:262-267, eq 5. https://doi.org/10.1002/asl.393
        """
        m, o = self._factor_means()
        divisor = abs(o) if abs(m) >= abs(o) else abs(m)
        return self._mean_absolute_error_value() / divisor

    def normed_mean_bias_factor(self):
        """Removed in 0.2.0. Raises ValueError that names the replacements."""
        raise ValueError(_REMOVED_METHODS["normed_mean_bias_factor"])

    def revised_nmbf(self):
        """Removed in 0.2.0. Raises ValueError that names the replacements."""
        raise ValueError(_REMOVED_METHODS["revised_nmbf"])

    @MetricRegistry.register(
        "Fractional Bias of the Means", "FBCH", "Fractional bias from the two means (Chang and Hanna 2004)",
        best=0.0,
        domain_note=_negative_values_note(
            "FBCH is meant for values of 0 or more, where it lies in [-2, 2]."),
        scale_degree=0,
        weighted=True,
    )
    def fractional_bias_of_means(self) -> float:
        """Fractional Bias of the Means (FBCH).

        Difference of the observation mean and the prediction mean, divided by half of their sum.

        Formula: (mean(obs) - mean(pred)) / (0.5 * (mean(obs) + mean(pred)))
        Range: -2 to 2 for values of 0 or more. No bound with negative values, which also trigger a MetricWarning. Best value: 0. Units: none.
        Needs: values of 0 or more, and means that do not sum to 0.
        Undefined (NaN with a MetricWarning) when: mean(obs) + mean(pred) is 0 (up to rounding). If the predictions equal the observations, the result is 0, also in that case. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, FBCH is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1, 2, 3] and pred [1e308, 1e308, 1], FBCH is -2. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
        Notes: Positive means the model underpredicts (mean(obs) above mean(pred)). This is the sign of Chang and Hanna (2004). MFB and FB in this library use pred - obs, so their sign is the opposite. FB is also a different formula: it averages the pointwise ratio 2 * (pred - obs) / (pred + obs), while this metric forms one ratio from the two means. Positive and negative errors can cancel in the means.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 0.0833 (mean(obs) 6.25, mean(pred) 5.75).

        References:
            Chang and Hanna (2004). Air quality model performance evaluation. Meteorol. Atmos. Phys. 87:167-196, Eq. 1. https://doi.org/10.1007/s00703-003-0070-7
            Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 35. https://doi.org/10.1007/s44150-021-00015-8
        """
        means = np.array([self.obs_mean, self.pred_mean])
        if _sum_overflows(means):
            raise _Undefined("a sum of the values overflows")
        if _sum_is_zero(means):
            raise _Undefined("the observation mean plus the prediction mean is 0")
        return (self.obs_mean - self.pred_mean) / (0.5 * (self.obs_mean + self.pred_mean))
