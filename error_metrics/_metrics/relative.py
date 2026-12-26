"""Normalized, relative and percentage error metrics."""

import numpy as np
import warnings

from .._checks import is_real_number as _is_real_number, to_float as _to_float
from .._helpers import (
    MetricWarning, _ArgumentError, _Undefined, _points, _reject_complex, _safe_divide, _steps, _sum_overflows, bn,
)
from .._registry import (
    MetricRegistry, _negative_value_note, _negative_values_note, _skipped_mean_note, _skipped_zero_note,
)


class _RelativeMetrics:
    """Normalized, relative and percentage error metrics."""

    @MetricRegistry.register(
        "Normalized Mean Square Error", "NMSE", "Normalized mean square error",
        best=0.0,
        domain_note=_negative_value_note,
        scale_degree=0,
        weighted=True,
    )
    def nmse(self) -> float:
        """Normalized Mean Square Error (NMSE).

        Mean squared error divided by the product of the prediction mean and the observation mean. This is the air-quality form. Other fields normalize by variance, energy, or range.

        Formula: mean((pred - obs)^2) / (mean(pred) * mean(obs))
        Range: 0 and above when the two means have the same sign. Negative when the signs differ, and a MetricWarning says so. Best value: 0. Units: none.
        Needs: prediction and observation means that are not 0.
        Undefined (NaN with a MetricWarning) when: the prediction mean or the observation mean is 0. If the predictions equal the observations, the result is 0 even in that case. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, NMSE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], NMSE is 0.002459. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 0.0835.

        References:
            Poli, A. A. and Cirillo, M. C. (1993). On the use of the normalized mean square error in evaluating dispersion model performance. https://doi.org/10.1016/0960-1686(93)90410-Z
            Chang, J. C. and Hanna, S. R. (2004). Air quality model performance evaluation. https://doi.org/10.1007/s00703-003-0070-7
        """
        if self._obs_mean_is_zero or self._pred_mean_is_zero:
            return np.nan
        denominator = self.pred_mean * self.obs_mean
        if not np.isfinite(denominator):
            raise _Undefined("the product of the means overflows")
        return _safe_divide(self._nan_mean(self.diff**2), denominator)

    @MetricRegistry.register(
        "Relative Error", "RE", "Relative Error",
        best=0.0,
        domain_note=_skipped_zero_note,
        weighted=True,
    )
    def relative_error(self) -> float:
        """Relative Error (RE).

        Average absolute error as a fraction of the observation.

        Formula: mean(|pred - obs| / |obs|), over the pairs where obs is not 0.
        Range: 0 and above. Best value: 0. Units: fraction.
        Needs: observations that are not 0. A pair with obs = 0 is skipped, and a MetricWarning says how many were skipped.
        Undefined (NaN with a MetricWarning) when: every observation is 0. If the predictions are also all 0, the result is 0. Extreme values also give NaN: sums overflow near 1e308. With point_weights the weighted mean of the ratios is used and does not overflow there.
        Notes: MAPE is 100 times this value. MNAE gives the same value. With point_weights the weights of the skipped pairs are left out and the others are scaled to sum to 1.
        Example: obs [0, 2, 4], pred [1, 2, 3] gives 0.125, and the pair with obs = 0 is skipped.

        References:
            scikit-learn maintainers (undated). mean_absolute_percentage_error. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_percentage_error.html
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/MRE.html (same formula; permetrics calls it MRE).
        """
        return self._mean_absolute_percentage_error(scale=1)

    @MetricRegistry.register("Mean Absolute Scaled Error", "MASE", "Mean Absolute Scaled Error", best=0.0, weighted=False)
    def mean_absolute_scaled_error(self, m: int = 1) -> float:
        """Mean Absolute Scaled Error (MASE).

        Mean absolute error divided by the mean absolute change of the observations over a lag of m steps.

        Formula: mean(|obs_t - pred_t|) / mean(|obs_t - obs_(t-m)|), where the scale averages over t = m+1..N of the evaluated series itself, not a training series.
        Range: 0 and above. Best value: 0. Units: none.
        Arguments: m, the lag in steps, an integer 1 or more (default 1). Use the season length for seasonal data. Other values raise ValueError.
        Needs: values in time order and evenly spaced.
        Undefined (NaN with a MetricWarning) when: N <= m, or every observation equals the observation m steps before. If the predictions equal the observations, the result is 0 even in those cases. Extreme values also give NaN when a pair's difference, or the change between two observations m steps apart, overflows near 1e308, for example obs 1e308 and -1e308 in consecutive steps. A large sum of absolute errors or changes alone does not: pred [1e308, 1e308, 1] with obs [1, 2, 3] gives about 6.67e307. A ratio beyond the float range gives NaN with "the result overflows".
        Notes: Pairs with a NaN or infinite value are removed first, and a MetricWarning says so. Inner gaps make the time steps uneven.
        Example: obs [1, 3, 3, 5], pred [1, 2, 3, 4] with the default m = 1 gives 0.375.

        References:
            Hyndman and Koehler (2006). Another look at measures of forecast accuracy. Int. J. Forecast. 22:679-688. https://doi.org/10.1016/j.ijforecast.2006.03.001
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/MASE.html (same formula and scaling with the evaluation series).
        """
        _reject_complex(m, "m")
        if isinstance(m, (bool, np.bool_)) or not isinstance(m, (int, np.integer)) or m < 1:
            raise _ArgumentError("m must be an integer >= 1")
        m = int(m)
        if self._n_dropped or self._n_zero_weight:
            warnings.warn(
                f"MASE skipped {self._skipped_text()}."
                + self._gap_sentence(),
                MetricWarning,
                stacklevel=2,
            )
        if self.N <= m:
            verb = "is" if self.N == 1 else "are"
            raise _Undefined(f"{_points(self.N)} {verb} too few for m = {m}")

        if self._diff_overflows:
            raise _Undefined("a difference overflows")
        changes = self.observations[m:] - self.observations[:-m]
        if not np.all(np.isfinite(changes)):
            raise _Undefined("a difference overflows")
        abs_errors = np.abs(self.diff)
        abs_changes = np.abs(changes)
        mae = bn.nanmean(abs_errors)
        scale = bn.nanmean(abs_changes)
        if scale == 0:
            raise _Undefined(f"each observation equals the observation {_steps(m)} before")
        if np.isfinite(mae) and np.isfinite(scale):
            with np.errstate(over="ignore"):
                value = mae / scale
        else:
            # A sum of absolute errors or of absolute changes is beyond the float range, but each mean may
            # still fit. Each array is divided by its own power of two (exact), so its sum stays small, and
            # the ratio is scaled back by the difference of the two exponents.
            error_exp = int(np.frexp(np.max(abs_errors))[1])
            change_exp = int(np.frexp(np.max(abs_changes))[1])
            with np.errstate(all="ignore"):
                mae_scaled = bn.nanmean(np.ldexp(abs_errors, -error_exp))
                scale_scaled = bn.nanmean(np.ldexp(abs_changes, -change_exp))
                value = np.ldexp(mae_scaled / scale_scaled, error_exp - change_exp)
        if not np.isfinite(value):
            raise _Undefined("the result overflows")
        return float(value)

    @MetricRegistry.register(
        "Mean Arctangent Absolute Percentage Error", "MAAPE", "Mean Arctangent Absolute Percentage Error",
        best=0.0,
        weighted=True,
    )
    def mean_arctangent_absolute_percentage_error(self) -> float:
        """Mean Arctangent Absolute Percentage Error (MAAPE).

        Average of the arctangent of the absolute percentage error. The arctangent keeps each term finite when an observation is 0 or small.

        Formula: mean(arctan(|pred - obs| / |obs|)). A pair with obs = 0 and pred != 0 contributes pi / 2. A (0, 0) pair contributes 0. With point_weights the mean is the weighted mean.
        Range: 0 to pi / 2 (about 1.571). Best value: 0. Units: radians.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Extreme values give NaN: differences overflow near 1e308, for example pred 1e308 with obs -1e308.
        Example: obs [0, 2, 4], pred [1, 2, 3] gives 0.605, where the pair with obs = 0 contributes pi / 2.

        References:
            Kim and Kim (2016). A new metric of absolute percentage error for intermittent demand forecasts. https://doi.org/10.1016/j.ijforecast.2015.12.003
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/MAAPE.html (same formula; this library follows the permetrics code).
        """
        if self._diff_overflows:
            raise _Undefined("a difference overflows")
        absolute_error = np.abs(self.diff)
        zero_observation = self.observations == 0
        contributions = np.empty_like(absolute_error)

        nonzero_observation = ~zero_observation
        contributions[nonzero_observation] = np.arctan(
            absolute_error[nonzero_observation]
            / np.abs(self.observations[nonzero_observation])
        )
        contributions[zero_observation] = np.where(
            absolute_error[zero_observation] == 0,
            0.0,
            np.pi / 2,
        )

        # No term is above pi / 2, but the rounded mean of many terms can be.
        return min(float(self._nan_mean(contributions)), np.pi / 2)

    def _ratio_share(self, lo: float, hi: float) -> float:
        """Share of points with observation / prediction in [lo, hi].

        A (0, 0) pair is a hit. A pair with exactly one zero is a miss. A ratio
        that is not finite is a miss. The denominator is N, or with point weights the sum of the weights
        (1), so the share is the weight of the hits.
        """
        obs, pred = self.observations, self.predictions
        both_nonzero = (obs != 0) & (pred != 0)
        ratio = np.divide(obs, pred, out=np.zeros_like(obs), where=both_nonzero)
        hit = both_nonzero & np.isfinite(ratio) & (ratio >= lo) & (ratio <= hi)
        hit = hit | ((obs == 0) & (pred == 0))
        if self._w is not None:
            return float(np.sum(self._w * hit))
        return float(np.mean(hit))

    @MetricRegistry.register(
        "Mean Normalized Absolute Error", "MNAE", "Mean Normalized Absolute Error",
        best=0.0,
        domain_note=_skipped_zero_note,
        weighted=True,
    )
    def mean_normalized_absolute_error(self) -> float:
        """Mean Normalized Absolute Error (MNAE).

        Average absolute error divided by each observation.

        Formula: mean(|pred - obs| / |obs|), over the pairs where obs is not 0.
        Range: 0 and above. Best value: 0. Units: fraction.
        Needs: observations that are not 0. A pair with obs = 0 is skipped, and a MetricWarning says how many were skipped.
        Undefined (NaN with a MetricWarning) when: every observation is 0. If the predictions are also all 0, the result is 0. Extreme values also give NaN: sums overflow near 1e308. With point_weights the weighted mean of the ratios is used and does not overflow there.
        Notes: RE gives the same value, and MAPE is 100 times it. MAGE is a different metric, mean(|pred - obs|) in data units. Yu et al. (2006) Table I divide by the signed observation, which agrees with this formula for positive observations. This library divides by |obs|, so a negative observation does not give a negative term. With point_weights the weights of the skipped pairs are left out and the others are scaled to sum to 1.
        Example: obs [0, 2, 4], pred [1, 2, 3] gives 0.125, and the pair with obs = 0 is skipped.

        References:
            scikit-learn maintainers (2026). mean_absolute_percentage_error. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_percentage_error.html (nearby comparison only.)
            Yu and coauthors (2006). New unbiased symmetric metrics for evaluation of air quality models. Atmos. Sci. Lett. 7:26-34, Table I. https://doi.org/10.1002/asl.125
            Zheng, Helian, Lane, Sun and Donald (2026). Learning to count small and clustered objects with application to bacterial colonies. arXiv:2604.20030, section 4.1.1. https://doi.org/10.48550/arXiv.2604.20030
        """
        return self._mean_absolute_percentage_error(scale=1)

    @MetricRegistry.register(
        "Fractional Absolute Error", "FAE", "Measure of relative absolute error",
        best=0.0,
        domain_note=_negative_values_note(
        "FAE is meant for values of 0 or more, where it lies in [0, 2]."),
        weighted=True,
    )
    def fae(self) -> float:
        """Fractional Absolute Error (FAE).

        Average of the per-point absolute fractional difference.

        Formula: 2 * mean(|pred - obs| / (pred + obs)), over the pairs that are not (0, 0).
        Range: 0 to 2 for values of 0 or more. With negative values the result can be negative, and a MetricWarning says so. Best value: 0. Units: none.
        Needs: values of 0 or more.
        Undefined (NaN with a MetricWarning) when: a pair has pred + obs = 0 with nonzero values, or every pair is (0, 0). If every pair is (0, 0), the predictions equal the observations and the result is 0. Extreme values also give NaN: sums or differences overflow near 1e308. With point_weights a pair's sum or difference still overflows there, but the weighted mean of the ratios does not.
        Names: FE, fractional gross error.
        Notes: MFE uses the same formula, but it counts a (0, 0) pair as 0 and rejects negative values. With point_weights the weights of the (0, 0) pairs are left out and the others are scaled to sum to 1.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 0.273.

        References:
            Boylan and Russell (2006). PM and light extinction model performance metrics, goals, and criteria for three-dimensional air quality models. https://doi.org/10.1016/j.atmosenv.2005.09.087
        """
        return self._mean_fractional_absolute_error("allow", "skip")

    @MetricRegistry.register(
        "Factor of Observations 2", "FAC2", "Factor of Observations 2",
        best=1.0,
        domain_note=_negative_values_note("FAC2 is meant for values of 0 or more."),
        weighted=True,
    )
    def factor_of_observations2(self) -> float:
        """Factor of Observations 2 (FAC2).

        Share of points whose observation-to-prediction ratio lies between 0.5 and 2.

        Formula: (1 / N) * count(0.5 <= obs / pred <= 2)
        Range: 0 to 1. Best value: 1. Units: fraction.
        Needs: values of 0 or more. A negative value triggers a MetricWarning.
        Undefined (NaN with a MetricWarning) when: never for finite data.
        Notes: A (0, 0) pair is a hit. A pair with a zero on one side only is a miss. A pair with a negative ratio is a miss. Chang and Hanna (2004) eq 6 use pred / obs from 0.5 to 2. That band is closed under inversion, so obs / pred gives the same count. With point_weights the share is the sum of the weights of the hits, and the weights sum to 1 over the points used.
        Example: obs [1, 2, 4], pred [3, 1, 2] gives 0.667.

        References:
            Chang and Hanna (2004). Air quality model performance evaluation. Meteorol. Atmos. Phys. 87:167-196. https://doi.org/10.1007/s00703-003-0070-7
            International Atomic Energy Agency (2014). Atmospheric Dispersion in Nuclear Power Plant Siting and Emergency Planning. https://www-pub.iaea.org/MTCD/Publications/PDF/TE-1738_web.pdf
        """
        return self._ratio_share(0.5, 2.0)

    @MetricRegistry.register("Relative Absolute Error", "RAE", "Relative Absolute Error", best=0.0, scale_degree=0, weighted=True)
    def relative_absolute_error(self) -> float:
        """Relative Absolute Error (RAE).

        Total absolute error divided by the total absolute error of always predicting the observation mean. A value of 1 means no better than the observation mean.

        Formula: sum(|pred - obs|) / sum(|obs - mean(obs)|)
        Range: 0 and above. Best value: 0. Units: none.
        Needs: observations that are not all equal.
        Undefined (NaN with a MetricWarning) when: the observations are constant, which includes a single point. If the predictions equal the observations, the result is 0 even in that case. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, RAE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1, 2, 3] and pred [1e308, 1e308, 1], RAE is 1e308. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
        Notes: RAE equals 1 - LCE.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 0.545.

        References:
            mlr3measures maintainers (2026). Relative Absolute Error. https://mlr3measures.mlr-org.com/reference/rae.html
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/RAE.html (differs: permetrics uses sqrt(sum(d^2)) / sqrt(sum(obs^2)), and this library did too before 0.2.0).
        """
        numerator = self._nan_sum(np.abs(self.diff))
        denominator = self._nan_sum(np.abs(self.observations - self.obs_mean))
        if self._diff_overflows:
            raise _Undefined("a difference overflows")
        if not (np.isfinite(numerator) and np.isfinite(denominator)):
            raise _Undefined("a sum overflows")
        return _safe_divide(numerator, denominator)

    @MetricRegistry.register("Relative Euclidean Distance", "RED", "Measure of relative distance", best=0.0, scale_degree=0, weighted=True)
    def red(self) -> float:
        """Relative Euclidean Distance (RED).

        Distance from a perfect match in relative mean, relative spread and correlation.

        Formula: sqrt(((mean(pred) - mean(obs)) / mean(obs))^2 + ((std(pred) - std(obs)) / std(obs))^2 + (r - 1)^2), with r the Pearson correlation and std the population standard deviation.
        Range: 0 and above. Best value: 0. Units: none.
        Needs: at least 2 points, predictions and observations that are not constant, and an observation mean that is not 0.
        Undefined (NaN with a MetricWarning) when: there are fewer than 2 points, either series is constant, or the observation mean is 0. If the predictions equal the observations, the result is 0 even in those cases. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, RED is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], RED is 0.09958. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Notes: RED equals 1 - KGE. Solar Forecast Arbiter sets the mean term to 0 when both means are 0. This library gives NaN in that case, because 0 / 0 is undefined.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 0.22.

        References:
            Wu, Liu and Betts (2012). Observationally based evaluation of NWP reanalyses in modeling cloud properties over the Southern Great Plains. J. Geophys. Res. Atmos. 117, D12202. https://doi.org/10.1029/2011JD016971
            Liu, Liu and Endo (2013). Evaluation of Surface Flux Parameterizations with Long-Term ARM Observations. Mon. Wea. Rev. 141:773-797. https://doi.org/10.1175/MWR-D-12-00095.1
            Electric Power Research Institute (2026). Solar Forecast Arbiter metric documentation. https://forecastarbiter.epri.com/metrics/
            Solar Forecast Arbiter core 1.0.1 (2020, MIT license), solarforecastarbiter/metrics/deterministic.py, relative_euclidean_distance. https://solarforecastarbiter-core.readthedocs.io/en/1.0.1/_modules/solarforecastarbiter/metrics/deterministic.html
        """
        return self._kge_distance()[0]

    @MetricRegistry.register(
        "Mean Percentage Error", "MPE", "Mean percentage error",
        best=0.0,
        domain_note=_skipped_zero_note,
        weighted=True,
    )
    def mean_percentage_error(self) -> float:
        """Mean Percentage Error (MPE).

        Average signed error as a percent of the observation. It shows whether predictions run high or low.

        Formula: 100 * mean((pred - obs) / obs), over the pairs where obs is not 0.
        Range: any real number. Best value: 0. Units: percent.
        Needs: observations that are not 0. A pair with obs = 0 is skipped, and a MetricWarning says how many were skipped.
        Undefined (NaN with a MetricWarning) when: every observation is 0. If the predictions are also all 0, the result is 0. Extreme values also give NaN: sums overflow near 1e308. With point_weights the weighted mean of the ratios is used and does not overflow there.
        Notes: Positive means predictions are higher than observations when the observations are positive. Hyndman and Koehler (2006) take actual minus forecast, so their sign is opposite. permetrics also uses obs - pred. MNB gives this value divided by 100. With point_weights the weights of the skipped pairs are left out and the others are scaled to sum to 1.
        Example: obs [0, 2, 4], pred [1, 2, 3] gives -12.5, and the pair with obs = 0 is skipped.

        References:
            Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22:679-688. https://doi.org/10.1016/j.ijforecast.2006.03.001
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/MPE.html (opposite sign).
        """
        return self._mean_percentage_error(scale=100)

    @MetricRegistry.register(
        "Mean Absolute Percentage Error", "MAPE", "Mean absolute percentage error",
        best=0.0,
        domain_note=_skipped_zero_note,
        weighted=True,
    )
    def mean_absolute_percentage_error(self) -> float:
        """Mean Absolute Percentage Error (MAPE).

        Average size of the error as a percent of the observed value.

        Formula: 100 * mean(|pred - obs| / |obs|), over the pairs where obs is not 0.
        Range: 0 and above. Best value: 0. Units: percent.
        Needs: observations that are not 0. A pair with obs = 0 is skipped, and a MetricWarning says how many were skipped.
        Undefined (NaN with a MetricWarning) when: every observation is 0. If the predictions are also all 0, the result is 0. Extreme values also give NaN: sums overflow near 1e308. With point_weights the weighted mean of the ratios is used and does not overflow there.
        Notes: Over-prediction has no upper limit. For positive observations and predictions of 0 or more, under-prediction stops at 100 percent. RE and MNAE give the same value divided by 100. With point_weights the weights of the skipped pairs are left out and the others are scaled to sum to 1.
        Example: obs [0, 2, 4], pred [1, 2, 3] gives 12.5, and the pair with obs = 0 is skipped.

        References:
            Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22:679-688. https://doi.org/10.1016/j.ijforecast.2006.03.001
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/MAPE.html (same formula; this library follows its docs page and reports percent).
        """
        return self._mean_absolute_percentage_error(scale=100)

    @MetricRegistry.register(
        "Median Absolute Percentage Error", "MdAPE", "Median absolute percentage error",
        best=0.0,
        domain_note=_skipped_zero_note,
        weighted=False,
    )
    def median_absolute_percentage_error(self) -> float:
        """Median Absolute Percentage Error (MdAPE).

        Middle value of the error sizes as a percent of the observed value. A few very large percentage errors move it less than they move MAPE.

        Formula: 100 * median(|pred - obs| / |obs|), over the pairs where obs is not 0. For an even number of pairs, the median is the mean of the two middle values.
        Range: 0 and above. Best value: 0. Units: percent.
        Needs: observations that are not 0. A pair with obs = 0 is skipped, and a MetricWarning says how many were skipped.
        Undefined (NaN with a MetricWarning) when: every observation is 0. If the predictions are also all 0, the result is 0. Also NaN when the result is beyond the float range. A pair whose difference overflows still counts, with the ratio |pred / obs - 1|.
        Notes: Over-prediction has no upper limit. For positive observations and predictions of 0 or more, under-prediction stops at 100 percent. MAPE is the mean of the same percentages.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 27.5.

        References:
            Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22:679-688, section 2.2. https://doi.org/10.1016/j.ijforecast.2006.03.001
        """
        keep = self.observations != 0
        if not keep.any():
            raise _Undefined("every observation is 0")
        pred, obs, diff = self.predictions[keep], self.observations[keep], self.diff[keep]
        with np.errstate(over="ignore"):
            ratios = np.abs(diff / obs)
            # A difference that overflows gives a ratio of 1 or more. pred / obs - 1 gives it without the overflow.
            overflowed = ~np.isfinite(diff)
            if overflowed.any():
                ratios[overflowed] = np.abs(pred[overflowed] / obs[overflowed] - 1)
            value = 100 * bn.nanmedian(ratios)
        if not np.isfinite(value):
            raise _Undefined("the result overflows")
        return value

    @MetricRegistry.register(
        "Median Symmetric Accuracy", "MSA", "Median symmetric accuracy",
        best=0.0,
        weighted=False,
    )
    def median_symmetric_accuracy(self) -> float:
        """Median Symmetric Accuracy (MSA).

        Typical error as a percent, where too high by a factor and too low by the same factor count the same. A prediction twice the observation and a prediction half the observation both give 100.

        Formula: 100 * (exp(median(|ln(pred / obs)|)) - 1), over the pairs where both values are above 0. For an even number of pairs, the median is the mean of the two middle values. Morley et al. (2018) call it zeta.
        Range: 0 and above. Best value: 0. Units: percent.
        Needs: pairs where both values are above 0. A pair with a value of 0 or less is skipped, and a MetricWarning says how many were skipped.
        Undefined (NaN with a MetricWarning) when: no pair has both values above 0. If the predictions equal the observations, the result is 0, also when no pair has both values above 0. Also NaN when the result is beyond the float range, that is when the median of |ln(pred / obs)| is above about 705. A pair whose ratio pred / obs overflows or underflows still counts, with ln(pred) - ln(obs).
        Notes: Swapping the predictions and the observations does not change MSA. SSPB gives the sign of the typical error on the same scale. MSA is eq 11 in section 4.1 of the accepted manuscript LA-UR-17-24737; the published version may number it differently.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 33.6.

        References:
            Morley, Brito and Welling (2018). Measures of model performance based on the log accuracy ratio. Space Weather 16:69-88. https://doi.org/10.1002/2017SW001669
            Accepted manuscript LA-UR-17-24737. https://www.osti.gov/servlets/purl/1416283
        """
        log_ratios = self._log_accuracy_ratios("MSA")
        with np.errstate(over="ignore"):
            value = 100 * np.expm1(bn.nanmedian(np.abs(log_ratios)))
        if not np.isfinite(value):
            raise _Undefined("the result overflows")
        return value

    @MetricRegistry.register(
        "Symmetric Mean Absolute Percentage Error", "sMAPE", "Symmetric mean absolute percentage error",
        best=0.0,
        weighted=True,
    )
    def symmetric_mean_absolute_percentage_error(self) -> float:
        """Symmetric Mean Absolute Percentage Error (sMAPE).

        Average size of the error as a percent of the mean magnitude of the observation and the prediction.

        Formula: 100 * mean(|pred - obs| / ((|obs| + |pred|) / 2)), over the pairs where obs and pred are not both 0. With point_weights the weights of the pairs that are left out are dropped and the others are scaled to sum to 1.
        Range: 0 to 200. Best value: 0. Units: percent.
        Undefined (NaN with a MetricWarning) when: every pair is (0, 0), but the predictions then equal the observations, so the result is 0 with a MetricWarning. Extreme values also give NaN: sums or differences overflow near 1e308. With point_weights a pair's sum or difference still overflows there, but the weighted mean of the ratios does not.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 27.3.

        References:
            Makridakis and Hibon (2000). The M3-Competition: results, conclusions and implications. International Journal of Forecasting 16:451-476. https://doi.org/10.1016/S0169-2070(00)00057-1
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/SMAPE.html (same formula; this library follows its docs page and reports percent).
        """
        if self._diff_overflows:
            raise _Undefined("a difference overflows")
        if self._sum_overflows:
            raise _Undefined("a sum overflows")
        denom = (np.abs(self.observations) + np.abs(self.predictions)) / 2
        if not np.all(np.isfinite(denom)):
            raise _Undefined("a sum overflows")
        safe_denom = np.where(denom == 0, np.nan, denom)
        return 100 * self._nan_mean(np.abs(self.predictions - self.observations) / safe_denom)

    @MetricRegistry.register(
        "Theil's Inequality Coefficient", "U2", "Theil's U2: error relative to a no-change forecast",
        best=0.0,
        weighted=False,
    )
    def theils_u2(self) -> float:
        """Theil's Inequality Coefficient (U2).

        Forecast error divided by the error of a no-change forecast, which predicts each point as the previous observation.

        Formula: sqrt(sum((pred_t - obs_t)^2)) / sqrt(sum((obs_t - obs_(t-1))^2)), for t = 2 to N. This is Theil's ratio on predicted and observed changes. The predicted change is pred_t - obs_(t-1), the observed change is obs_t - obs_(t-1), and their difference is pred_t - obs_t. The first point has no previous observation, so it is not used.
        Range: 0 and above. Best value: 0. Units: none.
        Needs: values in time order and evenly spaced.
        Undefined (NaN with a MetricWarning) when: fewer than 2 points remain or every observed change is 0. If the predictions equal the observations, the result is 0 even in those cases. Extreme values also give NaN: sums overflow near 1e308.
        Notes: A forecast that repeats the previous observation scores 1. Below 1 beats that forecast. Above 1 is worse. Points with a NaN or infinite value are removed first, which can make distant points neighbors, and a MetricWarning reports the removal. Kyriakidis et al. (2015, eq. 3) apply the same ratio to raw values, so a no-change forecast does not score 1 there. Obs 10, 11, 12 with pred 10, 10, 11 gives 0.074 there and 1 here.
        Example: obs [10, 11, 12], pred [10, 10, 11] gives 1, a no-change forecast.

        References:
            Theil (1966). Applied Economic Forecasting. https://archive.org/details/appliedeconomicf0000thei
            DescTools, TheilU help page. https://search.r-project.org/CRAN/refmans/DescTools/html/TheilU.html
            Bliemel (1973). Theil's Forecast Accuracy Coefficient: A Clarification. Journal of Marketing Research 10(4):444-446. https://doi.org/10.1177/002224377301000413 (paywalled; not read).
            Kyriakidis, Kukkonen, Karatzas, Papadourakis and Ware (2015). New Statistical Indices for Evaluating Model Forecasting Performance. Conference paper, Skiathos Island, Greece, pp. 105-118. https://www.researchgate.net/publication/301542011_New_Statistical_Indices_for_Evaluating_Model_Forecasting_Performance
        """
        if self._n_dropped or self._n_zero_weight:
            warnings.warn(
                f"U2 skipped {self._skipped_text()}."
                + self._gap_sentence(),
                MetricWarning,
                stacklevel=2,
            )
        if self.N < 2:
            raise _Undefined("there are fewer than 2 points")
        with np.errstate(all="ignore"):
            error = self.predictions[1:] - self.observations[1:]
            change = self.observations[1:] - self.observations[:-1]
        if not (np.all(np.isfinite(error)) and np.all(np.isfinite(change))):
            raise _Undefined("a difference overflows")
        if not np.any(change):
            raise _Undefined("the observations are constant")
        # Scale each norm on its own so squares neither underflow nor overflow.
        err_scale = np.max(np.abs(error))
        if err_scale == 0:
            return 0.0
        chg_scale = np.max(np.abs(change))
        num = np.sqrt(np.sum((error / err_scale) ** 2))
        den = np.sqrt(np.sum((change / chg_scale) ** 2))
        with np.errstate(all="ignore"):
            value = (err_scale / chg_scale) * (num / den)
        if not np.isfinite(value):
            raise _Undefined("the result overflows")
        return float(value)

    @MetricRegistry.register(
        "Inter-Quartile RMSE", "iqRMSE", "Inter-Quartile Root Mean Squared Error",
        best=0.0,
        scale_degree=0,
        weighted=False,
    )
    def interquartile_rmse(self) -> float:
        """Inter-Quartile RMSE (iqRMSE).

        RMSE divided by the inter-quartile range (IQR) of the observations.

        Formula: RMSE / (Q75(obs) - Q25(obs)), with linearly interpolated percentiles.
        Range: 0 and above. Best value: 0. Units: none.
        Needs: observations whose IQR is not 0.
        Undefined (NaN with a MetricWarning) when: the IQR of the observations is 0, which includes a single point. If the predictions equal the observations, the result is 0 even in that case. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, iqRMSE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], iqRMSE is 0.1. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 0.365.

        References:
            No paper read here defines iqRMSE.
            metrica R package vignette, which defines iqRMSE as RMSE normalized by the interquartile range length (between percentiles 25th and 75th) and cites no paper for it. https://cran.r-project.org/web/packages/metrica/vignettes/available_metrics_regression.html
            Correndo, metrica R package. https://adriancorrendo.github.io/metrica/
            HydroErr nrmse_iqr, same formula RMSE / (Q3 - Q1). https://hydroerr.readthedocs.io/en/stable/api/HydroErr.HydroErr.nrmse_iqr.html
            Pontius, Thontteh and Chen (2008). Components of information for multiple resolution comparison between maps that share a real variable. Environmental and Ecological Statistics 15:111-142. https://doi.org/10.1007/s10651-007-0043-y (cited by HydroErr; full text not read).
            Correndo and coauthors (2021). Revisiting linear regression to test agreement in continuous predicted-observed datasets. Agricultural Systems 192:103194. https://doi.org/10.1016/j.agsy.2021.103194 (closed access; full text not read; the metrica vignette does not cite it for iqRMSE).
        """
        rmse = self.root_mean_squared_error()
        q75 = np.percentile(self.observations, 75)
        q25 = np.percentile(self.observations, 25)
        iqr = q75 - q25
        if iqr == 0:
            raise _Undefined("the IQR of the observations is 0")
        return rmse / iqr

    @MetricRegistry.register(
        "Normalized Mean Absolute p-Error", "NMAEp", "Lp-norm accuracy normalized by mean observation",
        best=0.0,
        scale_degree=0,
        weighted=True,
    )
    def nmaep(self, p: float = 1.0) -> float:
        """Normalized Mean Absolute p-Error (NMAEp).

        The p-norm average of the absolute errors, divided by the absolute mean of the observations. With p = 1 it is MAE / |mean(obs)|.

        Formula: mean(|pred - obs|^p)^(1 / p) / |mean(obs)|
        Range: 0 and above. Best value: 0. Units: fraction.
        Arguments: p, the order of the norm, a finite number above 0 (default 1.0). Other values raise ValueError.
        Needs: an observation mean that is not 0.
        Undefined (NaN with a MetricWarning) when: the observation mean is 0 (up to rounding). If the predictions equal the observations, the result is 0 even in that case. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, NMAEp is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1, 2, 3] and pred [1e308, 1e308, 1], NMAEp is 3.333e307. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow. An error raised to the power p that is beyond about 1.8e308 still gives NaN, with or without weights, for example p = 3 and errors of 1e120.
        Notes: Wu et al. (2026) eq 4 define it this way.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] with the default p = 1 gives 0.24.

        References:
            Wu, Wei, Lu, Wei, Li, Zhang, Yuan, Liu and Dai (2026). Introducing the Model Fidelity Metric (MFM) for robust and diagnostic land surface model evaluation. Hydrology and Earth System Sciences 30:2651-2666, eq 4. https://doi.org/10.5194/hess-30-2651-2026
            NumPy developers (2026). numpy.linalg.norm (vector p-norm convention behind the p-th root). https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html
        """
        _reject_complex(p, "p")
        if p is None or isinstance(p, str) or not np.isscalar(p):
            raise _ArgumentError("p must be a positive number")
        as_float = _to_float(p) if _is_real_number(p) else None
        if as_float is None or not np.isfinite(as_float) or as_float <= 0:
            raise _ArgumentError("p must be finite and > 0")
        if not isinstance(p, (int, float, np.number)):
            p = as_float  # Decimal, Fraction; NumPy and plain numbers keep their own type
        if _sum_overflows(self.observations, self._w):
            raise _Undefined("a sum of the values overflows")
        if self._obs_mean_is_zero:
            raise _Undefined("the observation mean is 0")
        mean_power = self._nan_mean(np.abs(self.diff) ** p)
        if not np.isfinite(mean_power):
            raise _Undefined("|pred - obs|^p overflows")
        lp_norm = mean_power ** (1.0 / p)
        return float(lp_norm / np.abs(self.obs_mean))

    @MetricRegistry.register(
        "Mean Square Percentage Error", "MSPE", "Mean square percentage error",
        best=0.0,
        domain_note=_skipped_zero_note,
        scale_degree=0,
        weighted=True,
    )
    def mean_square_percentage_error(self) -> float:
        """Mean Square Percentage Error (MSPE).

        Average of the squared percentage errors. It is the square of RMSPE.

        Formula: mean(p^2), with p = 100 * (obs - pred) / obs, over the pairs where obs is not 0.
        Range: 0 and above. Best value: 0. Units: squared percent.
        Needs: observations that are not 0. A pair with obs = 0 is skipped, and a MetricWarning says how many were skipped.
        Undefined (NaN with a MetricWarning) when: every observation is 0. If the predictions are also all 0, the result is 0. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MSPE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e308, 1e308, 1] and pred [1, 2, 3], MSPE is 2e4. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Notes: Hyndman and Koehler (2006) define p_t and RMSPE but not MSPE. This metric is mean(p_t^2), the square of their RMSPE. The review (row 18) prints sum((|E|/|A|)^2) / (n/100). That is 100 * mean((E/A)^2), which is 100 times smaller than mean(p^2) and is not squared percent. This library follows Hyndman and Koehler. With point_weights the weights of the skipped pairs are left out and the others are scaled to sum to 1.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 698.09 (percentage errors 33.33, -25, -12.5, 30).

        References:
            Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22:679-688, Sect. 2.2. https://doi.org/10.1016/j.ijforecast.2006.03.001
            Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 18. https://doi.org/10.1007/s44150-021-00015-8
        """
        return self._nan_mean(self._percentage_errors() ** 2)

    @MetricRegistry.register(
        "Root Mean Square Percentage Error", "RMSPE", "Root mean square percentage error",
        best=0.0,
        domain_note=_skipped_zero_note,
        scale_degree=0,
        weighted=True,
    )
    def root_mean_square_percentage_error(self) -> float:
        """Root Mean Square Percentage Error (RMSPE).

        Square root of the average squared percentage error. Large percentage errors count more than in MAPE.

        Formula: sqrt(mean(p^2)), with p = 100 * (obs - pred) / obs, over the pairs where obs is not 0.
        Range: 0 and above. Best value: 0. Units: percent.
        Needs: observations that are not 0. A pair with obs = 0 is skipped, and a MetricWarning says how many were skipped.
        Undefined (NaN with a MetricWarning) when: every observation is 0. If the predictions are also all 0, the result is 0. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, RMSPE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e308, 1e308, 1] and pred [1, 2, 3], RMSPE is 141.4. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Notes: The review (row 19) prints sqrt(sum((|E|/|A|)^2) / (n/100)). That is 10 * sqrt(mean((E/A)^2)), which is 10 times smaller than the Hyndman and Koehler (2006) value 100 * sqrt(mean((E/A)^2)). This library follows Hyndman and Koehler. With point_weights the weights of the skipped pairs are left out and the others are scaled to sum to 1.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 26.42.

        References:
            Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22:679-688, Sect. 2.2. https://doi.org/10.1016/j.ijforecast.2006.03.001
            Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 19. https://doi.org/10.1007/s44150-021-00015-8
        """
        return float(np.sqrt(self._nan_mean(self._percentage_errors() ** 2)))

    @MetricRegistry.register(
        "Mean Relative Absolute Error", "MRAE", "Mean absolute error relative to the spread of the observations",
        best=0.0,
        domain_note=_skipped_mean_note,
        scale_degree=0,
        weighted=True,
    )
    def mean_relative_absolute_error(self) -> float:
        """Mean Relative Absolute Error (MRAE).

        Average of each absolute error divided by how far that observation lies from the observation mean.

        Formula: mean(|obs - pred| / |obs - mean(obs)|), over the pairs where obs differs from mean(obs) by more than rounding error.
        Range: 0 and above. Best value: 0. Units: none.
        Needs: observations that differ from their mean. A pair with obs equal to mean(obs), up to rounding, is skipped, and a MetricWarning says how many were skipped.
        Undefined (NaN with a MetricWarning) when: every observation equals the observation mean up to rounding (constant observations, or one point). If the predictions equal the observations, the result is 0, also in that case. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MRAE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e308, 1e308, 1] and pred [1, 2, 3], MRAE is 2. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
        Notes: This is NOT the MRAE of Armstrong and Collopy (1992), which divides each error by the error of a benchmark forecast. The formula here is the one in the review (row 9), which cites Ferreira (2001). Observations close to their mean give very large terms. The review divides the sum by n for all points. This library divides by the number of points that are not skipped, as MAPE does. With point_weights mean(obs) is the weighted mean and the weights of the skipped pairs are left out, and the others are scaled to sum to 1. A pair is skipped only when its observation lies within rounding of that weighted mean; an observation just outside gives a term of order 1/|obs - mean(obs)|, so a small change in the weights can change MRAE by a large amount.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 0.5309 (mean(obs) = 6.25).

        References:
            Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 9. https://doi.org/10.1007/s44150-021-00015-8
            Ferreira, C. (2001). Gene expression programming: a new adaptive algorithm for solving problems. Complex Systems 13(2):87-129. As cited in the review as its reference 50. https://arxiv.org/abs/cs/0102027
            Armstrong, J. S. and Collopy, F. (1992). Error measures for generalizing about forecasting methods: empirical comparisons. International Journal of Forecasting 8:69-80 (a different MRAE). https://doi.org/10.1016/0169-2070(92)90008-W
        """
        if self._diff_overflows:
            raise _Undefined("a difference overflows")
        if not np.isfinite(self.obs_mean):
            raise _Undefined("a sum overflows")
        deviation = np.abs(self.observations - self.obs_mean)
        if not np.all(np.isfinite(deviation)):
            raise _Undefined("a difference overflows")
        safe = np.where(self._obs_at_mean, np.nan, deviation)
        ratio = np.abs(self.diff) / safe
        if np.isnan(ratio).all():
            raise _Undefined("every observation equals the observation mean")
        return self._nan_mean(ratio)
