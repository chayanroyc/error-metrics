"""Core error metrics: absolute, squared and spread-of-residual errors."""

import numpy as np

from .._helpers import _ArgumentError, _Undefined, _points, _reject_complex, bn
from .._registry import MetricRegistry, _negative_value_note


class _ErrorMetrics:
    """Core error metrics: absolute, squared and spread-of-residual errors."""

    @MetricRegistry.register("Mean Absolute Error", "MAE", "Mean Absolute Error", best=0.0, scale_degree=1, weighted=True)
    def mean_absolute_error(self) -> float:
        """Mean Absolute Error (MAE).

        Average size of the difference between predictions and observations, ignoring direction.

        Formula: mean(|pred - obs|)
        Range: 0 and above. Best value: 0. Units: same as the data.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MAE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1, 2, 3] and pred [1e308, 1e308, 1], MAE is 6.667e307. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
        Notes: MAGE and CRPS use the same formula and give the same value.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 1.5.

        References:
            scikit-learn maintainers (undated). Metrics and scoring: Mean absolute error. https://scikit-learn.org/stable/modules/model_evaluation.html#mean-absolute-error
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/MAE.html (same formula).
        """
        return self._mean_absolute_error_value()

    @MetricRegistry.register("Median Absolute Error", "MedAE", "Median Absolute Error", best=0.0, weighted=False)
    def median_absolute_error(self) -> float:
        """Median Absolute Error (MedAE).

        Middle value of the absolute differences. A few large errors move it less than they move MAE.

        Formula: median(|pred - obs|). For an even number of points, the median is the mean of the two middle values.
        Range: 0 and above. Best value: 0. Units: same as the data.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. A difference beyond about 1.8e308 gives NaN, and with an even number of points so does the sum of the two middle errors.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 1.

        References:
            scikit-learn maintainers (undated). median_absolute_error. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.median_absolute_error.html
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/MedAE.html (same formula).
        """
        return bn.nanmedian(np.abs(self.diff))

    @MetricRegistry.register("Root Mean Squared Error", "RMSE", "Root Mean Squared Error", best=0.0, scale_degree=1, weighted=True)
    def root_mean_squared_error(self) -> float:
        """Root Mean Squared Error (RMSE).

        Square root of the average squared difference. Large errors count more than in MAE.

        Formula: sqrt(mean((pred - obs)^2))
        Range: 0 and above. Best value: 0. Units: same as the data.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, RMSE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], RMSE is 1e199. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 1.73.

        References:
            scikit-learn maintainers (undated). root_mean_squared_error. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.root_mean_squared_error.html
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/RMSE.html (same formula).
        """
        return np.sqrt(self._nan_mean(self.diff ** 2))

    @MetricRegistry.register("Max Error", "ME", "Max Error", best=0.0, weighted=False)
    def max_error(self) -> float:
        """Max Error (ME).

        Largest absolute difference between a prediction and its observation.

        Formula: max(|pred - obs|)
        Range: 0 and above. Best value: 0. Units: same as the data.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Extreme values give NaN: sums overflow near 1e308.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 3.

        References:
            scikit-learn maintainers (undated). max_error. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.max_error.html
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/ME.html (same formula).
        """
        # Calculate absolute differences
        abs_diff = np.abs(self.diff)
        
        # Return maximum error
        return bn.nanmax(abs_diff)

    @MetricRegistry.register("Mean Absolute Gross Error", "MAGE", "Mean Absolute Gross Error", best=0.0, scale_degree=1, weighted=True)
    def mean_absolute_gross_error(self) -> float:
        """Mean Absolute Gross Error (MAGE).

        Average absolute difference, in data units.

        Formula: mean(|pred - obs|)
        Range: 0 and above. Best value: 0. Units: same as the data.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MAGE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1, 2, 3] and pred [1e308, 1e308, 1], MAGE is 6.667e307. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
        Notes: MAE and CRPS use the same formula and give the same value. MNAE divides each error by the observation instead.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 1.5.

        References:
            Yu and coauthors (2006). New unbiased symmetric metrics for evaluation of air quality models. Atmos. Sci. Lett. 7:26-34, Table I. https://doi.org/10.1002/asl.125
            U.S. EPA (2002). Meteorological Model Evaluation Protocol. https://www.epa.gov/sites/default/files/2020-10/documents/tesche_2002_evaluation_protocol.pdf
        """
        return self._mean_absolute_error_value()

    @MetricRegistry.register(
        "Root Mean Square Difference", "RMSD", "Root Mean Square Difference",
        best=0.0,
        domain_note=_negative_value_note,
        scale_degree=0,
        weighted=True,
    )
    def root_mean_square_difference(self) -> float:
        """Root Mean Square Difference (RMSD).

        Root mean squared error as a percent of the observation mean. Some papers report RMSD in data units. This metric is relative.

        Formula: 100 * sqrt(mean((pred - obs)^2)) / mean(obs)
        Range: 0 and above when the observation mean is positive. Negative when the observation mean is negative, and a MetricWarning says so. Best value: 0. Units: percent of the observation mean.
        Needs: an observation mean that is not 0.
        Undefined (NaN with a MetricWarning) when: the observation mean is 0 (up to rounding). If the predictions equal the observations, the result is 0, also when the mean is 0. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, RMSD is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], RMSD is 5. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Notes: The denominator is the signed mean, not its absolute value.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 27.7.

        References:
            Riihelä and coauthors (2018). Validation of the SARAH-E Satellite-Based Surface Solar Radiation Estimates over India. Remote Sensing 10:392. https://doi.org/10.3390/rs10030392
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 2. https://doi.org/10.1016/j.rser.2014.07.117
        """
        return 100 * self._over_obs_mean(np.sqrt(self._nan_mean(self.diff ** 2)))

    @MetricRegistry.register(
        "Mean Absolute Difference", "MAD", "Mean Absolute Difference",
        best=0.0,
        domain_note=_negative_value_note,
        scale_degree=0,
        weighted=True,
    )
    def mean_absolute_difference(self) -> float:
        """Mean Absolute Difference (MAD).

        Mean absolute error as a percent of the observation mean. Some papers report MAD in data units. This metric is relative.

        Formula: 100 * mean(|pred - obs|) / mean(obs)
        Range: 0 and above when the observation mean is positive. Negative when the observation mean is negative, and a MetricWarning says so. Best value: 0. Units: percent of the observation mean.
        Needs: an observation mean that is not 0.
        Undefined (NaN with a MetricWarning) when: the observation mean is 0 (up to rounding). If the predictions equal the observations, the result is 0, also when the mean is 0. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MAD is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e308, 1e308, 1] and pred [1, 2, 3], MAD is 100. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
        Notes: The denominator is the signed mean, not its absolute value. MAD also abbreviates median absolute deviation, which this metric is not. Gueymard (2014) eq 3 prints no 1/N. This library uses the mean.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 24.

        References:
            NIST/SEMATECH (2012). Motivation: How do we Construct a Goodness-of-fit Metric for a Model? https://www.itl.nist.gov/div898/handbook/pri/section5/pri5992.htm
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 3. https://doi.org/10.1016/j.rser.2014.07.117
        """
        return 100 * self._over_obs_mean(self._nan_mean(np.abs(self.diff)))

    @MetricRegistry.register(
        "Standard Deviation of Residual", "SD", "Standard Deviation of Residual",
        best=0.0,
        domain_note=_negative_value_note,
        scale_degree=0,
        weighted=True,
    )
    def standard_deviation_of_residual(self) -> float:
        """Standard Deviation of Residual (SD).

        Spread of the errors (pred - obs) around their own mean, as a percent of the observation mean. A constant offset in the predictions does not change it.

        Formula: 100 * std(pred - obs) / mean(obs), with the population standard deviation (divisor N).
        Range: 0 and above when the observation mean is positive. Negative when the observation mean is negative and the errors vary, and a MetricWarning says so. Best value: 0. Units: percent of the observation mean.
        Needs: an observation mean that is not 0.
        Undefined (NaN with a MetricWarning) when: the observation mean is 0 (up to rounding). If the predictions equal the observations, the result is 0, also when the mean is 0. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, SD is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], SD is 4.714. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Notes: The regression residual standard deviation in the NIST handbook divides by the degrees of freedom. This metric divides by N.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 26.5.

        References:
            NumPy maintainers (2026). numpy.std. https://numpy.org/doc/stable/reference/generated/numpy.std.html
            NIST/SEMATECH (2012). Cumulative residual standard deviation plot. https://www.itl.nist.gov/div898/handbook/pri/section5/pri599.htm
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 4. https://doi.org/10.1016/j.rser.2014.07.117
        """
        return 100 * self._over_obs_mean(self._residual_std)

    @MetricRegistry.register("Residual Standard Error", "RSE", "Residual Standard Error", best=0.0, scale_degree=1, weighted=False)
    def residual_standard_error(self, p: int = 1) -> float:
        """Residual Standard Error (RSE).

        Typical size of an error after correcting for the number of fitted predictors.

        Formula: sqrt(sum((pred - obs)^2) / (N - p - 1))
        Range: 0 and above. Best value: 0. Units: same as the data.
        Arguments: p, the number of predictors in the fitted model, an integer 0 or more (default 1). The intercept is not counted, because the formula already subtracts 1 for it. Other values raise ValueError.
        Needs: predictions from a fitted model with p predictors, and more than p + 1 points.
        Undefined (NaN with a MetricWarning) when: N - p - 1 is 0 or less. If the predictions equal the observations, the result is 0 even in that case. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, RSE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], RSE is 1.732e199. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] with the default p = 1 gives 2.45.

        References:
            NIST/SEMATECH (2012). Residual standard deviation. https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd431.htm
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/RSE.html (differs: the permetrics default is p = N / 2, here p = 1).
        """
        _reject_complex(p, "p")
        if isinstance(p, (bool, np.bool_)) or not isinstance(p, (int, np.integer)) or p < 0:
            raise _ArgumentError("p must be an integer >= 0")
        # Calculate sum of squared residuals
        ss_res = bn.nansum(self.diff ** 2)
        
        # Calculate degrees of freedom (n - p - 1)
        df = self.N - p - 1
        if df <= 0:
            verb = "is" if self.N == 1 else "are"
            raise _Undefined(f"{_points(self.N)} {verb} too few for p = {int(p)}")
        
        # Calculate RSE
        return np.sqrt(ss_res / df)

    @MetricRegistry.register(
        "Continuous Ranked Probability Score", "CRPS", "Continuous ranked probability score",
        best=0.0,
        scale_degree=1,
        weighted=True,
    )
    def continuous_ranked_probability_score(self) -> float:
        """Continuous Ranked Probability Score (CRPS).

        Score for a probabilistic forecast. This library computes only the single-valued case, where the score equals the mean absolute error.

        Formula: mean(|pred - obs|)
        Range: 0 and above. Best value: 0. Units: same as the data.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, CRPS is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1, 2, 3] and pred [1e308, 1e308, 1], CRPS is 6.667e307. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
        Notes: MAE and MAGE use the same formula and give the same value.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 1.5.

        References:
            Gneiting and Raftery (2007). Strictly proper scoring rules, prediction, and estimation. Journal of the American Statistical Association 102:359-378. https://doi.org/10.1198/016214506000001437
        """
        return self._mean_absolute_error_value()

    @MetricRegistry.register(
        "Centered Root Mean Square", "CRMSE", "Centered root mean square error",
        best=0.0,
        scale_degree=1,
        weighted=True,
    )
    def centered_root_mean_square(self) -> float:
        """Centered Root Mean Square (CRMSE).

        RMSE after each series has its own mean removed. A constant offset between the series has no effect.

        Formula: sqrt(mean(((pred - mean(pred)) - (obs - mean(obs)))^2))
        Range: 0 and above. Best value: 0. Units: same as the data.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, CRMSE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], CRMSE is 9.428e198. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Notes: Any two constant series give 0, even when their levels differ. Pair it with MB, because CRMSE ignores a constant offset: RMSE^2 = CRMSE^2 + MB^2 (Taylor 2001).
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 1.66.

        References:
            Taylor (2001). Summarizing multiple aspects of model performance in a single diagram. Journal of Geophysical Research: Atmospheres 106:7183-7192 (centered RMS difference). https://doi.org/10.1029/2000JD900719
        """
        centred = (self.predictions - self.pred_mean) - (self.observations - self.obs_mean)
        if self._w is not None:
            return np.sqrt(np.sum(self._w * centred ** 2))
        return np.sqrt(np.mean(centred ** 2))

    @MetricRegistry.register(
        "Mean Squared Logarithmic Error", "MSLE", "Mean squared logarithmic error",
        best=0.0,
        weighted=True,
    )
    def mean_squared_logarithmic_error(self) -> float:
        """Mean Squared Logarithmic Error (MSLE).

        Mean squared difference of the log(1 + x) values. A prediction that is too low costs more than one that is too high by the same amount.

        Formula: mean((ln(1 + pred) - ln(1 + obs))^2)
        Range: 0 and above. Best value: 0. Units: none.
        Needs: values of 0 or more.
        Undefined (NaN with a MetricWarning) when: any value is negative. If the predictions equal the observations, the result is 0, also with negative values.
        Notes: For obs = 100, pred = 50 gives 0.467 and pred = 150 gives 0.162.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 0.0571.

        References:
            scikit-learn developers (2026). mean_squared_log_error (the log(1 + x) squared-error definition; it rejects negative values). https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_squared_log_error.html
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/MSLE.html (same formula; permetrics drops zero rows by default).
        """
        if np.any(self.predictions < 0) or np.any(self.observations < 0):
            raise _Undefined("some values are negative")
        # Add 1 to avoid log(0)
        log_pred = np.log1p(self.predictions)
        log_obs = np.log1p(self.observations)
        return self._nan_mean((log_pred - log_obs) ** 2)

    @MetricRegistry.register("Mean Squared Error", "MSE", "Mean squared error", best=0.0, scale_degree=2, weighted=True)
    def mean_squared_error(self) -> float:
        """Mean Squared Error (MSE).

        Average of the squared differences between predictions and observations. Large errors count more than in MAE.

        Formula: mean((obs - pred)^2)
        Range: 0 and above. Best value: 0. Units: squared data units.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MSE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e154, 2e154, 3e154] and pred [2e154, 3e154, 4e154], MSE is 1e308. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Notes: RMSE is the square root of this value. The squares make the sign of the error irrelevant, so obs - pred and pred - obs give the same value.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 3 (errors 1, -1, -1, 3).

        References:
            Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 12. https://doi.org/10.1007/s44150-021-00015-8
            Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22:679-688. https://doi.org/10.1016/j.ijforecast.2006.03.001
        """
        return self._nan_mean(self.diff ** 2)

    @MetricRegistry.register("Sum of Squared Errors", "SSE", "Sum of squared errors", best=0.0, weighted=False)
    def sum_of_squared_errors(self) -> float:
        """Sum of Squared Errors (SSE).

        Total of the squared differences between predictions and observations. It grows with the number of points.

        Formula: sum((obs - pred)^2)
        Range: 0 and above. Best value: 0. Units: squared data units.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Extreme values give NaN: squares overflow beyond about 1e154, and the sum overflows near 1e308.
        Notes: The review (row 14) defines SSE in words as the squared differences between each observation and its mean. That text is wrong for this formula, which uses the squared differences between each observation and its prediction. SSE equals N * MSE. The observation version is the total sum of squares used in NSE.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 12 (errors 1, -1, -1, 3).

        References:
            Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 14. https://doi.org/10.1007/s44150-021-00015-8
        """
        total = bn.nansum(self.diff ** 2)
        if not np.isfinite(total):
            raise _Undefined("the sum of the squares overflows")
        return total

    @MetricRegistry.register("Geometric Mean Absolute Error", "GMAE", "Geometric mean absolute error", best=0.0, weighted=True)
    def geometric_mean_absolute_error(self) -> float:
        """Geometric Mean Absolute Error (GMAE).

        N-th root of the product of the absolute errors. It averages relative sizes of errors and large errors move it less than they move MAE.

        Formula: (prod(|obs - pred|))^(1/N), computed as exp(mean(log|obs - pred|)). The result is 0 when any error is exactly 0.
        Range: 0 and above. Best value: 0. Units: same as the data.
        Undefined (NaN with a MetricWarning) when: never for ordinary data.
        Notes: One error of exactly 0 makes the product 0, so GMAE is 0 even when the other errors are large. Errors that are close to 0 pull the value toward 0 in the same way. GRMSE gives the same value. The geometric mean never exceeds the arithmetic mean, so GMAE is at most MAE. With point_weights the mean of the logarithms is the weighted mean, so the value is exp(sum(w * ln|error|)) with the weights summing to 1.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 1.316 (the fourth root of 1 * 1 * 1 * 3).

        References:
            Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 10. https://doi.org/10.1007/s44150-021-00015-8
        """
        return self._geometric_mean_absolute_error()

    @MetricRegistry.register(
        "Geometric Root Mean Squared Error", "GRMSE", "Geometric root mean squared error", best=0.0,
        weighted=True,
    )
    def geometric_root_mean_squared_error(self) -> float:
        """Geometric Root Mean Squared Error (GRMSE).

        The 2N-th root of the product of the squared errors. It is the geometric mean of the absolute errors.

        Formula: (prod((obs - pred)^2))^(1/(2N)), computed as exp(mean(log|obs - pred|)). The result is 0 when any error is exactly 0.
        Range: 0 and above. Best value: 0. Units: same as the data.
        Undefined (NaN with a MetricWarning) when: never for ordinary data.
        Notes: GRMSE equals GMAE exactly, because the 2N-th root of the product of E^2 is the N-th root of the product of |E|. One error of exactly 0 gives 0. Hyndman and Koehler (2006) note that Fildes (1992) used the name geometric root mean square error for a different measure, the geometric mean of relative absolute errors. With point_weights the mean of the logarithms is the weighted mean, so the value is exp(sum(w * ln|error|)) with the weights summing to 1.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 1.316.

        References:
            Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 17. https://doi.org/10.1007/s44150-021-00015-8
            Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22:679-688, Sect. 1. https://doi.org/10.1016/j.ijforecast.2006.03.001
        """
        return self._geometric_mean_absolute_error()
