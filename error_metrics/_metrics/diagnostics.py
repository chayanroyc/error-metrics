"""Diagnostic metrics: tolerance indices, uncertainty, trend and direction."""

import numpy as np
import warnings
from typing import Tuple, Optional

from .._checks import is_real_number as _is_real_number, to_float as _to_float
from .._helpers import (
    MetricWarning, _ArgumentError, _EPS, _Undefined, _points, _reject_complex, _safe_divide,
)
from .._registry import MetricRegistry, _negative_values_note

_PEAK_BATCH_ELEMENTS = 1 << 22  # PeakTiming gathers at most this many prediction values at once
_PEAK_ROLLING_RATIO = 5  # PeakTiming uses the rolling maximum when the windows to search hold more than this many times the series length


def _window_first_argmax(values, centres, window):
    """Index of the highest value in values[c - window : c + window + 1] for every c, the first one when values tie.

    Every window must lie inside the series. Where the windows are few, each is searched on its own, in batches that
    bound the memory. Where they hold many more points than the series, a rolling maximum is used: the series is cut
    into blocks of the window length, and a window is the end of one block joined to the start of the next, whose
    running maxima and their first positions are computed once for the whole series (van Herk and Gil-Werman).
    """
    size = 2 * window + 1
    if centres.size * size <= _PEAK_ROLLING_RATIO * values.size:
        span = np.arange(-window, window + 1)
        found = np.empty(centres.size, dtype=np.int64)
        batch = max(1, _PEAK_BATCH_ELEMENTS // size)
        for start in range(0, centres.size, batch):
            chunk = centres[start:start + batch]
            found[start:start + batch] = chunk - window + np.argmax(values[chunk[:, None] + span], axis=1)
        return found
    blocks = -(-values.size // size)
    padded = np.full(blocks * size, -np.inf)
    padded[:values.size] = values
    padded = padded.reshape(blocks, size)
    column = np.arange(size)
    # Left to right: the running maximum, and the column where it was first reached.
    prefix = np.maximum.accumulate(padded, axis=1)
    reached = np.ones(padded.shape, dtype=bool)
    reached[:, 1:] = padded[:, 1:] > prefix[:, :-1]
    prefix_at = np.maximum.accumulate(np.where(reached, column, 0), axis=1)
    # Right to left: the same, where a tie moves the position to the left.
    reverse = padded[:, ::-1]
    suffix = np.maximum.accumulate(reverse, axis=1)
    reached = np.ones(padded.shape, dtype=bool)
    reached[:, 1:] = reverse[:, 1:] >= suffix[:, :-1]
    suffix_at = (size - 1) - np.maximum.accumulate(np.where(reached, column, 0), axis=1)
    prefix, suffix = prefix.ravel(), suffix[:, ::-1].ravel()
    prefix_at, suffix_at = prefix_at.ravel(), suffix_at[:, ::-1].ravel()
    first, last = centres - window, centres + window
    from_start = (first // size) * size + suffix_at[first]
    from_end = (last // size) * size + prefix_at[last]
    return np.where(suffix[first] >= prefix[last], from_start, from_end)


class _DiagnosticMetrics:
    """Diagnostic metrics: tolerance indices, uncertainty, trend and direction."""

    def _a_index(self, tolerance: float) -> float:
        """Share of points with obs / pred in [1 - tolerance, 1 + tolerance]."""
        return self._ratio_share(1 - tolerance, 1 + tolerance)

    @MetricRegistry.register("A10 Index", "A10", "A10 Index", best=1.0, weighted=True)
    def a10_index(self) -> float:
        """A10 Index (A10).

        Share of points whose observation-to-prediction ratio is within 10 percent of 1.

        Formula: (1 / N) * count(0.9 <= obs / pred <= 1.1)
        Range: 0 to 1. Best value: 1. Units: fraction.
        Undefined (NaN with a MetricWarning) when: never for finite data.
        Names: AIndex with tolerance 0.10.
        Notes: A pair (0, 0) is a hit. A pair with a zero on one side only is a miss. A pair with opposite signs is a miss. A ratio too large to store is a miss. Le and coauthors (2022), eq 9, attribute the index to Apostolopoulou and coauthors (2019, 2020) and to Asteris and Mokos (2019). With point_weights the share is the sum of the weights of the hits, and the weights sum to 1 over the points used.
        Example: obs [10, 10, 10, 10], pred [10, 11, 12, 9] gives 0.5. The ratios are 1, 0.909, 0.833 and 1.111, and the first two are inside 0.9 to 1.1.

        References:
            Getachew and coauthors (2026). Data-informed multi-scale prediction of compressive strength in concrete with ground recycled cement. Mater. Today Commun. 53:115277, eq 7. https://doi.org/10.1016/j.mtcomm.2026.115277
            Le and coauthors (2022). Correlating the Unconfined Compressive Strength of Rock with the Compressional Wave Velocity Effective Porosity and Schmidt Hammer Rebound Number Using Artificial Neural Networks. Rock Mech. Rock Eng. 55:6805-6840, eq 9. https://doi.org/10.1007/s00603-022-02992-8
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/A10.html (the code uses the same obs / pred ratio band; the formula on its docs page does not).
        """
        return self._a_index(0.10)

    @MetricRegistry.register("Slope of Best-Fit Line", "SBF", "Slope of Best-Fit Line", best=1.0, scale_degree=0, weighted=True)
    def slope_of_best_fit_line(self) -> float:
        """Slope of Best-Fit Line (SBF).

        Slope b of the least-squares line that regresses the predictions on the observations (pred = a + b * obs). A value of 1 means the predictions change one for one with the observations.

        Formula: sum((pred - mean(pred)) * (obs - mean(obs))) / sum((obs - mean(obs))^2)
        Range: any real number. Best value: 1. Units: none.
        Needs: observations that are not all equal. A single point has no slope.
        Undefined (NaN with a MetricWarning) when: all observations are equal. If the predictions equal the observations, the result is 1 even in that case. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, SBF is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], SBF is 0.9. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Notes: Regressing the observations on the predictions gives a different slope, and this metric does not. A slope of 1 does not show agreement, because the intercept a can be nonzero. pred = obs + 10 gives a slope of 1.
        Example: obs [1, 2, 3], pred [2, 4, 6] gives 2.0.

        References:
            NIST/SEMATECH (2012). Linear Least Squares Regression. https://www.itl.nist.gov/div898/handbook/pmd/section1/pmd141.htm
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 6. https://doi.org/10.1016/j.rser.2014.07.117
        """
        own = self._obs_exponent  # tiny observations: the squares of their deviations underflow, so use 2^own times them and scale the slope back
        obs_dev = np.ldexp(self.observations - self.obs_mean, own) if own else self.observations - self.obs_mean
        numerator = self._nan_sum((self.predictions - self.pred_mean) * obs_dev)
        denominator = self._nan_sum(obs_dev ** 2)
        if not np.isfinite(numerator):
            raise _Undefined("a sum of products overflows")
        if not np.isfinite(denominator):
            raise _Undefined("a sum of squares overflows")
        slope = _safe_divide(numerator, denominator)
        return np.ldexp(slope, own) if own else slope

    @MetricRegistry.register("Uncertainty at 95%", "U95", "Uncertainty at 95%", best=0.0, scale_degree=0, weighted=True)
    def uncertainty_95(self) -> float:
        """Uncertainty at 95% (U95).

        Uncertainty score named for the 95 percent level. It combines the SD and RMSD metrics with the normal-distribution factor 1.96.

        Formula: 1.96 * sqrt(SD^2 + RMSD^2), where SD = 100 * std(pred - obs) / mean(obs) and RMSD = 100 * sqrt(mean((pred - obs)^2)) / mean(obs).
        Range: 0 and above. Best value: 0. Units: percent of the observation mean.
        Needs: an observation mean that is not 0.
        Undefined (NaN with a MetricWarning) when: the observation mean is 0 (up to rounding). If the predictions equal the observations, the result is 0, also when the mean is 0. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, U95 is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], U95 is 13.47. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Notes: SD and RMSD are signed. Squaring removes the sign, so a negative observation mean still gives a nonnegative result. RMSD^2 = SD^2 + MBD^2, so the spread is counted twice. For unbiased normal errors, U95 is about 2.77 standard deviations of the errors, which covers about 99.4 percent of them. It is a summary score for comparing models, not a 95 percent interval.
        Example: obs [10, 10], pred [11, 9] gives 27.72. SD and RMSD are both 10 percent.

        References:
            Haque and coauthors (2025). Machine learning models for mechanical properties prediction of basalt fiber-reinforced concrete incorporating graphical user interface. Scientific Reports 15:37029. https://doi.org/10.1038/s41598-025-20304-2
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 7. https://doi.org/10.1016/j.rser.2014.07.117
        """
        sd = self.standard_deviation_of_residual()
        rmsd = self.root_mean_square_difference()
        return 1.96 * np.sqrt(sd ** 2 + rmsd ** 2)

    @MetricRegistry.register("t-Statistic", "TS", "t-Statistic", best=0.0, scale_degree=0, weighted=False)
    def t_statistic(self) -> float:
        """t-Statistic (TS).

        Size of the mean error relative to the spread of the errors, scaled by the number of points. A large value means the bias is large compared with its scatter.

        Formula: sqrt(N - 1) * |mean(pred - obs)| / std(pred - obs), with the population standard deviation (divisor N). This equals sqrt((N - 1) * MBE^2 / (RMSE^2 - MBE^2)).
        Range: 0 and above. Best value: 0. Units: none.
        Needs: an observation mean that is not 0, at least 2 points, and errors that are not all equal.
        Undefined (NaN with a MetricWarning) when: the observation mean is 0 (up to rounding), there is one point, or every error is the same nonzero value. If the predictions equal the observations, the result is 0 with a MetricWarning. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, TS is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], TS is 0.5. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits.
        Notes: The absolute value discards the direction of the bias. It is a score, not a significance test. No p-value or critical value is computed.
        Example: obs [10, 20, 30, 40], pred [11, 19, 32, 43] gives 1.464. The errors are 1, -1, 2 and 3.

        References:
            Jacovides and Kontoyiannis (1995). Statistical procedures for the evaluation of evapotranspiration computing models. https://doi.org/10.1016/0378-3774(95)01152-9
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 8. https://doi.org/10.1016/j.rser.2014.07.117
        """
        mbd = self.mean_bias_difference()
        sd = self.standard_deviation_of_residual()
        if np.isnan(mbd) or np.isnan(sd):
            return np.nan
        bias = self._residual_mean
        if bias != 0 and self._residual_std <= self.N * _EPS * abs(bias):
            raise _Undefined("all prediction errors are equal")
        return _safe_divide(np.sqrt(self.N - 1) * abs(mbd), abs(sd))

    @MetricRegistry.register(
        "Figure of Merit", "FoM", "Measure of model performance",
        best=100.0,
        domain_note=_negative_values_note(
        "FoM is meant for values of 0 or more, where it lies in [0, 100]."),
        scale_degree=0,
        weighted=True,
    )
    def figure_of_merit(self) -> float:
        """Figure of Merit (FoM).

        Overlap between the observed and predicted amounts, as a percent of their union. Each value is treated as an area.

        Formula: 100 * sum(overlap) / sum(overlap + missed + false), with overlap = min(obs, pred), missed = obs - overlap and false = pred - overlap. This equals 100 * sum(min(obs, pred)) / sum(max(obs, pred)).
        Range: 0 to 100 for nonnegative data. Negative data can give values outside it, and a MetricWarning says so. Best value: 100. Units: percent.
        Needs: nonnegative values.
        Undefined (NaN with a MetricWarning) when: sum(max(obs, pred)) is 0. For nonnegative data this means all values are 0, where the predictions equal the observations and the result is 100 with a MetricWarning. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, FoM is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1, 2, 3] and pred [1e308, 1e308, 1], FoM is 2e-306. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
        Example: obs [2, 4], pred [4, 2] gives 50.0 (overlap 4 over a union of 8).

        References:
            Warner and coauthors (2004). User-Oriented Two-Dimensional Measure of Effectiveness for the Evaluation of Transport and Dispersion Models. J. Appl. Meteorol. 43:58-73. https://doi.org/10.1175/1520-0450(2004)043<0058:UTMOEF>2.0.CO;2 (intersection-over-union Figure of Merit in Space).
        """
        if self._diff_overflows:
            raise _Undefined("a difference overflows")
        Aov = np.minimum(self.observations, self.predictions)
        Afn = np.maximum(self.observations - Aov, 0)
        Afp = np.maximum(self.predictions - Aov, 0)

        Aov_sum = self._nan_sum(Aov)
        Afn_sum = self._nan_sum(Afn)
        Afp_sum = self._nan_sum(Afp)
        total = Aov_sum + Afn_sum + Afp_sum
        if not np.isfinite(total):
            raise _Undefined("a sum overflows")

        return 100 * _safe_divide(Aov_sum, total)

    @MetricRegistry.register(
        "Prediction of Change in Direction", "PCD", "Prediction of Change in Direction",
        best=1.0,
        weighted=False,
    )
    def prediction_of_change_in_direction(self) -> float:
        """Prediction of Change in Direction (PCD).

        Share of steps where the prediction moves in the same direction as the observation.

        Formula: (1 / (N - 1)) * count((pred_i - pred_(i-1)) * (obs_i - obs_(i-1)) > 0)
        Range: 0 to 1. Best value: 1. Units: fraction.
        Needs: values in time order. Points with NaN or infinite values are removed first, which can make distant points neighbors. A MetricWarning reports the removal.
        Undefined (NaN with a MetricWarning) when: fewer than 2 points remain. If the predictions equal the observations, the result is 1 with a MetricWarning when the formula alone gives less.
        Notes: A step where either series is flat does not count as correct.
        Example: obs [1, 2, 3, 2], pred [1, 3, 2, 1] gives 0.6667. The first and last steps match and the middle step does not.

        References:
            Pesaran and Timmermann (1992). A Simple Nonparametric Test of Predictive Performance. J. Bus. Econ. Stat. 10:461-465. https://doi.org/10.1080/07350015.1992.10509922
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/PCD.html (this library follows the docs, strict > 0; the permetrics code counts a flat step in both series as correct).
        """
        if self._n_dropped or self._n_zero_weight:
            warnings.warn(
                f"PCD skipped {self._skipped_text()}."
                + self._gap_sentence(),
                MetricWarning,
                stacklevel=2,
            )
        if self.N < 2:
            return np.nan
            
        # Calculate differences between consecutive points
        pred_diff = self.predictions[1:] - self.predictions[:-1]
        obs_diff = self.observations[1:] - self.observations[:-1]
        
        # A step matches when both differences are positive or both are negative. The signs are compared, not the
        # product, because the product of two tiny differences underflows to 0.
        direction_matches = ((pred_diff > 0) & (obs_diff > 0)) | ((pred_diff < 0) & (obs_diff < 0))
        
        # Calculate PCD as proportion of correct direction predictions
        return np.sum(direction_matches) / (self.N - 1)

    def _a_index_tolerance(self, tolerance) -> float:
        _reject_complex(tolerance, "tolerance")
        message = "tolerance must be a finite number with 0 < tolerance < 1"
        value = _to_float(tolerance) if _is_real_number(tolerance) else None
        if value is None:
            raise _ArgumentError(message)
        if not np.isfinite(value) or not 0 < value < 1:
            raise _ArgumentError(message)
        return value

    @MetricRegistry.register(
        "A-Index", "AIndex", "Share of points with observation/prediction within 1 +/- tolerance",
        best=1.0,
        weighted=True,
    )
    def a_index(self, tolerance: float = 0.20) -> float:
        """A-Index (AIndex).

        Share of points whose observation-to-prediction ratio is within 1 +/- tolerance.

        Formula: (1 / N) * count(1 - tolerance <= obs / pred <= 1 + tolerance)
        Range: 0 to 1. Best value: 1. Units: fraction.
        Arguments: tolerance, a finite real number with 0 < tolerance < 1 (default 0.20). Any other value raises ValueError.
        Undefined (NaN with a MetricWarning) when: never for finite data.
        Names: A10 is AIndex with tolerance 0.10. A20 is AIndex with tolerance 0.20.
        Notes: A pair (0, 0) is a hit. A pair with a zero on one side only is a miss. A pair with opposite signs is a miss. A ratio too large to store is a miss. Le and coauthors (2022), eq 9, attribute the index to Apostolopoulou and coauthors (2019, 2020) and to Asteris and Mokos (2019). With point_weights the share is the sum of the weights of the hits, and the weights sum to 1 over the points used.
        Example: obs [10, 10, 10, 10], pred [10, 11, 12, 9] gives 1.0, and 0.5 with tolerance=0.1.

        References:
            Getachew and coauthors (2026). Data-informed multi-scale prediction of compressive strength in concrete with ground recycled cement. Mater. Today Commun. 53:115277, eq 7. https://doi.org/10.1016/j.mtcomm.2026.115277
            Le and coauthors (2022). Correlating the Unconfined Compressive Strength of Rock with the Compressional Wave Velocity Effective Porosity and Schmidt Hammer Rebound Number Using Artificial Neural Networks. Rock Mech. Rock Eng. 55:6805-6840, eq 9. https://doi.org/10.1007/s00603-022-02992-8
        """
        return self._a_index(self._a_index_tolerance(tolerance))

    @MetricRegistry.register("A20 Index", "A20", "A20 Index", best=1.0, weighted=True)
    def a20_index(self) -> float:
        """A20 Index (A20).

        Share of points whose observation-to-prediction ratio is within 20 percent of 1.

        Formula: (1 / N) * count(0.8 <= obs / pred <= 1.2)
        Range: 0 to 1. Best value: 1. Units: fraction.
        Undefined (NaN with a MetricWarning) when: never for finite data.
        Names: AIndex with tolerance 0.20.
        Notes: A pair (0, 0) is a hit. A pair with a zero on one side only is a miss. A pair with opposite signs is a miss. A ratio too large to store is a miss. Le and coauthors (2022), eq 9, attribute the index to Apostolopoulou and coauthors (2019, 2020) and to Asteris and Mokos (2019). With point_weights the share is the sum of the weights of the hits, and the weights sum to 1 over the points used.
        Example: obs [10, 10, 10, 10], pred [10, 11, 13, 8] gives 0.5. The ratios are 1, 0.909, 0.769 and 1.25, and the first two are inside 0.8 to 1.2.

        References:
            Getachew and coauthors (2026). Data-informed multi-scale prediction of compressive strength in concrete with ground recycled cement. Mater. Today Commun. 53:115277, eq 7. https://doi.org/10.1016/j.mtcomm.2026.115277
            Le and coauthors (2022). Correlating the Unconfined Compressive Strength of Rock with the Compressional Wave Velocity Effective Porosity and Schmidt Hammer Rebound Number Using Artificial Neural Networks. Rock Mech. Rock Eng. 55:6805-6840, eq 9. https://doi.org/10.1007/s00603-022-02992-8
        """
        return self._a_index(0.20)

    @MetricRegistry.register(
        "Peak Timing Error", "PeakTiming", "Mean time offset between observed peaks and the highest prediction near each (Kratzert et al. 2021)",
        best=(0.0,),
        components=(
            ("mean |offset|", "mean time offset of the peaks, in time steps"),
            ("peaks used", "number of peaks used"),
        ),
        trailing_count=True,
        overall_first=True,
        weighted=False,
    )
    def peak_timing(self, window: int = 3, distance: int = 100,
                    prominence: Optional[float] = None) -> Tuple[float, int]:
        """Peak Timing Error (PeakTiming).

        For each peak of the observations, the number of time steps between that peak and the highest prediction near it. The score exists only at observed peaks, so it says nothing about timing elsewhere in the series.

        Formula: the observed peaks are scipy.signal.find_peaks(obs, distance=distance, prominence=prominence), with prominence = std(obs) (population form) when it is None. Peaks with fewer than window points before or after them are dropped. For each remaining peak at index i, the predicted peak is index i when pred[i] is larger than both of its neighbours. Otherwise it is the index of the highest prediction in pred[i - window : i + window + 1], the first one when values tie. The offset is the predicted peak index minus i.
        Returns: the tuple (mean |offset|, number of peaks used).
        Range: mean |offset| from 0 to window, and the count is an integer of 1 or more when the result is defined (0 when it is not). Best value: 0 for the first element; the count has no best value. Units: time steps.
        Arguments: window, the half width of the search window in time steps, an integer of 1 or more (default 3). distance, the smallest distance in time steps between two kept observed peaks, an integer of 1 or more (default 100). prominence, the smallest prominence of an observed peak, a finite number of 0 or more, or None (default) for the standard deviation of the observations. NumPy integers are accepted. Any other value raises ValueError.
        Needs: values in time order, at least 2 * window + 1 points, and window and distance set for the time step of the data. Points with NaN or infinite values are removed first, which can make distant points neighbors. A MetricWarning reports the removal.
        Undefined (NaN with a MetricWarning, count 0) when: no observed peak passes the filters. That happens when the series has fewer than 2 * window + 1 points, the observations are constant, or no peak meets the distance, prominence and end rules. If the predictions equal the observations, the result is (0, number of peaks), or (0, 0) when no peak is found. With prominence=None, extreme values also give NaN: squares overflow beyond about 1e154.
        Notes: Only predictions inside the window are searched, so no offset is larger than window. A prediction peak outside the window counts as an offset equal to the window size, because the predictions inside the window then rise, fall or stay flat, and the highest of them is at a window edge or, when all are equal, the first point. The offset comes from the highest prediction inside the window, even when a higher prediction lies outside it. When pred[i] is a local maximum and a higher value lies elsewhere in the window, the offset is 0. NeuralHydrology uses the same rule, and the paper text takes the highest value in the window instead. The defaults window=3 and distance=100 come from daily streamflow (Kratzert et al. 2021, Appendix B). The paper and NeuralHydrology report only the mean absolute offset, as this metric does. NeuralHydrology skips peaks next to date gaps. This library has no dates and does not skip them, and a MetricWarning reports removed points instead. With a flat-topped observed peak, the first point of a plateau of equal predictions wins the tie: for obs [0.25, 0.25, 0.5, 0.5, 0.5, 0.25, 0.25] (observed peak at index 3), pred [0.125, 0.25, 0.5, 0.5, 0.5, 0.25, 0.25] has the same plateau but gets offset 1 (predicted peak at index 2), where pred equal to obs gets 0.
        Example: obs [0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0], pred [0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0], distance=1 gives (1.0, 1). The predicted peak is one step off.

        References:
            Kratzert, Klotz, Hochreiter and Nearing (2021). A note on leveraging synergy in multiple meteorological data sets with deep learning for rainfall-runoff modeling. Hydrology and Earth System Sciences 25:2685-2703, Appendix B. https://doi.org/10.5194/hess-25-2685-2021
            NeuralHydrology (BSD-3-Clause). neuralhydrology/evaluation/metrics.py, mean_peak_timing. https://github.com/neuralhydrology/neuralhydrology
        """
        for value, name in ((window, "window"), (distance, "distance")):
            _reject_complex(value, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise _ArgumentError(f"{name} must be an integer >= 1")
        window, distance = int(window), int(distance)
        if prominence is not None:
            _reject_complex(prominence, "prominence")
            message = "prominence must be None or a finite number >= 0"
            prominence = _to_float(prominence) if _is_real_number(prominence) else None
            if prominence is None:
                raise _ArgumentError(message)
            if not np.isfinite(prominence) or prominence < 0:
                raise _ArgumentError(message)
        if self._n_dropped or self._n_zero_weight:
            warnings.warn(
                f"PeakTiming skipped {self._skipped_text()}."
                + self._gap_sentence(),
                MetricWarning,
                stacklevel=2,
            )
        nothing = (np.nan, 0)
        obs, pred = self.observations, self.predictions
        if self.N < 2 * window + 1:
            raise _Undefined(f"the series has fewer than {2 * window + 1} points", value=nothing)
        if np.all(obs == obs[0]):
            raise _Undefined("the observations are constant, so they have no peaks", value=nothing)
        if prominence is not None:
            threshold = prominence
        elif self._obs_exponent:  # tiny observations: the squares inside np.std underflow, so take it on 2^k times them
            threshold = float(np.ldexp(np.std(np.ldexp(obs, self._obs_exponent)), -self._obs_exponent))
        else:
            threshold = float(np.std(obs))
        if not np.isfinite(threshold):
            raise _Undefined("the observation spread is too large to store", value=nothing)
        from scipy.signal import find_peaks
        peaks, _ = find_peaks(obs, distance=distance, prominence=threshold)
        peaks = peaks[(peaks - window >= 0) & (peaks + window < self.N)]
        if not peaks.size:
            raise _Undefined("no observed peak passes the filters", value=nothing)
        # Offset 0 where pred[i] is larger than both neighbours; elsewhere the first highest prediction in the window.
        offsets = np.zeros(peaks.size)
        search = np.flatnonzero(~((pred[peaks] > pred[peaks - 1]) & (pred[peaks] > pred[peaks + 1])))
        if search.size:
            offsets[search] = _window_first_argmax(pred, peaks[search], window) - peaks[search]
        return (float(np.mean(np.abs(offsets))), len(offsets))
