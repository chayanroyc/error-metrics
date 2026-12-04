"""Diagnostic metrics: tolerance indices, uncertainty, trend and direction."""

import numpy as np
import warnings
from typing import Tuple, Optional

from .._checks import is_real_number as _is_real_number, to_float as _to_float
from .._helpers import (
    MetricWarning, _ArgumentError, _EPS, _Undefined, _points, _reject_complex, _safe_divide, bn,
)
from .._registry import MetricRegistry, _negative_values_note


class _DiagnosticMetrics:
    """Diagnostic metrics: tolerance indices, uncertainty, trend and direction."""

    def _a_index(self, tolerance: float) -> float:
        """Share of points with obs / pred in [1 - tolerance, 1 + tolerance]."""
        return self._ratio_share(1 - tolerance, 1 + tolerance)

    @MetricRegistry.register("A10 Index", "A10", "A10 Index", best=1.0)
    def a10_index(self) -> float:
        """A10 Index (A10).

        Share of points whose observation-to-prediction ratio lies within 10 percent of 1.

        Formula: (1 / N) * count(0.9 <= obs / pred <= 1.1)
        A (0, 0) pair is a hit. A zero on one side only is a miss. A negative ratio is a miss.
        Range: [0, 1]. Best value: 1. Units: fraction.
        Undefined (NaN with a warning) when: no case for finite data.
        Le et al. (2022) credit the index to Apostolopoulou et al. (2019, 2020) and Asteris and Mokos (2019).

        References:
            Getachew and coauthors (2026). Data-informed multi-scale prediction of compressive strength in concrete with ground recycled cement. Mater. Today Commun. 53:115277, eq 7. https://doi.org/10.1016/j.mtcomm.2026.115277
            Le and coauthors (2022). Correlating the Unconfined Compressive Strength of Rock with the Compressional Wave Velocity Effective Porosity and Schmidt Hammer Rebound Number Using Artificial Neural Networks. Rock Mech. Rock Eng. 55:6805-6840, eq 9. https://doi.org/10.1007/s00603-022-02992-8
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/A10.html (the code uses the same obs / pred ratio band; the formula on its docs page does not).
        """
        return self._a_index(0.10)

    @MetricRegistry.register("Slope of Best-Fit Line", "SBF", "Slope of Best-Fit Line", best=1.0)
    def slope_of_best_fit_line(self) -> float:
        """Slope of Best-Fit Line (SBF).

        Slope of the least-squares line that regresses predictions on observations (pred = a + b * obs). A value of 1 means the predictions change one for one with the observations.

        Formula: sum((pred - mean(pred)) * (obs - mean(obs))) / sum((obs - mean(obs))^2)
        Range: (-inf, +inf). Best value: 1. Units: none.
        Undefined (NaN with a warning) when: the observations are constant.
        Regressing observations on predictions gives a different slope. This function does not.
        A slope of 1 shows that the predictions change one for one with the observations, not that they agree. The intercept a can be nonzero: pred = obs + 10 gives a slope of 1.

        References:
            NIST/SEMATECH (2012). Linear Least Squares Regression. https://www.itl.nist.gov/div898/handbook/pmd/section1/pmd141.htm
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 6. https://doi.org/10.1016/j.rser.2014.07.117
        """
        numerator = bn.nansum((self.predictions - self.pred_mean) * (self.observations - self.obs_mean))
        denominator = bn.nansum((self.observations - self.obs_mean) ** 2)
        return _safe_divide(numerator, denominator)

    @MetricRegistry.register("Uncertainty at 95%", "U95", "Uncertainty at 95%", best=0.0)
    def uncertainty_95(self) -> float:
        """Uncertainty at 95% (U95).

        Uncertainty score named for the 95 percent level, built from the SD and RMSD metrics with the normal-distribution factor 1.96.

        Formula: 1.96 * sqrt(SD^2 + RMSD^2), where SD and RMSD are the percent forms in this library.
        Range: [0, +inf). Best value: 0. Units: percent of the observation mean.
        Undefined (NaN with a warning) when: the observation mean is 0 (up to rounding), which makes SD and RMSD undefined.
        The components are signed relative values. Squaring removes the sign, so a negative observation mean still gives a nonnegative result.
        RMSD^2 = SD^2 + MBD^2, so the spread is counted twice. For unbiased normal errors U95 is about 2.77 standard deviations and covers about 99.4 percent of them. It is a summary score for comparing models, not a 95 percent interval.

        References:
            Haque and coauthors (2025). Machine learning models for mechanical properties prediction of basalt fiber-reinforced concrete incorporating graphical user interface. Scientific Reports 15:37029. https://doi.org/10.1038/s41598-025-20304-2
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 7. https://doi.org/10.1016/j.rser.2014.07.117
        """
        sd = self.standard_deviation_of_residual()
        rmsd = self.root_mean_square_difference()
        return 1.96 * np.sqrt(sd ** 2 + rmsd ** 2)

    @MetricRegistry.register("t-Statistic", "TS", "t-Statistic", best=0.0)
    def t_statistic(self) -> float:
        """t-Statistic (TS).

        Size of the mean error relative to the spread of the errors, scaled by the number of points. A large value means the bias is large compared with its scatter.

        Formula: sqrt(N - 1) * |mean(pred - obs)| / std(pred - obs), with the population standard deviation. This equals sqrt((N - 1) * MBE^2 / (RMSE^2 - MBE^2)).
        Range: [0, +inf). Best value: 0. Units: none.
        Sign: none. The absolute value discards the direction of the bias.
        Undefined (NaN with a warning) when: the observation mean is 0 (up to rounding), there is one point, or every error is the same nonzero value.
        It is a score, not a significance test. No p-value or critical value is computed, and the formula assumes nothing beyond the population standard deviation of the errors.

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
    )
    def figure_of_merit(self) -> float:
        """Figure of Merit (FoM).

        Overlap between the observed and predicted amounts, as a percent of their union. Each value is treated as an area.

        Formula: 100 * sum(overlap) / sum(overlap + missed + false), with overlap = min(obs, pred), missed = obs - overlap and false = pred - overlap. This equals 100 * sum(min(obs, pred)) / sum(max(obs, pred)).
        Range: [0, 100] for nonnegative data. Negative data can leave this range and give a warning. Best value: 100. Units: percent.
        Undefined (NaN with a warning) when: the union is 0, which means all values are 0. Exact all-zero agreement returns 100.

        References:
            Warner and coauthors (2004). User-Oriented Two-Dimensional Measure of Effectiveness for the Evaluation of Transport and Dispersion Models. J. Appl. Meteorol. 43:58-73. https://doi.org/10.1175/1520-0450(2004)043<0058:UTMOEF>2.0.CO;2 (intersection-over-union Figure of Merit in Space).
        """
        Aov = np.minimum(self.observations, self.predictions)
        Afn = np.maximum(self.observations - Aov, 0)
        Afp = np.maximum(self.predictions - Aov, 0)

        Aov_sum = bn.nansum(Aov)
        Afn_sum = bn.nansum(Afn)
        Afp_sum = bn.nansum(Afp)

        return 100 * _safe_divide(Aov_sum, Aov_sum + Afn_sum + Afp_sum)

    @MetricRegistry.register(
        "Prediction of Change in Direction", "PCD", "Prediction of Change in Direction",
        best=1.0,
    )
    def prediction_of_change_in_direction(self) -> float:
        """Prediction of Change in Direction (PCD).

        Share of steps where the prediction moves in the same direction as the observation. The data must be in time order.

        Formula: (1 / (N - 1)) * count((pred_i - pred_(i-1)) * (obs_i - obs_(i-1)) > 0)
        A step where either series is flat does not count as correct.
        Range: [0, 1]. Best value: 1. Units: fraction.
        Points with NaN or infinite values are removed first, which can make distant points neighbors. A warning reports the removal.
        Undefined (NaN with a warning) when: fewer than 2 points remain. Exact agreement returns 1.

        References:
            Pesaran and Timmermann (1992). A Simple Nonparametric Test of Predictive Performance. J. Bus. Econ. Stat. 10:461-465. https://doi.org/10.1080/07350015.1992.10509922
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/PCD.html (this library follows the docs, strict > 0; the permetrics code counts a flat step in both series as correct).
        """
        if self._n_dropped:
            warnings.warn(
                f"PCD skipped {_points(self._n_dropped)} with NaN or infinite values."
                + self._gap_sentence(),
                MetricWarning,
                stacklevel=2,
            )
        if self.N < 2:
            return np.nan
            
        # Calculate differences between consecutive points
        pred_diff = self.predictions[1:] - self.predictions[:-1]
        obs_diff = self.observations[1:] - self.observations[:-1]
        
        # Check if direction changes match (both positive or both negative)
        # This is equivalent to checking if their product is positive
        direction_matches = (pred_diff * obs_diff) > 0
        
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
    )
    def a_index(self, tolerance: float = 0.20) -> float:
        """A-Index (AIndex).

        Share of points whose observation-to-prediction ratio lies within 1 +/- tolerance.

        Formula: (1 / N) * count(1 - t <= obs / pred <= 1 + t)
        A (0, 0) pair is a hit. A zero on one side only is a miss. A negative ratio is a miss.
        Range: [0, 1]. Best value: 1. Units: fraction.
        Undefined (NaN with a warning) when: no case for finite data.
        Shares its engine with A10 and A20 (same formula; differs only in tolerance).
        Le et al. (2022) credit the index to Apostolopoulou et al. (2019, 2020) and Asteris and Mokos (2019).

        Args:
            tolerance: Finite real number with 0 < tolerance < 1 (default 0.20). Other values raise ValueError.

        References:
            Getachew and coauthors (2026). Data-informed multi-scale prediction of compressive strength in concrete with ground recycled cement. Mater. Today Commun. 53:115277, eq 7. https://doi.org/10.1016/j.mtcomm.2026.115277
            Le and coauthors (2022). Correlating the Unconfined Compressive Strength of Rock with the Compressional Wave Velocity Effective Porosity and Schmidt Hammer Rebound Number Using Artificial Neural Networks. Rock Mech. Rock Eng. 55:6805-6840, eq 9. https://doi.org/10.1007/s00603-022-02992-8
        """
        return self._a_index(self._a_index_tolerance(tolerance))

    @MetricRegistry.register("A20 Index", "A20", "A20 Index", best=1.0)
    def a20_index(self) -> float:
        """A20 Index (A20).

        Share of points whose observation-to-prediction ratio lies within 20 percent of 1. It is AIndex with tolerance 0.20.

        Formula: (1 / N) * count(0.8 <= obs / pred <= 1.2)
        A (0, 0) pair is a hit. A zero on one side only is a miss. A negative ratio is a miss.
        Range: [0, 1]. Best value: 1. Units: fraction.
        Undefined (NaN with a warning) when: no case for finite data.
        Shares its engine with A10 and AIndex (same formula; differs only in tolerance).
        Le et al. (2022) credit the index to Apostolopoulou et al. (2019, 2020) and Asteris and Mokos (2019).

        References:
            Getachew and coauthors (2026). Data-informed multi-scale prediction of compressive strength in concrete with ground recycled cement. Mater. Today Commun. 53:115277, eq 7. https://doi.org/10.1016/j.mtcomm.2026.115277
            Le and coauthors (2022). Correlating the Unconfined Compressive Strength of Rock with the Compressional Wave Velocity Effective Porosity and Schmidt Hammer Rebound Number Using Artificial Neural Networks. Rock Mech. Rock Eng. 55:6805-6840, eq 9. https://doi.org/10.1007/s00603-022-02992-8
        """
        return self._a_index(0.20)

    @MetricRegistry.register(
        "Peak Timing Error", "PeakTiming", "Mean time offset between observed peaks and the highest prediction near each (Kratzert et al. 2021)",
        best=(0.0, 0.0),
        trailing_count=True,
        overall_first=False,
    )
    def peak_timing(self, window: int = 3, distance: int = 100,
                    prominence: Optional[float] = None) -> Tuple[float, float, int]:
        """Peak Timing Error (PeakTiming).

        Finds the peaks of the observations, then measures how many time steps the highest prediction near each peak is away from it. The data must be in time order. The score exists only at observed peaks, so it says nothing about timing elsewhere in the series.

        Formula: peaks are the observed peaks from scipy.signal.find_peaks(obs, distance=distance, prominence=prominence), with prominence = std(obs) (population standard deviation) when it is None. Peaks closer than window steps to either end are dropped. For each remaining peak at index i, the predicted peak is index i when pred[i] is larger than both of its neighbours, and otherwise the index of the highest prediction in pred[i - window : i + window + 1] (the first one when values tie). The offset is the predicted peak index minus i.
        Returns: the tuple (mean |offset|, mean offset, number of peaks used). A positive mean offset means the predictions are late. The signed mean is added by this library; Kratzert et al. report only the mean absolute offset. An offset cannot exceed window in size, so a prediction peak outside the window is counted at the window edge.
        Defaults: window 3 and distance 100 come from daily streamflow (a window of 3 days, peaks at least 100 days apart). Adapt them to the time step of the data. Units: time steps.
        NeuralHydrology (BSD-3-Clause), neuralhydrology/evaluation/metrics.py, function mean_peak_timing, is the reference implementation. This method follows its rule for the predicted peak. The paper text takes the highest prediction in the window, which differs only when the predictions have a local maximum at the observed peak and a higher value elsewhere in the window. This method does not copy the date-based gap check of NeuralHydrology.
        Range: mean |offset| in [0, window], mean offset in [-window, window], count an integer >= 1 when defined (0 when undefined). Best value: (0, 0), with the count of peaks used as third entry. Units: time steps.
        Points with NaN or infinite values are removed first, which can make distant points neighbors. A warning reports the removal.
        Undefined (NaN with a warning, count 0) when: no observed peak passes the filters, for example the series is shorter than 2 * window + 1 points, the observations are constant, or the peaks are too close to the ends. Exact agreement returns (0, 0, number of peaks).

        Args:
            window: Half width in time steps of the search window, an integer >= 1 (default 3). NumPy integers are accepted. Other values raise ValueError.
            distance: Smallest distance in time steps between two kept observed peaks, an integer >= 1 (default 100). NumPy integers are accepted. Other values raise ValueError.
            prominence: Smallest prominence of an observed peak, a finite number >= 0, or None (default) for the standard deviation of the observations. Other values raise ValueError.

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
        if self._n_dropped:
            warnings.warn(
                f"PeakTiming skipped {_points(self._n_dropped)} with NaN or infinite values."
                + self._gap_sentence(),
                MetricWarning,
                stacklevel=2,
            )
        nothing = (np.nan, np.nan, 0)
        obs, pred = self.observations, self.predictions
        if self.N < 2 * window + 1:
            raise _Undefined(f"the series has fewer than {2 * window + 1} points", value=nothing)
        if np.all(obs == obs[0]):
            raise _Undefined("the observations are constant, so they have no peaks", value=nothing)
        threshold = float(np.std(obs)) if prominence is None else prominence
        if not np.isfinite(threshold):
            raise _Undefined("the observation spread is too large to store", value=nothing)
        from scipy.signal import find_peaks
        peaks, _ = find_peaks(obs, distance=distance, prominence=threshold)
        offsets = []
        for i in peaks:
            if i - window < 0 or i + window >= self.N:
                continue
            if pred[i] > pred[i - 1] and pred[i] > pred[i + 1]:
                offsets.append(0)
            else:
                offsets.append(int(np.argmax(pred[i - window:i + window + 1])) - window)
        if not offsets:
            raise _Undefined("no observed peak passes the filters", value=nothing)
        offsets = np.asarray(offsets, dtype=float)
        return (float(np.mean(np.abs(offsets))), float(np.mean(offsets)), len(offsets))
