"""Distribution and summary-statistic metrics."""

import numpy as np
from functools import cached_property
from typing import Tuple

from .._helpers import (
    _ArgumentError, _Undefined, _ad_ksamp, _bin_edges, _ecdf, _reject_complex, _safe_divide, _sum_is_zero,
    _sum_overflows, bn,
)
from .._registry import MetricRegistry, NO_IDEAL, _few_points_note, _negative_values_note


class _DistributionMetrics:
    """Distribution and summary-statistic metrics."""

    @cached_property
    def _ecdf_areas(self):
        """(raw KSI, raw OVER, value range) from one pooled ECDF comparison, built once for KSI, OVER and CPI.

        With D(x) = |F_obs - F_pred| at the sorted pooled values x and dx the gaps between neighbouring values,
        raw KSI = sum(D * dx) and raw OVER = sum(max(D - Vc, 0) * dx) with Vc = 1.63 / sqrt(N). The value range
        is the largest minus the smallest pooled value.
        """
        x = np.unique(np.concatenate((self.observations, self.predictions)))
        D = np.abs(_ecdf(self.observations, x) - _ecdf(self.predictions, x))
        dx = np.diff(x)
        Vc = 1.63 / np.sqrt(len(self.observations))
        ksi = np.sum(D[:-1] * dx)
        over = np.sum(np.where(D > Vc, D - Vc, 0.0)[:-1] * dx)
        with np.errstate(over="ignore"):
            value_range = x.max() - x.min()
        return ksi, over, value_range

    @MetricRegistry.register(
        "Kolmogorov-Smirnov Test Integral", "KSI", "Measure of distribution similarity",
        best=0.0,
        weighted=False,
    )
    def ksi(self, normed: bool = True) -> float:
        """Kolmogorov-Smirnov Test Integral (KSI).

        Area between the empirical cumulative distribution functions (ECDF) of the observations and the predictions. The ECDF at x is the share of values at or below x. KSI compares the two distributions and ignores which prediction pairs with which observation.

        Formula: sum(D * dx), with D(x) = |F_obs(x) - F_pred(x)| at the sorted values of both series pooled together. Each gap dx between neighbouring pooled values is weighted by D at its left end. With normed=True the result is 100 * KSI / Ac, with Ac = 1.63 / sqrt(N) * (x_max - x_min) (Gueymard 2014, eq 12-14). N is the number of pairs. With normed=False the result is the raw area.
        Range: 0 and above. Best value: 0. Units: percent of Ac when normed=True, data units when normed=False.
        Arguments: normed, True or False (default True). Any other value raises ValueError.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. If all values are equal, the predictions equal the observations, and the result is 0 with a MetricWarning. With normed=True, extreme values give NaN: sums overflow near 1e308.
        Notes: CPI uses the raw form (normed=False).
        Example: obs [1, 2, 3, 4], pred [1, 2, 3, 10] gives 20.45, and 1.5 with normed=False.

        References:
            Espinar and coauthors (2009). Analysis of different comparison parameters applied to solar radiation data from satellite and German radiometric stations. Solar Energy 83:118-125. https://doi.org/10.1016/j.solener.2008.07.009
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 12-14. https://doi.org/10.1016/j.rser.2014.07.117
            Solar Forecast Arbiter (2020). Solar Forecast Arbiter core 1.0.1, solarforecastarbiter/metrics/deterministic.py, kolmogorov_smirnov_integral (MIT license). https://solarforecastarbiter-core.readthedocs.io/en/1.0.1/_modules/solarforecastarbiter/metrics/deterministic.html
        """
        _reject_complex(normed, "normed")
        if not isinstance(normed, (bool, np.bool_)):
            raise _ArgumentError("normed must be a bool")
        ksi = self._ecdf_areas[0]

        if normed:
            value_range = self._ecdf_areas[2]
            if not np.isfinite(value_range):
                raise _Undefined("the value range overflows")
            Vc = _safe_divide(1.63, np.sqrt(len(self.observations)))
            a_critical = Vc * value_range
            return 100 * _safe_divide(ksi, a_critical)
        return ksi

    @MetricRegistry.register(
        "Percentage of Histogram Intersection", "PHI", "Histogram-overlap distribution similarity",
        best=1.0,
        domain_note=_few_points_note,
        weighted=False,
    )
    def phi(self, n_bins: int = 10) -> float:
        """Percentage of Histogram Intersection (PHI).

        Overlap of the histograms of the predictions and the observations. A histogram splits the value range into equal-width bins and counts the points in each bin. PHI compares the two distributions and ignores which prediction pairs with which observation.

        Formula: sum over bins of min(p_pred, p_obs), where p is the share of a series' points in each of n_bins equal-width bins that span the values of both series.
        Range: 0 to 1. Best value: 1. Units: fraction (not multiplied by 100, despite the name).
        Arguments: n_bins, an integer of 1 or more (default 10). NumPy integers are accepted. Any other value, including True, raises ValueError.
        Needs: the same n_bins for every PHI value you compare, because the value depends on n_bins. At least as many points as bins. With fewer points some bins must be empty, and a MetricWarning says how many.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Extreme values give NaN: sums overflow near 1e308.
        Example: obs [1, 2, 3, 4], pred [1, 2, 3, 10], n_bins=2 gives 0.75. The bins are 1 to 5.5 and 5.5 to 10. The shares are (1, 0) for the observations and (0.75, 0.25) for the predictions, so the overlap is 0.75.

        References:
            Swain and Ballard (1991). Color indexing. https://doi.org/10.1007/BF00130487
            Wu, Wei, Lu, Wei, Li, Zhang, Yuan, Liu and Dai (2026). Introducing the Model Fidelity Metric (MFM) for robust and diagnostic land surface model evaluation. Hydrology and Earth System Sciences 30:2651-2666, eq 11. https://doi.org/10.5194/hess-30-2651-2026
        """
        _reject_complex(n_bins, "n_bins")
        if isinstance(n_bins, (bool, np.bool_)) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
            raise _ArgumentError("n_bins must be an integer >= 1")
        n_bins = int(n_bins)
        edges = _bin_edges(np.concatenate((self.predictions, self.observations)), n_bins)
        pred_counts, _ = np.histogram(self.predictions, bins=edges)
        obs_counts, _ = np.histogram(self.observations, bins=edges)
        pred_probability = pred_counts / pred_counts.sum()
        obs_probability = obs_counts / obs_counts.sum()
        # The overlap is in [0, 1] in exact arithmetic; the sum of the minima can round to 1 + 2e-16.
        return float(np.clip(np.sum(np.minimum(pred_probability, obs_probability)), 0.0, 1.0))

    @staticmethod
    def _shannon_entropy(data: np.ndarray, edges: np.ndarray) -> float:
        counts, _ = np.histogram(data, bins=edges)
        probabilities = counts / counts.sum()
        probabilities = probabilities[probabilities > 0]
        return float(-np.sum(probabilities * np.log(probabilities)))

    @MetricRegistry.register(
        "Scaled and Unscaled Shannon Entropy Difference", "SUSE", "Entropy-based variability similarity",
        best=0.0,
        domain_note=_few_points_note,
        weighted=False,
    )
    def suse(self, n_bins: int = 10) -> float:
        """Scaled and Unscaled Shannon Entropy Difference (SUSE).

        Difference between the Shannon entropy of the predictions and of the observations, computed on histograms. The entropy is H = -sum(p * ln(p)) over the histogram bins, where p is the share of points in a bin. H is 0 when all points sit in one bin and is largest when they spread evenly over the bins. A large SUSE means the two series spread over the bins differently.

        Formula: max(scaled, unscaled). scaled = |H(pred) - H(obs)| with both series on the same n_bins equal-width bins that span the values of both. unscaled = |H(pred) - H(obs)| with each series on n_bins bins that span its own range.
        Range: 0 to ln(n_bins). Best value: 0. Units: nats (natural log). It is not divided by ln(n_bins).
        Arguments: n_bins, an integer of 1 or more (default 10). NumPy integers are accepted. Any other value, including True, raises ValueError.
        Needs: the same n_bins for every SUSE value you compare, because the value depends on n_bins. At least as many points as bins. With fewer points some bins must be empty, and a MetricWarning says how many.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Extreme values give NaN: sums overflow near 1e308.
        Notes: Wu et al. (2026) eq 7-10 write log without a base. The authors' code (mfm.py in github.com/wuzezhen5577/Model-Fidelity-Metric) uses np.log, the natural log, and so does this library. Two different constant series both have entropy 0, so SUSE is 0 for them.
        Example: obs [1, 2, 3, 4], pred [1, 2, 3, 10], n_bins=2 gives 0.5623.

        References:
            Pechlivanidis and coauthors (2014). Use of an entropy-based metric in multiobjective calibration to improve model performance. https://doi.org/10.1002/2013WR014537
            Pechlivanidis and coauthors (2016). Robust informational entropy-based descriptors of flow in catchment hydrology. https://doi.org/10.1080/02626667.2014.983516
            Shannon (1948). A Mathematical Theory of Communication. https://doi.org/10.1002/j.1538-7305.1948.tb01338.x
            Wu, Wei, Lu, Wei, Li, Zhang, Yuan, Liu and Dai (2026). Introducing the Model Fidelity Metric (MFM) for robust and diagnostic land surface model evaluation. Hydrology and Earth System Sciences 30:2651-2666, eq 7-10. https://doi.org/10.5194/hess-30-2651-2026
        """
        _reject_complex(n_bins, "n_bins")
        if isinstance(n_bins, (bool, np.bool_)) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
            raise _ArgumentError("n_bins must be an integer >= 1")
        n_bins = int(n_bins)
        common = _bin_edges(np.concatenate((self.predictions, self.observations)), n_bins)
        scaled = abs(self._shannon_entropy(self.predictions, common) - self._shannon_entropy(self.observations, common))
        pred_edges = _bin_edges(self.predictions, n_bins)
        obs_edges = _bin_edges(self.observations, n_bins)
        unscaled = abs(self._shannon_entropy(self.predictions, pred_edges) - self._shannon_entropy(self.observations, obs_edges))
        return float(max(scaled, unscaled))

    @MetricRegistry.register("OVER Statistic", "OVER", "KSI area above the critical value", best=0.0, weighted=False)
    def over_metric(self, normed: bool = True) -> float:
        """OVER Statistic (OVER).

        Area where the gap between the ECDF of the observations and the ECDF of the predictions exceeds the Kolmogorov-Smirnov critical value. The ECDF at x is the share of values at or below x. OVER does not measure over-estimation, because the gap counts in either direction. It ignores which prediction pairs with which observation.

        Formula: sum(max(D - Vc, 0) * dx), with D(x) = |F_obs(x) - F_pred(x)| at the sorted values of both series pooled together and Vc = 1.63 / sqrt(N). Each gap dx between neighbouring pooled values is weighted at its left end. With normed=True the result is 100 * OVER / Ac, with Ac = Vc * (x_max - x_min) (Gueymard 2014, eq 15). N is the number of pairs. With normed=False the result is the raw area.
        Range: 0 and above. Best value: 0. Units: percent of Ac when normed=True, data units when normed=False.
        Arguments: normed, True or False (default True). Any other value raises ValueError.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. If all values are equal, the predictions equal the observations, and the result is 0 with a MetricWarning. With normed=True, extreme values give NaN: sums overflow near 1e308.
        Notes: CPI uses the raw form (normed=False).
        Example: obs [1, 2, 3], pred [10, 11, 12] gives 3.984, and 0.4124 with normed=False.

        References:
            Espinar and coauthors (2009). Analysis of different comparison parameters applied to solar radiation data from satellite and German radiometric stations. Solar Energy 83:118-125. https://doi.org/10.1016/j.solener.2008.07.009
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 15. https://doi.org/10.1016/j.rser.2014.07.117
            Solar Forecast Arbiter core 1.0.1 (2020, MIT license), solarforecastarbiter/metrics/deterministic.py. https://solarforecastarbiter-core.readthedocs.io/en/1.0.1/_modules/solarforecastarbiter/metrics/deterministic.html
        """
        _reject_complex(normed, "normed")
        if not isinstance(normed, (bool, np.bool_)):
            raise _ArgumentError("normed must be a bool")
        over = self._ecdf_areas[1]

        if normed:
            value_range = self._ecdf_areas[2]
            if not np.isfinite(value_range):
                raise _Undefined("the value range overflows")
            Vc = 1.63 / np.sqrt(len(self.observations))
            a_critical = Vc * value_range
            if a_critical == 0:
                raise _Undefined("all values are equal, so the critical area is 0")
            return 100 * over / a_critical
        return over

    @MetricRegistry.register("Interquartile Range", "IQR", "Measure of statistical dispersion", best=NO_IDEAL, weighted=False)
    def IQR(self) -> float:
        """Interquartile Range (IQR).

        Spread of the middle half of the observations, from the 25th to the 75th percentile. It ignores the prediction values, but drops any observation whose paired prediction is NaN or infinite.

        Formula: percentile(obs, 75) - percentile(obs, 25), with linear interpolation between ranks.
        Range: 0 and above. Best value: none (descriptive statistic). Units: same as the data.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Extreme values give NaN: sums overflow near 1e308.
        Notes: Other interpolation methods give different values for small samples.
        Example: obs [1, 2, 3, 4, 5] gives 2.0 (the quartiles are 2 and 4).

        References:
            NumPy developers (2026). numpy.percentile documentation. https://numpy.org/doc/stable/reference/generated/numpy.percentile.html
        """
        return np.percentile(self.observations, 75) - np.percentile(self.observations, 25)

    @MetricRegistry.register("Standard Deviation", "STD", "Measure of data spread", best=NO_IDEAL, scale_degree=1, weighted=True)
    def STD(self) -> float:
        """Standard Deviation (STD).

        Spread of the observations around their mean. It ignores the prediction values, but drops any observation whose paired prediction is NaN or infinite.

        Formula: sqrt(mean((obs - mean(obs))^2)), the population form with divisor N. With point_weights both means are weighted means, sqrt(sum(w (obs - m)^2)) with m = sum(w obs).
        Range: 0 and above. Best value: none (descriptive statistic). Units: same as the data.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, STD is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], STD is 8.165e199. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Notes: The sample form with divisor N - 1 gives a larger value.
        Example: obs [2, 4, 4, 4, 5, 5, 7, 9] gives 2.0.

        References:
            NumPy developers (2026). numpy.std documentation. https://numpy.org/doc/stable/reference/generated/numpy.std.html
        """
        return self._obs_std

    @MetricRegistry.register("Combined Performance Index", "CPI", "Overall performance measure", best=0.0, scale_degree=1, weighted=False)
    def cpi(self) -> float:
        """Combined Performance Index (CPI).

        One score that combines two distribution-gap measures (KSI and OVER) with twice the RMSE.

        Formula: (KSI + OVER + 2 * RMSE) / 4, with KSI and OVER in their raw form (normed=False). Every term is in data units.
        Range: 0 and above. Best value: 0. Units: same as the data.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, CPI is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], CPI is 7.5e198. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits.
        Notes: This is the Solar Forecast Arbiter form. Gueymard (2014) eq 16 is the all-percent version, where every term is a percentage.
        Example: obs [1, 2, 3, 4], pred [1, 2, 3, 6] gives 0.625. The raw KSI is 0.5, the raw OVER is 0 and the RMSE is 1.

        References:
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 16. https://doi.org/10.1016/j.rser.2014.07.117
            Fernandez-Peruchena and coauthors (2020). Site-Adaptation of Modeled Solar Radiation Data: The SiteAdapt Procedure. Remote Sensing 12:2127. Uses normalized terms, (KSI + OVER + 2 relRMSD) / 4. https://doi.org/10.3390/rs12132127
            Solar Forecast Arbiter core 1.0.1 (2020, MIT license), solarforecastarbiter/metrics/deterministic.py. Computes (raw KSI + raw OVER + 2 RMSE) / 4. https://solarforecastarbiter-core.readthedocs.io/en/1.0.1/_modules/solarforecastarbiter/metrics/deterministic.html
        """
        ksi_val = self.ksi(normed=False)
        over_val = self.over_metric(normed=False)
        rmse_val = self.root_mean_squared_error()
        return (ksi_val + over_val + 2 * rmse_val) / 4

    @MetricRegistry.register(
        "Anderson-Darling Distance", "AD", "Two-sample Anderson-Darling rank statistic (Scholz and Stephens 1987)",
        best=0.0,
        weighted=False,
    )
    def anderson_darling_distance(self) -> float:
        """Anderson-Darling Distance (AD).

        Two-sample Anderson-Darling rank statistic A2akN between the observations and the predictions. It compares the two distributions, not the pairs, so swapping the two series gives the same value.

        Formula (Scholz and Stephens 1987, eq 7, midrank form, k = 2 samples): A2 = (N - 1) / N * sum_i (1 / n_i) * sum_j (l_j / N) * (N * M_ij - n_i * B_j)^2 / (B_j * (N - B_j) - N * l_j / 4).
        Here N is the pooled count and n_i the size of sample i. The z_j are the distinct pooled values and l_j the count of pooled values equal to z_j. B_j is the count below z_j plus l_j / 2. M_ij is the count of sample i below z_j plus half the count equal to z_j.
        Range: 0 and above. Best value: 0 (identical samples). Units: none.
        Undefined (NaN with a MetricWarning) when: never for finite data. If all pooled values are equal, the predictions equal the observations, and the result is 0 with a MetricWarning.
        Notes: The result is A2, which is unstandardized. scipy.stats.anderson_ksamp reports the standardized T = (A2 - (k - 1)) / sigma_N, which can be negative. The computing form follows scipy.stats.anderson_ksamp with midrank=True.
        Example: obs [1, 2, 3, 4], pred [1, 2, 3, 10] gives 0.1532.

        References:
            Scholz and Stephens (1987). K-Sample Anderson-Darling Tests. Journal of the American Statistical Association 82:918-924, eq 6 and eq 7. https://doi.org/10.1080/01621459.1987.10478517
            SciPy developers (2026). scipy.stats.anderson_ksamp, _anderson_ksamp_midrank and _anderson_ksamp_right in scipy/stats/_morestats.py (BSD-3-Clause). https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.anderson_ksamp.html
        """
        return _ad_ksamp([self.observations, self.predictions], midrank=True)

    @MetricRegistry.register(
        "Kullback-Leibler Divergence", "KLD", "Kullback-Leibler divergence",
        best=0.0,
        domain_note=_negative_values_note(
        "KLD uses their absolute values, so the signs are lost."),
        scale_degree=0,
        weighted=False,
    )
    def kullback_leibler_divergence(self) -> float:
        """Kullback-Leibler Divergence (KLD).

        Information lost when the predictions stand in for the observations, after both series are turned into probability distributions. P is the distribution of the observations and Q is the distribution of the predictions. The divergence is the sum of P * ln(P / Q). It is 0 only when the two are equal.

        Formula: sum(P * ln(P / Q)), with P = |obs| / sum(|obs|) and Q = |pred| / sum(|pred|).
        Range: 0 and above. Best value: 0. Units: none (natural logarithm, so nats).
        Undefined (NaN with a MetricWarning) when: all observations are 0, all predictions are 0, or an observation is nonzero where the prediction is 0. If both series are all 0, the predictions equal the observations, and the result is 0 with a MetricWarning. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, KLD is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], KLD is 0.001332. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits.
        Notes: It is not symmetric. Signs are discarded, and a MetricWarning says so when any value is negative. When both series are constant and nonzero, the result is 0.
        Example: obs [1, 3], pred [2, 2] gives 0.1308.

        References:
            Kullback and Leibler (1951). On information and sufficiency. Annals of Mathematical Statistics 22:79-86. https://doi.org/10.1214/aoms/1177729694
            SciPy developers (2026). scipy.special.rel_entr documentation (elementwise x * log(x / y) and its boundary cases). https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.rel_entr.html
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/KLD.html (permetrics uses the raw arrays and log base 2; this library normalizes each series and uses the natural log).
        """
        from scipy.special import rel_entr
    
        pred = self.predictions.copy()
        obs = self.observations.copy()
    
        # Convert to probability distributions
        pred = np.abs(pred)
        obs = np.abs(obs)
        
        pred_total = bn.nansum(pred)
        obs_total = bn.nansum(obs)
        if pred_total == 0 or obs_total == 0 or not np.isfinite(pred_total * obs_total):
            return np.nan
        if self._pred_constant and self._obs_constant:
            return 0.0  # both distributions are uniform and equal; obs / sum and pred / sum can differ in the last bit
        pred = pred / pred_total
        obs = obs / obs_total
    
        return bn.nansum(rel_entr(np.abs(obs), pred))

    @MetricRegistry.register(
        "Mean Values", "MEAN", "Mean values of observations and predictions",
        best=NO_IDEAL,
        components=(
            ("obs", "mean of the observations"),
            ("pred", "mean of the predictions"),
        ),
        nan_length=2,
        scale_degree=1,
        weighted=True,
    )
    def meann(self) -> Tuple[float, float]:
        """Mean Values (MEAN).

        Mean of the observations and mean of the predictions.

        Formula: (mean(obs), mean(pred)). With point_weights each is the weighted mean sum(w x).
        Returns: a tuple of two numbers. The first is the mean of the observations. The second is the mean of the predictions.
        Range: any finite real number for each element. Best value: none (descriptive statistic). Units: same as the data.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MEAN is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1, 2, 3] and pred [1e308, 1e308, 1], MEAN is (2, 6.667e307). NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
        Example: obs [1, 2, 6], pred [2, 2, 2] gives (3.0, 2.0).

        References:
            NIST/SEMATECH (2012). e-Handbook of Statistical Methods: Measures of Location (the sample mean). https://www.itl.nist.gov/div898/handbook/eda/section3/eda351.htm
        """
        return self.obs_mean, self.pred_mean

    @MetricRegistry.register(
        "Median Values", "MEDIAN", "Median values of observations and predictions",
        best=NO_IDEAL,
        components=(
            ("obs", "median of the observations"),
            ("pred", "median of the predictions"),
        ),
        nan_length=2,
        weighted=False,
    )
    def mediann(self) -> Tuple[float, float]:
        """Median Values (MEDIAN).

        Median of the observations and median of the predictions. The median is the middle value of the sorted series. For an even count it is the mean of the two middle values.

        Formula: (median(obs), median(pred))
        Returns: a tuple of two numbers. The first is the median of the observations. The second is the median of the predictions.
        Range: any finite real number for each element. Best value: none (descriptive statistic). Units: same as the data.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. With an even number of points, the two middle values are added, and a sum beyond about 1.8e308 gives NaN.
        Example: obs [1, 2, 6], pred [2, 2, 2] gives (2.0, 2.0).

        References:
            NIST/SEMATECH (2012). e-Handbook of Statistical Methods: Measures of Location (the median as a robust measure of location). https://www.itl.nist.gov/div898/handbook/eda/section3/eda351.htm
        """
        return bn.nanmedian(self.observations), bn.nanmedian(self.predictions)

    @MetricRegistry.register(
        "Gini Coefficient", "Gini", "Gini coefficient for ranking evaluation",
        best=NO_IDEAL,
        scale_degree=0,
        weighted=False,
    )
    def gini_coefficient(self) -> float:
        """Gini Coefficient (Gini).

        Ranking score. Sort the pairs by prediction, highest first, and measure how much of the total observation falls early in that order. Pairs with equal predictions share their observations equally. Without ties it is the unnormalized form of Ben Hamner's implementation.

        Formula: (1 / N) * sum_k (L_k - k / N), where L_k is the cumulative share of the observations in the first k pairs of that order. Within each block of equal predictions, every observation is first replaced by the mean observation of the block.
        Range: not 0 to 1. For nonnegative observations it lies between -(N - 1) / (2N) and +(N - 1) / (2N). Best value: none (no fixed ideal). A higher value means the predictions rank larger observations earlier. For a given set of observations, the highest value comes when the predictions rank the observations from highest to lowest. Units: none.
        Needs: nonnegative observations, such as losses or counts, that do not sum to 0. Negative observations are accepted when the sum is not 0. The shares L_k are then relative to a total that can be small or negative. They can leave 0 to 1, and the bound above does not hold.
        Undefined (NaN with a MetricWarning) when: the observations sum to 0 (up to rounding). Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, Gini is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e308, 1e308, 1] and pred [1, 2, 3], Gini is -0.1667. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits.
        Notes: The mean over a block of equal predictions is the average score over all orders of the tied pairs, so the order of the rows changes the score only by rounding. Constant predictions give exactly 0 when the observations do not sum to 0. pred [1, 1, 0] gives 0.1667 for obs [1, 0, 0] and for obs [0, 1, 0], and pred [1, 1, 1] gives 0 for obs [1, 2, 3] and for obs [3, 2, 1].
        Example: obs [1, 2, 3], pred [1, 2, 3] gives 0.1111, and pred [3, 2, 1] gives -0.1111.

        References:
            Sen (1973). On Economic Inequality. Oxford University Press. https://doi.org/10.1093/0198281935.001.0001
            Hamner, Metrics repository (2012), MATLAB gini.m. https://github.com/benhamner/Metrics/blob/master/MATLAB/metrics/gini.m
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/GINI.html (same unnormalized form).
        """
        if self.N == 0:
            return np.nan

        total_losses = bn.nansum(self.observations)

        if _sum_overflows(self.observations) or not np.isfinite(total_losses):
            raise _Undefined("the observation sum overflows")
        if _sum_is_zero(self.observations):
            raise _Undefined("the observations sum to 0")

        if self._obs_constant:
            return 0.0  # every share is 1 / N, so L_k = k / N for any order of the pairs

        # Sort by predictions in descending order, then score = (1 / N) * sum_k (L_k - k / N).
        sort_indices = np.argsort(-self.predictions)
        shares = self.observations[sort_indices] / total_losses
        sorted_predictions = self.predictions[sort_indices]
        tied = sorted_predictions[1:] == sorted_predictions[:-1]
        if tied.any():
            # Each block of equal predictions takes the mean share of its pairs, the average score over all orders of the tied pairs.
            first = np.concatenate(([0], np.flatnonzero(~tied) + 1))
            if len(first) == 1:
                return 0.0
            sizes = np.diff(np.append(first, self.N))
            shares = np.repeat(np.add.reduceat(shares, first) / sizes, sizes)
        accumulated_loss = np.cumsum(shares)
        accumulated_population = np.cumsum(np.full(self.N, 1.0 / self.N))
        # A sequential cumulative sum keeps the order of additions of a plain loop, so the result is unchanged.
        return np.cumsum(accumulated_loss - accumulated_population)[-1] / self.N
