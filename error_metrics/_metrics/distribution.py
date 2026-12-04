"""Distribution and summary-statistic metrics."""

import numpy as np
from typing import Tuple

from .._helpers import (
    _ArgumentError, _Undefined, _ad_ksamp, _bin_edges, _ecdf, _reject_complex, _safe_divide, _sum_is_zero, bn,
)
from .._registry import MetricRegistry, NO_IDEAL, _few_points_note, _negative_values_note


class _DistributionMetrics:
    """Distribution and summary-statistic metrics."""

    @MetricRegistry.register(
        "Kolmogorov-Smirnov Test Integral", "KSI", "Measure of distribution similarity",
        best=0.0,
    )
    def ksi(self, normed: bool = True) -> float:
        """Kolmogorov-Smirnov Test Integral (KSI).

        Area between the empirical cumulative distribution functions (ECDF) of the observations and the predictions. It compares the two distributions and ignores the pairing of points.

        Formula: sum(D * dx), with D(x) = |F_obs(x) - F_pred(x)| on the pooled grid of all values. With normed=True the result is 100 * KSI / Ac, with Ac = 1.63 / sqrt(N) * (x_max - x_min) (Gueymard 2014, eq 12-14). With normed=False it is the raw area.
        The integral is a left-rectangle sum: each gap dx between neighbouring pooled values is weighted by D at its left end. N is the number of pairs kept after dropping nonfinite pairs, which is the size of each series, not of the pooled grid.
        Range: [0, +inf). Best value: 0. Units: percent of the critical area when normed, data units otherwise.
        Undefined (NaN with a warning) when: normed=True and all values are equal, so the critical area is 0, or normed=True and the pooled value range overflows.

        Args:
            normed: If True (default), return the normalized KSI in percent. Other values raise ValueError.

        References:
            Espinar and coauthors (2009). Analysis of different comparison parameters applied to solar radiation data from satellite and German radiometric stations. Solar Energy 83:118-125. https://doi.org/10.1016/j.solener.2008.07.009
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 12-14. https://doi.org/10.1016/j.rser.2014.07.117
            Solar Forecast Arbiter (2020). Solar Forecast Arbiter core 1.0.1, solarforecastarbiter/metrics/deterministic.py, kolmogorov_smirnov_integral (MIT license). https://solarforecastarbiter-core.readthedocs.io/en/1.0.1/_modules/solarforecastarbiter/metrics/deterministic.html
        """
        _reject_complex(normed, "normed")
        if not isinstance(normed, (bool, np.bool_)):
            raise _ArgumentError("normed must be a bool")
        x = np.unique(np.concatenate((self.observations, self.predictions)))
        y_o = _ecdf(self.observations, x)
        y_f = _ecdf(self.predictions, x)

        D = np.abs(y_o - y_f)
        ksi = np.sum(D[:-1] * np.diff(x))

        if normed:
            with np.errstate(over="ignore"):
                value_range = x.max() - x.min()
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
    )
    def phi(self, n_bins: int = 10) -> float:
        """Percentage of Histogram Intersection (PHI).

        Overlap of the histograms of the predictions and the observations. It compares the two distributions and ignores the pairing of points.

        Formula: sum over bins of min(p_pred, p_obs), where p is the share of points in each of n_bins equal-width bins spanning all values.
        Range: [0, 1]. Best value: 1. Units: fraction. Despite the name, it is not multiplied by 100.
        Undefined (NaN with a warning) when: the value range is too large to bin.
        The value depends on n_bins. Compare PHI values only when they use the same n_bins.
        Warns when there are fewer points than bins, because some bins must then be empty.

        Args:
            n_bins: Number of histogram bins, an integer >= 1 (default 10). NumPy integers are accepted. Other values raise ValueError.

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
        return float(np.sum(np.minimum(pred_probability, obs_probability)))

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
    )
    def suse(self, n_bins: int = 10) -> float:
        """Scaled and Unscaled Shannon Entropy Difference (SUSE).

        Difference between the Shannon entropy of the predictions and the observations, computed on histograms. A large value means the two series spread over the bins differently.

        Formula: max(scaled, unscaled), where H = -sum(p * ln(p)) over bins. scaled = |H(pred) - H(obs)| on common bins spanning all values. unscaled = |H(pred) - H(obs)| with each series binned over its own range.
        Range: [0, ln(n_bins)]. Best value: 0. Units: nats (natural log). It is not divided by ln(n_bins).
        Wu et al. (2026) eq 7-10 define it this way. The paper writes log without a base. The authors' code uses the natural log, as this library does.
        Undefined (NaN with a warning) when: the value range is too large to bin.
        Warns when there are fewer points than bins, because some bins must then be empty.
        Two different constant series both have entropy 0, so SUSE is 0 for them.

        Args:
            n_bins: Number of histogram bins, an integer >= 1 (default 10). NumPy integers are accepted. Other values raise ValueError.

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

    @MetricRegistry.register("OVER Statistic", "OVER", "KSI area above the critical value", best=0.0)
    def over_metric(self, normed: bool = True) -> float:
        """OVER Statistic (OVER).

        Area where the gap between the observation and prediction ECDFs exceeds the Kolmogorov-Smirnov critical value. It does not measure over-estimation. The gap counts in either direction.

        Formula: sum(max(D - Vc, 0) * dx), with D(x) = |F_obs(x) - F_pred(x)| on the pooled grid and Vc = 1.63 / sqrt(N). With normed=True the result is 100 * OVER / Ac, with Ac = Vc * (x_max - x_min) (Gueymard 2014, eq 15). With normed=False it is the raw area (the Solar Forecast Arbiter form).
        Range: [0, +inf). Best value: 0. Units: percent of the critical area when normed, data units otherwise.
        Undefined (NaN with a warning) when: normed=True and the pooled value range overflows. All values equal means exact agreement, which returns 0.

        Args:
            normed: If True (default), return the normalized OVER in percent. Other values raise ValueError.

        References:
            Espinar and coauthors (2009). Analysis of different comparison parameters applied to solar radiation data from satellite and German radiometric stations. Solar Energy 83:118-125. https://doi.org/10.1016/j.solener.2008.07.009
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 15. https://doi.org/10.1016/j.rser.2014.07.117
            Solar Forecast Arbiter core 1.0.1 (2020, MIT license), solarforecastarbiter/metrics/deterministic.py. https://solarforecastarbiter-core.readthedocs.io/en/1.0.1/_modules/solarforecastarbiter/metrics/deterministic.html
        """
        _reject_complex(normed, "normed")
        if not isinstance(normed, (bool, np.bool_)):
            raise _ArgumentError("normed must be a bool")
        x = np.unique(np.concatenate((self.observations, self.predictions)))
        D = np.abs(_ecdf(self.observations, x) - _ecdf(self.predictions, x))
        Vc = 1.63 / np.sqrt(len(self.observations))
        Dstar = np.where(D > Vc, D - Vc, 0.0)
        over = np.sum(Dstar[:-1] * np.diff(x))

        if normed:
            with np.errstate(over="ignore"):
                value_range = x.max() - x.min()
            if not np.isfinite(value_range):
                raise _Undefined("the value range overflows")
            a_critical = Vc * value_range
            if a_critical == 0:
                raise _Undefined("all values are equal, so the critical area is 0")
            return 100 * over / a_critical
        return over

    @MetricRegistry.register("Interquartile Range", "IQR", "Measure of statistical dispersion", best=NO_IDEAL)
    def IQR(self) -> float:
        """Interquartile Range (IQR).

        Spread of the middle half of the observations. Ignores prediction values, but drops observations whose paired prediction is NaN or infinite.

        Formula: percentile(obs, 75) - percentile(obs, 25), with linear interpolation between ranks.
        Range: [0, +inf). Best value: none (descriptive statistic). Units: same as data.
        Undefined (NaN with a warning) when: no case for finite data.
        Other interpolation methods give different values for small samples.

        References:
            NumPy developers (2026). numpy.percentile documentation. https://numpy.org/doc/stable/reference/generated/numpy.percentile.html
        """
        return np.percentile(self.observations, 75) - np.percentile(self.observations, 25)

    @MetricRegistry.register("Standard Deviation", "STD", "Measure of data spread", best=NO_IDEAL)
    def STD(self) -> float:
        """Standard Deviation (STD).

        Spread of the observations around their mean. Ignores prediction values, but drops observations whose paired prediction is NaN or infinite.

        Formula: sqrt(mean((obs - mean(obs))^2)), the population form with divisor N.
        Range: [0, +inf). Best value: none (descriptive statistic). Units: same as data.
        Undefined (NaN with a warning) when: a value is above about 1e154 in magnitude, where the squares overflow (not every such input gives NaN).
        The sample form with divisor N - 1 gives a larger value.

        References:
            NumPy developers (2026). numpy.std documentation. https://numpy.org/doc/stable/reference/generated/numpy.std.html
        """
        return self._obs_std

    @MetricRegistry.register("Combined Performance Index", "CPI", "Overall performance measure", best=0.0)
    def cpi(self) -> float:
        """Combined Performance Index (CPI).

        One score that combines two distribution-gap measures (KSI and OVER) with twice the RMSE.

        Formula: (KSI + OVER + 2 * RMSE) / 4, with KSI and OVER raw (normed=False). All terms are in data units.
        This is the Solar Forecast Arbiter form. Gueymard (2014) eq 16 is the all-percent version, where every term is a percentage.
        Range: [0, +inf). Best value: 0. Units: same as data.
        Undefined (NaN with a warning) when: no case for finite data. The raw KSI and OVER have no normalizing denominator. Identical series return 0.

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
    )
    def anderson_darling_distance(self) -> float:
        """Anderson-Darling Distance (AD).

        Two-sample Anderson-Darling rank statistic A2akN between the observations and the predictions. It compares the two distributions, not the pairs, so swapping the samples gives the same value.

        Formula (Scholz and Stephens 1987, eq 7, midrank form, k = 2 samples): A2 = (N - 1) / N * sum_i (1 / n_i) * sum_j (l_j / N) * (N * M_ij - n_i * B_j)^2 / (B_j * (N - B_j) - N * l_j / 4).
        N is the pooled count and n_i the size of sample i. The z_j are the distinct pooled values and l_j the count of pooled values equal to z_j. B_j is the count below z_j plus l_j / 2. M_ij is the count of sample i below z_j plus half the count equal to z_j.
        The result is unstandardized. scipy.stats.anderson_ksamp reports the standardized T = (A2 - (k - 1)) / sigma_N, which can be negative. This method returns A2.
        Range: [0, +inf). Best value: 0 (identical samples). Units: none.
        Undefined (NaN with a warning) when: all pooled values are equal. Exact agreement returns 0.
        The computing form follows scipy.stats.anderson_ksamp (BSD-3-Clause), midrank=True. The pre-0.2.0 formula had no published source.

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
    )
    def kullback_leibler_divergence(self) -> float:
        """Kullback-Leibler Divergence (KLD).

        Information lost when the predictions stand in for the observations, after both series are turned into probability distributions.

        Formula: sum(p_obs * ln(p_obs / p_pred)), with p = |x| / sum(|x|) for each series.
        Range: [0, +inf). Best value: 0. Units: none (natural logarithm).
        It is not symmetric. Signs are discarded, with a warning when any value is negative. Nonzero constant series of any size return 0.
        Undefined (NaN with a warning) when: either series sums to 0, or observation mass sits where prediction mass is 0 (the infinite value is returned as NaN). Exact all-zero agreement returns 0.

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
        pred = pred / pred_total
        obs = obs / obs_total
    
        return bn.nansum(rel_entr(np.abs(obs), pred))

    @MetricRegistry.register(
        "Mean Values", "MEAN", "Mean values of observations and predictions",
        best=NO_IDEAL,
        nan_length=2,
    )
    def meann(self) -> Tuple[float, float]:
        """Mean Values (MEAN).

        Mean of the observations and mean of the predictions.

        Formula: (mean(obs), mean(pred))
        Range: each value is any finite real number. Best value: equal components. Units: same as data.
        Undefined (NaN with a warning) when: no case for finite data.

        References:
            NIST/SEMATECH (2012). e-Handbook of Statistical Methods: Measures of Location (the sample mean). https://www.itl.nist.gov/div898/handbook/eda/section3/eda351.htm
        """
        return self.obs_mean, self.pred_mean

    @MetricRegistry.register(
        "Median Values", "MEDIAN", "Median values of observations and predictions",
        best=NO_IDEAL,
        nan_length=2,
    )
    def mediann(self) -> Tuple[float, float]:
        """Median Values (MEDIAN).

        Median of the observations and median of the predictions.

        Formula: (median(obs), median(pred))
        Range: each value is any finite real number. Best value: equal components. Units: same as data.
        Undefined (NaN with a warning) when: no case for finite data.

        References:
            NIST/SEMATECH (2012). e-Handbook of Statistical Methods: Measures of Location (the median as a robust measure of location). https://www.itl.nist.gov/div898/handbook/eda/section3/eda351.htm
        """
        return bn.nanmedian(self.observations), bn.nanmedian(self.predictions)

    @MetricRegistry.register(
        "Gini Coefficient", "Gini", "Gini coefficient for ranking evaluation",
        best=NO_IDEAL,
    )
    def gini_coefficient(self) -> float:
        """Gini Coefficient (Gini).

        Ranking score. Sort the pairs by prediction, highest first, and measure how much of the total observation falls early in that order. This is the unnormalized form of Ben Hamner's implementation.

        Formula: (1 / N) * sum_k (L_k - k / N), where L_k is the cumulative share of the observations in the first k pairs of that order.
        Range: data-dependent, not [0, 1]. For nonnegative observations it lies within +/- (N - 1) / (2N). Units: none.
        Observations: meant for nonnegative values (losses, counts). Negative observations are accepted when they do not sum to 0. The shares L_k are then relative to a total that can be small or negative, they can leave [0, 1], and the +/- (N - 1) / (2N) bound does not hold.
        Best value: the largest value reachable with the given observations, which is when the predictions rank the observations from highest to lowest.
        Tied predictions are ordered by argsort, so the score can depend on input order. There is no perfect-forecast value.
        Undefined (NaN with a warning) when: the observations sum to 0 (up to rounding) or the sum overflows.

        References:
            Sen (1973). On Economic Inequality. Oxford University Press. https://doi.org/10.1093/0198281935.001.0001
            Hamner, Metrics repository (2012), MATLAB gini.m. https://github.com/benhamner/Metrics/blob/master/MATLAB/metrics/gini.m
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/GINI.html (same unnormalized form).
        """
        if self.N == 0:
            return np.nan
            
        # Sort by predictions in descending order
        sort_indices = np.argsort(-self.predictions)
        
        population_delta = 1.0 / self.N
        accumulated_population_percentage_sum = 0.0
        accumulated_loss_percentage_sum = 0.0
        score = 0.0
        total_losses = bn.nansum(self.observations)
        
        if _sum_is_zero(self.observations):
            raise _Undefined("the observations sum to 0")
        if not np.isfinite(total_losses):
            raise _Undefined("the observation sum overflows")
            
        for i in range(self.N):
            loc = sort_indices[i]
            accumulated_loss_percentage_sum += self.observations[loc] / total_losses
            accumulated_population_percentage_sum += population_delta
            score += accumulated_loss_percentage_sum - accumulated_population_percentage_sum
            
        return score / self.N
