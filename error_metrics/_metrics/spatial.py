"""Spatial pattern efficiency metrics (SPAEF family)."""

import numpy as np
from typing import Tuple, Optional

from .._helpers import (
    _ArgumentError, _SPATIAL_TOO_EXTREME, _Undefined, _bin_edges, _mean, _own_exponent, _reject_complex, _std,
    _sum_is_zero, _sum_overflows,
)
from .._registry import MetricRegistry, _spec


class _SpatialMetrics:
    """Spatial pattern efficiency metrics (SPAEF family)."""

    def _spatial_inputs(self, abbr: str, need_means: bool, own_scale: bool = False):
        """Return (pred, obs, pred mean, obs mean, pred std, obs std) of the data divided by the common scale.

        MSPAEF does not change when both series are multiplied by the same positive constant, so it divides both by the common scale. SPAEF and Esp (own_scale=True) do not change when each series is multiplied by its own positive constant, so each is divided by its own largest absolute value. The division only protects against overflow and underflow. Raises _Undefined (all-NaN tuple) when a series is constant, a mean needed for a coefficient of variation is 0, or there are fewer than 2 points.
        """
        nothing = (np.nan,) * len(_spec(abbr).best)
        raw_pred, raw_obs = self.predictions, self.observations
        if self.N < 2:
            raise _Undefined("there are fewer than 2 points", value=nothing)
        if np.all(raw_obs == raw_obs[0]):
            raise _Undefined("the observations are constant, so their standard deviation is 0", value=nothing)
        if np.all(raw_pred == raw_pred[0]):
            raise _Undefined("the predictions are constant, so their standard deviation is 0", value=nothing)
        if own_scale:
            pred = raw_pred / np.max(np.abs(raw_pred))
            obs = raw_obs / np.max(np.abs(raw_obs))
        else:
            scale = self._common_scale
            pred, obs = raw_pred / scale, raw_obs / scale
        mean_pred, mean_obs = float(_mean(pred)), float(_mean(obs))
        std_pred, std_obs = float(_std(pred, mean_pred)), float(_std(obs, mean_obs))
        if std_obs == 0 or std_pred == 0:
            raise _Undefined("the spread of a series is too small to measure next to its largest value", value=nothing)
        if need_means and _sum_overflows(obs):
            raise _Undefined("a sum of the values overflows, so the coefficient of variation is undefined", value=nothing)
        if need_means and _sum_overflows(pred):
            raise _Undefined("a sum of the values overflows, so the coefficient of variation is undefined", value=nothing)
        if need_means and _sum_is_zero(obs):
            raise _Undefined("the observation mean is 0, so the coefficient of variation is undefined", value=nothing)
        if need_means and _sum_is_zero(pred):
            raise _Undefined("the prediction mean is 0, so the coefficient of variation is undefined", value=nothing)
        return pred, obs, mean_pred, mean_obs, std_pred, std_obs

    @staticmethod
    def _cv_ratio(mean_pred, mean_obs, std_pred, std_obs) -> float:
        """Coefficient of variation of the predictions over that of the observations."""
        return (std_pred / mean_pred) / (std_obs / mean_obs)

    @MetricRegistry.register(
        "Modified Spatial Efficiency", "MSPAEF", "Modified Spatial Efficiency (Karpasitis et al. 2026)",
        best=(1.0, 1.0, 0.0, 0.0, 0.0),
        components=(
            ("MSPAEF", "score"),
            ("r", "Pearson correlation"),
            ("NRMSE", "RMSE divided by the IQR of the observations"),
            ("G", "absolute mean difference divided by the IQR of the observations"),
            ("D", "standard deviation ratio term"),
        ),
        overall_first=True,
        weighted=False,
    )
    def modified_spatial_efficiency(self) -> Tuple[float, float, float, float, float]:
        """Modified Spatial Efficiency (MSPAEF).

        Score for how well a predicted map matches an observed map. It combines correlation, root mean square error, mean bias and a standard deviation ratio. The errors are scaled by the interquartile range (IQR) of the observations, which is the 75th minus the 25th percentile.

        Formula: 1 - sqrt((r - 1)^2 + NRMSE^2 + G^2 + D^2) / sqrt(4), with r the Pearson correlation, NRMSE = sqrt(mean((pred - obs)^2)) / IQR_obs, G = |mean(pred) - mean(obs)| / IQR_obs, D = sqrt((s^2 - 1)^2 + (1 / s^2 - 1)^2) and s = std(pred) / std(obs). std is the population standard deviation (divides by N). IQR_obs uses numpy.percentile with linear interpolation.
        Returns: the tuple (MSPAEF, r, NRMSE, G, D).
        Range: the score is 1 or below, with no lower limit. Best value: 1 for the score, (1, 1, 0, 0, 0) for the tuple. Units: none.
        Needs: maps (or any paired 1-D data) that ErrorMetrics flattens to 1-D. Cell position is not used, there is no area weighting, and pairs with a NaN or an infinity are dropped.
        Undefined (NaN with a MetricWarning) when: there are fewer than 2 points, the observation IQR is 0, either series is constant, or the spread of a series is too small next to the largest absolute value of the two series (for example one series near 1e300 and the other near 1). In these cases all five values are NaN. A second case is a score that cannot be stored as a float, for example one series near 1e160 and the other near 1, or an observation IQR that is tiny next to the errors. Then the score is NaN, and so is each of NRMSE, G and D that cannot be stored. r keeps its value. If the predictions equal the observations, the result is the best value even for constant series.
        Names: the paper writes the same quantity as a distance from 0 (best value 0). This library uses the 1-minus form of Eq. 7, so 1 is best.
        Notes: D is the same for s and 1 / s, so it does not say which series has the larger spread. The score does not change when both series are multiplied by the same positive constant or shifted by the same constant. The authors' code (Zenodo 10.5281/zenodo.15094921, CC BY 4.0, Metric_counterexample.py) divides the observations by the predictions for the standard deviation ratio, which gives the same D.
        Example: obs [2, 2, 4, 4, 6], pred [1, 2, 3, 5, 4] gives (0.6376, 0.7559, 0.5916, 0.3, 0.1609).

        References:
            Karpasitis, Hadjinicolaou and Zittis (2026). Geoscientific Model Development 19:345-367, Eq. 7-9. https://doi.org/10.5194/gmd-19-345-2026
            Authors' code (CC BY 4.0): Metric_counterexample.py in https://doi.org/10.5281/zenodo.15094921
        """
        nothing = (np.nan,) * 5
        pred, obs, mean_pred, mean_obs, std_pred, std_obs = self._spatial_inputs("MSPAEF", need_means=False)
        q75, q25 = np.percentile(obs, [75, 25])
        iqr = float(q75 - q25)
        if iqr == 0:
            raise _Undefined("the interquartile range of the observations is 0", value=nothing)
        # r does not change when one series is multiplied by a positive number. A series that is tiny next to the other
        # is multiplied by its own power of two first (_own_exponent), so its squares do not underflow.
        k_pred, k_obs = _own_exponent(pred), _own_exponent(obs)
        if k_pred or k_obs:
            r = float(np.corrcoef(np.ldexp(pred, k_pred), np.ldexp(obs, k_obs))[0, 1])
        else:
            r = float(np.corrcoef(pred, obs)[0, 1])
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            nrmse = float(np.sqrt(np.mean((pred - obs) ** 2))) / iqr
            g = abs(mean_pred - mean_obs) / iqr
            s2 = (np.float64(std_pred) / std_obs) ** 2
            d = float(np.hypot(s2 - 1, 1 / s2 - 1))
            total = np.hypot(np.hypot(r - 1, nrmse), np.hypot(g, d))
            score = 1 - total / np.sqrt(4)
        if not np.all(np.isfinite([score, nrmse, g, d])):
            raise _Undefined(_SPATIAL_TOO_EXTREME, value=(np.nan, r, nrmse, g, d))
        return float(score), r, nrmse, float(g), d

    @MetricRegistry.register(
        "Spatial Efficiency", "SPAEF", "Spatial Efficiency (Demirel et al. 2018)",
        best=(1.0, 1.0, 1.0, 1.0),
        components=(
            ("SPAEF", "score"),
            ("a", "Pearson correlation"),
            ("b", "ratio of coefficients of variation"),
            ("g", "histogram overlap of the z-scores"),
        ),
        overall_first=True,
        ratio=frozenset([2]),
        weighted=False,
    )
    def spatial_efficiency(self, n_bins: Optional[int] = None) -> Tuple[float, float, float, float]:
        """Spatial Efficiency (SPAEF).

        Score for how well a predicted map matches an observed map. It combines the Pearson correlation, the ratio of the coefficients of variation (standard deviation divided by mean) and the overlap of the histograms of the standardized values.

        Formula: 1 - sqrt((a - 1)^2 + (b - 1)^2 + (g - 1)^2), with a the Pearson correlation, b = (std(pred) / mean(pred)) / (std(obs) / mean(obs)) and g = sum(min(K, L)) / sum(K). K and L are the histogram counts of the z-scores of the observations and of the predictions. z = (x - mean(x)) / std(x), with the population standard deviation (divides by N).
        Returns: the tuple (SPAEF, a, b, g).
        Range: the score is 1 or below, with no lower limit. Best value: 1 for the score, (1, 1, 1, 1) for the tuple. Units: none.
        Arguments: n_bins is the number of histogram bins, an integer >= 1, or None (default) for int(round(sqrt(N))), and at least 1. NumPy integers are accepted. Other values raise ValueError.
        Needs: maps (or any paired 1-D data) that ErrorMetrics flattens to 1-D. Cell position is not used, there is no area weighting, and pairs with a NaN or an infinity are dropped. Neither mean may be 0. The value depends on n_bins, so compare SPAEF values only when they use the same n_bins.
        Undefined (NaN with a MetricWarning) when: there are fewer than 2 points, either mean is 0, or either series is constant. All four values are NaN. If the predictions equal the observations, the result is the best value even in those cases.
        Notes: Both histograms use the same n_bins equal-width bins that span the minimum to the maximum of both z-score sets together (the papers say "n common bins"). A z-score on the edge between two bins counts in the upper one. With tied values, rounding can put a z-score on either side of an edge and change g by a few counts. The authors' Python reference code bins each map over its own range, which this method does not copy. The code of Karpasitis et al. (2026) uses fixed z-score bin edges from -4 to 4 in steps of 0.1, which differs from both this default and the cuneyd code. The default n_bins is the one in the authors' reference code.
            The score changes when a constant is added to the predictions, because the coefficient of variation uses the mean. Multiplying either series, or both, by a positive constant does not change the result, up to rounding. Precision falls when the spread of a series is tiny next to its largest value (about 1e-12 of it or less), because digits are lost when the series is divided by its largest value.
            The coefficient of variation term uses the signed means, as in the papers. For anomaly fields, fields whose mean is near 0, or fields where the predictions and observations have means of opposite sign, that term becomes unstable or negative. For example an observation mean of 5 and a prediction mean of -5 give a negative ratio. MSPAEF has no such term.
        Example: obs [2, 2, 4, 4, 6], pred [1, 2, 3, 5, 4] gives (0.6572, 0.7559, 1.1339, 0.8).

        References:
            Demirel, Mai, Mendiguren, Koch, Samaniego and Stisen (2018). Combining satellite data and appropriate objective functions for improved spatial pattern performance of a distributed hydrologic model. Hydrology and Earth System Sciences 22:1299-1315, Sect. 4.1, Eq. 7. https://doi.org/10.5194/hess-22-1299-2018
            Koch, Demirel and Stisen (2018). The SPAtial EFficiency metric (SPAEF): multiple-component evaluation of spatial patterns for optimization of hydrological models. Geoscientific Model Development 11:1873-1886. https://doi.org/10.5194/gmd-11-1873-2018
            Authors' code (MIT): https://github.com/cuneyd/spaef
        """
        if n_bins is not None:
            _reject_complex(n_bins, "n_bins")
            if isinstance(n_bins, (bool, np.bool_)) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
                raise _ArgumentError("n_bins must be None or an integer >= 1")
            n_bins = int(n_bins)
        pred, obs, mean_pred, mean_obs, std_pred, std_obs = self._spatial_inputs("SPAEF", need_means=True, own_scale=True)
        if n_bins is None:
            n_bins = max(1, int(round(np.sqrt(self.N))))
        a = float(np.corrcoef(pred, obs)[0, 1])
        b = float(self._cv_ratio(mean_pred, mean_obs, std_pred, std_obs))
        z_obs, z_pred = (obs - mean_obs) / std_obs, (pred - mean_pred) / std_pred
        edges = _bin_edges(np.concatenate((z_obs, z_pred)), n_bins)
        k, _ = np.histogram(z_obs, bins=edges)
        l, _ = np.histogram(z_pred, bins=edges)
        g = float(np.sum(np.minimum(k, l)) / np.sum(k))
        score = 1 - np.hypot(np.hypot(a - 1, b - 1), g - 1)
        if not np.all(np.isfinite([score, b])):
            raise _Undefined(_SPATIAL_TOO_EXTREME, value=(np.nan, a, b, g))
        return float(score), a, b, g

    @MetricRegistry.register(
        "Spatial Pattern Efficiency", "Esp", "Spatial Pattern Efficiency (Dembélé et al. 2020)",
        best=(1.0, 1.0, 1.0, 1.0),
        components=(
            ("Esp", "score"),
            ("rs", "Spearman rank correlation"),
            ("g", "ratio of coefficients of variation"),
            ("a", "one minus the RMS difference of the z-scores"),
        ),
        overall_first=True,
        ratio=frozenset([2]),
        weighted=False,
    )
    def spatial_pattern_efficiency(self) -> Tuple[float, float, float, float]:
        """Spatial Pattern Efficiency (Esp).

        Score for how well a predicted map matches an observed map. It combines the Spearman rank correlation, the ratio of the coefficients of variation (standard deviation divided by mean) and the root mean square difference of the standardized values.

        Formula: 1 - sqrt((rs - 1)^2 + (g - 1)^2 + (a - 1)^2), with rs the Spearman rank correlation, g = (std(pred) / mean(pred)) / (std(obs) / mean(obs)) and a = 1 - sqrt(mean((zP - zO)^2)). z = (x - mean(x)) / std(x), with the population standard deviation (divides by N).
        Returns: the tuple (Esp, rs, g, a).
        Range: the score is 1 or below, with no lower limit. Best value: 1 for the score, (1, 1, 1, 1) for the tuple. Units: none.
        Needs: maps (or any paired 1-D data) that ErrorMetrics flattens to 1-D. Cell position is not used, there is no area weighting, and pairs with a NaN or an infinity are dropped. Neither mean may be 0.
        Undefined (NaN with a MetricWarning) when: there are fewer than 2 points, either mean is 0, or either series is constant. All four values are NaN. If the predictions equal the observations, the result is the best value even in those cases.
        Notes: The paper does not say how ties are ranked. This method uses scipy.stats.spearmanr, which gives tied values their average rank.
            The score changes when a constant is added to the predictions, because the coefficient of variation uses the mean. Multiplying either series, or both, by a positive constant does not change the result, up to rounding. Precision falls when the spread of a series is tiny next to its largest value (about 1e-12 of it or less), because digits are lost when the series is divided by its largest value.
            The coefficient of variation term uses the signed means, as in the papers. For anomaly fields, fields whose mean is near 0, or fields where the predictions and observations have means of opposite sign, that term becomes unstable or negative. For example an observation mean of 5 and a prediction mean of -5 give a negative ratio. MSPAEF has no such term.
        Example: obs [2, 2, 4, 4, 6], pred [1, 2, 3, 5, 4] gives (0.2584, 0.7906, 1.1339, 0.3013).

        References:
            Dembélé, Hrachowitz, Savenije, Mariéthoz and Schaefli (2020). Improving the predictive skill of a distributed hydrological model by calibration on spatial patterns with multiple satellite data sets. Water Resources Research 56(1):e2019WR026085, Eq. 4-7. https://doi.org/10.1029/2019WR026085
        """
        pred, obs, mean_pred, mean_obs, std_pred, std_obs = self._spatial_inputs("Esp", need_means=True, own_scale=True)
        from scipy.stats import spearmanr
        rs = float(spearmanr(self.predictions, self.observations)[0])
        g = float(self._cv_ratio(mean_pred, mean_obs, std_pred, std_obs))
        z_obs, z_pred = (obs - mean_obs) / std_obs, (pred - mean_pred) / std_pred
        a = float(1 - np.sqrt(np.mean((z_pred - z_obs) ** 2)))
        score = 1 - np.hypot(np.hypot(rs - 1, g - 1), a - 1)
        if not np.all(np.isfinite([score, g])):
            raise _Undefined(_SPATIAL_TOO_EXTREME, value=(np.nan, rs, g, a))
        return float(score), rs, g, a

    @MetricRegistry.register(
        "Wasserstein Spatial Efficiency", "WASPAEF", "Wasserstein Spatial Efficiency (Gomez et al. 2024)",
        best=(0.0, 1.0, 1.0, 0.0),
        components=(
            ("WASPAEF", "score"),
            ("r", "Pearson correlation"),
            ("c", "ratio of standard deviations"),
            ("phi", "Wasserstein term"),
        ),
        overall_first=True,
        ratio=frozenset([2]),
        weighted=False,
    )
    def wasserstein_spatial_efficiency(self) -> Tuple[float, float, float, float]:
        """Wasserstein Spatial Efficiency (WASPAEF).

        Distance between a predicted map and an observed map. It combines the Pearson correlation, the ratio of standard deviations and a Wasserstein distance between the two sets of values, plus the gap between the means. The Wasserstein distance of order 2 between two sets of equal size is the square root of the mean squared gap between their sorted values. Here each set is first centred and scaled to standard deviation 1.

        Formula: sqrt((r - 1)^2 + (c - 1)^2 + phi^2), with r the Pearson correlation, c = std(pred) / std(obs) (model over reference) and phi = sqrt(mean((sort(zp) + g - sort(zo))^2)) = sqrt(g^2 + mean((sort(zp) - sort(zo))^2)). zo = (obs - mean(obs)) / std(obs), zp = (pred - mean(pred)) / std(pred) and g = (mean(pred) - mean(obs)) / std(obs). std is the population standard deviation (divides by N).
        Returns: the tuple (WASPAEF, r, c, phi).
        Range: the score is 0 and above. Best value: 0 for the score, (0, 1, 1, 0) for the tuple. Lower is better, unlike MSPAEF, SPAEF and Esp. Units: none.
        Needs: maps (or any paired 1-D data) that ErrorMetrics flattens to 1-D. Cell position is not used, there is no area weighting, and pairs with a NaN or an infinity are dropped.
        Undefined (NaN with a MetricWarning) when: there are fewer than 2 points, or either series is constant. All four values are NaN. If the predictions equal the observations, the result is the best value even for constant series. If the ratio of the standard deviations or the score is too large to store (for example one series near 1e300 and the other near 1e-300), the score, c and phi are NaN and r keeps its value.
        Names: Karpasitis, Hadjinicolaou and Zittis (2026) call this score WSPAEF.
        Notes: r does not change when either series is multiplied by a positive constant or shifted by a constant. phi does not change when the same constant is added to both series or when both are multiplied by the same positive constant. It does change when only one series is shifted or rescaled, because the mean gap then changes. c does not change when both series are multiplied by the same factor or when a constant is added to either series, up to rounding. Precision falls when the spread of a series is tiny next to its largest value (about 1e-12 of it or less), because digits are lost when the series is divided by its largest value.
            Gomez et al. (2024), Sect. 2.1.3-2.1.4, print phi as the Wasserstein distance of order 2, (sum |x_i - y_i|^2)^(1/2), "applied over the scaled vectors with variance equal to 1". They define the distance generally as the infimum of (E|X - Y|^p)^(1/p). This library reads that as follows. (1) Each series is sorted before pairing, because the distance between two empirical distributions pairs order statistics, and the paper says the distance does not consider the position of the values. (2) The sum is averaged (the 1/n of the expectation form), so the score does not grow with the number of grid cells. The printed sum omits 1/n. (3) Each series is centred and scaled to standard deviation 1, and the mean gap enters phi in units of the observation standard deviation, so the score has no units. This reproduces Gomez et al. Fig. 4 (see docs/spatial-behaviour.md). The text of the paper does not state the centring.
            Karpasitis et al. (2026) differ in three ways. Their text computes phi on the original (unscaled) values. Their code uses 1 - 1/std_ratio (the ratio inverted) and a scipy order-1 Wasserstein distance between 100-bin histograms of the raw values.
        Example: obs [2, 2, 4, 4, 6], pred [1, 2, 3, 5, 4] gives (0.5775, 0.7559, 0.9449, 0.5205).

        References:
            Gomez, Barboza, Hidalgo and Alfaro (2024). Comparison of indicators to evaluate the performance of climate models. International Journal of Climatology 44(13):4907-4924, Sect. 2.1.3-2.1.4. https://doi.org/10.1002/joc.8619
            Karpasitis, Hadjinicolaou and Zittis (2026). Geoscientific Model Development 19:345-367. https://doi.org/10.5194/gmd-19-345-2026
        """
        pred, obs, mean_pred, mean_obs, std_pred, std_obs = self._spatial_inputs("WASPAEF", need_means=False, own_scale=True)
        max_pred = np.float64(np.max(np.abs(self.predictions)))
        max_obs = np.float64(np.max(np.abs(self.observations)))
        r = float(np.corrcoef(pred, obs)[0, 1])
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            # c = (std_pred * max_pred) / (std_obs * max_obs), kept in mantissa and exponent so
            # that no intermediate product overflows when c itself can be stored.
            (m1, e1), (m2, e2) = np.frexp(std_pred), np.frexp(std_obs)
            (m3, e3), (m4, e4) = np.frexp(max_pred), np.frexp(max_obs)
            c = float(np.ldexp((m1 / m2) * (m3 / m4), int(e1) - int(e2) + int(e3) - int(e4)))
            # pred and obs were divided by their own largest absolute values, so the mean gap is
            # rebuilt on the raw scale: (mean_pred * max_pred - mean_obs * max_obs) / (std_obs * max_obs).
            # The z-scores do not depend on the division.
            z_obs, z_pred = np.sort((obs - mean_obs) / std_obs), np.sort((pred - mean_pred) / std_pred)
            ratio = np.ldexp(m3 / m4, int(e3) - int(e4))  # max_pred / max_obs
            g = float((mean_pred * ratio - mean_obs) / std_obs) if mean_pred != 0 else float(-mean_obs / std_obs)
            # sqrt(mean((z_pred + g - z_obs)^2)) = hypot(g, rms(z_pred - z_obs)), because each sorted z has mean 0.
            phi = float(np.hypot(g, np.sqrt(np.mean((z_pred - z_obs) ** 2))))
            score = float(np.hypot(np.hypot(r - 1, c - 1), phi))
        if not np.all(np.isfinite([score, c, phi])):
            raise _Undefined(_SPATIAL_TOO_EXTREME, value=(np.nan, r, c, phi))
        return score, r, c, phi
