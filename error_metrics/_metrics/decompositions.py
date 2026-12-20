"""Decompositions that split a total error into components."""

import numpy as np
from typing import Tuple

from .._helpers import (
    _ArgumentError, _SKILL_TOO_NEGATIVE, _Undefined, _mean, _name_list, _own_exponent, _points, _reject_complex, _std, bn,
)
from .._registry import MetricRegistry, _few_points_note, _spec


def _quantile_group_bounds(sorted_observations, n_bins):
    """Start and end positions of the n_bins groups of QuantileDecomposition in the sorted series.

    The sizes come from numpy.array_split. The upper edge of a group is its largest observation,
    and each pair goes to the lowest group whose edge is at or above its observation. Equal
    observations therefore share one group, and the groups stay contiguous in the sorted series.
    A group that takes no pair has equal start and end.
    """
    count = len(sorted_observations)
    sizes = np.full(n_bins, count // n_bins)
    sizes[: count % n_bins] += 1
    last = np.cumsum(sizes)
    edges = sorted_observations[last - 1]
    ends = np.searchsorted(sorted_observations, edges, side="right")
    return np.concatenate(([0], ends[:-1])), ends


def _quantile_empty_note(self, value, args, kwargs, abbr):
    """Domain check for QuantileDecomposition: groups that take no pair, from too few points or from ties."""
    n_bins = int(kwargs.get("n_bins", args[0] if args else _spec(abbr).per_bin_default))
    empty = self._quantile_empty_groups
    if empty == 0:
        return None
    if self.N < n_bins and empty == n_bins - self.N:
        return _few_points_note(self, value, args, kwargs, abbr)
    bins = "1 bin is" if empty == 1 else f"{empty} bins are"
    if self.N < n_bins:
        return f"{abbr} has {_points(self.N)} but {n_bins} bins, and equal observations stay in one bin, so {bins} empty."
    return f"{abbr} has {_points(self.N)} and {n_bins} bins, but equal observations stay in one bin, so {bins} empty."


class _DecompositionMetrics:
    """Decompositions that split a total error into components."""

    def _np_mean(self, values: np.ndarray) -> float:
        """``np.mean``, or with point_weights the weighted mean. A constant array gives its common value exactly."""
        if self._w is None:
            return values[0] if values.size and values.min() == values.max() else np.mean(values)
        return self._data_mean(values)

    def _spread(self, values: np.ndarray, mean: float) -> float:
        """Population standard deviation about ``mean``: the two-pass form, or sqrt(sum(w (x - mean)^2)) with point_weights."""
        if self._w is None:
            return _std(values, mean)
        return np.sqrt(np.sum(self._w * (values - mean) ** 2))

    def msd(self) -> float:
        """Calculate Mean Square Deviation. Available through msd_decomposition()."""
        return self._nan_mean(self.diff ** 2)

    def sb(self) -> float:
        """Calculate Systematic Bias. Available through msd_decomposition()."""
        if self._w is None:
            return bn.nanmean(self.diff) ** 2
        return self._residual_mean ** 2

    def nu(self) -> float:
        """Calculate Non-uniformity. Available through msd_decomposition()."""
        b1, _ = self.linear_regression()
        if self._pred_exponent:  # tiny predictions: (1 - b1)^2 overflows where the variance underflows, so square the product
            return ((1 - b1) * self._pred_std) ** 2
        return (1 - b1) ** 2 * self._pred_var

    def lc(self) -> float:
        """Calculate Lack of Correlation. Available through msd_decomposition()."""
        _, r2 = self.linear_regression()
        return (1 - r2) * self._obs_var

    @MetricRegistry.register(
        "MSD Decomposition", "MSDdecomposition", "Mean Square Deviation decomposition (Gauch, Hwang and Fick 2003)",
        best=(0.0, 0.0, 0.0, 0.0),
        components=(
            ("MSD", "mean square deviation"),
            ("SB", "squared bias"),
            ("NU", "non-unity slope"),
            ("LC", "lack of correlation"),
        ),
        overall_first=True,
        scale_degree=2,
        weighted=True,
    )
    def msd_decomposition(self) -> Tuple[float, float, float, float]:
        """MSD Decomposition (MSDdecomposition).

        Splits the mean square deviation (MSD) between predictions and observations into three additive components, the Gauch et al. (2003) split. The components are the squared bias, the non-unity slope and the lack of correlation.

        Formula: MSD = SB + NU + LC, with
            MSD = mean((pred - obs)^2)
            SB = mean(pred - obs)^2, the squared bias
            NU = (1 - b)^2 * Var(pred), where b is the slope of the least-squares regression of obs on pred
            LC = (1 - r2) * Var(obs), where r2 is the R-squared of that regression
        Var is the population variance (divides by N). With point_weights every mean, variance and the regression are weighted: each mean(x) is sum(w x), each Var is sum(w (x - mean)^2), and the regression is weighted least squares.
        Returns: the tuple (MSD, SB, NU, LC).
        Range: each component is 0 and above. Best value: (0, 0, 0, 0). Units: squared data units.
        Undefined (NaN with a MetricWarning) when: there are fewer than 2 points (NU and LC are NaN), the predictions are constant (NU and LC are NaN), or the observations are constant (LC is NaN). MSD and SB stay defined. If the predictions equal the observations, the result is (0, 0, 0, 0) even in those cases. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MSDdecomposition is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e154, 2e154, 3e154] and pred [2e154, 3e154, 4e154], MSDdecomposition is (1e308, 1e308, 0, 0). NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Notes: MSEsystematic regresses the predictions on the observations instead, and gives a different split.
        Example: obs [2, 2, 4, 4, 6], pred [1, 2, 3, 5, 4] gives (1.4, 0.36, 0.08, 0.96).

        References:
            Gauch, Hwang, and Fick (2003). Model evaluation by comparison of model-based predictions and measured values. Agronomy Journal 95(6):1442-1446. https://doi.org/10.2134/agronj2003.1442
        """
        total_msd = self.msd()
        sb_component = self.sb()
        nu_component = self.nu()
        lc_component = self.lc()
        return total_msd, sb_component, nu_component, lc_component

    @MetricRegistry.register(
        "SMA Decomposition", "SMAdecomposition", "SMA regression and error decomposition (Correndo et al. 2021)",
        best=(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        components=(
            ("slope", "slope of the SMA line"),
            ("intercept", "intercept of the SMA line"),
            ("MSE", "mean square error"),
            ("MLA", "lack of accuracy"),
            ("MLP", "lack of precision"),
            ("PLA", "MLA as a percent of the MSE"),
            ("PLP", "MLP as a percent of the MSE"),
        ),
        overall_first=False,
        scale_degree=(0, 1, 2, 2, 2, 0, 0),
        weighted=True,
    )
    def sma_decomposition(self) -> Tuple[float, float, float, float, float, float, float]:
        """SMA Decomposition (SMAdecomposition).

        Fits a standardized major axis (SMA) line of the predictions on the observations. It also splits the mean square error (MSE) into a lack of accuracy (MLA) and a lack of precision (MLP).

        Formula: with population standard deviations s and the Pearson correlation r (with point_weights, the weighted forms: means sum(w x), variances sum(w (x - mean)^2), and every mean below is a weighted mean),
            slope = sign(r) * s_pred / s_obs
            intercept = mean(pred) - slope * mean(obs)
            MSE = mean((pred - obs)^2)
            MLA = (mean(pred) - mean(obs))^2 + (s_pred - s_obs)^2
            MLP = 2 * s_pred * s_obs * (1 - r)
            PLA = 100 * MLA / MSE and PLP = 100 * MLP / MSE (both 0 when MSE is 0)
        Returns: the tuple (slope, intercept, MSE, MLA, MLP, PLA, PLP).
        Range: slope and intercept are any real number. MSE, MLA and MLP are 0 and above. PLA and PLP are 0 to 100. Best value: (1, 0, 0, 0, 0, 0, 0).
        Units: slope is unitless, intercept is in data units, MSE, MLA and MLP are in squared data units, PLA and PLP are percent.
        Undefined (NaN with a MetricWarning) when: there are fewer than 2 points, or either series is constant. Slope, intercept, MLP and PLP are NaN, and MSE, MLA and PLA stay defined. If the predictions equal the observations, the result is the best value even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, SMAdecomposition is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e154, 2e154, 3e154] and pred [2e154, 3e154, 4e154], SMAdecomposition starts with 1, 1e154, 1e308. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Notes: MSE = MLA + MLP, so PLA + PLP = 100.
        Example: obs [2, 2, 4, 4, 6], pred [1, 2, 3, 5, 4] gives (0.9449, -0.4017, 1.4, 0.3668, 1.0332, 26.2, 73.8).

        References:
            Correndo and coauthors (2021). Revisiting linear regression to test agreement in continuous predicted-observed datasets. Agricultural Systems 192:103194. https://doi.org/10.1016/j.agsy.2021.103194
        """
        mean_obs = self.obs_mean
        mean_sim = self.pred_mean

        std_obs = self._obs_std
        std_sim = self._pred_std

        r = self._pearson_r
        if np.isnan(r) or std_obs == 0:
            slope_sma = np.nan
        else:
            slope_sma = np.sign(r) * (std_sim / std_obs)
        intercept_sma = mean_sim - (slope_sma * mean_obs)

        mse = self._nan_mean(self.diff ** 2)
        mla = (mean_sim - mean_obs) ** 2 + (std_sim - std_obs) ** 2
        mlp = 2 * std_sim * std_obs * (1 - r)

        if mse == 0:
            pla = 0.0
            plp = 0.0
        elif not np.isfinite(mse):
            # A share of an infinite total would be 0, a finite value that is wrong.
            pla = np.nan
            plp = np.nan
        else:
            pla = (mla / mse) * 100
            plp = (mlp / mse) * 100

        return slope_sma, intercept_sma, mse, mla, mlp, pla, plp

    def linear_regression(self) -> Tuple[float, float]:
        """Perform linear regression of observations on predictions."""
        return self._linreg

    @MetricRegistry.register(
        "Bias-Variance Decomposition", "BVdecomposition", "Mean squared error split into squared bias and error variance (Hodson et al. 2021)",
        best=(0.0, 0.0, 0.0),
        components=(
            ("MSE", "mean squared error"),
            ("Bias^2", "squared bias"),
            ("Var(e)", "variance of the errors"),
        ),
        overall_first=True,
        scale_degree=2,
        weighted=True,
    )
    def bias_variance_decomposition(self) -> Tuple[float, float, float]:
        """Bias-Variance Decomposition (BVdecomposition).

        Splits the mean squared error (MSE) into the squared mean error (bias) and the variance of the errors. The two components add up to the MSE.

        Formula: MSE = Bias^2 + Var(e), with e = pred - obs, Bias = mean(e), MSE = mean(e^2) and Var(e) = mean((e - Bias)^2). Var is the population variance (divides by N). With point_weights each mean is the weighted mean sum(w x), so the identity still holds.
        Returns: the tuple (MSE, Bias^2, Var(e)).
        Range: each component is 0 and above. Best value: (0, 0, 0). Units: squared data units.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, BVdecomposition is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e154, 2e154, 3e154] and pred [2e154, 3e154, 4e154], BVdecomposition is (1e308, 1e308, 1.477e276). NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Example: obs [1, 3], pred [1, 2] gives (0.5, 0.25, 0.25).

        References:
            Hodson, Over and Foks (2021). Mean Squared Error, Deconstructed. Journal of Advances in Modeling Earth Systems 13(12):e2021MS002681, eq 13. https://doi.org/10.1029/2021MS002681
            Geman, Bienenstock and Doursat (1992). Neural Networks and the Bias/Variance Dilemma. Neural Computation 4(1):1-58. https://doi.org/10.1162/neco.1992.4.1.1
        """
        errors = self.predictions - self.observations
        mse = float(self._np_mean(errors ** 2))
        bias = float(self._np_mean(errors))
        variance = float(self._np_mean((errors - bias) ** 2))
        return mse, bias ** 2, variance

    @MetricRegistry.register(
        "Bias-Distribution-Sequence Decomposition", "BDSdecomposition", "Mean squared error split into bias, distribution and sequence components (Hodson et al. 2021)",
        best=(0.0, 0.0, 0.0, 0.0),
        components=(
            ("MSE", "mean squared error"),
            ("Bias^2", "squared bias"),
            ("Distribution", "error in the set of values, regardless of timing"),
            ("Sequence", "error in the order or timing of the values"),
        ),
        overall_first=True,
        scale_degree=2,
        weighted=False,
    )
    def bias_distribution_sequence_decomposition(self) -> Tuple[float, float, float, float]:
        """Bias-Distribution-Sequence Decomposition (BDSdecomposition).

        Splits the mean squared error (MSE) into three additive components. Bias^2 is the squared bias. Distribution is the error in the set of values, regardless of timing. Sequence is the error in the order or timing of the values.

        Formula: MSE = Bias^2 + Distribution + Sequence, with e = pred - obs and Bias = mean(e).
            Distribution = Var(w), where w = sort(pred) - sort(obs), both sorted ascending.
            Sequence = Var(e) - Var(w).
        Var is the population variance (divides by N).
        Returns: the tuple (MSE, Bias^2, Distribution, Sequence).
        Range: each component is 0 and above. Best value: (0, 0, 0, 0). Units: squared data units.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, BDSdecomposition is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e154, 2e154, 3e154] and pred [2e154, 3e154, 4e154], BDSdecomposition is (1e308, 1e308, 1.477e276, 0). NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits.
        Names: Hodson et al. (2021) also call it the bias-distribution-phase decomposition, once.
        Notes: Distribution is the error left when each prediction is matched to the observation of the same rank. Sequence is the extra error from the actual pairing. Sequence is never negative, because pairing the sorted series minimizes the sum of squared differences (rearrangement inequality). A tiny negative value from rounding is set to 0.
        Example: obs [1, 2, 3], pred [3, 1, 2] gives (2, 0, 0, 2). Both series hold the same values, so only the order is wrong.

        References:
            Hodson, Over and Foks (2021). Mean Squared Error, Deconstructed. Journal of Advances in Modeling Earth Systems 13(12):e2021MS002681, eq 23-31. https://doi.org/10.1029/2021MS002681
        """
        errors = self.predictions - self.observations
        sorted_errors = np.sort(self.predictions) - np.sort(self.observations)
        mse = float(np.mean(errors ** 2))
        bias = float(np.mean(errors))
        distribution = float(np.mean((sorted_errors - np.mean(sorted_errors)) ** 2))
        error_variance = float(np.mean((errors - bias) ** 2))
        if self._obs_constant and self._pred_constant and np.isfinite(distribution):
            distribution = 0.0  # one error value at every rank: its variance is 0, not the rounding residue of the mean
        sequence = error_variance - distribution
        if (self._obs_constant or self._pred_constant) and np.isfinite(sequence):
            sequence = 0.0  # the errors and the sorted errors are then the same values, so their variances are equal
        if sequence < 0:
            sequence = 0.0
        return mse, bias ** 2, distribution, sequence

    @MetricRegistry.register(
        "Quantile Decomposition", "QuantileDecomposition", "Mean squared error split by observation quantile bins (Hodson et al. 2021)",
        best=(0.0, 0.0, 0.0, 0.0, 0.0),
        components=(
            ("MSE", "mean squared error"),
            ("share_{k}", "share of the MSE in observation group {k}"),
        ),
        per_bin_default=4,
        overall_first=True,
        domain_note=_quantile_empty_note,
        scale_degree=2,
        weighted=False,
    )
    def quantile_decomposition(self, n_bins: int = 4) -> Tuple[float, ...]:
        """Quantile Decomposition (QuantileDecomposition).

        Splits the mean squared error (MSE) by the size of the observation. The pairs are sorted by observation and cut into n_bins groups of nearly equal size, from the lowest observations to the highest. Equal observations always fall in the same group. Each share is the component of the MSE that comes from one group.

        Formula: MSE = share_1 + ... + share_k, with k = n_bins, e = pred - obs, MSE = mean(e^2) and share_j = sum of e^2 over group j / N. Every share divides by the total N, so the shares add up to the MSE.
        Returns: the tuple (MSE, share_1, ..., share_k), of length n_bins + 1.
        Range: each component is 0 and above. Best value: all zeros, (0, ..., 0) with n_bins + 1 entries. Units: squared data units.
        Arguments: n_bins is the number of groups, an integer >= 1 (default 4). NumPy integers are accepted. Other values raise ValueError.
        Needs: a choice of n_bins. The value depends on n_bins, so compare values only when they use the same n_bins.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, QuantileDecomposition is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e154, 2e154, 3e154, 4e154] and pred [2e154, 3e154, 4e154, 5e154], QuantileDecomposition starts with 1e308, 2.5e307, 2.5e307. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits.
        Notes: The sort and numpy.array_split give the group sizes, so the first groups get one more pair when N is not a multiple of n_bins. The upper edge of a group is its largest observation. Each pair goes to the lowest group whose upper edge is at or above its observation, as in Hodson et al. (2021), eq 34, where a pair belongs to a group by its observed value. Equal observations therefore share one group, so a group can hold more pairs than its size, or none. The order of the rows changes the shares only by rounding. Hodson et al. (2021) use 4 groups (quartiles). A MetricWarning is raised when a group is empty, either because there are fewer points than bins or because equal observations fill the groups before it. The shares of empty groups are 0.
        Example: obs [2, 2, 4, 4, 6], pred [1, 2, 3, 5, 4] gives (1.4, 0.2, 0.4, 0.0, 0.8) and a MetricWarning, because both observations equal to 4 fall in group 2 and group 3 is empty.

        References:
            Hodson, Over and Foks (2021). Mean Squared Error, Deconstructed. Journal of Advances in Modeling Earth Systems 13(12):e2021MS002681, eq 32-35. https://doi.org/10.1029/2021MS002681
        """
        _reject_complex(n_bins, "n_bins")
        if isinstance(n_bins, (bool, np.bool_)) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
            raise _ArgumentError("n_bins must be an integer >= 1")
        n_bins = int(n_bins)
        order = np.argsort(self.observations, kind="stable")
        squared = (self.predictions - self.observations)[order] ** 2
        count = len(squared)
        starts, ends = _quantile_group_bounds(self.observations[order], n_bins)
        self._quantile_empty_groups = int(np.sum(starts == ends))  # read by _quantile_empty_note right after this call
        shares = [float(np.sum(squared[start:end])) / count for start, end in zip(starts, ends)]
        return (float(np.sum(squared)) / count, *shares)

    def _ols_fit_of_pred_on_obs(self) -> np.ndarray:
        """OLS fit of the predictions on the observations, P_hat = a + s * O.

        Used by MAEdecomposition and MSEsystematic. Undefined when there are
        fewer than 2 points or the observations are constant (no slope).
        """
        if self.N < 2:
            raise _Undefined("there are fewer than 2 points, so no regression line exists")
        obs, pred = self.observations, self.predictions
        if np.all(obs == obs[0]):
            raise _Undefined("the observations are constant, so the slope of the predictions on the observations is undefined")
        # Tiny observations next to ordinary predictions: the squares of their deviations underflow, so the slope is
        # fitted on the deviations multiplied by 2 ** own (exact) and multiplied by 2 ** own again.
        own = self._obs_exponent
        if self._w is not None:
            # Weighted least squares: the weighted means and sums replace the plain ones.
            obs_dev = np.ldexp(obs - self.obs_mean, own) if own else obs - self.obs_mean
            numerator = np.sum(self._w * obs_dev * (pred - self.pred_mean))
            denominator = np.sum(self._w * obs_dev ** 2)
            if not np.isfinite(numerator):
                raise _Undefined("a sum of products overflows")
            if not np.isfinite(denominator):
                raise _Undefined("a sum of squares overflows")
            slope = numerator / denominator
            if own:
                slope = np.ldexp(slope, own)
            return (self.pred_mean - slope * self.obs_mean) + slope * obs
        mean_obs, mean_pred = self._np_mean(obs), self._np_mean(pred)
        obs_dev = obs - mean_obs
        if own:
            obs_dev = np.ldexp(obs_dev, own)
        numerator = np.sum(obs_dev * (pred - mean_pred))
        denominator = np.sum(obs_dev ** 2)
        if not np.isfinite(numerator):
            raise _Undefined("a sum of products overflows")
        if not np.isfinite(denominator):
            raise _Undefined("a sum of squares overflows")
        slope = numerator / denominator
        if own:
            slope = np.ldexp(slope, own)
        intercept = mean_pred - slope * mean_obs
        return intercept + slope * obs

    @MetricRegistry.register(
        "MAE Decomposition", "MAEdecomposition", "Mean absolute error split into bias, proportionality and unsystematic components (Robeson and Willmott 2023)",
        best=(0.0, 0.0, 0.0, 0.0),
        components=(
            ("MAE", "mean absolute error"),
            ("MAE_b", "overall bias"),
            ("MAE_p", "proportionality error"),
            ("MAE_u", "unsystematic scatter"),
        ),
        overall_first=True,
        scale_degree=1,
        weighted=True,
    )
    def mae_decomposition(self) -> Tuple[float, float, float, float]:
        """MAE Decomposition (MAEdecomposition).

        Splits the mean absolute error (MAE) into three components: the overall bias, the proportionality error (the slope of the predictions on the observations is not 1) and the unsystematic scatter around the regression line. Each point's absolute error is shared among the three sources in proportion to the size of each source at that point. The three components add up to the MAE. It is the absolute-error counterpart of MSEsystematic.

        Formula: MAE = MAE_b + MAE_p + MAE_u, with P_hat = a + s * O the least-squares fit of the predictions on the observations, MBE = mean(P) - mean(O), and per point
            b = |MBE|, p_i = |P_hat_i - MBE - O_i|, u_i = |P_i - P_hat_i|
            MAE_x = (1 / N) * sum_i [w_i / (b + p_i + u_i)] * |P_i - O_i|, with w = b, p_i, u_i for x = b, p, u.
        N is the total number of pairs. A point with b + p_i + u_i = 0 has error 0 and is left out of the sums, as the paper states. With point_weights every (1 / N) sum is the weighted mean sum(w_i x_i) over all pairs (a point left out counts as 0), the means in MBE are weighted means, and P_hat is the weighted least-squares fit.
        Returns: the tuple (MAE, MAE_b, MAE_p, MAE_u).
        Range: each component is 0 and above. Best value: (0, 0, 0, 0). Units: data units.
        Undefined (NaN with a MetricWarning) when: there are fewer than 2 points, or the observations are constant (the slope of the predictions on the observations is undefined). All four values are NaN. If the predictions equal the observations, the result is (0, 0, 0, 0) even in those cases. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MAEdecomposition is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], MAEdecomposition is (1e199, 2.444e198, 4e198, 3.556e198). NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Notes: The authors' S1 File R and Matlab code does not leave out a point with b + p_i + u_i = 0 and returns NaN in that case.
        Example: obs [2, 2, 4, 4, 6], pred [1, 2, 3, 5, 4] gives (1.0, 0.3521, 0.2172, 0.4307).

        References:
            Robeson and Willmott (2023). Decomposition of the mean absolute error (MAE) into systematic and unsystematic components. PLoS ONE 18(2):e0279774, eq 8-17. https://doi.org/10.1371/journal.pone.0279774
            Robeson and Willmott (2023). S1 File, R and Matlab functions. https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0279774.s001
        """
        fitted = self._ols_fit_of_pred_on_obs()
        obs, pred = self.observations, self.predictions
        abs_error = np.abs(pred - obs)
        mbe = self._np_mean(pred) - self._np_mean(obs)
        bias = np.full(self.N, abs(mbe))
        proportional = np.abs(fitted - mbe - obs)
        unsystematic = np.abs(pred - fitted)
        total = bias + proportional + unsystematic
        used = total > 0
        scaled = np.zeros(self.N)
        scaled[used] = abs_error[used] / total[used]
        return (float(self._np_mean(abs_error)), float(self._np_mean(bias * scaled)),
                float(self._np_mean(proportional * scaled)), float(self._np_mean(unsystematic * scaled)))

    @MetricRegistry.register(
        "Systematic and Unsystematic MSE", "MSEsystematic", "Mean squared error split into systematic and unsystematic components (Willmott 1981)",
        best=(0.0, 0.0, 0.0),
        components=(
            ("MSE", "mean squared error"),
            ("MSE_s", "systematic component"),
            ("MSE_u", "unsystematic component"),
        ),
        overall_first=True,
        scale_degree=2,
        weighted=True,
    )
    def mse_systematic_unsystematic(self) -> Tuple[float, float, float]:
        """Systematic and Unsystematic MSE (MSEsystematic).

        Splits the mean squared error (MSE) into a systematic component, the error of the regression line against the observations, and an unsystematic component, the scatter of the predictions around that line. The two components add up to the MSE.

        Formula: MSE = MSE_s + MSE_u, with P_hat = a + s * O the least-squares fit of the predictions on the observations, MSE = mean((P - O)^2), MSE_s = mean((P_hat - O)^2) and MSE_u = mean((P - P_hat)^2). The sum rule holds exactly because the fit residuals are uncorrelated with O and P_hat. With point_weights every mean is the weighted mean sum(w x) and P_hat is the weighted least-squares fit, so the sum rule still holds.
        Returns: the tuple (MSE, MSE_s, MSE_u).
        Range: each component is 0 and above. Best value: (0, 0, 0). Units: squared data units.
        Undefined (NaN with a MetricWarning) when: there are fewer than 2 points, or the observations are constant (the slope of the predictions on the observations is undefined). All three values are NaN. If the predictions equal the observations, the result is (0, 0, 0) even in those cases. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MSEsystematic is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e154, 2e154, 3e154] and pred [2e154, 3e154, 4e154], MSEsystematic is (1e308, 1e308, 2.954e276). NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Notes: MSDdecomposition (Gauch et al. 2003) regresses the observations on the predictions and splits into bias, non-unity slope and lack of correlation. It gives a different split.
        Example: obs [2, 2, 4, 4, 6], pred [1, 2, 3, 5, 4] gives (1.4, 0.5429, 0.8571).

        References:
            Willmott (1981). On the validation of models. Physical Geography 2(2):184-194. https://doi.org/10.1080/02723646.1981.10642213
            Robeson and Willmott (2023). Decomposition of the mean absolute error (MAE) into systematic and unsystematic components. PLoS ONE 18(2):e0279774, eq 4-6. https://doi.org/10.1371/journal.pone.0279774
        """
        fitted = self._ols_fit_of_pred_on_obs()
        obs, pred = self.observations, self.predictions
        return (float(self._np_mean((pred - obs) ** 2)), float(self._np_mean((fitted - obs) ** 2)),
                float(self._np_mean((pred - fitted) ** 2)))

    @MetricRegistry.register(
        "Kobayashi-Salam MSD Decomposition", "KSdecomposition", "Mean squared deviation split into squared bias, squared difference between standard deviations and lack of correlation (Kobayashi and Salam 2000)",
        best=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        components=(
            ("MSD", "mean squared deviation"),
            ("SB", "squared bias"),
            ("SDSD", "squared difference between the standard deviations"),
            ("LCS", "lack of positive correlation, weighted by the standard deviations"),
            ("SB/MSD", "share of the MSD from SB"),
            ("SDSD/MSD", "share of the MSD from SDSD"),
            ("LCS/MSD", "share of the MSD from LCS"),
        ),
        overall_first=True,
        weighted=False,
    )
    def kobayashi_salam_decomposition(self) -> Tuple[float, float, float, float, float, float, float]:
        """Kobayashi-Salam MSD Decomposition (KSdecomposition).

        Splits the mean squared deviation (MSD) between predictions and observations into three additive components. The components are the squared bias (SB), the squared difference between the standard deviations (SDSD) and the lack of positive correlation weighted by the standard deviations (LCS). The tuple also gives each component's share of the MSD.

        Formula: MSD = SB + SDSD + LCS, with s = predictions, m = observations (eq 24) and
            MSD = mean((s - m)^2)
            SB = (mean(s) - mean(m))^2
            SDSD = (SD_s - SD_m)^2
            LCS = 2 * SD_s * SD_m * (1 - r) = 2 * (SD_s * SD_m - cov(s, m))
        SD and cov are population values (divide by N), as the paper defines them (eq 17-19), and r = cov / (SD_s * SD_m). LCS is computed from the covariance. This equals the paper's form whenever r is defined, and it stays defined when a series is constant.
        Returns: the tuple (MSD, SB, SDSD, LCS, SB/MSD, SDSD/MSD, LCS/MSD). The last three are each component's share of the MSD, as in Gupta et al. (2009) eq 6. The three shares add up to 1, and are all 0 when the MSD is 0.
        Range: MSD, SB, SDSD and LCS are 0 and above. Each share is 0 to 1. Best value: (0, 0, 0, 0, 0, 0, 0). Units: squared data units for the first four, none for the shares.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Constant series and a single point are defined. Extreme values give NaN for a squared-unit component whose true value is above about 1.8e308 or below about 5e-324, which does not fit in a float.
        Notes: LCS is 0 whenever either standard deviation is 0, so the correlation itself is not needed. SB + SDSD equals the MLA of SMAdecomposition and LCS equals its MLP. This method gives SB and SDSD separately. Values are scaled by the largest absolute value first, so the three shares stay exact at any scale, while the four squared-unit components are NaN for extreme values.
        Example: obs [2, 2, 4, 4, 6], pred [1, 2, 3, 5, 4] gives (1.4, 0.36, 0.0068, 1.0332, 0.2571, 0.0049, 0.738).

        References:
            Kobayashi and Salam (2000). Comparing simulated and measured values using mean squared deviation and its components. Agronomy Journal 92(2):345-352, eq 13, 15, 17-19, 21, 22 and 24. https://doi.org/10.2134/agronj2000.922345x
            Gupta, Kling, Yilmaz and Martinez (2009). Decomposition of the mean squared error and NSE performance criteria: Implications for improving hydrological modelling. https://doi.org/10.1016/j.jhydrol.2009.08.003, eq 5-6.
        """
        scale = self._common_scale
        if scale == 0 or self._is_perfect:
            return (0.0,) * 7
        pred = self.predictions / scale
        obs = self.observations / scale
        mean_pred, mean_obs = _mean(pred), _mean(obs)
        own_pred, own_obs = _own_exponent(pred), _own_exponent(obs)
        if own_pred or own_obs:
            # A series that is tiny next to the other one: its spread and the covariance are formed on the series
            # multiplied by its own power of two (exact) and scaled back, as the squares would underflow.
            unit_pred, unit_obs = np.ldexp(pred, own_pred), np.ldexp(obs, own_obs)
            unit_mean_pred, unit_mean_obs = _mean(unit_pred), _mean(unit_obs)
            sd_pred = np.ldexp(_std(unit_pred, unit_mean_pred), -own_pred)
            sd_obs = np.ldexp(_std(unit_obs, unit_mean_obs), -own_obs)
            cov = np.ldexp(np.mean((unit_pred - unit_mean_pred) * (unit_obs - unit_mean_obs)), -own_pred - own_obs)
        else:
            sd_pred, sd_obs = _std(pred, mean_pred), _std(obs, mean_obs)
            cov = np.mean((pred - mean_pred) * (obs - mean_obs))
        msd = np.mean((pred - obs) ** 2)
        sb = (mean_pred - mean_obs) ** 2
        sdsd = (sd_pred - sd_obs) ** 2
        lcs = max(0.0, 2.0 * (sd_pred * sd_obs - cov))
        if msd == 0:
            shares = (0.0, 0.0, 0.0)
        else:
            shares = (sb / msd, sdsd / msd, lcs / msd)
        # Scaled components are in units of scale^2. Multiply back one factor at a time.
        components, too_small, too_large = [], [], []
        for name, component in zip(("MSD", "SB", "SDSD", "LCS"), (msd, sb, sdsd, lcs)):
            with np.errstate(all="ignore"):
                restored = float(component * scale * scale)
            if not np.isfinite(restored):
                too_large.append(name)
                restored = np.nan
            elif restored == 0 and component > 0:
                too_small.append(name)
                restored = np.nan
            components.append(restored)
        result = (*components, *(float(x) for x in shares))
        if too_small or too_large:
            clauses = [f"{_name_list(names)} {'is' if len(names) == 1 else 'are'} too {size} to store as a float"
                       for names, size in ((too_large, "large"), (too_small, "small")) if names]
            raise _Undefined(", and ".join(clauses), value=result)
        return result

    @MetricRegistry.register(
        "Murphy NSE Decomposition", "NSEdecomposition", "Skill score against the observation mean (NSE) split into correlation, conditional bias and unconditional bias terms (Murphy 1988)",
        best=(1.0, 1.0, 0.0, 0.0),
        components=(
            ("SS", "skill score, equals NSE"),
            ("A", "correlation strength"),
            ("B", "conditional bias"),
            ("C", "unconditional bias"),
        ),
        overall_first=True,
        weighted=True,
    )
    def nse_decomposition(self) -> Tuple[float, float, float, float]:
        """Murphy NSE Decomposition (NSEdecomposition).

        Writes the skill score of the predictions against the observation mean as a correlation term minus two bias terms. In this library that skill score is the Nash-Sutcliffe efficiency (NSE).

        Formula: SS = A - B - C (Murphy 1988, eq 12), with s_f, s_x the population standard deviations of the predictions and observations, r their Pearson correlation and
            SS = 1 - MSE / s_x^2, MSE = mean((pred - obs)^2)
            A = r^2, the correlation strength
            B = (r - s_f / s_x)^2, the conditional bias (the reliability of the predictions)
            C = ((mean(pred) - mean(obs)) / s_x)^2, the unconditional bias
        With point_weights every mean, s_f, s_x and r are the weighted forms: means sum(w x), s = sqrt(sum(w (x - mean)^2)) and r = sum(w (f - mean(f)) (x - mean(x))) / (s_f * s_x).
        Murphy eq 11 and Gupta et al. (2009) eq 4 write the same sum as 2 * alpha * r - alpha^2 - beta_n^2, with alpha = s_f / s_x and beta_n = (mean(pred) - mean(obs)) / s_x.
        Returns: the tuple (SS, A, B, C). SS equals the NSE metric.
        Range: SS is 1 or below, with no lower limit. A is 0 to 1. B and C are 0 and above. Best value: (1, 1, 0, 0). Units: none.
        Undefined (NaN with a MetricWarning) when: the observations are constant (all four values are NaN), or there are fewer than 2 points (all four values are NaN). When only the predictions are constant, r is undefined, so A and B are NaN while SS and C stay defined. When the observations vary far less than the errors, SS is below about -1e308 and cannot be stored, so SS is NaN while A, B and C are kept where they can be stored. If the predictions equal the observations, the result is (1, 1, 0, 0).
        Notes: Values are scaled by the largest absolute value first, so huge or tiny values do not overflow or underflow.
        Example: obs [2, 2, 4, 4, 6], pred [1, 2, 3, 5, 4] gives (0.375, 0.5714, 0.0357, 0.1607).

        References:
            Murphy (1988). Skill scores based on the mean square error and their relationships to the correlation coefficient. Monthly Weather Review 116:2417-2424, eq 11-12. https://doi.org/10.1175/1520-0493(1988)116<2417:SSBOTM>2.0.CO;2
            Gupta, Kling, Yilmaz and Martinez (2009). Decomposition of the mean squared error and NSE performance criteria: Implications for improving hydrological modelling. https://doi.org/10.1016/j.jhydrol.2009.08.003, eq 3-4.
        """
        obs, pred = self.observations, self.predictions
        if self.N < 2:
            raise _Undefined("there are fewer than 2 points")
        if np.all(obs == obs[0]):
            raise _Undefined("the observations are constant, so the observation standard deviation is 0")
        scale = self._common_scale
        pred, obs = pred / scale, obs / scale
        mean_pred, mean_obs = self._data_mean(pred), self._data_mean(obs)
        # A series that is tiny next to the other one has squares that underflow. r and the spread of each series are
        # taken on the series multiplied by its own power of two (exact); r does not change, and a spread is scaled back.
        own_pred, own_obs = _own_exponent(pred), _own_exponent(obs)
        if own_pred or own_obs:
            unit_pred, unit_obs = np.ldexp(pred, own_pred), np.ldexp(obs, own_obs)
            unit_mean_pred, unit_mean_obs = self._data_mean(unit_pred), self._data_mean(unit_obs)
        else:
            unit_pred, unit_obs, unit_mean_pred, unit_mean_obs = pred, obs, mean_pred, mean_obs
        unit_sd_pred, unit_sd_obs = self._spread(unit_pred, unit_mean_pred), self._spread(unit_obs, unit_mean_obs)
        sd_pred = np.ldexp(unit_sd_pred, -own_pred) if own_pred else unit_sd_pred
        sd_obs = np.ldexp(unit_sd_obs, -own_obs) if own_obs else unit_sd_obs
        pred_constant = bool(np.all(pred == pred[0]))
        if pred_constant:
            r = np.nan
        elif self._w is None:
            r = np.corrcoef(unit_pred, unit_obs)[0, 1]
        elif not (unit_sd_pred > 0 and unit_sd_obs > 0):
            r = np.nan
        else:
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                cov = np.sum(self._w * (unit_pred - unit_mean_pred) * (unit_obs - unit_mean_obs))
                r = float(np.clip(cov / unit_sd_pred / unit_sd_obs, -1.0, 1.0))
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            skill = 1.0 - self._np_mean((pred - obs) ** 2) / sd_obs ** 2
            c_term = ((mean_pred - mean_obs) / sd_obs) ** 2
            b_term = np.nan if pred_constant else (r - sd_pred / sd_obs) ** 2
        a_term = np.nan if pred_constant else float(r ** 2)
        if not np.isfinite(skill):
            # Observations vary, but far less than the errors: SS is below -1e308.
            components = (np.nan, a_term, float(b_term) if np.isfinite(b_term) else np.nan,
                     float(c_term) if np.isfinite(c_term) else np.nan)
            raise _Undefined(_SKILL_TOO_NEGATIVE, value=components)
        return (float(skill), a_term, float(b_term), float(c_term))
