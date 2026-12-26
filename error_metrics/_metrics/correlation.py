"""Correlation and agreement metrics."""

import numpy as np
from typing import Tuple

from .._helpers import _Undefined, _safe_divide, _sum_overflows
from .._registry import MetricRegistry


def _mean_abs_difference_all_pairs(pred, obs):
    """mean(|pred_j - obs_i|) over all N x M pairs, in O(N log N) time and O(N) memory.

    Sorts pred and uses prefix sums. For each obs value with k predictions below it, the sum
    over j of |pred_j - obs_i| is obs_i * k - S[k] + (S[N] - S[k]) - obs_i * (N - k).
    """
    centre = 0.5 * (np.mean(pred) + np.mean(obs))  # differences do not change; centring limits cancellation
    pred = np.sort(pred - centre)
    obs = obs - centre
    n = pred.size
    prefix = np.concatenate(([0.0], np.cumsum(pred)))
    k = np.searchsorted(pred, obs, side="left")
    below = obs * k - prefix[k]
    above = (prefix[n] - prefix[k]) - obs * (n - k)
    return float(np.sum(below + above) / (n * obs.size))


_DCOR_CONDITION_LIMIT = 1e6  # above this the float result may lose about 1e-9 relative or more to cancellation
_DCOR_EXACT_MAX_N = 20000  # the exact integer path costs about 14 us per point, so it is used up to this size only


def _dcor_scale(values):
    """Scale into [-1, 1] by an exact power of 2. Returns None for a constant series.

    dCor does not change under scaling, so this keeps squares and sums finite for any finite input.
    """
    v = np.asarray(values, dtype=float)
    if v.min() == v.max():
        return None
    _, e = np.frexp(np.max(np.abs(v)))
    return np.ldexp(v, -int(e))


def _dcor_prepare(values):
    """Scale as in _dcor_scale, then shift by the mean and rescale into [-1, 1]. Returns None for a constant series."""
    v = _dcor_scale(values)
    if v is None:
        return None
    v = v - v.mean()
    _, e = np.frexp(np.max(np.abs(v)))
    return np.ldexp(v, -int(e))


def _to_exact_ints(v):
    """Return v * 2^k as an object array of Python ints, with k the smallest power that makes every value an integer."""
    m, e = np.frexp(v)
    m = np.ldexp(m, 53).astype(np.int64)  # v = m * 2^(e - 53), m exact
    e = e.astype(np.int64) - 53
    low = int(e[m != 0].min()) if np.any(m != 0) else 0
    return np.array([int(a) << int(b - low) for a, b in zip(m, e)], dtype=object)


def _abs_row_sums(x):
    """Return a_i = sum_j |x_i - x_j| for every i, in O(N log N) by sorting. Works for float arrays and for object arrays of ints (exact)."""
    n = x.size
    order = np.argsort(x, kind="stable")
    xs = x[order]
    cs = np.cumsum(xs)
    k = np.arange(n)
    if x.dtype == object:
        k = k.astype(object)
    sums_sorted = xs * (2 * k - n + 2) - 2 * cs + cs[-1]
    out = np.empty(n, dtype=x.dtype)
    out[order] = sums_sorted
    return out


def _stable_group_order(group):
    """Stable argsort of non-negative integers, by 16-bit radix passes (faster than a comparison sort)."""
    if group.size == 0 or int(group.max()) < 65536:
        return np.argsort(group.astype(np.uint16), kind="stable")
    low = np.argsort((group & 0xFFFF).astype(np.uint16), kind="stable")
    high = np.argsort((group[low] >> 16).astype(np.uint16), kind="stable")
    return low[high]


def _abs_product_pair_sum(x, y):
    """Return sum over pairs i < j of |x_i - x_j| * |y_i - y_j|, in O(N log N) time and O(N) memory.

    Sort by x. For a pair with x_i <= x_j the term is (x_j - x_i)(y_j - y_i) * sign(y_j - y_i), so
    the sum is 2 * (pairs with y_i < y_j) - (all pairs). The first part is accumulated level by level
    of a bottom-up merge sort: inside each pair of blocks, the elements of the left block with a smaller
    y rank are summed by cumulative sums of 1, x, y and x*y (Chaudhuri and Hu 2019; Huo and Szekely 2016).
    Ties in x or y give a zero term, so their order does not matter.
    Works for float arrays and for object arrays of ints (exact).
    """
    n = x.size
    exact = x.dtype == object
    one, zero = (1, 0) if exact else (1.0, 0.0)
    order = np.argsort(x, kind="stable")
    xs = x[order]
    ys = y[order]
    by_y = np.argsort(ys, kind="stable")  # positions in x order, listed in increasing y
    base_cols = (np.full(n, one, dtype=x.dtype), xs, ys, xs * ys)
    less_total = zero
    w = 1
    while w < n:
        perm = by_y[_stable_group_order(by_y // (2 * w))]  # block by block, increasing y inside each block
        right = ((perm // w) & 1).astype(bool)
        left_sorted = (~right).astype(x.dtype) if not exact else (~right).astype(np.int64).astype(object)
        starts = (perm // (2 * w)) * (2 * w)
        sums = []
        for col in base_cols:
            c = np.concatenate(([zero], np.cumsum(col[perm] * left_sorted)))
            sums.append(c[1:] - c[starts])
        cnt, sx, sy, sxy = (s_[right] for s_ in sums)
        xj = xs[perm][right]
        yj = ys[perm][right]
        less_total += np.sum(cnt * xj * yj - xj * sy - yj * sx + sxy)
        w *= 2
    all_pairs = n * np.sum(xs * ys) - np.sum(xs) * np.sum(ys)
    return 2 * less_total - all_pairs


def _dcov2_numerators(x, y, row_x=None, row_y=None):
    """Return n^4 * dCov^2(x, y) as S1 + S2 - 2 * S3 pieces (n^2 * cross, (sum a)(sum b), n * sum_i a_i b_i), where
    cross = sum over all ordered pairs of |dx||dy|. Row sums already computed by _abs_row_sums can be passed in."""
    n = x.size
    cross = 2 * (_abs_product_pair_sum(x, y) if x is not y else n * np.sum(x * x) - np.sum(x) ** 2)
    if row_x is None:
        row_x = _abs_row_sums(x)
    if row_y is None:
        row_y = row_x if y is x else _abs_row_sums(y)
    return n * n * cross, np.sum(row_x) * np.sum(row_y), n * np.sum(row_x * row_y)


def _dcor_exact(x, y):
    """Exact distance correlation of two float series (scaled by powers of 2), using Python integers. Slow: for ill-conditioned inputs only."""
    from fractions import Fraction

    xi = _to_exact_ints(x)
    yi = _to_exact_ints(y)

    def dcov4(a, b):
        s1, s2, s3 = _dcov2_numerators(a, b)
        return s1 + s2 - 2 * s3

    d_xy, d_xx, d_yy = dcov4(xi, yi), dcov4(xi, xi), dcov4(yi, yi)
    if d_xx == 0 or d_yy == 0:
        return np.nan
    ratio = float(Fraction(d_xy * d_xy, d_xx * d_yy))  # dCor^4
    return float(min(ratio ** 0.25, 1.0))


class _CorrelationMetrics:
    """Correlation and agreement metrics."""

    @MetricRegistry.register("Correlation Coefficient", "R", "Pearson correlation coefficient", best=1.0, scale_degree=0, weighted=True)
    def correlation_coefficient(self) -> float:
        """Pearson Correlation Coefficient (R).

        Strength of the linear relationship between the predictions and the observations.

        Formula: cov(pred, obs) / (std(pred) * std(obs)), computed with numpy.corrcoef(pred, obs)[0, 1]. With point_weights the covariance and the standard deviations are the weighted population forms.
        Range: -1 to 1. Best value: 1. Units: none.
        Undefined (NaN with a MetricWarning) when: there is only 1 point or either series is constant. If pred equals obs exactly, the result is 1 even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, R is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], R is 0.9979. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Notes: R ignores bias and scale, so pred = 2 * obs + 5 also gives 1. R is -1 for an inverted series.
        Example: obs [1, 3, 2, 4], pred [1, 2, 3, 5] gives 0.8315.

        References:
            NumPy maintainers (undated). numpy.corrcoef. https://numpy.org/doc/stable/reference/generated/numpy.corrcoef.html
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/R.html (same formula).
        """
        return self._pearson_r

    @MetricRegistry.register(
        "Spearman Rank Correlation", "SpearmanR", "Spearman rank correlation coefficient",
        best=1.0,
        weighted=False,
    )
    def spearman_r(self) -> float:
        """Spearman Rank Correlation (SpearmanR).

        Strength of the monotonic relationship between the predictions and the observations, computed on their ranks.

        Formula: Pearson correlation of rank(pred) and rank(obs). Tied values get the average of their ranks (scipy.stats.spearmanr).
        Range: -1 to 1. Best value: 1. Units: none.
        Undefined (NaN with a MetricWarning) when: there is only 1 point or either series is constant. If pred equals obs exactly, the result is 1 even for constant series.
        Notes: Only the order of the values matters, so a monotonic curve such as pred = exp(obs) gives 1.
        Example: obs [1, 3, 2, 4], pred [1, 2, 3, 5] gives 0.8.

        References:
            Spearman, C. (1904). The Proof and Measurement of Association between Two Things. https://doi.org/10.2307/1412159
            SciPy maintainers (undated). scipy.stats.spearmanr. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html
        """
        from scipy import stats
        return stats.spearmanr(self.predictions, self.observations)[0]

    @MetricRegistry.register(
        "Kendall Tau Correlation", "KendallTau", "Kendall's tau rank correlation coefficient",
        best=1.0,
        weighted=False,
    )
    def kendall_tau(self) -> float:
        """Kendall Tau Correlation (KendallTau).

        Agreement between the order of the predictions and the order of the observations, from pair counts.

        Formula: tau-b = (C - D) / sqrt((C + D + Tp) * (C + D + To)), over all pairs of points. C is the number of concordant pairs (both series order the pair the same way), D the number of discordant pairs, Tp the pairs tied only in pred, To the pairs tied only in obs. Computed with scipy.stats.kendalltau (variant "b"). With no ties this is (C - D) / (N * (N - 1) / 2).
        Range: -1 to 1. Best value: 1. Units: none.
        Undefined (NaN with a MetricWarning) when: there is only 1 point or either series is entirely tied. If pred equals obs exactly, the result is 1 even for constant series.
        Example: obs [1, 3, 2, 4], pred [1, 2, 3, 5] gives 0.6667 (5 concordant pairs, 1 discordant pair, 6 pairs).

        References:
            Kendall, M. G. (1938). A New Measure of Rank Correlation. https://doi.org/10.1093/biomet/30.1-2.81
            SciPy maintainers (undated). scipy.stats.kendalltau. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kendalltau.html
        """
        from scipy.stats import kendalltau
        correlation, _ = kendalltau(self.observations, self.predictions, nan_policy='omit')
        return correlation

    @MetricRegistry.register("Lin's Concordance Correlation", "LCCC", "Measure of agreement", best=1.0, scale_degree=0, weighted=True)
    def lccc(self) -> float:
        """Lin's Concordance Correlation Coefficient (LCCC).

        Agreement between the predictions and the observations along the 1:1 line. It drops when the means differ, the spreads differ, or the correlation is low.

        Formula: 2 * cov(pred, obs) / (var(pred) + var(obs) + (mean(pred) - mean(obs))^2), using population (divisor N) moments.
        Range: -1 to 1. Best value: 1. Units: none.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Two constant series with different values give 0, not NaN. If pred equals obs exactly, the result is 1 even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, LCCC is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], LCCC is 0.9917. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Notes: Lambda has the same value when the covariance is not negative. For a negative covariance, lambda is 0 and LCCC is negative.
        Example: obs [1, 3, 2, 4], pred [1, 2, 3, 5] gives 0.7857.

        References:
            Lin, L. I-K. (1989). A Concordance Correlation Coefficient to Evaluate Reproducibility. https://doi.org/10.2307/2532051
        """
        return self._concordance(kappa=False)

    @MetricRegistry.register("Confidence Index", "CI", "Confidence Index", best=1.0, scale_degree=0, weighted=True)
    def confidence_index(self) -> float:
        """Confidence Index (CI).

        Product of the Pearson correlation and Willmott's index of agreement.

        Formula: R * WIA.
        Range: -1 to 1. Best value: 1. Units: none.
        Undefined (NaN with a MetricWarning) when: R is undefined (only 1 point, either series constant). If pred equals obs exactly, the result is 1 even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, CI is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], CI is 0.9938. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Notes: Conceição (2004) quotes the classes of Camargo and Sentelhas (1997): above 0.85 optimal, 0.76 to 0.85 very good, 0.66 to 0.75 good, 0.51 to 0.65 fair, 0.41 to 0.50 poor, below 0.40 very poor. The source assigns no class to 0.40 to 0.41.
        Example: obs [1, 3, 2, 4], pred [1, 2, 3, 5] gives 0.7391.

        References:
            Camargo and Sentelhas (1997). Avaliação do desempenho de diferentes métodos de estimativa da evapotranspiração potencial no Estado de São Paulo, Brasil. Revista Brasileira de Agrometeorologia 5(1):89-97. No DOI exists; the repository record is https://repositorio.usp.br/item/000977579 (metadata only; the full text was not read).
            Conceição (2004). XXXIII Congresso Brasileiro de Engenharia Agrícola (CONBEA). https://www.alice.cnptia.embrapa.br/alice/bitstream/doc/539628/1/ID5869.pdf (quotes c = r * d from Camargo and Sentelhas (1997)).
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/CI.html (same formula).
        """
        # Calculate Pearson correlation (R)
        r = self.correlation_coefficient()
        
        # Calculate Willmott's Index (WI)
        wi = self.willmotts_index_of_agreement()
        
        # Calculate Confidence Index
        return r * wi

    @MetricRegistry.register("Coefficient of Determination", "R2", "R-squared", best=1.0, scale_degree=0, weighted=True)
    def coefficient_of_determination(self) -> float:
        """Coefficient of Determination (R2).

        Squared Pearson correlation between the predictions and the observations.

        Formula: r^2, where r is the Pearson correlation of pred and obs.
        Range: 0 to 1. Best value: 1. Units: none.
        Undefined (NaN with a MetricWarning) when: there is only 1 point or either series is constant. If pred equals obs exactly, the result is 1 even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, R2 is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], R2 is 0.9959. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Notes: R2 ignores the sign of the correlation, so an inverted series (obs [1, 2, 3, 4], pred [4, 3, 2, 1]) scores 1. It also ignores bias and scale. scikit-learn r2_score computes 1 - SSE/SST, which is NSE here, not this metric.
        Example: obs [1, 3, 2, 4], pred [1, 2, 3, 5] gives 0.6914.

        References:
            Moriasi and coauthors (2007). Model evaluation guidelines for systematic quantification of accuracy in watershed simulations. Trans. ASABE 50(3):885-900. https://doi.org/10.13031/2013.23153
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 5. https://doi.org/10.1016/j.rser.2014.07.117
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/R2.html (differs: permetrics computes 1 - SSE/SST; this library uses the squared Pearson r since 0.2.0).
        """
        return float(self._pearson_r ** 2)

    @MetricRegistry.register(
        "Willmott's Index of Agreement", "WIA", "Willmott's Index of Agreement",
        best=1.0,
        scale_degree=0,
        weighted=True,
    )
    def willmotts_index_of_agreement(self) -> float:
        """Willmott's Index of Agreement (WIA).

        Squared error divided by the largest squared error that deviations from the observation mean can produce. 1 is a perfect match.

        Formula: 1 - sum((pred - obs)^2) / sum((|pred - mean(obs)| + |obs - mean(obs)|)^2)
        Range: 0 to 1. Best value: 1. Units: none.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Constant observations do not give NaN (the value is 0 unless pred equals obs, which gives 1). Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, WIA is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], WIA is 0.9959. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Example: obs [1, 3, 2, 4], pred [1, 2, 3, 5] gives 0.8889.

        References:
            Willmott (1981). On the validation of models. https://doi.org/10.1080/02723646.1981.10642213
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/WI.html (same formula).
        """
        numerator = self._nan_sum((self.predictions - self.observations) ** 2)
        denominator = self._nan_sum((np.abs(self.predictions - self.obs_mean) + 
                                    np.abs(self.observations - self.obs_mean)) ** 2)
        if not np.isfinite(numerator):
            raise _Undefined("a sum of squares overflows")
        if not np.isfinite(denominator):
            raise _Undefined("a sum of squares overflows")
        # 1 - SSE / D is in [0, 1] in exact arithmetic; rounding can leave it 2e-16 outside. NaN stays NaN.
        return float(np.clip(1 - _safe_divide(numerator, denominator), 0.0, 1.0))

    @MetricRegistry.register(
        "Refined Index of Agreement", "WIAr", "Refined Index of Agreement (Willmott et al. 2012)",
        best=1.0,
        scale_degree=0,
        weighted=True,
    )
    def refined_index_of_agreement(self) -> float:
        """Refined Index of Agreement (WIAr).

        Willmott's refined index. It uses absolute errors, so large errors weigh less than in WIA.

        Formula: with A = sum(|pred - obs|) and B = 2 * sum(|obs - mean(obs)|), the value is 1 - A / B if A <= B, and B / A - 1 if A > B (eq 5).
        Range: -1 to 1. Best value: 1. Units: none.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Constant observations with a nonzero error give -1. If pred equals obs exactly, the result is 1 even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, WIAr is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1, 2, 3] and pred [1e308, 1e308, 1], WIAr is -1. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
        Example: obs [1, 3, 2, 4], pred [1, 2, 3, 5] gives 0.625.

        References:
            Willmott, Robeson and Matsuura (2012). A refined index of model performance. Int. J. Climatol. 32(13):2088-2094. https://doi.org/10.1002/joc.2419
        """
        # Mean of observed values
        Om = self.obs_mean
        
        # Constant 'c' value
        c = 2
        
        # Components of the formula
        A = self._nan_sum(np.abs(self.predictions - self.observations))
        B = c * self._nan_sum(np.abs(self.observations - Om))
        if self._diff_overflows:
            raise _Undefined("a difference overflows")
        if not (np.isfinite(A) and np.isfinite(B)):
            raise _Undefined("a sum overflows")

        if A <= B:
            dr = 1 - _safe_divide(A, B)
        else:
            dr = _safe_divide(B, A) - 1
        
        return dr

    @MetricRegistry.register("Berry-Mielke Index", "BM", "Berry & Mielke's agreement score", best=1.0, weighted=False)
    def berry_mielke_score(self) -> float:
        """Berry-Mielke Index (BM).

        Agreement between the predictions and the observations: one minus the mean paired absolute difference divided by the mean absolute difference over all prediction-observation pairs.

        Formula: 1 - delta / mu, with delta = (1/N) * sum_i |pred_i - obs_i| and mu = (1/N^2) * sum_i sum_j |pred_j - obs_i|.
        Range: -1 to 1. Best value: 1. Units: none.
        Undefined (NaN with a MetricWarning) when: never for finite data. If every value is the same number, pred equals obs and the result is 1.
        Notes: mu is computed by sorting the predictions and using prefix sums, so it takes O(N log N) time and O(N) memory. There is no constant in mu (Kyriakidis et al. 2015, eq 4-6). mu equals the average of delta over all N! ways of pairing the predictions with the observations. A value of 0 means no better than a random pairing, 1 is a perfect forecast, and a value below 0 is worse than a random pairing. Both series are divided by the largest absolute value first, because the ratio does not change under a common scale. Huge or tiny values then do not overflow or underflow.
        Example: obs [1, 3, 2, 4], pred [1, 2, 3, 5] gives 0.5.

        References:
            Berry and Mielke (1988). A generalization of Cohen's kappa agreement measure to interval measurement and multiple raters. Educational and Psychological Measurement 48:921-933. https://doi.org/10.1177/0013164488484007 (full text not read).
            Kyriakidis, Kukkonen, Karatzas, Papadourakis and Ware (2015). New Statistical Indices for Evaluating Model Forecasting Performance. Conference paper, Skiathos Island, Greece, pp. 105-118. https://www.researchgate.net/publication/301542011_New_Statistical_Indices_for_Evaluating_Model_Forecasting_Performance
        """
        scale = np.max(np.abs(np.concatenate((self.predictions, self.observations))))
        if scale == 0:
            raise _Undefined("every value is the same number")
        pred = self.predictions / scale
        obs = self.observations / scale
        delta = np.mean(np.abs(pred - obs))
        if self._pred_constant or self._obs_constant:
            mu = delta  # with one series constant, all N^2 pair distances are the N paired distances, so mu = delta
        else:
            mu = _mean_abs_difference_all_pairs(pred, obs)
        if mu == 0:
            raise _Undefined("every value is the same number")
        return float(1 - delta / mu)

    @MetricRegistry.register(
        "Distance Correlation", "dCor", "Distance correlation (Székely et al. 2007)",
        best=1.0,
        weighted=False,
    )
    def distance_correlation(self) -> float:
        """Distance Correlation (dCor).

        Dependence between the predictions and the observations. It detects linear and non-linear relationships, but not their direction: an inverted series scores 1.

        Formula: dCov(obs, pred) / sqrt(dCov(obs, obs) * dCov(pred, pred)), with dCov^2(x, y) = mean(A * B). A and B are the double-centered matrices of pairwise distances |x_i - x_j| and |y_i - y_j|. This is the biased (V-statistic) sample estimator of Szekely, Rizzo and Bakirov (2007), not the bias-corrected U-statistic.
        Range: 0 to 1. Best value: 1 (perfect dependence). Units: none.
        Undefined (NaN with a MetricWarning) when: there is only 1 point or either series is constant. If pred equals obs exactly, the result is 1 even for constant series. Extreme values do not give NaN: both series are rescaled by exact powers of 2 first, so any finite values work.
        Notes: Time is O(N log N) and memory is O(N); no N x N matrix is built. The sums of the double-centered formula are computed by sorting and prefix sums (Huo and Szekely 2016; Chaudhuri and Hu 2019): dCov^2 = mean(|dx||dy|) - 2 mean_i(a_i b_i) + mean(a) mean(b), where a_i and b_i are the row sums of the distance matrices, and the first term is a sum over pairs computed level by level of a merge sort with cumulative sums. Both series are shifted by their mean and scaled by a power of 2 first, because dCor does not change under shift and scale; this keeps the subtraction of large sums accurate. The float result is checked for cancellation (dCov^2 far smaller than the sums it is built from, as for unrelated or very sparse series); if the check fails and N <= 20000, dCor is recomputed exactly with Python integers (about 14 microseconds per point). Above that size the float result can be off by about 1e-9 relative for unrelated series and up to about 1e-7 relative (4e-11 absolute) for very sparse series. The estimator is biased upward in small samples. 10 unrelated random points average about 0.5, not 0, and 2 points always give 1.
        Example: obs [1, 3, 2, 4], pred [1, 2, 3, 5] gives 0.8573.

        References:
            Szekely, Rizzo, and Bakirov (2007). Measuring and testing dependence by correlation of distances. Annals of Statistics 35:2769-2794. https://doi.org/10.1214/009053607000000505
            Huo and Szekely (2016). Fast computing for distance covariance. Technometrics 58:435-447. https://doi.org/10.1080/00401706.2015.1054435
            Chaudhuri and Hu (2019). A fast algorithm for computing distance correlation. Computational Statistics and Data Analysis 135:15-24. https://doi.org/10.1016/j.csda.2019.01.016. The implementation follows the method of the dcor package (MIT licence, github.com/vnmabus/dcor) without depending on it.
        """
        if self.N < 2:
            return np.nan

        xs = _dcor_scale(self.observations)
        ys = _dcor_scale(self.predictions)
        if xs is None or ys is None:
            return np.nan
        x = _dcor_prepare(xs)
        y = _dcor_prepare(ys)

        n = x.size
        dcov2 = []
        worst = 0.0  # largest (sum of the absolute pieces) / (their signed sum): how much rounding error is amplified
        rows_x, rows_y = _abs_row_sums(x), _abs_row_sums(y)  # shared by the three covariance terms
        for a, b, row_a, row_b in ((x, y, rows_x, rows_y), (x, x, rows_x, rows_x), (y, y, rows_y, rows_y)):
            s1, s2, s3 = _dcov2_numerators(a, b, row_a, row_b)
            total = s1 + s2 - 2.0 * s3
            dcov2.append(max(total, 0.0) / float(n) ** 4)
            worst = max(worst, (abs(s1) + abs(s2) + 2.0 * abs(s3)) / total) if total > 0 else np.inf
        if worst > _DCOR_CONDITION_LIMIT and n <= _DCOR_EXACT_MAX_N:
            return _dcor_exact(xs, ys)

        dcov2_xy, dcov2_xx, dcov2_yy = dcov2
        dcor = np.sqrt(dcov2_xy) / np.sqrt(np.sqrt(dcov2_xx) * np.sqrt(dcov2_yy))
        return float(min(dcor, 1.0))

    @MetricRegistry.register(
        "Duveiller Agreement Coefficient", "lambda", "Symmetric agreement coefficient (Duveiller et al. 2016)",
        best=1.0,
        scale_degree=0,
        weighted=True,
    )
    def duveiller_agreement_coefficient(self) -> float:
        """Duveiller Agreement Coefficient (lambda).

        Symmetric agreement index between the predictions and the observations. It equals Lin's concordance coefficient (LCCC) when the covariance is not negative, and is 0 when the covariance is negative.

        Formula (eq 13 to 15, per-N form): 1 - MSE / (var(obs) + var(pred) + (mean(obs) - mean(pred))^2 + kappa), with kappa = 0 if cov(obs, pred) >= 0 and kappa = 2 * |cov(obs, pred)| otherwise. MSE is mean((pred - obs)^2). Var and cov are population (divisor N) moments.
        Range: 0 to 1. Best value: 1. Units: none.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Two constant series with different values give 0. If the predictions equal the observations, the result is 1 even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, lambda is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e200, 2e200, 3e200] and pred [1.1e200, 2.1e200, 2.9e200], lambda is 0.9917. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Notes: When cov < 0, MSE equals the denominator exactly, so lambda is 0.
        Example: obs [1, 3, 2, 4], pred [1, 2, 3, 5] gives 0.7857.

        References:
            Duveiller, Fasbender, and Meroni (2016). Revisiting the concept of a symmetric index of agreement for continuous datasets. Scientific Reports 6:19401. https://doi.org/10.1038/srep19401
            Duveiller, Fasbender, and Meroni (2022). Author Correction: Revisiting the concept of a symmetric index of agreement for continuous datasets. Scientific Reports 12. It corrects the kappa equation: kappa is not divided by the sample size. https://doi.org/10.1038/s41598-022-23771-z
        """
        return self._concordance(kappa=True)

    @MetricRegistry.register(
        "Relative Index of Agreement", "RD", "Relative index of agreement (Krause et al. 2005)",
        best=1.0,
        scale_degree=0,
        weighted=True,
    )
    def relative_index_of_agreement(self) -> float:
        """Relative Index of Agreement (RD).

        Willmott's index of agreement with every deviation divided by an observation or by the observation mean. Errors at low values count as much as errors at high values.

        Formula: 1 - sum(((obs - pred) / obs)^2) / sum(((|pred - mean(obs)| + |obs - mean(obs)|) / mean(obs))^2)
        Range: 1 or below, with no lower limit. Best value: 1. Units: none.
        Needs: observations that are not 0, and an observation mean that is not 0.
        Undefined (NaN with a MetricWarning) when: any observation is 0, the observation mean is 0 (up to rounding), or the denominator is 0. If pred equals obs exactly, the result is 1 even in those cases. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, RD is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e308, 1e308, 1] and pred [1, 2, 3], RD is 0.2941. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
        Names: d_rel in Krause et al. (2005).
        Notes: The review (row 36) prints the formula wrongly and cites Willmott (1981). The formula here is Eq. 8 of Krause et al. (2005). The numerator is divided by each observation and the denominator by the observation mean, so the two sums have different scales. The value is therefore not limited to 0 to 1, unlike WIA. An observation close to 0 gives a very large numerator term, so the value can be far below 0.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 0.8999 (mean(obs) = 6.25).

        References:
            Krause, P., Boyle, D. P. and Bäse, F. (2005). Comparison of different efficiency criteria for hydrological model assessment. Advances in Geosciences 5:89-97, Eq. 8. https://doi.org/10.5194/adgeo-5-89-2005
            Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 36. https://doi.org/10.1007/s44150-021-00015-8
            Willmott (1981). On the validation of models. https://doi.org/10.1080/02723646.1981.10642213
        """
        if not np.isfinite(self.obs_mean):
            raise _Undefined("a sum overflows")
        if _sum_overflows(self.observations, self._w):
            raise _Undefined("a sum of the values overflows")
        if self._obs_mean_is_zero:
            raise _Undefined("the observation mean is 0")
        if np.any(self.observations == 0):
            raise _Undefined("some observations are 0")
        mean = self.obs_mean
        numerator = self._nan_sum((self.diff / self.observations) ** 2)
        denominator = self._nan_sum(
            ((np.abs(self.predictions - mean) + np.abs(self.observations - mean)) / mean) ** 2)
        if self._diff_overflows:
            raise _Undefined("a difference overflows")
        if not (np.isfinite(numerator) and np.isfinite(denominator)):
            raise _Undefined("a sum overflows")
        if denominator == 0:
            raise _Undefined("the denominator is 0")
        return 1 - numerator / denominator

    @MetricRegistry.register(
        "Golbraikh-Tropsha Criteria", "GTcriteria",
        "External predictivity statistics of Golbraikh and Tropsha (R^2, k, k', R0^2, R0'^2)",
        best=(1.0, 1.0, 1.0, 1.0, 1.0),
        components=(
            ("R^2", "squared Pearson correlation"),
            ("k", "slope of y = k y~ through the origin"),
            ("k'", "slope of y~ = k' y through the origin"),
            ("R0^2", "determination coefficient of y = k y~"),
            ("R0'^2", "determination coefficient of y~ = k' y"),
        ),
        overall_first=False,
        weighted=True,
    )
    def golbraikh_tropsha_criteria(self) -> Tuple[float, float, float, float, float]:
        """Golbraikh-Tropsha criteria (GTcriteria).

        The five statistics that Golbraikh and Tropsha use to judge a model on an external test set. y is the observation and y~ the prediction. k and k' are the slopes of the lines y = k y~ and y~ = k' y through the origin. R0^2 and R0'^2 are the determination coefficients of those two lines.

        Formula (the components are named in the Returns line):
            R^2 = the squared Pearson correlation of y and y~ (Eq. 4 squared)
            k = sum(y y~) / sum(y~^2) (Eq. 5a)
            k' = sum(y y~) / sum(y^2) (Eq. 5b)
            R0^2 = 1 - sum((y - k y~)^2) / sum((y - mean(y))^2) (Eq. 6a, as written here)
            R0'^2 = 1 - sum((y~ - k' y)^2) / sum((y~ - mean(y~))^2) (Eq. 6b, as written here)
        Returns: the tuple (R^2, k, k', R0^2, R0'^2). Its components are numbered 0 to 4, and a single component is named with an index such as "GTcriteria[1]".
        Range: R^2 is 0 to 1. k and k' have no limits. R0^2 and R0'^2 are 1 or below, with no lower limit. Best value: (1, 1, 1, 1, 1). Units: none.
        Needs: observations and predictions that are not constant.
        Undefined (NaN with a MetricWarning, only the affected components) when: the observations are constant (R^2 and R0^2 are NaN). The predictions are constant (R^2 and R0'^2 are NaN). Every prediction is 0 (k and R0^2 are NaN). Every observation is 0 (k' and R0'^2 are NaN). A series about 1e-160 times smaller than the other has squares that round to 0, which gives the same NaN components as a constant or all-zero series. If the predictions equal the observations, the result is the best tuple, also in those cases.
        Thresholds: Golbraikh and Tropsha (2002, p. 273) and Golbraikh et al. (2003, Eqs. 11 to 15) call a model predictive when all of these hold. This function returns the five statistics and does not test them.
            R^2 > 0.6 (2003 Eq. 12).
            (R^2 - R0^2) / R^2 < 0.1 and 0.85 <= k <= 1.15 (2003 Eq. 13), or (R^2 - R0'^2) / R^2 < 0.1 and 0.85 <= k' <= 1.15 (2003 Eq. 14).
            |R0^2 - R0'^2| < 0.3 (2003 Eq. 15, a weaker condition than the R0^2 close to R0'^2 of 2002).
            q^2 > 0.5 (2003 Eq. 11) is a leave-one-out cross-validation value from the training set. It needs the training set, so it is not computed here.
        Notes: Eq. 6a and 6b in the print are not consistent with the text and with Fig. 1 of Golbraikh and Tropsha (2002). Eq. 6a prints sum((y~ - y_r0)^2) / sum((y~ - mean(y~))^2) with y_r0 = k y~, which compares the predictions with k times themselves and never uses the observations. Eq. 6b prints the mirror form sum((y - y~_r0)^2) / sum((y - mean(y))^2) with y~_r0 = k' y. The fit y = k y~ of Fig. 1a (observed against predicted, R0^2 = -3.3825) needs the observations as the fitted quantity. This function therefore uses the forms above: R0^2 compares y with k y~ and R0'^2 compares y~ with k' y. Golbraikh et al. (2003) describe R0^2 and R0'^2 with the two directions named the other way round. R0^2 can be far below 0, and then the threshold tests fail. All five values are unchanged when both series are multiplied by one number. Both series are divided by the largest absolute value first, so huge or tiny values do not overflow or underflow. Swapping the predictions and the observations swaps k with k' and R0^2 with R0'^2.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] give (0.6713, 1.0566, 0.8889, 0.6491, 0.6386). Here sum(y y~) = 168, sum(y~^2) = 159 and sum(y^2) = 189.

        References:
            Golbraikh and Tropsha (2002). Beware of q2! Journal of Molecular Graphics and Modelling 20:269-276, Eqs. 4, 5a, 5b, 6a, 6b, p. 273. https://doi.org/10.1016/S1093-3263(01)00123-1
            Golbraikh, Shen, Xiao, Xiao, Lee and Tropsha (2003). Rational selection of training and test sets for the development of validated QSAR models. Journal of Computer-Aided Molecular Design 17:241-253, Eqs. 11-15. https://doi.org/10.1023/A:1025386326946
        """
        values, causes = self._origin_regression_scores()
        if causes:
            names = ("R^2", "k", "k'", "R0^2", "R0'^2")
            def listed(items):
                items = list(items)
                return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

            parts = [f"{text}, so {listed(names[i] for i in idx)} are NaN" for text, idx in causes]
            raise _Undefined(". Also, ".join(parts), value=values)
        return values

    @MetricRegistry.register(
        "Modified Squared Correlation", "Rm", "Roy and Roy modified squared correlation r_m^2", best=1.0,
        weighted=True,
    )
    def modified_squared_correlation(self) -> float:
        """Modified squared correlation (Rm).

        The squared correlation of the observations and the predictions, lowered by how far it is from the determination coefficient of the line through the origin.

        Formula: r_m^2 = r^2 * (1 - sqrt(|r^2 - r0^2|)), with r^2 the squared Pearson correlation of the observations and the predictions, and r0^2 the R0^2 of GTcriteria: 1 - sum((obs - k pred)^2) / sum((obs - mean(obs))^2), with k = sum(obs pred) / sum(pred^2). With point_weights every sum is the weighted sum and every mean the weighted mean.
        How r^2 - r0^2 is computed: not by subtracting the two values. With W the number of pairs (1 with point_weights), a the mean of obs, b the mean of pred, sxy = sum(obs pred), stt = sum(pred^2), s_y and s_t the sums of squared deviations of obs and pred, the difference is W (b sxy - a stt)^2 / (s_y s_t stt), which is never negative and is exactly 0 when pred is proportional to obs. Subtracting two rounded values leaves noise of about 1e-16 where the true difference is 0, and the square root turns that into about 1e-8.
        Range: 1 or below, with no lower limit. Best value: 1. Units: none.
        Needs: observations and predictions that are not constant, and predictions that are not all 0.
        Undefined (NaN with a MetricWarning) when: r^2 or r0^2 is undefined. That happens when the observations are constant, the predictions are constant, or every prediction is 0. If the predictions equal the observations, the result is 1, also in those cases.
        Notes: Roy and Roy (2008) write r0^2 as the r^2 with the intercept set to zero and give no formula for it. This library takes r0^2 as the R0^2 of GTcriteria, which is the Golbraikh and Tropsha determination coefficient of the line obs = k pred through the origin (the observations are the fitted quantity). The direction is an assumption. The two directions give different r_m^2 (pred = k' obs gives the R0'^2 of GTcriteria). Roy and Roy state r_m^2 in 0 to r^2, but |r^2 - r0^2| can exceed 1 when r0^2 is far below 0, and then r_m^2 is negative. Roy and Roy take r_m^2 > 0.5 as a sign of good external predictability. The square root enlarges small differences between r^2 and r0^2. Both series are divided by one power of 2 near the largest absolute value first (an exact division), so values up to 1e308 do not overflow. Values below about 1e-160 times the largest value, in either series, lose digits or give NaN because their squares underflow. The sums are formed with a compensated sum, so the value differs from the exact value by at most a few units in the last digit (4 in the tests) for data whose r^2 is well conditioned. When r^2 is near 0 or obs is nearly constant, r^2 itself loses digits to cancellation, and so does r_m^2.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] give 0.5714 (r^2 = 0.6713, r0^2 = 0.6491).

        References:
            Roy and Roy (2008). On some aspects of variable selection for partial least squares regression models. QSAR and Combinatorial Science 27(3):302-313, p. 312. https://doi.org/10.1002/qsar.200710043
            Golbraikh and Tropsha (2002). Beware of q2! Journal of Molecular Graphics and Modelling 20:269-276. https://doi.org/10.1016/S1093-3263(01)00123-1
        """
        values, causes = self._origin_regression_scores()
        r2, r0 = values[0], values[3]
        if not (np.isfinite(r2) and np.isfinite(r0)):
            texts = [text for text, idx in causes if 0 in idx or 3 in idx]
            raise _Undefined("r^2 or r0^2 is undefined. Cause: " + " and ".join(texts))
        # r^2 - r0^2 without subtracting the two values. With W the total weight (N pairs, or 1 with
        # point_weights), a and b the means of obs and pred, and sxy, stt, s_y, s_t, cross the sums of
        # _origin_regression_data (cross = sum((y - a)(yt - b)) = sxy - W a b, s_t = stt - W b^2):
        #   r^2 = cross^2 / (s_y s_t),  r0^2 = (sxy^2 / stt - W a^2) / s_y,
        #   r^2 - r0^2 = (cross^2 stt - s_t (sxy^2 - W a^2 stt)) / (s_y s_t stt) = W (b sxy - a stt)^2 / (s_y s_t stt)
        #              = W (b cross - a s_t)^2 / (s_y s_t stt),
        # which is never negative. Two values that agree to 1e-16 differ by noise of that size, and the square root
        # turns it into 1e-8. The form below is accurate when the difference is 0. The square root is formed by
        # dividing one factor at a time, so that a product of tiny sums does not underflow.
        _, _, sums = self._origin_regression_data(power_of_two=True)
        s_y, s_t, stt = sums["s_y"], sums["s_t"], sums["stt"]
        gap = abs(sums["mean_yt"] * sums["cross"] - sums["mean_y"] * s_t)
        with np.errstate(all="ignore"):
            s_y, s_t, stt = np.float64(s_y), np.float64(s_t), np.float64(stt)
            r2 = min(sums["cross"] ** 2 / (s_y * s_t), 1.0)  # r^2 is at most 1; rounding can give 1 + 2e-16
            root = np.sqrt(sums["total"]) * gap / np.sqrt(s_t) / np.sqrt(stt) / np.sqrt(s_y)
        return float(r2 * (1.0 - root))
