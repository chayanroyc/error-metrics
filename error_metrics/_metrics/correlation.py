"""Correlation and agreement metrics."""

import numpy as np
from typing import Tuple
from scipy.spatial.distance import pdist, squareform

from .._helpers import _Undefined, _safe_divide, bn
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


class _CorrelationMetrics:
    """Correlation and agreement metrics."""

    @MetricRegistry.register("Correlation Coefficient", "R", "Pearson correlation coefficient", best=1.0)
    def correlation_coefficient(self) -> float:
        """Pearson Correlation Coefficient (R).

        Strength of the linear relationship between the predictions and the observations.

        Formula: cov(pred, obs) / (std(pred) * std(obs)), computed with numpy.corrcoef(pred, obs)[0, 1].
        Range: -1 to 1. Best value: 1. Units: none.
        Undefined (NaN with a MetricWarning) when: there is only 1 point or either series is constant. If pred equals obs exactly, the result is 1 even for constant series. Extreme values also give NaN: squares overflow beyond about 1e154 and underflow below about 1e-162.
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

    @MetricRegistry.register("Lin's Concordance Correlation", "LCCC", "Measure of agreement", best=1.0)
    def lccc(self) -> float:
        """Lin's Concordance Correlation Coefficient (LCCC).

        Agreement between the predictions and the observations along the 1:1 line. It drops when the means differ, the spreads differ, or the correlation is low.

        Formula: 2 * cov(pred, obs) / (var(pred) + var(obs) + (mean(pred) - mean(obs))^2), using population (divisor N) moments.
        Range: -1 to 1. Best value: 1. Units: none.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Two constant series with different values give 0, not NaN. If pred equals obs exactly, the result is 1 even for constant series. Extreme values give NaN: squares overflow beyond about 1e154 and underflow below about 1e-162.
        Notes: Lambda has the same value when the covariance is not negative. For a negative covariance, lambda is 0 and LCCC is negative.
        Example: obs [1, 3, 2, 4], pred [1, 2, 3, 5] gives 0.7857.

        References:
            Lin, L. I-K. (1989). A Concordance Correlation Coefficient to Evaluate Reproducibility. https://doi.org/10.2307/2532051
        """
        return self._concordance(kappa=False)

    @MetricRegistry.register("Confidence Index", "CI", "Confidence Index", best=1.0)
    def confidence_index(self) -> float:
        """Confidence Index (CI).

        Product of the Pearson correlation and Willmott's index of agreement.

        Formula: R * WIA.
        Range: -1 to 1. Best value: 1. Units: none.
        Undefined (NaN with a MetricWarning) when: R is undefined (only 1 point, either series constant). If pred equals obs exactly, the result is 1 even for constant series. Extreme values also give NaN: squares overflow beyond about 1e154 and underflow below about 1e-162.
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

    @MetricRegistry.register("Coefficient of Determination", "R2", "R-squared", best=1.0)
    def coefficient_of_determination(self) -> float:
        """Coefficient of Determination (R2).

        Squared Pearson correlation between the predictions and the observations.

        Formula: r^2, where r is the Pearson correlation of pred and obs.
        Range: 0 to 1. Best value: 1. Units: none.
        Undefined (NaN with a MetricWarning) when: there is only 1 point or either series is constant. If pred equals obs exactly, the result is 1 even for constant series. Extreme values also give NaN: squares overflow beyond about 1e154 and underflow below about 1e-162.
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
    )
    def willmotts_index_of_agreement(self) -> float:
        """Willmott's Index of Agreement (WIA).

        Squared error divided by the largest squared error that deviations from the observation mean can produce. 1 is a perfect match.

        Formula: 1 - sum((pred - obs)^2) / sum((|pred - mean(obs)| + |obs - mean(obs)|)^2)
        Range: 0 to 1. Best value: 1. Units: none.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Constant observations do not give NaN (the value is 0 unless pred equals obs, which gives 1). Extreme values give NaN: squares overflow beyond about 1e154 and underflow below about 1e-162.
        Example: obs [1, 3, 2, 4], pred [1, 2, 3, 5] gives 0.8889.

        References:
            Willmott (1981). On the validation of models. https://doi.org/10.1080/02723646.1981.10642213
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/WI.html (same formula).
        """
        numerator = bn.nansum((self.predictions - self.observations) ** 2)
        denominator = bn.nansum((np.abs(self.predictions - self.obs_mean) + 
                               np.abs(self.observations - self.obs_mean)) ** 2)
        return 1 - _safe_divide(numerator, denominator)

    @MetricRegistry.register(
        "Refined Index of Agreement", "WIAr", "Refined Index of Agreement (Willmott et al. 2012)",
        best=1.0,
    )
    def refined_index_of_agreement(self) -> float:
        """Refined Index of Agreement (WIAr).

        Willmott's refined index. It uses absolute errors, so large errors weigh less than in WIA.

        Formula: with A = sum(|pred - obs|) and B = 2 * sum(|obs - mean(obs)|), the value is 1 - A / B if A <= B, and B / A - 1 if A > B (eq 5).
        Range: -1 to 1. Best value: 1. Units: none.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Constant observations with a nonzero error give -1. If pred equals obs exactly, the result is 1 even for constant series. Extreme values give NaN: sums overflow near 1e308.
        Example: obs [1, 3, 2, 4], pred [1, 2, 3, 5] gives 0.625.

        References:
            Willmott, Robeson and Matsuura (2012). A refined index of model performance. Int. J. Climatol. 32(13):2088-2094. https://doi.org/10.1002/joc.2419
        """
        # Mean of observed values
        Om = self.obs_mean
        
        # Constant 'c' value
        c = 2
        
        # Components of the formula
        A = bn.nansum(np.abs(self.predictions - self.observations))
        B = c * bn.nansum(np.abs(self.observations - Om))
        
        if A <= B:
            dr = 1 - _safe_divide(A, B)
        else:
            dr = _safe_divide(B, A) - 1
        
        return dr

    @MetricRegistry.register("Berry-Mielke Index", "BM", "Berry & Mielke's agreement score", best=1.0)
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
        mu = _mean_abs_difference_all_pairs(pred, obs)
        if mu == 0:
            raise _Undefined("every value is the same number")
        return float(1 - delta / mu)

    @MetricRegistry.register(
        "Distance Correlation", "dCor", "Distance correlation (Székely et al. 2007)",
        best=1.0,
    )
    def distance_correlation(self) -> float:
        """Distance Correlation (dCor).

        Dependence between the predictions and the observations. It detects linear and non-linear relationships, but not their direction: an inverted series scores 1.

        Formula: dCov(obs, pred) / sqrt(dCov(obs, obs) * dCov(pred, pred)), with dCov^2(x, y) = mean(A * B). A and B are the double-centered matrices of pairwise distances |x_i - x_j| and |y_i - y_j|. This is the sample estimator of Szekely, Rizzo and Bakirov (2007).
        Range: 0 to 1. Best value: 1 (perfect dependence). Units: none.
        Undefined (NaN with a MetricWarning) when: there is only 1 point or either series is constant. If pred equals obs exactly, the result is 1 even for constant series. Extreme values also give NaN: squares overflow beyond about 1e154 and underflow below about 1e-162.
        Notes: The estimator is biased upward in small samples. 10 unrelated random points average about 0.5, not 0, and 2 points always give 1.
        Example: obs [1, 3, 2, 4], pred [1, 2, 3, 5] gives 0.8573.

        References:
            Szekely, Rizzo, and Bakirov (2007). Measuring and testing dependence by correlation of distances. Annals of Statistics 35:2769-2794. https://doi.org/10.1214/009053607000000505
        """
        if self.N < 2:
            return np.nan

        obs = self.observations[:, None]
        preds = self.predictions[:, None]

        # Compute pairwise Euclidean distance matrices
        a = squareform(pdist(obs, metric="euclidean"))
        b = squareform(pdist(preds, metric="euclidean"))

        # Double centering
        mu_a = np.mean(a)
        mu_b = np.mean(b)
        mu_a_row = np.mean(a, axis=1)
        mu_b_row = np.mean(b, axis=1)

        A = a - mu_a_row[:, None] - mu_a_row[None, :] + mu_a
        B = b - mu_b_row[:, None] - mu_b_row[None, :] + mu_b

        # Distance covariance components
        dcov2_xy = max(np.mean(A * B), 0.0)
        dcov2_xx = max(np.mean(A * A), 0.0)
        dcov2_yy = max(np.mean(B * B), 0.0)

        if dcov2_xx == 0 or dcov2_yy == 0:
            return np.nan

        dcov_xy = np.sqrt(dcov2_xy)
        dcov_xx = np.sqrt(dcov2_xx)
        dcov_yy = np.sqrt(dcov2_yy)

        return dcov_xy / np.sqrt(dcov_xx * dcov_yy)

    @MetricRegistry.register(
        "Duveiller Agreement Coefficient", "lambda", "Symmetric agreement coefficient (Duveiller et al. 2016)",
        best=1.0,
    )
    def duveiller_agreement_coefficient(self) -> float:
        """Duveiller Agreement Coefficient (lambda).

        Symmetric agreement index between the predictions and the observations. It equals Lin's concordance coefficient (LCCC) when the covariance is not negative, and is 0 when the covariance is negative.

        Formula (eq 13 to 15, per-N form): 1 - MSE / (var(obs) + var(pred) + (mean(obs) - mean(pred))^2 + kappa), with kappa = 0 if cov(obs, pred) >= 0 and kappa = 2 * |cov(obs, pred)| otherwise. MSE is mean((pred - obs)^2). Var and cov are population (divisor N) moments.
        Range: 0 to 1. Best value: 1. Units: none.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Two constant series with different values give 0. Extreme values give NaN: squares overflow beyond about 1e154.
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
    )
    def relative_index_of_agreement(self) -> float:
        """Relative Index of Agreement (RD).

        Willmott's index of agreement with every deviation divided by an observation or by the observation mean. Errors at low values count as much as errors at high values.

        Formula: 1 - sum(((obs - pred) / obs)^2) / sum(((|pred - mean(obs)| + |obs - mean(obs)|) / mean(obs))^2)
        Range: 1 or below, with no lower limit. Best value: 1. Units: none.
        Needs: observations that are not 0, and an observation mean that is not 0.
        Undefined (NaN with a MetricWarning) when: any observation is 0, the observation mean is 0 (up to rounding), or the denominator is 0. If pred equals obs exactly, the result is 1 even in those cases. Extreme values also give NaN: squares overflow.
        Names: d_rel in Krause et al. (2005).
        Notes: The review (row 36) prints the formula wrongly and cites Willmott (1981). The formula here is Eq. 8 of Krause et al. (2005). The numerator is divided by each observation and the denominator by the observation mean, so the two sums have different scales. The value is therefore not limited to 0 to 1, unlike WIA. An observation close to 0 gives a very large numerator term, so the value can be far below 0.
        Example: obs [3, 4, 8, 10], pred [2, 5, 9, 7] gives 0.8999 (mean(obs) = 6.25).

        References:
            Krause, P., Boyle, D. P. and Bäse, F. (2005). Comparison of different efficiency criteria for hydrological model assessment. Advances in Geosciences 5:89-97, Eq. 8. https://doi.org/10.5194/adgeo-5-89-2005
            Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 36. https://doi.org/10.1007/s44150-021-00015-8
            Willmott (1981). On the validation of models. https://doi.org/10.1080/02723646.1981.10642213
        """
        if self._obs_mean_is_zero:
            raise _Undefined("the observation mean is 0")
        if np.any(self.observations == 0):
            raise _Undefined("some observations are 0")
        mean = self.obs_mean
        numerator = bn.nansum((self.diff / self.observations) ** 2)
        denominator = bn.nansum(
            ((np.abs(self.predictions - mean) + np.abs(self.observations - mean)) / mean) ** 2)
        if denominator == 0:
            raise _Undefined("the denominator is 0")
        return 1 - numerator / denominator

    @MetricRegistry.register(
        "Golbraikh-Tropsha Criteria", "GTcriteria",
        "External predictivity statistics of Golbraikh and Tropsha (R^2, k, k', R0^2, R0'^2)",
        best=(1.0, 1.0, 1.0, 1.0, 1.0),
        overall_first=False,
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
        Undefined (NaN with a MetricWarning, only the affected components) when: the observations are constant (R^2 and R0^2 are NaN). The predictions are constant (R^2 and R0'^2 are NaN). Every prediction is 0 (k and R0^2 are NaN). Every observation is 0 (k' and R0'^2 are NaN). If the predictions equal the observations, the result is the best tuple, also in those cases.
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
            parts = [f"{text}, so {' and '.join(names[i] for i in idx)} are NaN" for text, idx in causes]
            raise _Undefined(". Also, ".join(q[0].upper() + q[1:] if n else q for n, q in enumerate(parts)), value=values)
        return values

    @MetricRegistry.register(
        "Modified Squared Correlation", "Rm", "Roy and Roy modified squared correlation r_m^2", best=1.0,
    )
    def modified_squared_correlation(self) -> float:
        """Modified squared correlation (Rm).

        The squared correlation of the observations and the predictions, lowered by how far it is from the determination coefficient of the line through the origin.

        Formula: r_m^2 = r^2 * (1 - sqrt(|r^2 - r0^2|)), with r^2 the squared Pearson correlation of the observations and the predictions, and r0^2 the R0^2 of GTcriteria: 1 - sum((obs - k pred)^2) / sum((obs - mean(obs))^2), with k = sum(obs pred) / sum(pred^2).
        Range: 1 or below, with no lower limit. Best value: 1. Units: none.
        Needs: observations and predictions that are not constant, and predictions that are not all 0.
        Undefined (NaN with a MetricWarning) when: r^2 or r0^2 is undefined. That happens when the observations are constant, the predictions are constant, or every prediction is 0. If the predictions equal the observations, the result is 1, also in those cases.
        Notes: Roy and Roy (2008) write r0^2 as the r^2 with the intercept set to zero and give no formula for it. This library takes r0^2 as the R0^2 of GTcriteria, which is the Golbraikh and Tropsha determination coefficient of the line obs = k pred through the origin (the observations are the fitted quantity). The direction is an assumption. The two directions give different r_m^2 (pred = k' obs gives the R0'^2 of GTcriteria). Roy and Roy state r_m^2 in 0 to r^2, but |r^2 - r0^2| can exceed 1 when r0^2 is far below 0, and then r_m^2 is negative. Roy and Roy take r_m^2 > 0.5 as a sign of good external predictability. The square root enlarges small differences between r^2 and r0^2. Both series are divided by the largest absolute value first, so huge or tiny values do not overflow or underflow.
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
        return float(r2 * (1.0 - np.sqrt(abs(r2 - r0))))
