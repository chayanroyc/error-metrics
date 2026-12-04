"""Correlation and agreement metrics."""

import numpy as np
from scipy.spatial.distance import pdist, squareform

from .._helpers import _Undefined, _safe_divide, bn
from .._registry import MetricRegistry


class _CorrelationMetrics:
    """Correlation and agreement metrics."""

    @MetricRegistry.register("Correlation Coefficient", "R", "Pearson correlation coefficient", best=1.0)
    def correlation_coefficient(self) -> float:
        """Pearson Correlation Coefficient (R).

        Strength of the linear relationship between predictions and observations.

        Formula: numpy.corrcoef(pred, obs)[0, 1]
        Range: [-1, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: there are fewer than 2 points, or either series is constant.
        Exception: predictions exactly equal to the observations return 1, even when both series are constant. A warning is added only when the formula alone would give NaN (constant series or a single point).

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

        Strength of the monotonic relationship between predictions and observations, computed on their ranks.

        Formula: scipy.stats.spearmanr(pred, obs)[0]. Ties follow the SciPy default of the installed version.
        Range: [-1, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: there are too few points, or either series is constant.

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

        Formula: scipy.stats.kendalltau(obs, pred, nan_policy="omit") with the default variant tau-b.
        Tau-b is (concordant pairs - discordant pairs) divided by a tie-adjusted pair count. With no ties it equals tau-a, (concordant - discordant) / total pairs.
        Range: [-1, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: fewer than 2 points remain, or either series is entirely tied.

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

        Agreement between predictions and observations along the 1:1 line. It drops when the means differ, the spreads differ, or the correlation is low.

        Formula: 2 * cov(pred, obs) / (var(pred) + var(obs) + (mean(pred) - mean(obs))^2), using population moments.
        Range: [-1, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: the denominator is 0, which needs both series constant with equal values.
        Shares its engine with lambda (same formula; differs in the Duveiller kappa term for a negative covariance, and at a zero denominator lambda gives 1 and LCCC gives NaN).

        References:
            Lin, L. I-K. (1989). A Concordance Correlation Coefficient to Evaluate Reproducibility. https://doi.org/10.2307/2532051
        """
        return self._concordance(kappa=False)

    @MetricRegistry.register("Confidence Index", "CI", "Confidence Index", best=1.0)
    def confidence_index(self) -> float:
        """Confidence Index (CI).

        Product of the Pearson correlation and Willmott's index of agreement.

        Formula: CI = R * WIA
        Range: [-1, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: R is undefined (fewer than 2 points, or either series constant).
        Conceição (2004) rates CI with the criterion of Camargo and Sentelhas (1997): above 0.85 optimal, 0.76-0.85 very good, 0.66-0.75 good, 0.51-0.65 fair, 0.41-0.50 poor and below 0.40 very poor. Band labels vary between later papers.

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

        Squared Pearson correlation between predictions and observations.

        Formula: R2 = r^2, where r is the Pearson correlation of pred and obs.
        Range: [0, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: there are fewer than 2 points, or either series is constant.
        Note: scikit-learn r2_score computes 1 - SSE/SST, which is NSE in this library.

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

        Squared error relative to the largest error that the observation mean could produce. It is 1 for a perfect match.

        Formula: 1 - sum((pred - obs)^2) / sum((|pred - mean(obs)| + |obs - mean(obs)|)^2)
        Range: [0, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: a value is above about 1e154 in magnitude, where the squares overflow (not every such input gives NaN). The denominator is 0 only for exact constant agreement, which returns 1.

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
        Range: [-1, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: no case for finite data. A = B = 0 happens only for exact constant agreement, which returns 1.
        Constant observations with a nonzero error give -1.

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

        Agreement between predictions and observations: one minus the mean paired absolute difference divided by the mean absolute difference over all prediction-observation pairs.

        Formula: 1 - delta / mu, with delta = (1/N) * sum_i |pred_i - obs_i| and mu = (1/N^2) * sum_i sum_j |pred_j - obs_i|.
        There is no constant in mu. mu equals the average of delta over all N! ways of pairing the predictions with the observations. So 0 means no better than a random pairing, 1 is a perfect forecast, and below 0 is worse than random pairing.
        Range: [-1, 1]. Best value: 1. Units: none.
        The ratio does not change when both series are scaled together, so values are scaled by the largest absolute value first. Huge or tiny values do not overflow or underflow.
        Undefined (NaN with a warning) when: every value is the same number, which makes mu 0. That case is a perfect forecast and returns 1.
        Variants: this library used mu = (2 / N^2) * sum_i sum_j |pred_j - obs_i| before 0.2.0, with an argument c for the factor 2. No source supports the factor. It moved "no better than random" from 0 to 0.5. Obs 1, 2 with pred 2, 1 gave 0 there and gives -1 here.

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
        mu = np.mean(np.abs(np.subtract.outer(pred, obs)))
        if mu == 0:
            raise _Undefined("every value is the same number")
        return float(1 - delta / mu)

    @MetricRegistry.register(
        "Distance Correlation", "dCor", "Distance correlation (Székely et al. 2007)",
        best=1.0,
    )
    def distance_correlation(self) -> float:
        """Distance Correlation (dCor).

        Dependence between predictions and observations. It detects linear and non-linear relationships, but not direction: an inverted series scores 1.

        Formula: dCov(obs, pred) / sqrt(dCov(obs, obs) * dCov(pred, pred)), with dCov^2(x, y) = mean(A * B). A and B are the double-centered pairwise distance matrices of the two series.
        Range: [0, 1]. Best value: 1 (perfect dependence). Units: none.
        Undefined (NaN with a warning) when: fewer than 2 points remain, or either series is constant. Exact agreement returns 1.
        This is the sample estimator of Szekely, Rizzo and Bakirov (2007). For unrelated data it is biased upward in small samples: 10 unrelated random points give about 0.5, not 0.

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

        Symmetric agreement index between predictions and observations. It equals Lin's concordance coefficient (LCCC) when the covariance is not negative, and 0 when it is negative.

        Formula (eq 13 to 15, per-n form): 1 - MSE / (Var(obs) + Var(pred) + MBE^2 + kappa), with kappa = 0 if Cov >= 0 and kappa = 2 * |Cov(obs, pred)| otherwise.
        MSE is mean((pred - obs)^2). Var and Cov are population moments. MBE is mean(obs) - mean(pred). The sign of Cov decides kappa, which matches the sign of r wherever r is defined.
        When Cov < 0, MSE equals the denominator exactly, so lambda is 0.
        Range: [0, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: never. A zero denominator (equal constant series) returns 1.
        Shares its engine with LCCC (same formula; differs in the kappa term for a negative covariance, and at a zero denominator lambda gives 1 and LCCC gives NaN).

        References:
            Duveiller, Fasbender, and Meroni (2016). Revisiting the concept of a symmetric index of agreement for continuous datasets. Scientific Reports 6:19401. https://doi.org/10.1038/srep19401
            Duveiller, Fasbender, and Meroni (2022). Author Correction: Revisiting the concept of a symmetric index of agreement for continuous datasets. Scientific Reports 12. It corrects the kappa equation: kappa is not divided by the sample size. https://doi.org/10.1038/s41598-022-23771-z
        """
        return self._concordance(kappa=True)
