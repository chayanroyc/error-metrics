"""Efficiency and skill-score metrics (NSE, KGE family and relatives)."""

import numpy as np
from typing import Tuple

from .._helpers import _safe_divide, bn
from .._registry import MetricRegistry


class _EfficiencyMetrics:
    """Efficiency and skill-score metrics (NSE, KGE family and relatives)."""

    def _explained_variance_ratio(self) -> float:
        """Return 1 - Var(obs - pred) / Var(obs); shared by EV and VAF."""
        return 1 - _safe_divide(bn.nanvar(self.diff), self._obs_var)

    @MetricRegistry.register("Explained Variance", "EV", "Proportion of variance explained", best=1.0)
    def ev(self) -> float:
        """Explained Variance (EV).

        Share of the observation variance that the predictions explain. A constant offset in the predictions does not lower it.

        Formula: 1 - var(pred - obs) / var(obs), using population variances.
        Range: (-inf, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: the observations are constant. Some libraries return a finite score in that case.
        Shares its engine with VAF (same formula; differs only in scale, 1 versus 100).

        References:
            scikit-learn maintainers (undated). Metrics and scoring: Explained variance score. https://scikit-learn.org/stable/modules/model_evaluation.html#explained-variance-score
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/EVS.html (same formula; permetrics calls it EVS).
        """
        return self._explained_variance_ratio()

    @MetricRegistry.register("Efficiency Coefficient", "EC", "Efficiency Coefficient", best=1.0)
    def efficiency_coefficient(self) -> float:
        """Efficiency Coefficient (EC).

        Skill of the predictions compared with predicting the observation mean every time.

        Formula: 1 - sum((pred - obs)^2) / sum((obs - mean(obs))^2)
        Range: (-inf, 1]. Best value: 1. Units: none.
        Values are scaled by the largest absolute value first, so huge or tiny values do not overflow or underflow.
        Undefined (NaN with a warning) when: the observations are constant. Also NaN when the observations vary far less than the errors, so the score is below about -1e308 and cannot be stored as a float.
        Shares its engine with NSE and SS (same formula; differs only in name). R2 differs: since 0.2.0 it is the squared Pearson r.

        References:
            Nash, J. E. and Sutcliffe, J. V. (1970). River flow forecasting through conceptual models part I. https://doi.org/10.1016/0022-1694(70)90255-6
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/EC.html (same formula; it is Nash-Sutcliffe efficiency).
        """
        return self._skill_vs_mean_baseline()

    @MetricRegistry.register("Nash-Sutcliffe Efficiency", "NSE", "Nash-Sutcliffe Efficiency", best=1.0)
    def nash_sutcliffe_efficiency(self) -> float:
        """Nash-Sutcliffe Efficiency (NSE).

        Squared error of the predictions compared with the squared error of always predicting the observation mean. A value of 0 means no better than the observation mean.

        Formula: 1 - sum((pred - obs)^2) / sum((obs - mean(obs))^2)
        Range: (-inf, 1]. Best value: 1. Units: none.
        Values are scaled by the largest absolute value first, so huge or tiny values do not overflow or underflow.
        Undefined (NaN with a warning) when: the observations are constant. Also NaN when the observations vary far less than the errors, so the score is below about -1e308 and cannot be stored as a float.
        Shares its engine with EC and SS (same formula; differs only in name).

        References:
            Nash and Sutcliffe (1970). River flow forecasting through conceptual models part I. https://doi.org/10.1016/0022-1694(70)90255-6
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/NSE.html (same formula).
        """
        return self._skill_vs_mean_baseline()

    @MetricRegistry.register("Normalized NSE", "NNSE", "Normalized Nash-Sutcliffe Efficiency", best=1.0)
    def normalized_nse(self) -> float:
        """Normalized Nash-Sutcliffe Efficiency (NNSE).

        NSE mapped onto (0, 1]. An NSE of 0 gives 0.5, and an NSE of 1 gives 1.

        Formula: 1 / (2 - NSE)
        Range: (0, 1]. Best value: 1. Units: none.
        Values are scaled by the largest absolute value first, so huge or tiny values do not overflow or underflow.
        Undefined (NaN with a warning) when: NSE is undefined, which means the observations are constant. Also NaN when the observations vary far less than the errors, so NSE is below about -1e308 and cannot be stored as a float.

        References:
            Smith and coauthors (2020). Hyper Resolution Modeling of Urban Flood Inundation. NOAA Technical Report NWS 56, section 8.2, which defines NNSE. https://doi.org/10.25923/9t55-tn77
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/NNSE.html (same formula).
        """
        nse = self._skill_vs_mean_baseline()
        return _safe_divide(1, 2 - nse)

    @MetricRegistry.register("Variance Accounted For", "VAF", "Variance Accounted For", best=100.0)
    def variance_accounted_for(self) -> float:
        """Variance Accounted For (VAF).

        Percentage of the observation variance that the predictions account for. A constant offset in the predictions does not lower it.

        Formula: 100 * (1 - var(obs - pred) / var(obs)), using population variances.
        Range: (-inf, 100]. Best value: 100. Units: percent.
        Undefined (NaN with a warning) when: the observations are constant, or a value is above about 1e154 in magnitude, where the squares overflow (not every such input gives NaN).
        Shares its engine with EV (same formula; differs only in scale, 100 versus 1).

        References:
            permetrics maintainers (2025). permetrics v1.4.3 regression.py (VAF), the code this formula follows. https://github.com/thieu1995/permetrics
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/VAF.html (the code matches; the formula on that page does not).
        """
        return 100 * self._explained_variance_ratio()

    def _kge_distance(self) -> Tuple[float, float, float, float]:
        """Shared engine of KGE and RED. Return (distance, r, alpha, beta)."""
        std_obs = self._obs_std
        std_pred = self._pred_std
        r = self._pearson_r
        alpha = _safe_divide(std_pred, std_obs)
        beta = self._over_obs_mean(self.pred_mean)
        distance = np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
        return distance, r, alpha, beta

    @MetricRegistry.register(
        "Kling-Gupta Efficiency", "KGE", "Kling-Gupta Efficiency (2009 version)",
        best=(1.0, 1.0, 1.0, 1.0),
        overall_first=True,
        ratio=frozenset([2, 3]),
    )
    def kling_gupta_efficiency(self) -> Tuple[float, float, float, float]:
        """Kling-Gupta Efficiency, 2009 form (KGE).

        Distance from the ideal point (r, alpha, beta) = (1, 1, 1), which combines correlation, variability ratio and bias ratio.

        Formula: 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2), with r the Pearson correlation, alpha = std(pred) / std(obs), beta = mean(pred) / mean(obs).
        Returns: the tuple (KGE, r, alpha, beta).
        Range: score (-inf, 1]. Best value: 1 for the score, (1, 1, 1, 1) for the tuple. Units: none.
        Undefined (NaN with a warning) when: there are fewer than 2 points, either series is constant, or the observation mean is 0.
        The 2012 form is KGE2012.
        Shares its engine with RED (same formula; differs: RED is the distance, KGE is 1 minus it).

        References:
            Gupta, Kling, Yilmaz and Martinez (2009). Decomposition of the mean squared error and NSE performance criteria: Implications for improving hydrological modelling. https://doi.org/10.1016/j.jhydrol.2009.08.003
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/KGE.html (its KGE is the 2012 form, which is KGE2012 here, not this one).
        """
        distance, r, alpha, beta = self._kge_distance()
        return 1 - distance, r, alpha, beta

    @MetricRegistry.register(
        "Modified Kling-Gupta Efficiency", "KGE2012", "Kling-Gupta Efficiency (2012 version)",
        best=(1.0, 1.0, 1.0, 1.0),
        overall_first=True,
        ratio=frozenset([2, 3]),
    )
    def modified_kling_gupta_efficiency(self) -> Tuple[float, float, float, float]:
        """Modified Kling-Gupta Efficiency, 2012 form (KGE2012).

        Like KGE, but the variability term compares coefficients of variation instead of standard deviations, so it does not depend on the bias ratio.

        Formula: 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2), with r the Pearson correlation, alpha = (std(pred) / mean(pred)) / (std(obs) / mean(obs)), beta = mean(pred) / mean(obs).
        Returns: the tuple (KGE2012, r, alpha, beta). The paper calls alpha gamma.
        Range: score (-inf, 1]. Best value: 1 for the score, (1, 1, 1, 1) for the tuple. Units: none.
        Undefined (NaN with a warning) when: there are fewer than 2 points, either series is constant, or either mean is 0.

        References:
            Kling, Fuchs and Paulin (2012). Runoff conditions in the upper Danube basin under an ensemble of climate change scenarios. https://doi.org/10.1016/j.jhydrol.2012.01.011
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/KGE.html (same formula; permetrics calls it KGE).
        """
        std_obs = self._obs_std
        std_pred = self._pred_std
        r = self._pearson_r
        # Alpha is ratio of coefficients of variation (CV)
        cv_pred = np.nan if self._pred_mean_is_zero else std_pred / self.pred_mean
        cv_obs = self._over_obs_mean(std_obs)
        alpha = _safe_divide(cv_pred, cv_obs)
        beta = self._over_obs_mean(self.pred_mean)
        kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
        return kge, r, alpha, beta

    @MetricRegistry.register(
        "Kling-Gupta Efficiency Double Prime", "KGEdp", "Kling-Gupta Efficiency (Tang et al. 2021)",
        best=(1.0, 1.0, 1.0, 0.0),
        overall_first=True,
        ratio=frozenset([2]),
    )
    def kling_gupta_efficiency_double_prime(self) -> Tuple[float, float, float, float]:
        """Kling-Gupta Efficiency Double Prime (KGEdp).

        Like KGE, but the bias term is the mean difference divided by the observation standard deviation. It stays defined when the observation mean is 0.

        Formula: 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + beta_n^2), with r the Pearson correlation, alpha = std(pred) / std(obs), beta_n = (mean(pred) - mean(obs)) / std(obs).
        Returns: the tuple (KGEdp, r, alpha, beta_n). beta_n is squared directly because its ideal value is 0.
        Range: score (-inf, 1]. Best value: 1 for the score, (1, 1, 1, 0) for the tuple. Units: none.
        Undefined (NaN with a warning) when: there are fewer than 2 points, or either series is constant.

        References:
            Tang, Clark and Papalexiou (2021). SC-Earth: A Station-Based Serially Complete Earth Dataset from 1950 to 2019. https://doi.org/10.1175/JCLI-D-21-0067.1
        """
        std_obs = self._obs_std
        std_pred = self._pred_std
        r = self._pearson_r
        alpha = _safe_divide(std_pred, std_obs)
        # Normalized bias: (mean_pred - mean_obs) / std_obs
        beta_n = _safe_divide(self.pred_mean - self.obs_mean, std_obs)
        # Note: beta_n is squared directly, not (beta_n - 1)²
        kge_dp = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + beta_n ** 2)
        return kge_dp, r, alpha, beta_n

    @MetricRegistry.register(
        "Diagnostic Efficiency", "DE", "Diagnostic Efficiency (Schwemmle et al. 2021)",
        best=(0.0, 1.0, 0.0, 0.0),
        overall_first=True,
    )
    def diagnostic_efficiency(self) -> Tuple[float, float, float, float]:
        """Diagnostic Efficiency (DE).

        Combines a constant bias, a dynamic bias and a timing error. The two biases come from flow duration curves (FDC): the observations and the predictions are each sorted in descending order, separately.

        Formula: sqrt(B_rel_mean^2 + B_area^2 + (r - 1)^2), with B_rel = (pred_fdc - obs_fdc) / obs_fdc, B_rel_mean = mean(B_rel), B_area = trapezoid integral over [0, 1] of |B_rel - B_rel_mean|, and r the Pearson correlation.
        Returns: the tuple (DE, r, B_area, B_rel_mean).
        Range: [0, +inf). Best value: 0. Units: none.
        Undefined (NaN with a warning) when: either series is constant, or fewer than 2 pairs have obs > 0.
        Pairs with obs <= 0 are dropped before the FDCs are built, because eq 3 has no rule for zero flow. They still count in r.

        References:
            Schwemmle, Demand and Weiler (2021). Technical note: Diagnostic efficiency - specific evaluation of model performance. Hydrol. Earth Syst. Sci. 25:2187-2198, eq 1-6. https://doi.org/10.5194/hess-25-2187-2021
        """
        obs = self.observations
        sim = self.predictions
        
        # --- 1. Timing Error (r) ---
        # Check for constant arrays (zero variance)
        if self._obs_std == 0 or self._pred_std == 0:
            r = np.nan
        else:
            r = self._pearson_r
        
        # --- Pre-processing: Remove zeros before FDC construction ---
        valid = obs > 0
        if np.sum(valid) < 2:
            return np.nan, r, np.nan, np.nan
        
        obs_valid = obs[valid]
        sim_valid = sim[valid]
        
        # Sort independently in descending order for FDC
        obs_fdc = np.sort(obs_valid)[::-1]
        sim_fdc = np.sort(sim_valid)[::-1]
        
        # --- 2. Constant Error (B_rel_mean) ---
        # B_rel(i) = (Qsim(i) - Qobs(i)) / Qobs(i)
        b_rel = (sim_fdc - obs_fdc) / obs_fdc
        b_rel_mean = np.mean(b_rel)
        
        # --- 3. Dynamic Error (B_area) ---
        # Residual bias after removing constant error
        b_res = b_rel - b_rel_mean
        
        # Integrate using trapezoidal rule over normalized domain [0, 1]
        n = len(b_res)
        exceedance_prob = np.linspace(0, 1, n)
        integrate = getattr(np, "trapezoid", None) or np.trapz
        b_area = integrate(np.abs(b_res), exceedance_prob)
        
        # --- Final Calculation ---
        de = np.sqrt(b_rel_mean**2 + b_area**2 + (r - 1)**2)
        
        return de, r, b_area, b_rel_mean

    @MetricRegistry.register(
        "Liu Model Efficiency", "LME", "Liu Model Efficiency (Liu 2020)",
        best=(1.0, 1.0, 1.0, 1.0, 1.0),
        overall_first=True,
        ratio=frozenset([2, 3]),
    )
    def liu_model_efficiency(self) -> Tuple[float, float, float, float, float]:
        """Liu Model Efficiency (LME).

        Distance from the ideal point, where the correlation and variability ratio are merged into one slope term r * alpha.

        Formula: 1 - sqrt((r * alpha - 1)^2 + (beta - 1)^2), with r the Pearson correlation, alpha = std(pred) / std(obs), beta = mean(pred) / mean(obs).
        Returns: the tuple (LME, r, alpha, beta, r * alpha).
        Range: score (-inf, 1]. Best value: 1 for the score, (1, 1, 1, 1, 1) for the tuple. Units: none.
        Undefined (NaN with a warning) when: there are fewer than 2 points, either series is constant, or the observation mean is 0.

        References:
            Liu (2020). A rational performance criterion for hydrological model. https://doi.org/10.1016/j.jhydrol.2020.125488
        """
        r = self._pearson_r
        
        # Beta (Bias ratio) and alpha (variability ratio); NaN when undefined
        beta = self._over_obs_mean(self.pred_mean)
        alpha = _safe_divide(self._pred_std, self._obs_std)
        
        # Slope Term (r * alpha)
        # This represents the slope of the regression line (sim = k * obs + c)
        slope_term = r * alpha
        
        # LME Calculation
        # LME = 1 - sqrt((r*alpha - 1)² + (beta - 1)²)
        # We use Euclidean distance of the components from the ideal point (1, 1)
        euclidean_dist = np.sqrt((slope_term - 1) ** 2 + (beta - 1) ** 2)
        lme = 1 - euclidean_dist
        
        return lme, r, alpha, beta, slope_term

    @MetricRegistry.register(
        "Least-squares Combined Efficiency", "LCEf", "Least-squares Combined Efficiency (Lee & Choi 2022)",
        best=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        overall_first=True,
        ratio=frozenset([2, 3]),
    )
    def least_squares_combined_efficiency(self) -> Tuple[float, float, float, float, float, float]:
        """Least-squares Combined Efficiency (LCEf).

        Distance from the ideal point using both the forward slope r * alpha and the reverse slope r / alpha, so over- and underestimated variability count alike.

        Formula: 1 - sqrt((r * alpha - 1)^2 + (r / alpha - 1)^2 + (beta - 1)^2), with r the Pearson correlation, alpha = std(pred) / std(obs), beta = mean(pred) / mean(obs).
        Returns: the tuple (LCEf, r, alpha, beta, r * alpha, r / alpha).
        Range: score (-inf, 1]. Best value: 1 for the score, (1, 1, 1, 1, 1, 1) for the tuple. Units: none.
        Undefined (NaN with a warning) when: there are fewer than 2 points, either series is constant, or the observation mean is 0.
        Other names: the paper calls it LCE. The abbreviation LCEf avoids a clash with the Legates metric LCE.

        References:
            Lee and Choi (2022). A rebalanced performance criterion for hydrological model calibration. https://doi.org/10.1016/j.jhydrol.2021.127372
        """
        r = self._pearson_r
        
        # Beta (Bias ratio) and alpha (variability ratio); NaN when undefined
        beta = self._over_obs_mean(self.pred_mean)
        alpha = _safe_divide(self._pred_std, self._obs_std)
        
        # Slope Terms
        slope_1 = r * alpha  # Sim vs Obs slope
        slope_2 = _safe_divide(r, alpha)  # Obs vs Sim slope term (NaN for flat simulation)
        
        # LCEf = 1 - Euclidean distance of components from (1, 1, 1)
        euclidean_dist = np.sqrt(
            (slope_1 - 1) ** 2 +
            (slope_2 - 1) ** 2 +
            (beta - 1) ** 2
        )
        lcef = 1 - euclidean_dist
        
        return lcef, r, alpha, beta, slope_1, slope_2

    @MetricRegistry.register(
        "Legates Coefficient of Efficiency", "LCE", "Legates Coefficient of Efficiency",
        best=1.0,
    )
    def legates_coefficient_of_efficiency(self) -> float:
        """Legates Coefficient of Efficiency (LCE).

        Absolute-error version of NSE. It compares the total absolute error with that of always predicting the observation mean.

        Formula: 1 - sum(|pred - obs|) / sum(|obs - mean(obs)|)
        Range: (-inf, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: the observations are constant.
        Equals 1 - RAE.
        Other names: E1 in the literature. The paper by Lee and Choi also uses LCE for a different metric, which is LCEf here.

        References:
            Legates and McCabe (1999). Evaluating the use of goodness-of-fit measures in hydrologic and hydroclimatic model validation. https://doi.org/10.1029/1998WR900018
        """
        numerator = bn.nansum(np.abs(self.predictions - self.observations))
        denominator = bn.nansum(np.abs(self.observations - self.obs_mean))
        return 1 - _safe_divide(numerator, denominator)

    @MetricRegistry.register("Skill Score vs Climatology", "SS", "Skill score against climatology", best=1.0)
    def skill_score_against_climatology(self) -> float:
        """Skill Score vs Climatology (SS).

        Gain over a reference forecast that always predicts the mean of the observations (the climatology).

        Formula: 1 - sum((pred - obs)^2) / sum((obs - mean(obs))^2)
        Range: (-inf, 1]. Best value: 1. Units: none. A score of 0 matches the climatology. A score below 0 is worse.
        Values are scaled by the largest absolute value first, so huge or tiny values do not overflow or underflow.
        Undefined (NaN with a warning) when: the observations are constant (zero denominator). Also NaN when the observations vary far less than the errors, so the score is below about -1e308 and cannot be stored as a float. Exact agreement returns 1.
        Shares its engine with NSE and EC (same formula; differs only in name).

        References:
            Nash and Sutcliffe (1970). River flow forecasting through conceptual models part I: A discussion of principles. Journal of Hydrology 10:282-290. https://doi.org/10.1016/0022-1694(70)90255-6
        """
        return self._skill_vs_mean_baseline()

    @MetricRegistry.register(
        "Non-parametric KGE", "RNP", "Non-parametric Kling-Gupta efficiency",
        best=(1.0, 1.0, 1.0, 1.0),
        overall_first=True,
        ratio=frozenset([3]),
    )
    def rnp(self) -> Tuple[float, float, float, float]:
        """Non-parametric Kling-Gupta Efficiency (RNP).

        Distance from a perfect fit, built from a rank correlation, a flow duration curve (FDC) match and a mean ratio.

        Formula: RNP = 1 - sqrt((alpha - 1)^2 + (beta - 1)^2 + (r - 1)^2), with
            r = Spearman rank correlation of pred and obs
            alpha = 1 - 0.5 * sum(|FDC_pred - FDC_obs|), FDC = sorted(x / (mean(x) * N))
            beta = mean(pred) / mean(obs)
        Returns: the tuple (RNP, r, alpha, beta).
        Range: (-inf, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: the observation mean is 0 (alpha and beta are NaN), the prediction mean is 0 (alpha is NaN), or either series is constant (r is NaN). Exact constant agreement returns (1, 1, 1, 1).

        References:
            Pool, Vis, Knight, and Seibert (2018). Evaluating model performance: towards a non-parametric variant of the Kling-Gupta efficiency. Hydrological Sciences Journal 63:1941-1953. https://doi.org/10.1080/02626667.2018.1552002
        """
        # Calculate means
        mean_sim = self.pred_mean
        mean_obs = self.obs_mean
        
        # Calculate normalized flow duration curves (undefined for a zero mean)
        if self._pred_mean_is_zero or self._obs_mean_is_zero:
            rnp_alpha = np.nan
        else:
            fdc_sim = np.sort(self.predictions / (mean_sim * self.N))
            fdc_obs = np.sort(self.observations / (mean_obs * self.N))
            # Calculate alpha component (flow duration curve similarity)
            rnp_alpha = 1 - 0.5 * bn.nansum(np.abs(fdc_sim - fdc_obs))
        
        # Calculate beta component (mean ratio)
        rnp_beta = self._over_obs_mean(mean_sim)
        
        # Calculate r component (Spearman correlation)
        from scipy.stats import spearmanr
        rnp_r = spearmanr(self.predictions, self.observations)[0]
        
        # Calculate RNP value
        rnp = 1 - np.sqrt((rnp_alpha - 1)**2 + (rnp_beta - 1)**2 + (rnp_r - 1)**2)
        
        return rnp, rnp_r, rnp_alpha, rnp_beta

    @MetricRegistry.register("Taylor Skill Score", "TSS", "Taylor skill score", best=1.0)
    def taylor_skill_score(self) -> float:
        """Taylor Skill Score (TSS).

        Skill from the correlation and the ratio of standard deviations, as used with the Taylor diagram.

        Formula: 4 * (1 + r)^4 / ((s + 1 / s)^2 * (1 + R0)^4), with r the Pearson correlation, s = std(pred) / std(obs) and R0 = 1.
        Range: [0, 1]. Best value: 1 (r = 1 and s = 1). Units: none.
        Undefined (NaN with a warning) when: either series is constant. Exact agreement returns 1.
        The standard deviation convention does not matter. s is a ratio of two standard deviations over the same points, so the divisor cancels.

        References:
            Taylor (2001). Summarizing multiple aspects of model performance in a single diagram. Journal of Geophysical Research: Atmospheres 106:7183-7192. https://doi.org/10.1029/2000JD900719
        """
        r = self.correlation_coefficient()
        std_ratio = _safe_divide(self._pred_std, self._obs_std)
        return _safe_divide(
            4 * (1 + r)**4,
            (_safe_divide(1, std_ratio) + std_ratio)**2 * (1 + 1)**4,
        )
