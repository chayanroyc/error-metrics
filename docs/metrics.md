[Home](../README.md) | [Usage](usage.md) | [Metrics](metrics.md) | [Ranking](ranking.md) | [Error sources](error-sources.md) | [Intervals](intervals.md) | [Weights](weights.md) | [Groups](groups.md) | [All pages](../README.md#documentation)

# Metric reference

This page groups the metrics by family and lists every metric with its method, range, and ideal value.

## Metric families

The table groups the 119 metrics by what they measure. A decomposition splits one total error, such as the MSE, into components that add up to it.

| Family | Relevant abbreviations |
| --- | --- |
| Core error | `MAE`, `MedAE`, `RMSE`, `ME`, `MAGE`, `RMSD`, `MAD`, `SD`, `RSE`, `CRMSE`, `MSLE`, `CRPS`, `PinballLoss`, `MSE`, `SSE`, `GMAE`, `GRMSE` |
| Normalized or relative error | `NMSE`, `RE`, `MASE`, `MNAE`, `RAE`, `FAE`, `RED`, `iqRMSE`, `NMAEp`, `U2`, `MRAE`, `NMAEF` |
| Bias | `MB`, `CRM`, `MNB`, `FB`, `MFB`, `MFE`, `GMB`, `MBD`, `MBF`, `NMBF`, `FBCH`, `SSPB` |
| Correlation and agreement | `R`, `SpearmanR`, `KendallTau`, `LCCC`, `R2`, `CI`, `WIA`, `WIAr`, `RD`, `GTcriteria`, `Rm`, `BM`, `dCor`, `lambda` |
| Efficiency and environmental scores | `EV`, `EC`, `NSE`, `NNSE`, `VAF`, `KGE`, `KGE2012`, `KGEdp`, `DE`, `LME`, `LCEf`, `LCE`, `RNP`, `TSS`, `SS`, `RelSE`, `RRSE` |
| Distribution and statistics | `KSI`, `PHI`, `SUSE`, `AD`, `KLD`, `IQR`, `STD`, `Gini` |
| Percentage | `MAAPE`, `FAC2`, `MPE`, `MAPE`, `sMAPE`, `MSPE`, `RMSPE`, `MdAPE`, `MSA` |
| Trend and direction | `PCD`, `PeakTiming`, `SBF` |
| Spatial pattern | `MSPAEF`, `SPAEF`, `Esp`, `WASPAEF` |
| Binary events | `EventScores`, `ClassScores`, `DiagRatios` |
| Diagnostics and decompositions | `A10`, `A20`, `AIndex`, `U95`, `TS`, `OVER`, `CPI`, `FoM`, `MSDdecomposition`, `SMAdecomposition`, `BVdecomposition`, `BDSdecomposition`, `QuantileDecomposition`, `MAEdecomposition`, `MSEsystematic`, `KSdecomposition`, `NSEdecomposition`, `INE`, `MEAN`, `MEDIAN` |

## Complete metric reference

The table lists every metric in the registry, in registry order. "Method" is the method name on `ErrorMetrics`. "Range" is the set of possible values, and "Ideal" is the value for a perfect match. "Context-dependent" means that no single value applies. In the table, OLS is an ordinary least-squares straight-line fit, SD is the standard deviation, and CV is the coefficient of variation. The Lp-norm in the `NMAEp` row is `mean(abs(error) ** p) ** (1 / p)`. With `p=2` it is the RMSE, and with `p=1` it is the MAE.

<details>
<summary>Show the table of all 119 metrics</summary>

<!-- metric-reference:start -->
| Abbreviation | Metric | Method | Purpose | Range | Ideal |
| --- | --- | --- | --- | --- | --- |
| `MB` | Mean Bias | `mean_bias` | Mean Bias | Unbounded | `0` |
| `MAE` | Mean Absolute Error | `mean_absolute_error` | Mean Absolute Error | [0, ∞) | `0` |
| `MedAE` | Median Absolute Error | `median_absolute_error` | Median Absolute Error | [0, ∞) | `0` |
| `RMSE` | Root Mean Squared Error | `root_mean_squared_error` | Root Mean Squared Error | [0, ∞) | `0` |
| `R` | Correlation Coefficient | `correlation_coefficient` | Pearson correlation coefficient | [-1, 1] | `1` |
| `SpearmanR` | Spearman Rank Correlation | `spearman_r` | Spearman rank correlation coefficient | [-1, 1] | `1` |
| `KendallTau` | Kendall Tau Correlation | `kendall_tau` | Kendall's tau rank correlation coefficient | [-1, 1] | `1` |
| `LCCC` | Lin's Concordance Correlation | `lccc` | Measure of agreement | [-1, 1] | `1` |
| `EV` | Explained Variance | `ev` | Proportion of variance explained | (-∞, 1] | `1` |
| `NMSE` | Normalized Mean Square Error | `nmse` | Normalized mean square error | Context-dependent | `0` |
| `CRM` | Coefficient of Residual Mass | `coefficient_of_residual_mass` | Coefficient of Residual Mass | Unbounded | `0` |
| `RE` | Relative Error | `relative_error` | Relative Error | [0, ∞) | `0` |
| `EC` | Efficiency Coefficient | `efficiency_coefficient` | Efficiency Coefficient | (-∞, 1] | `1` |
| `MASE` | Mean Absolute Scaled Error | `mean_absolute_scaled_error` | Mean Absolute Scaled Error | [0, ∞) | `0` |
| `MAAPE` | Mean Arctangent Absolute Percentage Error | `mean_arctangent_absolute_percentage_error` | Bounded angular percentage error (radians) | [0, π/2] | `0` |
| `A10` | A10 Index | `a10_index` | A10 Index | [0, 1] | `1` |
| `CI` | Confidence Index | `confidence_index` | Confidence Index | [-1, 1] | `1` |
| `ME` | Max Error | `max_error` | Max Error | [0, ∞) | `0` |
| `R2` | Coefficient of Determination | `coefficient_of_determination` | R-squared | [0, 1] | `1` |
| `MNB` | Mean Normalized Bias | `mean_normalized_bias` | Mean Normalized Bias | Unbounded | `0` |
| `MNAE` | Mean Normalized Absolute Error | `mean_normalized_absolute_error` | Mean Normalized Absolute Error | [0, ∞) | `0` |
| `FB` | Fractional Bias | `fb` | Measure of relative bias | Unbounded | `0` |
| `FAE` | Fractional Absolute Error | `fae` | Measure of relative absolute error | Context-dependent | `0` |
| `MFB` | Mean Fractional Bias | `mean_fractional_bias` | Pointwise mean fractional bias; requires nonnegative paired inputs | [-2, 2] | `0` |
| `MFE` | Mean Fractional Error | `mean_fractional_error` | Pointwise mean fractional absolute error; requires nonnegative paired inputs | [0, 2] | `0` |
| `MAGE` | Mean Absolute Gross Error | `mean_absolute_gross_error` | Mean Absolute Gross Error | [0, ∞) | `0` |
| `GMB` | Geometric Mean Bias | `geometric_mean_bias` | Geometric Mean Bias | (0, ∞) | `1` |
| `FAC2` | Factor of Observations 2 | `factor_of_observations2` | Share of points with observation/prediction in [0.5, 2] | [0, 1] | `1` |
| `MBD` | Mean Bias Difference | `mean_bias_difference` | Mean Bias Difference | Unbounded | `0` |
| `RMSD` | Root Mean Square Difference | `root_mean_square_difference` | Root Mean Square Difference | Context-dependent | `0` |
| `MAD` | Mean Absolute Difference | `mean_absolute_difference` | Mean Absolute Difference | Context-dependent | `0` |
| `SD` | Standard Deviation of Residual | `standard_deviation_of_residual` | Standard Deviation of Residual | Context-dependent | `0` |
| `SBF` | Slope of Best-Fit Line | `slope_of_best_fit_line` | Slope of Best-Fit Line | Unbounded | `1` |
| `U95` | Uncertainty at 95% | `uncertainty_95` | Uncertainty at 95% | [0, ∞) | `0` |
| `TS` | t-Statistic | `t_statistic` | t-Statistic | [0, ∞) | `0` |
| `NSE` | Nash-Sutcliffe Efficiency | `nash_sutcliffe_efficiency` | Nash-Sutcliffe Efficiency | (-∞, 1] | `1` |
| `NNSE` | Normalized NSE | `normalized_nse` | Normalized Nash-Sutcliffe Efficiency | [0, 1] | `1` |
| `RAE` | Relative Absolute Error | `relative_absolute_error` | Relative Absolute Error | [0, ∞) | `0` |
| `VAF` | Variance Accounted For | `variance_accounted_for` | Variance Accounted For | (-∞, 100] | `100` |
| `RSE` | Residual Standard Error | `residual_standard_error` | Residual Standard Error | [0, ∞) | `0` |
| `KGE` | Kling-Gupta Efficiency | `kling_gupta_efficiency` | Kling-Gupta Efficiency (2009 version) | (-∞, 1] | `(1, 1, 1, 1)` |
| `KGE2012` | Modified Kling-Gupta Efficiency | `modified_kling_gupta_efficiency` | Kling-Gupta Efficiency (2012 version) | (-∞, 1] | `(1, 1, 1, 1)` |
| `KGEdp` | Kling-Gupta Efficiency Double Prime | `kling_gupta_efficiency_double_prime` | Kling-Gupta Efficiency (Tang et al. 2021) | (-∞, 1] | `(1, 1, 1, 0)` |
| `DE` | Diagnostic Efficiency | `diagnostic_efficiency` | Diagnostic Efficiency (Schwemmle et al. 2021) | [0, ∞) | `(0, 1, 0, 0)` |
| `LME` | Liu Model Efficiency | `liu_model_efficiency` | Liu Model Efficiency (Liu 2020) | (-∞, 1] | `(1, 1, 1, 1, 1)` |
| `LCEf` | Least-squares Combined Efficiency | `least_squares_combined_efficiency` | Least-squares Combined Efficiency (Lee & Choi 2022) | (-∞, 1] | `(1, 1, 1, 1, 1, 1)` |
| `WIA` | Willmott's Index of Agreement | `willmotts_index_of_agreement` | Willmott's Index of Agreement | [0, 1] | `1` |
| `WIAr` | Refined Index of Agreement | `refined_index_of_agreement` | Refined Index of Agreement (Willmott et al. 2012) | [-1, 1] | `1` |
| `LCE` | Legates Coefficient of Efficiency | `legates_coefficient_of_efficiency` | Legates Coefficient of Efficiency | (-∞, 1] | `1` |
| `KSI` | Kolmogorov-Smirnov Test Integral | `ksi` | Measure of distribution similarity | [0, ∞) | `0` |
| `PHI` | Percentage of Histogram Intersection | `phi` | Histogram-overlap distribution similarity; requires integer `n_bins >= 1` | [0, 1] | `1` |
| `SUSE` | Scaled and Unscaled Shannon Entropy Difference | `suse` | Entropy-based variability similarity; requires integer `n_bins >= 1` | [0, ∞) | `0` |
| `OVER` | OVER Statistic | `over_metric` | KSI area above the critical value | [0, ∞) | `0` |
| `IQR` | Interquartile Range | `IQR` | Measure of statistical dispersion | [0, ∞) | No fixed ideal |
| `STD` | Standard Deviation | `STD` | Measure of data spread | [0, ∞) | No fixed ideal |
| `MBF` | Mean Bias Factor | `mean_bias_factor` | Ratio of mean prediction to mean observation; requires strictly positive prediction and observation means | (0, ∞) | `1` |
| `NMBF` | Normalized Mean Bias Factor | `nmbf` | Measure of bias factor | (-∞, ∞) | `0` |
| `CPI` | Combined Performance Index | `cpi` | Overall performance measure | [0, ∞) | `0` |
| `RED` | Relative Euclidean Distance | `red` | Measure of relative distance | [0, ∞) | `0` |
| `FoM` | Figure of Merit | `figure_of_merit` | Measure of model performance | Context-dependent | `100` |
| `MSDdecomposition` | MSD Decomposition | `msd_decomposition` | Mean Square Deviation decomposition (Gauch, Hwang and Fick 2003) | Context-dependent | `(0, 0, 0, 0)` |
| `SS` | Skill Score vs Climatology | `skill_score_against_climatology` | Skill score against climatology | (-∞, 1] | `1` |
| `AD` | Anderson-Darling Distance | `anderson_darling_distance` | Two-sample Anderson-Darling rank statistic (Scholz and Stephens 1987) | [0, ∞) | `0` |
| `KLD` | Kullback-Leibler Divergence | `kullback_leibler_divergence` | Kullback-Leibler divergence | [0, ∞) | `0` |
| `MPE` | Mean Percentage Error | `mean_percentage_error` | Mean percentage error | Context-dependent | `0` |
| `MAPE` | Mean Absolute Percentage Error | `mean_absolute_percentage_error` | Mean absolute percentage error | [0, ∞) | `0` |
| `sMAPE` | Symmetric Mean Absolute Percentage Error | `symmetric_mean_absolute_percentage_error` | Symmetric mean absolute percentage error | [0, 200] | `0` |
| `CRPS` | Continuous Ranked Probability Score | `continuous_ranked_probability_score` | Continuous ranked probability score | [0, ∞) | `0` |
| `U2` | Theil's Inequality Coefficient | `theils_u2` | Theil's U2: error relative to a no-change forecast | [0, ∞) | `0` |
| `BM` | Berry-Mielke Index | `berry_mielke_score` | Berry & Mielke's agreement score: 0 is no better than a random pairing | [-1, 1] | `1` |
| `dCor` | Distance Correlation | `distance_correlation` | Distance correlation (Székely et al. 2007) | [0, 1] | `1` |
| `lambda` | Duveiller Agreement Coefficient | `duveiller_agreement_coefficient` | Symmetric agreement coefficient with the kappa correction (Duveiller et al. 2016) | [0, 1] | `1` |
| `iqRMSE` | Inter-Quartile RMSE | `interquartile_rmse` | Inter-Quartile Root Mean Squared Error | [0, ∞) | `0` |
| `SMAdecomposition` | SMA Decomposition | `sma_decomposition` | SMA regression and error decomposition (Correndo et al. 2021) | Context-dependent | `(1, 0, 0, 0, 0, 0, 0)` |
| `RNP` | Non-parametric KGE | `rnp` | Non-parametric Kling-Gupta efficiency | Context-dependent | `(1, 1, 1, 1)` |
| `TSS` | Taylor Skill Score | `taylor_skill_score` | Taylor skill score | Context-dependent | `1` |
| `MEAN` | Mean Values | `meann` | Mean values of observations and predictions | Context-dependent | No fixed ideal |
| `MEDIAN` | Median Values | `mediann` | Median values of observations and predictions | Context-dependent | No fixed ideal |
| `CRMSE` | Centered Root Mean Square | `centered_root_mean_square` | Centered root mean square error | [0, ∞) | `0` |
| `MSLE` | Mean Squared Logarithmic Error | `mean_squared_logarithmic_error` | Mean squared logarithmic error | [0, ∞) | `0` |
| `NMAEp` | Normalized Mean Absolute p-Error | `nmaep` | Lp-norm accuracy normalized by mean observation; requires finite `p > 0` and nonzero observation mean | [0, ∞) | `0` |
| `Gini` | Gini Coefficient | `gini_coefficient` | Gini coefficient for ranking evaluation | Context-dependent | No fixed ideal |
| `PCD` | Prediction of Change in Direction | `prediction_of_change_in_direction` | Prediction of Change in Direction | [0, 1] | `1` |
| `AIndex` | A-Index | `a_index` | Share of points with observation/prediction within 1 +/- tolerance (default 0.20, 0 < tolerance < 1) | [0, 1] | `1` |
| `A20` | A20 Index | `a20_index` | A20 Index | [0, 1] | `1` |
| `BVdecomposition` | Bias-Variance Decomposition | `bias_variance_decomposition` | MSE split into squared bias and error variance (Hodson et al. 2021); returns (MSE, Bias^2, Var(e)) | Each component [0, ∞) | `(0, 0, 0)` |
| `BDSdecomposition` | Bias-Distribution-Sequence Decomposition | `bias_distribution_sequence_decomposition` | MSE split into bias, distribution and sequence components (Hodson et al. 2021); returns (MSE, Bias^2, Distribution, Sequence) | Each component [0, ∞) | `(0, 0, 0, 0)` |
| `QuantileDecomposition` | Quantile Decomposition | `quantile_decomposition` | MSE split by observation quantile bins (Hodson et al. 2021); integer `n_bins >= 1`, default 4; returns (MSE, share_1, ..., share_k) | Each component [0, ∞) | All zeros (length `n_bins + 1`) |
| `MAEdecomposition` | MAE Decomposition | `mae_decomposition` | MAE shared among bias, proportionality and unsystematic components (Robeson and Willmott 2023); returns (MAE, MAE_b, MAE_p, MAE_u) | Each component [0, ∞) | `(0, 0, 0, 0)` |
| `MSEsystematic` | Systematic and Unsystematic MSE | `mse_systematic_unsystematic` | MSE split into systematic and unsystematic components from the OLS fit of predictions on observations (Willmott 1981); returns (MSE, MSE_s, MSE_u) | Each component [0, ∞) | `(0, 0, 0)` |
| `KSdecomposition` | Kobayashi-Salam MSD Decomposition | `kobayashi_salam_decomposition` | MSD split into squared bias, squared difference of standard deviations and lack of correlation, plus each share of the MSD (Kobayashi and Salam 2000); returns (MSD, SB, SDSD, LCS, SB/MSD, SDSD/MSD, LCS/MSD) | Components [0, ∞); shares [0, 1] | `(0, 0, 0, 0, 0, 0, 0)` |
| `NSEdecomposition` | Murphy NSE Decomposition | `nse_decomposition` | Skill score against the observation mean (NSE) as correlation strength minus conditional bias minus unconditional bias (Murphy 1988); returns (SS, A, B, C) | SS (-∞, 1]; A [0, 1]; B, C [0, ∞) | `(1, 1, 0, 0)` |
| `PeakTiming` | Peak Timing Error | `peak_timing` | Mean time offset between observed peaks and the highest prediction near each (Kratzert et al. 2021); integer `window >= 1` (default 3), integer `distance >= 1` (default 100), `prominence` None or >= 0; returns (mean abs offset, peaks used) | mean abs offset [0, window] | `0` and the peak count |
| `MSPAEF` | Modified Spatial Efficiency | `modified_spatial_efficiency` | One minus a distance built from correlation, IQR-scaled RMSE, IQR-scaled mean bias and a symmetric standard deviation ratio term, for maps passed flattened (Karpasitis et al. 2026, Eq. 7-9); returns (MSPAEF, r, NRMSE, G, D) | MSPAEF (-∞, 1]; r [-1, 1]; NRMSE, G, D [0, ∞) | `(1, 1, 0, 0, 0)` |
| `SPAEF` | Spatial Efficiency | `spatial_efficiency` | One minus a distance built from correlation, ratio of coefficients of variation and histogram overlap of z-scores on common bins (Demirel et al. 2018); `n_bins` None (int(round(sqrt(N)))) or integer >= 1; returns (SPAEF, correlation, CV ratio, histogram intersection) | SPAEF (-∞, 1]; correlation [-1, 1]; histogram intersection [0, 1] | `(1, 1, 1, 1)` |
| `Esp` | Spatial Pattern Efficiency | `spatial_pattern_efficiency` | One minus a distance built from Spearman correlation, ratio of coefficients of variation and the RMS difference of z-scores (Dembélé et al. 2020); returns (Esp, rs, CV ratio, z-score term) | Esp (-∞, 1]; rs [-1, 1] | `(1, 1, 1, 1)` |
| `WASPAEF` | Wasserstein Spatial Efficiency | `wasserstein_spatial_efficiency` | Distance built from correlation, SD ratio and a Wasserstein distance of the values centred and scaled to SD 1 plus the mean gap in observation SD units, for maps passed flattened (Gómez et al. 2024); lower is better; returns (WASPAEF, r, SD ratio, Wasserstein term) | WASPAEF [0, ∞); r [-1, 1] | `(0, 1, 1, 0)` |
| `INE` | Information and Noise Error | `information_noise` | Splits the forecast error into an information error along the observed anomaly and a noise error at right angles to it (Bonavita and Geer 2026). `climatology` is None, a number or an array, and is needed when `subtract_mean=False`. `subtract_mean` is True or False. `weights` is None (equal weights) or an array of non-negative point weights, such as cos(latitude), with the shape of the inputs or the same number of values flattened. Returns (total, IE, NE, FI, ACC, SDAF/SDAV), where FI is the forecast information, ACC is the anomaly correlation and SDAF/SDAV is the activity ratio | total, IE, NE [0, ∞); FI any real; ACC [-1, 1]; ratio [0, ∞) | `(0, 0, 0, 1, 1, 1)` |
| `EventScores` | Event Scores | `event_scores` | Scores of the 2x2 table of hits, false alarms, misses and correct negatives, where an event is a value at or above `threshold` in both series, or at or below it with `direction="below"`, and `inclusive=False` leaves out values equal to `threshold` (Hogan and Mason 2012; Peirce 1884; Gilbert 1884; Heidke 1926; Ferro and Stephenson 2011). `threshold` is required, `inclusive` is True or False and `direction` is `"above"` or `"below"`. `contingency_table(threshold, inclusive, direction="above")` returns the counts (a, b, c, d). `all_metrics()` skips it unless `params` has an `EventScores` entry with a threshold. Returns (FBI, POD, FAR, POFD, CSI, ETS, HSS, PSS, SEDI) | FBI [0, ∞); POD, FAR, POFD, CSI [0, 1]; ETS [-1/3, 1]; HSS, PSS, SEDI [-1, 1] | `(1, 1, 0, 0, 1, 1, 1, 1, 1)` |
| `ClassScores` | Classification Scores | `class_scores` | Scores of the same 2x2 table as `EventScores` with the names of classification, where an event is a value at or above `threshold` in both series, or at or below it with `direction="below"`, and `inclusive=False` leaves out values equal to `threshold` (Matthews 1975; van Rijsbergen 1979; Powers 2011; Brodersen et al. 2010; Naser and Alavi 2023, Table 2). `threshold` is required, `inclusive` is True or False and `direction` is `"above"` or `"below"`. ACA with weight 0.5 is `BA` and Hamming loss for one binary label is `1 - ACC`, so neither is a component. `all_metrics()` skips it unless `params` has a `ClassScores` entry with a threshold. Returns (TNR, NPV, FOR, LR-, ACC, F1, F2, MCC, MK, BA) | TNR, NPV, FOR, ACC, F1, F2, BA [0, 1]; LR- [0, ∞); MCC, MK [-1, 1] | `(1, 1, 0, 0, 1, 1, 1, 1, 1, 1)` |
| `DiagRatios` | Diagnostic Ratios | `diagnostic_ratios` | Positive likelihood ratio and diagnostic odds ratio of the same 2x2 table (Glas et al. 2003; Naser and Alavi 2023, Table 2). Both are infinite for a forecast without false alarms, so they are `NaN` with a `MetricWarning` there, also for a perfect forecast, and they have no best value. `threshold` is required, `inclusive` is True or False and `direction` is `"above"` or `"below"`. `all_metrics()` skips it unless `params` has a `DiagRatios` entry with a threshold. Returns (LR+, DOR) | [0, ∞) | No fixed ideal |
| `PinballLoss` | Pinball Loss | `pinball_loss` | Mean pinball (quantile) loss at quantile level `alpha`: under-prediction costs `alpha` per unit and over-prediction costs `1 - alpha` (Koenker and Bassett 1978; Gneiting and Raftery 2007; Gneiting 2011). `alpha` is required and is a finite number strictly between 0 and 1. `alpha = 0.5` gives `MAE / 2`. `all_metrics()` skips it unless `params` has a `PinballLoss` entry with `alpha` | [0, ∞) | `0` |
| `MSE` | Mean Squared Error | `mean_squared_error` | Mean of the squared errors | [0, ∞) | `0` |
| `SSE` | Sum of Squared Errors | `sum_of_squared_errors` | Sum of the squared errors | [0, ∞) | `0` |
| `RelSE` | Relative Squared Error | `relative_squared_error` | Squared error relative to predicting the observation mean (1 - NSE) | [0, ∞) | `0` |
| `RRSE` | Root Relative Squared Error | `root_relative_squared_error` | Square root of RelSE | [0, ∞) | `0` |
| `GMAE` | Geometric Mean Absolute Error | `geometric_mean_absolute_error` | Geometric mean of the absolute errors | [0, ∞) | `0` |
| `GRMSE` | Geometric Root Mean Squared Error | `geometric_root_mean_squared_error` | Same value as GMAE, written with squared errors | [0, ∞) | `0` |
| `MSPE` | Mean Square Percentage Error | `mean_square_percentage_error` | Mean of the squared percentage errors | [0, ∞) | `0` |
| `RMSPE` | Root Mean Square Percentage Error | `root_mean_square_percentage_error` | Square root of MSPE, in percent | [0, ∞) | `0` |
| `MRAE` | Mean Relative Absolute Error | `mean_relative_absolute_error` | Absolute error relative to the distance of each observation from the observation mean | [0, ∞) | `0` |
| `RD` | Relative Index of Agreement | `relative_index_of_agreement` | Willmott's index of agreement on relative deviations (Krause et al. 2005) | (-∞, 1] | `1` |
| `FBCH` | Fractional Bias of the Means | `fractional_bias_of_means` | Mean difference over the mean of the two means, positive for underprediction (Chang and Hanna 2004) | [-2, 2] for values of 0 or more | `0` |
| `GTcriteria` | Golbraikh-Tropsha Criteria | `golbraikh_tropsha_criteria` | Five statistics for external predictivity: R^2, the slopes k and k' through the origin, and R0^2 and R0'^2 (Golbraikh and Tropsha 2002). Compare them with the thresholds in the docstring. | Context-dependent | `(1, 1, 1, 1, 1)` |
| `Rm` | Modified Squared Correlation | `modified_squared_correlation` | Squared correlation reduced by its gap to the through-origin R0^2 (Roy and Roy 2008) | (-∞, 1] | `1` |
| `NMAEF` | Normalized Mean Absolute Error Factor | `nmaef` | Mean absolute error divided by the smaller of the two mean magnitudes (Gustafson and Yu 2012); requires prediction and observation means that are not 0 and have the same sign | [0, ∞) | `0` |
| `MdAPE` | Median Absolute Percentage Error | `median_absolute_percentage_error` | Median of the absolute percentage errors (Hyndman and Koehler 2006); skips pairs where the observation is 0 | [0, ∞) | `0` |
| `MSA` | Median Symmetric Accuracy | `median_symmetric_accuracy` | Typical error as a percent from the median of abs(ln(pred / obs)), so a factor too high and the same factor too low count the same (Morley et al. 2018); skips pairs with a value of 0 or less | [0, ∞) | `0` |
| `SSPB` | Symmetric Signed Percentage Bias | `symmetric_signed_percentage_bias` | Typical bias as a signed percent from the median of ln(pred / obs), positive when predictions are higher (Morley et al. 2018); skips pairs with a value of 0 or less | Unbounded | `0` |
<!-- metric-reference:end -->

</details>

<details>
<summary>Formulas for MBF, MFB, MFE, NMAEp, PHI, and SUSE</summary>

In these formulas, $`P_i`$ are the predictions, $`O_i`$ the observations, $`n`$ the number of pairs, and $`\bar P`$ and $`\bar O`$ the means.

### Bias metrics

- `MBF` needs two positive means.

  $`\displaystyle \mathrm{MBF} = \frac{\bar P}{\bar O}`$

- `MFB` and `MFE` need values of zero or more. A pair where both values are zero adds
  zero.

  $`\displaystyle \mathrm{MFB} = \frac{1}{n} \sum_{i=1}^{n} \frac{2 \, (P_i - O_i)}{P_i + O_i} \qquad \mathrm{MFE} = \frac{1}{n} \sum_{i=1}^{n} \frac{2 \, \lvert P_i - O_i \rvert}{P_i + O_i}`$

### Normalized error

- `NMAEp` takes `p`, which must be finite and greater than 0. The mean observation must be nonzero.
  With `p=2`, the numerator is the RMSE.

  $`\displaystyle \mathrm{NMAE}_p = \frac{\left( \frac{1}{n} \sum_{i=1}^{n} \lvert P_i - O_i \rvert^p \right)^{1/p}}{\lvert \bar O \rvert}`$

### Distribution similarity

- `PHI` adds up the smaller of the two histogram probabilities in each bin $`k`$: $`p_k`$ for the predictions and $`o_k`$ for the observations.
  `n_bins` must be an integer of 1 or more. Both histograms use the same bins.
  A value of 1 means identical histograms, and 0 means no overlap.

  $`\displaystyle \mathrm{PHI} = \sum_{k} \min(p_k, \, o_k)`$
- `SUSE` is the larger of two entropy differences. $`H`$ is the Shannon entropy,
  with the natural logarithm, of the nonzero histogram probabilities. $`H_{\mathrm{common}}`$ uses
  common bins that span both series. $`H_{\mathrm{own}}`$ uses separate bins that come from each series alone.
  `n_bins` must be an integer of 1 or more.

  $`\displaystyle \mathrm{SUSE} = \max\left( \lvert H_{\mathrm{common}}(P) - H_{\mathrm{common}}(O) \rvert, \; \lvert H_{\mathrm{own}}(P) - H_{\mathrm{own}}(O) \rvert \right)`$

</details>
