[Home](../README.md) | [Usage](usage.md) | [Metrics](metrics.md) | [Ranking](ranking.md) | [Error sources](error-sources.md) | [Intervals](intervals.md) | [Weights](weights.md) | [Groups](groups.md) | [All pages](../README.md#documentation)

# Metric reference

This page groups the metrics by family and lists every metric with its method, range, and ideal value.

> [!WARNING]
> `R2` here is not `r2_score` from scikit-learn. `R2` is the squared Pearson correlation, so it ignores bias. For the number that `r2_score` gives, use `NSE`.
>
> Example: the observations are 1, 2, 3, 4, 5 and the predictions are 3, 4, 5, 6, 7, always 2 too high. `R2` is 1, but `NSE` and `r2_score` are -1.

## Metric families

The table groups the 117 metrics by what they measure. Each name links to the formula, an example and the references of the metric. A decomposition splits one total error, such as the MSE, into components that add up to it.

| Family | Relevant abbreviations |
| --- | --- |
| Core error | [`MAE`](metric-details.md#mae), [`MedAE`](metric-details.md#medae), [`RMSE`](metric-details.md#rmse), [`ME`](metric-details.md#me), [`MAGE`](metric-details.md#mage), [`RMSD`](metric-details.md#rmsd), [`MAD`](metric-details.md#mad), [`SD`](metric-details.md#sd), [`RSE`](metric-details.md#rse), [`CRMSE`](metric-details.md#crmse), [`MSLE`](metric-details.md#msle), [`CRPS`](metric-details.md#crps), [`PinballLoss`](metric-details.md#pinballloss), [`MSE`](metric-details.md#mse), [`SSE`](metric-details.md#sse), [`GMAE`](metric-details.md#gmae), [`GRMSE`](metric-details.md#grmse) |
| Normalized or relative error | [`NMSE`](metric-details.md#nmse), [`RE`](metric-details.md#re), [`MASE`](metric-details.md#mase), [`MNAE`](metric-details.md#mnae), [`RAE`](metric-details.md#rae), [`FAE`](metric-details.md#fae), [`RED`](metric-details.md#red), [`iqRMSE`](metric-details.md#iqrmse), [`NMAEp`](metric-details.md#nmaep), [`U2`](metric-details.md#u2), [`MRAE`](metric-details.md#mrae), [`NMAEF`](metric-details.md#nmaef) |
| Bias | [`MB`](metric-details.md#mb), [`CRM`](metric-details.md#crm), [`MNB`](metric-details.md#mnb), [`FB`](metric-details.md#fb), [`MFB`](metric-details.md#mfb), [`MFE`](metric-details.md#mfe), [`GMB`](metric-details.md#gmb), [`MBD`](metric-details.md#mbd), [`MBF`](metric-details.md#mbf), [`NMBF`](metric-details.md#nmbf), [`FBCH`](metric-details.md#fbch), [`SSPB`](metric-details.md#sspb) |
| Correlation and agreement | [`R`](metric-details.md#r), [`SpearmanR`](metric-details.md#spearmanr), [`KendallTau`](metric-details.md#kendalltau), [`LCCC`](metric-details.md#lccc), [`R2`](metric-details.md#r2), [`CI`](metric-details.md#ci), [`WIA`](metric-details.md#wia), [`WIAr`](metric-details.md#wiar), [`RD`](metric-details.md#rd), [`GTcriteria`](metric-details.md#gtcriteria), [`Rm`](metric-details.md#rm), [`BM`](metric-details.md#bm), [`dCor`](metric-details.md#dcor), [`lambda`](metric-details.md#lambda) |
| Efficiency and environmental scores | [`EV`](metric-details.md#ev), [`EC`](metric-details.md#ec), [`NSE`](metric-details.md#nse), [`NNSE`](metric-details.md#nnse), [`VAF`](metric-details.md#vaf), [`KGE`](metric-details.md#kge), [`KGE2012`](metric-details.md#kge2012), [`KGEdp`](metric-details.md#kgedp), [`DE`](metric-details.md#de), [`LME`](metric-details.md#lme), [`LCEf`](metric-details.md#lcef), [`LCE`](metric-details.md#lce), [`RNP`](metric-details.md#rnp), [`TSS`](metric-details.md#tss), [`SS`](metric-details.md#ss), [`RelSE`](metric-details.md#relse), [`RRSE`](metric-details.md#rrse) |
| Distribution and statistics | [`KSI`](metric-details.md#ksi), [`PHI`](metric-details.md#phi), [`SUSE`](metric-details.md#suse), [`AD`](metric-details.md#ad), [`KLD`](metric-details.md#kld), [`IQR`](metric-details.md#iqr), [`STD`](metric-details.md#std), [`Gini`](metric-details.md#gini) |
| Percentage | [`MAAPE`](metric-details.md#maape), [`FAC2`](metric-details.md#fac2), [`MPE`](metric-details.md#mpe), [`MAPE`](metric-details.md#mape), [`sMAPE`](metric-details.md#smape), [`MSPE`](metric-details.md#mspe), [`RMSPE`](metric-details.md#rmspe), [`MdAPE`](metric-details.md#mdape), [`MSA`](metric-details.md#msa) |
| Trend and direction | [`PCD`](metric-details.md#pcd), [`PeakTiming`](metric-details.md#peaktiming), [`SBF`](metric-details.md#sbf) |
| Spatial pattern | [`MSPAEF`](metric-details.md#mspaef), [`SPAEF`](metric-details.md#spaef), [`Esp`](metric-details.md#esp), [`WASPAEF`](metric-details.md#waspaef) |
| Binary events | [`EventScores`](metric-details.md#eventscores), [`ClassScores`](metric-details.md#classscores), [`DiagRatios`](metric-details.md#diagratios) |
| Diagnostics and decompositions | [`AIndex`](metric-details.md#aindex), [`U95`](metric-details.md#u95), [`TS`](metric-details.md#ts), [`OVER`](metric-details.md#over), [`CPI`](metric-details.md#cpi), [`FoM`](metric-details.md#fom), [`MSDdecomposition`](metric-details.md#msddecomposition), [`SMAdecomposition`](metric-details.md#smadecomposition), [`BVdecomposition`](metric-details.md#bvdecomposition), [`BDSdecomposition`](metric-details.md#bdsdecomposition), [`QuantileDecomposition`](metric-details.md#quantiledecomposition), [`MAEdecomposition`](metric-details.md#maedecomposition), [`MSEsystematic`](metric-details.md#msesystematic), [`KSdecomposition`](metric-details.md#ksdecomposition), [`NSEdecomposition`](metric-details.md#nsedecomposition), [`INE`](metric-details.md#ine), [`MEAN`](metric-details.md#mean), [`MEDIAN`](metric-details.md#median) |

## Complete metric reference

The table lists every metric in the registry, in registry order. "Metric" links to the formula, an example and the references of the metric. "Method" is the method name on `ErrorMetrics`. "Range" is the set of possible values, and "Ideal" is the value for a perfect match. "Takes weights" says whether the metric accepts unequal `point_weights` (see [Weights for each pair](weights.md)). "Returns" is how many numbers the metric gives. A metric with more than one returns a tuple. "Context-dependent" means that no single value applies. In the table, OLS is an ordinary least-squares straight-line fit, SD is the standard deviation, and CV is the coefficient of variation. The Lp-norm in the `NMAEp` row is `mean(abs(error) ** p) ** (1 / p)`. With `p=2` it is the RMSE, and with `p=1` it is the MAE.

<details>
<summary>Show the table of all 117 metrics</summary>

<!-- metric-reference:start -->
| Abbreviation | Metric | Method | Purpose | Range | Ideal | Takes weights | Returns |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `MB` | [Mean Bias](metric-details.md#mb) | `mean_bias` | Mean Bias | Unbounded | `0` | yes | 1 |
| `MAE` | [Mean Absolute Error](metric-details.md#mae) | `mean_absolute_error` | Mean Absolute Error | [0, ∞) | `0` | yes | 1 |
| `MedAE` | [Median Absolute Error](metric-details.md#medae) | `median_absolute_error` | Median Absolute Error | [0, ∞) | `0` | no | 1 |
| `RMSE` | [Root Mean Squared Error](metric-details.md#rmse) | `root_mean_squared_error` | Root Mean Squared Error | [0, ∞) | `0` | yes | 1 |
| `R` | [Correlation Coefficient](metric-details.md#r) | `correlation_coefficient` | Pearson correlation coefficient | [-1, 1] | `1` | yes | 1 |
| `SpearmanR` | [Spearman Rank Correlation](metric-details.md#spearmanr) | `spearman_r` | Spearman rank correlation coefficient | [-1, 1] | `1` | no | 1 |
| `KendallTau` | [Kendall Tau Correlation](metric-details.md#kendalltau) | `kendall_tau` | Kendall's tau rank correlation coefficient | [-1, 1] | `1` | no | 1 |
| `LCCC` | [Lin's Concordance Correlation](metric-details.md#lccc) | `lccc` | Measure of agreement | [-1, 1] | `1` | yes | 1 |
| `EV` | [Explained Variance](metric-details.md#ev) | `ev` | Proportion of variance explained | (-∞, 1] | `1` | yes | 1 |
| `NMSE` | [Normalized Mean Square Error](metric-details.md#nmse) | `nmse` | Normalized mean square error | Context-dependent | `0` | yes | 1 |
| `CRM` | [Coefficient of Residual Mass](metric-details.md#crm) | `coefficient_of_residual_mass` | Coefficient of Residual Mass | Unbounded | `0` | yes | 1 |
| `RE` | [Relative Error](metric-details.md#re) | `relative_error` | Relative Error | [0, ∞) | `0` | yes | 1 |
| `EC` | [Efficiency Coefficient](metric-details.md#ec) | `efficiency_coefficient` | Efficiency Coefficient | (-∞, 1] | `1` | yes | 1 |
| `MASE` | [Mean Absolute Scaled Error](metric-details.md#mase) | `mean_absolute_scaled_error` | Mean Absolute Scaled Error | [0, ∞) | `0` | no | 1 |
| `MAAPE` | [Mean Arctangent Absolute Percentage Error](metric-details.md#maape) | `mean_arctangent_absolute_percentage_error` | Bounded angular percentage error (radians) | [0, π/2] | `0` | yes | 1 |
| `CI` | [Confidence Index](metric-details.md#ci) | `confidence_index` | Confidence Index | [-1, 1] | `1` | yes | 1 |
| `ME` | [Max Error](metric-details.md#me) | `max_error` | Max Error | [0, ∞) | `0` | no | 1 |
| `R2` | [Coefficient of Determination](metric-details.md#r2) | `coefficient_of_determination` | R-squared | [0, 1] | `1` | yes | 1 |
| `MNB` | [Mean Normalized Bias](metric-details.md#mnb) | `mean_normalized_bias` | Mean Normalized Bias | Unbounded | `0` | yes | 1 |
| `MNAE` | [Mean Normalized Absolute Error](metric-details.md#mnae) | `mean_normalized_absolute_error` | Mean Normalized Absolute Error | [0, ∞) | `0` | yes | 1 |
| `FB` | [Fractional Bias](metric-details.md#fb) | `fb` | Measure of relative bias | Unbounded | `0` | yes | 1 |
| `FAE` | [Fractional Absolute Error](metric-details.md#fae) | `fae` | Measure of relative absolute error | Context-dependent | `0` | yes | 1 |
| `MFB` | [Mean Fractional Bias](metric-details.md#mfb) | `mean_fractional_bias` | Pointwise mean fractional bias; requires nonnegative paired inputs | [-2, 2] | `0` | yes | 1 |
| `MFE` | [Mean Fractional Error](metric-details.md#mfe) | `mean_fractional_error` | Pointwise mean fractional absolute error; requires nonnegative paired inputs | [0, 2] | `0` | yes | 1 |
| `MAGE` | [Mean Absolute Gross Error](metric-details.md#mage) | `mean_absolute_gross_error` | Mean Absolute Gross Error | [0, ∞) | `0` | yes | 1 |
| `GMB` | [Geometric Mean Bias](metric-details.md#gmb) | `geometric_mean_bias` | Geometric Mean Bias | (0, ∞) | `1` | yes | 1 |
| `FAC2` | [Factor of Observations 2](metric-details.md#fac2) | `factor_of_observations2` | Share of points with observation/prediction in [0.5, 2] | [0, 1] | `1` | yes | 1 |
| `MBD` | [Mean Bias Difference](metric-details.md#mbd) | `mean_bias_difference` | Mean Bias Difference | Unbounded | `0` | yes | 1 |
| `RMSD` | [Root Mean Square Difference](metric-details.md#rmsd) | `root_mean_square_difference` | Root Mean Square Difference | Context-dependent | `0` | yes | 1 |
| `MAD` | [Mean Absolute Difference](metric-details.md#mad) | `mean_absolute_difference` | Mean Absolute Difference | Context-dependent | `0` | yes | 1 |
| `SD` | [Standard Deviation of Residual](metric-details.md#sd) | `standard_deviation_of_residual` | Standard Deviation of Residual | Context-dependent | `0` | yes | 1 |
| `SBF` | [Slope of Best-Fit Line](metric-details.md#sbf) | `slope_of_best_fit_line` | Slope of Best-Fit Line | Unbounded | `1` | yes | 1 |
| `U95` | [Uncertainty at 95%](metric-details.md#u95) | `uncertainty_95` | Uncertainty at 95% | [0, ∞) | `0` | yes | 1 |
| `TS` | [t-Statistic](metric-details.md#ts) | `t_statistic` | t-Statistic | [0, ∞) | `0` | no | 1 |
| `NSE` | [Nash-Sutcliffe Efficiency](metric-details.md#nse) | `nash_sutcliffe_efficiency` | Nash-Sutcliffe Efficiency | (-∞, 1] | `1` | yes | 1 |
| `NNSE` | [Normalized NSE](metric-details.md#nnse) | `normalized_nse` | Normalized Nash-Sutcliffe Efficiency | [0, 1] | `1` | yes | 1 |
| `RAE` | [Relative Absolute Error](metric-details.md#rae) | `relative_absolute_error` | Relative Absolute Error | [0, ∞) | `0` | yes | 1 |
| `VAF` | [Variance Accounted For](metric-details.md#vaf) | `variance_accounted_for` | Variance Accounted For | (-∞, 100] | `100` | yes | 1 |
| `RSE` | [Residual Standard Error](metric-details.md#rse) | `residual_standard_error` | Residual Standard Error | [0, ∞) | `0` | no | 1 |
| `KGE` | [Kling-Gupta Efficiency](metric-details.md#kge) | `kling_gupta_efficiency` | Kling-Gupta Efficiency (2009 version) | (-∞, 1] | `(1, 1, 1, 1)` | yes | 4 |
| `KGE2012` | [Modified Kling-Gupta Efficiency](metric-details.md#kge2012) | `modified_kling_gupta_efficiency` | Kling-Gupta Efficiency (2012 version) | (-∞, 1] | `(1, 1, 1, 1)` | yes | 4 |
| `KGEdp` | [Kling-Gupta Efficiency Double Prime](metric-details.md#kgedp) | `kling_gupta_efficiency_double_prime` | Kling-Gupta Efficiency (Tang et al. 2021) | (-∞, 1] | `(1, 1, 1, 0)` | yes | 4 |
| `DE` | [Diagnostic Efficiency](metric-details.md#de) | `diagnostic_efficiency` | Diagnostic Efficiency (Schwemmle et al. 2021) | [0, ∞) | `(0, 1, 0, 0)` | no | 4 |
| `LME` | [Liu Model Efficiency](metric-details.md#lme) | `liu_model_efficiency` | Liu Model Efficiency (Liu 2020) | (-∞, 1] | `(1, 1, 1, 1, 1)` | yes | 5 |
| `LCEf` | [Least-squares Combined Efficiency](metric-details.md#lcef) | `least_squares_combined_efficiency` | Least-squares Combined Efficiency (Lee & Choi 2022) | (-∞, 1] | `(1, 1, 1, 1, 1, 1)` | yes | 6 |
| `WIA` | [Willmott's Index of Agreement](metric-details.md#wia) | `willmotts_index_of_agreement` | Willmott's Index of Agreement | [0, 1] | `1` | yes | 1 |
| `WIAr` | [Refined Index of Agreement](metric-details.md#wiar) | `refined_index_of_agreement` | Refined Index of Agreement (Willmott et al. 2012) | [-1, 1] | `1` | yes | 1 |
| `LCE` | [Legates Coefficient of Efficiency](metric-details.md#lce) | `legates_coefficient_of_efficiency` | Legates Coefficient of Efficiency | (-∞, 1] | `1` | yes | 1 |
| `KSI` | [Kolmogorov-Smirnov Test Integral](metric-details.md#ksi) | `ksi` | Measure of distribution similarity | [0, ∞) | `0` | no | 1 |
| `PHI` | [Percentage of Histogram Intersection](metric-details.md#phi) | `phi` | Histogram-overlap distribution similarity; requires integer `n_bins >= 1` | [0, 1] | `1` | no | 1 |
| `SUSE` | [Scaled and Unscaled Shannon Entropy Difference](metric-details.md#suse) | `suse` | Entropy-based variability similarity; requires integer `n_bins >= 1` | [0, ∞) | `0` | no | 1 |
| `OVER` | [OVER Statistic](metric-details.md#over) | `over_metric` | KSI area above the critical value | [0, ∞) | `0` | no | 1 |
| `IQR` | [Interquartile Range](metric-details.md#iqr) | `IQR` | Measure of statistical dispersion | [0, ∞) | No fixed ideal | no | 1 |
| `STD` | [Standard Deviation](metric-details.md#std) | `STD` | Measure of data spread | [0, ∞) | No fixed ideal | yes | 1 |
| `MBF` | [Mean Bias Factor](metric-details.md#mbf) | `mean_bias_factor` | Ratio of mean prediction to mean observation; requires strictly positive prediction and observation means | (0, ∞) | `1` | yes | 1 |
| `NMBF` | [Normalized Mean Bias Factor](metric-details.md#nmbf) | `nmbf` | Measure of bias factor | (-∞, ∞) | `0` | yes | 1 |
| `CPI` | [Combined Performance Index](metric-details.md#cpi) | `cpi` | Overall performance measure | [0, ∞) | `0` | no | 1 |
| `RED` | [Relative Euclidean Distance](metric-details.md#red) | `red` | Measure of relative distance | [0, ∞) | `0` | yes | 1 |
| `FoM` | [Figure of Merit](metric-details.md#fom) | `figure_of_merit` | Measure of model performance | Context-dependent | `100` | yes | 1 |
| `MSDdecomposition` | [MSD Decomposition](metric-details.md#msddecomposition) | `msd_decomposition` | Mean Square Deviation decomposition (Gauch, Hwang and Fick 2003) | Context-dependent | `(0, 0, 0, 0)` | yes | 4 |
| `SS` | [Skill Score vs Climatology](metric-details.md#ss) | `skill_score_against_climatology` | Skill score against climatology | (-∞, 1] | `1` | yes | 1 |
| `AD` | [Anderson-Darling Distance](metric-details.md#ad) | `anderson_darling_distance` | Two-sample Anderson-Darling rank statistic (Scholz and Stephens 1987) | [0, ∞) | `0` | no | 1 |
| `KLD` | [Kullback-Leibler Divergence](metric-details.md#kld) | `kullback_leibler_divergence` | Kullback-Leibler divergence | [0, ∞) | `0` | no | 1 |
| `MPE` | [Mean Percentage Error](metric-details.md#mpe) | `mean_percentage_error` | Mean percentage error | Context-dependent | `0` | yes | 1 |
| `MAPE` | [Mean Absolute Percentage Error](metric-details.md#mape) | `mean_absolute_percentage_error` | Mean absolute percentage error | [0, ∞) | `0` | yes | 1 |
| `sMAPE` | [Symmetric Mean Absolute Percentage Error](metric-details.md#smape) | `symmetric_mean_absolute_percentage_error` | Symmetric mean absolute percentage error | [0, 200] | `0` | yes | 1 |
| `CRPS` | [Continuous Ranked Probability Score](metric-details.md#crps) | `continuous_ranked_probability_score` | Continuous ranked probability score | [0, ∞) | `0` | yes | 1 |
| `U2` | [Theil's Inequality Coefficient](metric-details.md#u2) | `theils_u2` | Theil's U2: error relative to a no-change forecast | [0, ∞) | `0` | no | 1 |
| `BM` | [Berry-Mielke Index](metric-details.md#bm) | `berry_mielke_score` | Berry & Mielke's agreement score: 0 is no better than a random pairing | [-1, 1] | `1` | no | 1 |
| `dCor` | [Distance Correlation](metric-details.md#dcor) | `distance_correlation` | Distance correlation (Székely et al. 2007) | [0, 1] | `1` | no | 1 |
| `lambda` | [Duveiller Agreement Coefficient](metric-details.md#lambda) | `duveiller_agreement_coefficient` | Symmetric agreement coefficient with the kappa correction (Duveiller et al. 2016) | [0, 1] | `1` | yes | 1 |
| `iqRMSE` | [Inter-Quartile RMSE](metric-details.md#iqrmse) | `interquartile_rmse` | Inter-Quartile Root Mean Squared Error | [0, ∞) | `0` | no | 1 |
| `SMAdecomposition` | [SMA Decomposition](metric-details.md#smadecomposition) | `sma_decomposition` | SMA regression and error decomposition (Correndo et al. 2021) | Context-dependent | `(1, 0, 0, 0, 0, 0, 0)` | yes | 7 |
| `RNP` | [Non-parametric KGE](metric-details.md#rnp) | `rnp` | Non-parametric Kling-Gupta efficiency | Context-dependent | `(1, 1, 1, 1)` | no | 4 |
| `TSS` | [Taylor Skill Score](metric-details.md#tss) | `taylor_skill_score` | Taylor skill score | Context-dependent | `1` | yes | 1 |
| `MEAN` | [Mean Values](metric-details.md#mean) | `meann` | Mean values of observations and predictions | Context-dependent | No fixed ideal | yes | 2 |
| `MEDIAN` | [Median Values](metric-details.md#median) | `mediann` | Median values of observations and predictions | Context-dependent | No fixed ideal | no | 2 |
| `CRMSE` | [Centered Root Mean Square](metric-details.md#crmse) | `centered_root_mean_square` | Centered root mean square error | [0, ∞) | `0` | yes | 1 |
| `MSLE` | [Mean Squared Logarithmic Error](metric-details.md#msle) | `mean_squared_logarithmic_error` | Mean squared logarithmic error | [0, ∞) | `0` | yes | 1 |
| `NMAEp` | [Normalized Mean Absolute p-Error](metric-details.md#nmaep) | `nmaep` | Lp-norm accuracy normalized by mean observation; requires finite `p > 0` and nonzero observation mean | [0, ∞) | `0` | yes | 1 |
| `Gini` | [Gini Coefficient](metric-details.md#gini) | `gini_coefficient` | Gini coefficient for ranking evaluation | Context-dependent | No fixed ideal | no | 1 |
| `PCD` | [Prediction of Change in Direction](metric-details.md#pcd) | `prediction_of_change_in_direction` | Prediction of Change in Direction | [0, 1] | `1` | no | 1 |
| `AIndex` | [A-Index](metric-details.md#aindex) | `a_index` | Share of points with observation/prediction within 1 +/- tolerance (default 0.20, 0 < tolerance < 1) | [0, 1] | `1` | yes | 1 |
| `BVdecomposition` | [Bias-Variance Decomposition](metric-details.md#bvdecomposition) | `bias_variance_decomposition` | MSE split into squared bias and error variance (Hodson et al. 2021); returns (MSE, Bias^2, Var(e)) | Each component [0, ∞) | `(0, 0, 0)` | yes | 3 |
| `BDSdecomposition` | [Bias-Distribution-Sequence Decomposition](metric-details.md#bdsdecomposition) | `bias_distribution_sequence_decomposition` | MSE split into bias, distribution and sequence components (Hodson et al. 2021); returns (MSE, Bias^2, Distribution, Sequence) | Each component [0, ∞) | `(0, 0, 0, 0)` | no | 4 |
| `QuantileDecomposition` | [Quantile Decomposition](metric-details.md#quantiledecomposition) | `quantile_decomposition` | MSE split by observation quantile bins (Hodson et al. 2021); integer `n_bins >= 1`, default 4; returns (MSE, share_1, ..., share_k) | Each component [0, ∞) | All zeros (length `n_bins + 1`) | no | `n_bins + 1` |
| `MAEdecomposition` | [MAE Decomposition](metric-details.md#maedecomposition) | `mae_decomposition` | MAE shared among bias, proportionality and unsystematic components (Robeson and Willmott 2023); returns (MAE, MAE_b, MAE_p, MAE_u) | Each component [0, ∞) | `(0, 0, 0, 0)` | yes | 4 |
| `MSEsystematic` | [Systematic and Unsystematic MSE](metric-details.md#msesystematic) | `mse_systematic_unsystematic` | MSE split into systematic and unsystematic components from the OLS fit of predictions on observations (Willmott 1981); returns (MSE, MSE_s, MSE_u) | Each component [0, ∞) | `(0, 0, 0)` | yes | 3 |
| `KSdecomposition` | [Kobayashi-Salam MSD Decomposition](metric-details.md#ksdecomposition) | `kobayashi_salam_decomposition` | MSD split into squared bias, spread difference and lack of correlation (Kobayashi and Salam 2000). See [Notes](#notes) | Components [0, ∞); shares [0, 1] | `(0, 0, 0, 0, 0, 0, 0)` | no | 7 |
| `NSEdecomposition` | [Murphy NSE Decomposition](metric-details.md#nsedecomposition) | `nse_decomposition` | Skill score against the observation mean (NSE) as correlation strength minus conditional bias minus unconditional bias (Murphy 1988); returns (SS, A, B, C) | SS (-∞, 1]; A [0, 1]; B, C [0, ∞) | `(1, 1, 0, 0)` | yes | 4 |
| `PeakTiming` | [Peak Timing Error](metric-details.md#peaktiming) | `peak_timing` | Mean time offset between observed peaks and the highest prediction near each (Kratzert et al. 2021). See [Notes](#notes) | mean abs offset [0, window] | `0` and the peak count | no | 2 |
| `MSPAEF` | [Modified Spatial Efficiency](metric-details.md#mspaef) | `modified_spatial_efficiency` | Map score from correlation, error, bias and spread (Karpasitis et al. 2026). See [Notes](#notes) | MSPAEF (-∞, 1]; r [-1, 1]; NRMSE, G, D [0, ∞) | `(1, 1, 0, 0, 0)` | no | 5 |
| `SPAEF` | [Spatial Efficiency](metric-details.md#spaef) | `spatial_efficiency` | Map score from correlation, variation and histogram overlap (Demirel et al. 2018). See [Notes](#notes) | SPAEF (-∞, 1]; correlation [-1, 1]; histogram intersection [0, 1] | `(1, 1, 1, 1)` | no | 4 |
| `Esp` | [Spatial Pattern Efficiency](metric-details.md#esp) | `spatial_pattern_efficiency` | One minus a distance built from Spearman correlation, ratio of coefficients of variation and the RMS difference of z-scores (Dembélé et al. 2020); returns (Esp, rs, CV ratio, z-score term) | Esp (-∞, 1]; rs [-1, 1] | `(1, 1, 1, 1)` | no | 4 |
| `WASPAEF` | [Wasserstein Spatial Efficiency](metric-details.md#waspaef) | `wasserstein_spatial_efficiency` | Map distance from correlation, spread and a Wasserstein distance; lower is better (Gómez et al. 2024). See [Notes](#notes) | WASPAEF [0, ∞); r [-1, 1] | `(0, 1, 1, 0)` | no | 4 |
| `INE` | [Information and Noise Error](metric-details.md#ine) | `information_noise` | Forecast error split into an information error and a noise error (Bonavita and Geer 2026). See [Notes](#notes) | total, IE, NE [0, ∞); FI any real; ACC [-1, 1]; ratio [0, ∞) | `(0, 0, 0, 1, 1, 1)` | yes | 6 |
| `EventScores` | [Event Scores](metric-details.md#eventscores) | `event_scores` | Scores for hits, misses and false alarms of events beyond a `threshold`. See [Notes](#notes) | FBI [0, ∞); POD, FAR, POFD, CSI [0, 1]; ETS [-1/3, 1]; HSS, PSS, SEDI [-1, 1] | `(1, 1, 0, 0, 1, 1, 1, 1, 1)` | no | 9 |
| `ClassScores` | [Classification Scores](metric-details.md#classscores) | `class_scores` | Classification scores, such as accuracy and F1, for events beyond a `threshold`. See [Notes](#notes) | TNR, NPV, FOR, ACC, F1, F2, BA [0, 1]; LR- [0, ∞); MCC, MK [-1, 1] | `(1, 1, 0, 0, 1, 1, 1, 1, 1, 1)` | no | 10 |
| `DiagRatios` | [Diagnostic Ratios](metric-details.md#diagratios) | `diagnostic_ratios` | Positive likelihood ratio and diagnostic odds ratio for events beyond a `threshold`. See [Notes](#notes) | [0, ∞) | No fixed ideal | no | 2 |
| `PinballLoss` | [Pinball Loss](metric-details.md#pinballloss) | `pinball_loss` | Mean loss of a quantile forecast at level `alpha` (Koenker and Bassett 1978). See [Notes](#notes) | [0, ∞) | `0` | yes | 1 |
| `MSE` | [Mean Squared Error](metric-details.md#mse) | `mean_squared_error` | Mean of the squared errors | [0, ∞) | `0` | yes | 1 |
| `SSE` | [Sum of Squared Errors](metric-details.md#sse) | `sum_of_squared_errors` | Sum of the squared errors | [0, ∞) | `0` | no | 1 |
| `RelSE` | [Relative Squared Error](metric-details.md#relse) | `relative_squared_error` | Squared error relative to predicting the observation mean (1 - NSE) | [0, ∞) | `0` | yes | 1 |
| `RRSE` | [Root Relative Squared Error](metric-details.md#rrse) | `root_relative_squared_error` | Square root of RelSE | [0, ∞) | `0` | yes | 1 |
| `GMAE` | [Geometric Mean Absolute Error](metric-details.md#gmae) | `geometric_mean_absolute_error` | Geometric mean of the absolute errors | [0, ∞) | `0` | yes | 1 |
| `GRMSE` | [Geometric Root Mean Squared Error](metric-details.md#grmse) | `geometric_root_mean_squared_error` | Same value as GMAE, written with squared errors | [0, ∞) | `0` | yes | 1 |
| `MSPE` | [Mean Square Percentage Error](metric-details.md#mspe) | `mean_square_percentage_error` | Mean of the squared percentage errors | [0, ∞) | `0` | yes | 1 |
| `RMSPE` | [Root Mean Square Percentage Error](metric-details.md#rmspe) | `root_mean_square_percentage_error` | Square root of MSPE, in percent | [0, ∞) | `0` | yes | 1 |
| `MRAE` | [Mean Relative Absolute Error](metric-details.md#mrae) | `mean_relative_absolute_error` | Absolute error relative to the distance of each observation from the observation mean | [0, ∞) | `0` | yes | 1 |
| `RD` | [Relative Index of Agreement](metric-details.md#rd) | `relative_index_of_agreement` | Willmott's index of agreement on relative deviations (Krause et al. 2005) | (-∞, 1] | `1` | yes | 1 |
| `FBCH` | [Fractional Bias of the Means](metric-details.md#fbch) | `fractional_bias_of_means` | Mean difference over the mean of the two means, positive for underprediction (Chang and Hanna 2004) | [-2, 2] for values of 0 or more | `0` | yes | 1 |
| `GTcriteria` | [Golbraikh-Tropsha Criteria](metric-details.md#gtcriteria) | `golbraikh_tropsha_criteria` | Five statistics for external predictivity: R^2, the slopes k and k' through the origin, and R0^2 and R0'^2 (Golbraikh and Tropsha 2002). Compare them with the thresholds in the docstring. | Context-dependent | `(1, 1, 1, 1, 1)` | yes | 5 |
| `Rm` | [Modified Squared Correlation](metric-details.md#rm) | `modified_squared_correlation` | Squared correlation reduced by its gap to the through-origin R0^2 (Roy and Roy 2008) | (-∞, 1] | `1` | yes | 1 |
| `NMAEF` | [Normalized Mean Absolute Error Factor](metric-details.md#nmaef) | `nmaef` | Mean absolute error divided by the smaller of the two mean magnitudes (Gustafson and Yu 2012); requires prediction and observation means that are not 0 and have the same sign | [0, ∞) | `0` | yes | 1 |
| `MdAPE` | [Median Absolute Percentage Error](metric-details.md#mdape) | `median_absolute_percentage_error` | Median of the absolute percentage errors (Hyndman and Koehler 2006); skips pairs where the observation is 0 | [0, ∞) | `0` | no | 1 |
| `MSA` | [Median Symmetric Accuracy](metric-details.md#msa) | `median_symmetric_accuracy` | Typical error as a percent, with equal weight for too high and too low by the same factor (Morley et al. 2018). See [Notes](#notes) | [0, ∞) | `0` | no | 1 |
| `SSPB` | [Symmetric Signed Percentage Bias](metric-details.md#sspb) | `symmetric_signed_percentage_bias` | Typical bias as a signed percent, positive when predictions are higher (Morley et al. 2018). See [Notes](#notes) | Unbounded | `0` | no | 1 |
<!-- metric-reference:end -->

### Notes

- `KSdecomposition`: MSD split into squared bias, squared difference of standard deviations and lack of correlation, plus each share of the MSD (Kobayashi and Salam 2000); returns (MSD, SB, SDSD, LCS, SB/MSD, SDSD/MSD, LCS/MSD).
- `PeakTiming`: Mean time offset between observed peaks and the highest prediction near each (Kratzert et al. 2021); integer `window >= 1` (default 3), integer `distance >= 1` (default 100), `prominence` None or >= 0; returns (mean abs offset, peaks used).
- `MSPAEF`: One minus a distance built from correlation, IQR-scaled RMSE, IQR-scaled mean bias and a symmetric standard deviation ratio term, for maps passed flattened (Karpasitis et al. 2026, Eq. 7-9); returns (MSPAEF, r, NRMSE, G, D).
- `SPAEF`: One minus a distance built from correlation, ratio of coefficients of variation and histogram overlap of z-scores on common bins (Demirel et al. 2018); `n_bins` None (int(round(sqrt(N)))) or integer >= 1; returns (SPAEF, correlation, CV ratio, histogram intersection).
- `WASPAEF`: Distance built from correlation, SD ratio and a Wasserstein distance of the values centred and scaled to SD 1 plus the mean gap in observation SD units, for maps passed flattened (Gómez et al. 2024); lower is better; returns (WASPAEF, r, SD ratio, Wasserstein term).
- `INE`: Splits the forecast error into an information error along the observed anomaly and a noise error at right angles to it (Bonavita and Geer 2026). `climatology` is None, a number or an array, and is needed when `subtract_mean=False`. `subtract_mean` is True or False. `weights` is None (equal weights) or an array of non-negative point weights, such as cos(latitude), with the shape of the inputs or the same number of values flattened. Returns (total, IE, NE, FI, ACC, SDAF/SDAV), where FI is the forecast information, ACC is the anomaly correlation and SDAF/SDAV is the activity ratio.
- `EventScores`: Scores of the 2x2 table of hits, false alarms, misses and correct negatives, where an event is a value at or above `threshold` in both series, or at or below it with `direction="below"`, and `inclusive=False` leaves out values equal to `threshold` (Hogan and Mason 2012; Peirce 1884; Gilbert 1884; Heidke 1926; Ferro and Stephenson 2011). `threshold` is required, `inclusive` is True or False and `direction` is `"above"` or `"below"`. `contingency_table(threshold, inclusive, direction="above")` returns the counts (a, b, c, d). `all_metrics()` skips it unless `params` has an `EventScores` entry with a threshold. Returns (FBI, POD, FAR, POFD, CSI, ETS, HSS, PSS, SEDI).
- `ClassScores`: Scores of the same 2x2 table as `EventScores` with the names of classification, where an event is a value at or above `threshold` in both series, or at or below it with `direction="below"`, and `inclusive=False` leaves out values equal to `threshold` (Matthews 1975; van Rijsbergen 1979; Powers 2011; Brodersen et al. 2010; Naser and Alavi 2023, Table 2). `threshold` is required, `inclusive` is True or False and `direction` is `"above"` or `"below"`. ACA with weight 0.5 is `BA` and Hamming loss for one binary label is `1 - ACC`, so neither is a component. `all_metrics()` skips it unless `params` has a `ClassScores` entry with a threshold. Returns (TNR, NPV, FOR, LR-, ACC, F1, F2, MCC, MK, BA).
- `DiagRatios`: Positive likelihood ratio and diagnostic odds ratio of the same 2x2 table (Glas et al. 2003; Naser and Alavi 2023, Table 2). Both are infinite for a forecast without false alarms, so they are `NaN` with a `MetricWarning` there, also for a perfect forecast, and they have no best value. `threshold` is required, `inclusive` is True or False and `direction` is `"above"` or `"below"`. `all_metrics()` skips it unless `params` has a `DiagRatios` entry with a threshold. Returns (LR+, DOR).
- `PinballLoss`: Mean pinball (quantile) loss at quantile level `alpha`: under-prediction costs `alpha` per unit and over-prediction costs `1 - alpha` (Koenker and Bassett 1978; Gneiting and Raftery 2007; Gneiting 2011). `alpha` is required and is a finite number strictly between 0 and 1. `alpha = 0.5` gives `MAE / 2`. `all_metrics()` skips it unless `params` has a `PinballLoss` entry with `alpha`.
- `MSA`: Typical error as a percent from the median of abs(ln(pred / obs)), so a factor too high and the same factor too low count the same (Morley et al. 2018); skips pairs with a value of 0 or less.
- `SSPB`: Typical bias as a signed percent from the median of ln(pred / obs), positive when predictions are higher (Morley et al. 2018); skips pairs with a value of 0 or less.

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
