[Home](../README.md) | [Usage](usage.md) | [Metrics](metrics.md) | [Ranking](ranking.md) | [Error sources](error-sources.md) | [Intervals](intervals.md) | [Weights](weights.md) | [Groups](groups.md) | [All pages](../README.md#documentation)

# Metric Behavior Audit

This report is generated from `audit/metrics.yaml`. Do not edit it by hand.

## Audit summary

- Total registered metrics: 119
- Completed: 119
- Pending: 0

### Metrics by category

| Category | Metrics | Findings |
| --- | ---: | ---: |
| bias | 10 | 11 |
| core error | 14 | 15 |
| correlation and agreement | 14 | 14 |
| diagnostic and decomposition | 13 | 13 |
| distribution and statistical comparison | 11 | 10 |
| efficiency and environmental evaluation | 24 | 22 |
| normalized and relative error | 22 | 22 |
| percentage error | 9 | 9 |
| trend and direction | 2 | 2 |

### Findings by type

Priority groups the finding types. It does not change any finding.

| Finding type | Count | Review priority |
| --- | ---: | --- |
| `possible-defect` | 0 | High |
| `definition-variant` | 28 | Medium |
| `validation-gap` | 0 | Medium |
| `duplicate-or-overlap` | 8 | Low |
| `test-gap` | 0 | Low |
| `documentation-gap` | 1 | Low |
| `consistent` | 81 | Low |

## bias

| Abbreviation | Name | Method | Status |
| --- | --- | --- | --- |
| [`MB`](#metric-mb) | Mean Bias | `mean_bias` | complete |
| [`FB`](#metric-fb) | Fractional Bias | `fb` | complete |
| [`MFB`](#metric-mfb) | Mean Fractional Bias | `mean_fractional_bias` | complete |
| [`GMB`](#metric-gmb) | Geometric Mean Bias | `geometric_mean_bias` | complete |
| [`MBD`](#metric-mbd) | Mean Bias Difference | `mean_bias_difference` | complete |
| [`TS`](#metric-ts) | t-Statistic | `t_statistic` | complete |
| [`MBF`](#metric-mbf) | Mean Bias Factor | `mean_bias_factor` | complete |
| [`NMBF`](#metric-nmbf) | Normalized Mean Bias Factor | `nmbf` | complete |
| [`FBCH`](#metric-fbch) | Fractional Bias of the Means | `fractional_bias_of_means` | complete |
| [`SSPB`](#metric-sspb) | Symmetric Signed Percentage Bias | `symmetric_signed_percentage_bias` | complete |

## core error

| Abbreviation | Name | Method | Status |
| --- | --- | --- | --- |
| [`MAE`](#metric-mae) | Mean Absolute Error | `mean_absolute_error` | complete |
| [`MedAE`](#metric-medae) | Median Absolute Error | `median_absolute_error` | complete |
| [`RMSE`](#metric-rmse) | Root Mean Squared Error | `root_mean_squared_error` | complete |
| [`ME`](#metric-me) | Max Error | `max_error` | complete |
| [`RMSD`](#metric-rmsd) | Root Mean Square Difference | `root_mean_square_difference` | complete |
| [`RSE`](#metric-rse) | Residual Standard Error | `residual_standard_error` | complete |
| [`CRPS`](#metric-crps) | Continuous Ranked Probability Score | `continuous_ranked_probability_score` | complete |
| [`CRMSE`](#metric-crmse) | Centered Root Mean Square | `centered_root_mean_square` | complete |
| [`MSLE`](#metric-msle) | Mean Squared Logarithmic Error | `mean_squared_logarithmic_error` | complete |
| [`PinballLoss`](#metric-pinballloss) | Pinball Loss | `pinball_loss` | complete |
| [`MSE`](#metric-mse) | Mean Squared Error | `mean_squared_error` | complete |
| [`SSE`](#metric-sse) | Sum of Squared Errors | `sum_of_squared_errors` | complete |
| [`GMAE`](#metric-gmae) | Geometric Mean Absolute Error | `geometric_mean_absolute_error` | complete |
| [`GRMSE`](#metric-grmse) | Geometric Root Mean Squared Error | `geometric_root_mean_squared_error` | complete |

## correlation and agreement

| Abbreviation | Name | Method | Status |
| --- | --- | --- | --- |
| [`R`](#metric-r) | Correlation Coefficient | `correlation_coefficient` | complete |
| [`SpearmanR`](#metric-spearmanr) | Spearman Rank Correlation | `spearman_r` | complete |
| [`KendallTau`](#metric-kendalltau) | Kendall Tau Correlation | `kendall_tau` | complete |
| [`LCCC`](#metric-lccc) | Lin's Concordance Correlation | `lccc` | complete |
| [`CI`](#metric-ci) | Confidence Index | `confidence_index` | complete |
| [`SBF`](#metric-sbf) | Slope of Best-Fit Line | `slope_of_best_fit_line` | complete |
| [`BM`](#metric-bm) | Berry-Mielke Index | `berry_mielke_score` | complete |
| [`dCor`](#metric-dcor) | Distance Correlation | `distance_correlation` | complete |
| [`lambda`](#metric-lambda) | Duveiller Agreement Coefficient | `duveiller_agreement_coefficient` | complete |
| [`TSS`](#metric-tss) | Taylor Skill Score | `taylor_skill_score` | complete |
| [`Gini`](#metric-gini) | Gini Coefficient | `gini_coefficient` | complete |
| [`RD`](#metric-rd) | Relative Index of Agreement | `relative_index_of_agreement` | complete |
| [`GTcriteria`](#metric-gtcriteria) | Golbraikh-Tropsha Criteria | `golbraikh_tropsha_criteria` | complete |
| [`Rm`](#metric-rm) | Modified Squared Correlation | `modified_squared_correlation` | complete |

## efficiency and environmental evaluation

| Abbreviation | Name | Method | Status |
| --- | --- | --- | --- |
| [`EV`](#metric-ev) | Explained Variance | `ev` | complete |
| [`EC`](#metric-ec) | Efficiency Coefficient | `efficiency_coefficient` | complete |
| [`R2`](#metric-r2) | Coefficient of Determination | `coefficient_of_determination` | complete |
| [`NSE`](#metric-nse) | Nash-Sutcliffe Efficiency | `nash_sutcliffe_efficiency` | complete |
| [`NNSE`](#metric-nnse) | Normalized NSE | `normalized_nse` | complete |
| [`VAF`](#metric-vaf) | Variance Accounted For | `variance_accounted_for` | complete |
| [`KGE`](#metric-kge) | Kling-Gupta Efficiency | `kling_gupta_efficiency` | complete |
| [`KGE2012`](#metric-kge2012) | Modified Kling-Gupta Efficiency | `modified_kling_gupta_efficiency` | complete |
| [`KGEdp`](#metric-kgedp) | Kling-Gupta Efficiency Double Prime | `kling_gupta_efficiency_double_prime` | complete |
| [`DE`](#metric-de) | Diagnostic Efficiency | `diagnostic_efficiency` | complete |
| [`LME`](#metric-lme) | Liu Model Efficiency | `liu_model_efficiency` | complete |
| [`LCEf`](#metric-lcef) | Least-squares Combined Efficiency | `least_squares_combined_efficiency` | complete |
| [`WIA`](#metric-wia) | Willmott's Index of Agreement | `willmotts_index_of_agreement` | complete |
| [`WIAr`](#metric-wiar) | Refined Index of Agreement | `refined_index_of_agreement` | complete |
| [`LCE`](#metric-lce) | Legates Coefficient of Efficiency | `legates_coefficient_of_efficiency` | complete |
| [`CPI`](#metric-cpi) | Combined Performance Index | `cpi` | complete |
| [`SS`](#metric-ss) | Skill Score vs Climatology | `skill_score_against_climatology` | complete |
| [`RNP`](#metric-rnp) | Non-parametric KGE | `rnp` | complete |
| [`MSPAEF`](#metric-mspaef) | Modified Spatial Efficiency | `modified_spatial_efficiency` | complete |
| [`SPAEF`](#metric-spaef) | Spatial Efficiency | `spatial_efficiency` | complete |
| [`Esp`](#metric-esp) | Spatial Pattern Efficiency | `spatial_pattern_efficiency` | complete |
| [`WASPAEF`](#metric-waspaef) | Wasserstein Spatial Efficiency | `wasserstein_spatial_efficiency` | complete |
| [`RelSE`](#metric-relse) | Relative Squared Error | `relative_squared_error` | complete |
| [`RRSE`](#metric-rrse) | Root Relative Squared Error | `root_relative_squared_error` | complete |

## normalized and relative error

| Abbreviation | Name | Method | Status |
| --- | --- | --- | --- |
| [`NMSE`](#metric-nmse) | Normalized Mean Square Error | `nmse` | complete |
| [`CRM`](#metric-crm) | Coefficient of Residual Mass | `coefficient_of_residual_mass` | complete |
| [`RE`](#metric-re) | Relative Error | `relative_error` | complete |
| [`MASE`](#metric-mase) | Mean Absolute Scaled Error | `mean_absolute_scaled_error` | complete |
| [`A10`](#metric-a10) | A10 Index | `a10_index` | complete |
| [`MNB`](#metric-mnb) | Mean Normalized Bias | `mean_normalized_bias` | complete |
| [`MNAE`](#metric-mnae) | Mean Normalized Absolute Error | `mean_normalized_absolute_error` | complete |
| [`FAE`](#metric-fae) | Fractional Absolute Error | `fae` | complete |
| [`MFE`](#metric-mfe) | Mean Fractional Error | `mean_fractional_error` | complete |
| [`MAGE`](#metric-mage) | Mean Absolute Gross Error | `mean_absolute_gross_error` | complete |
| [`MAD`](#metric-mad) | Mean Absolute Difference | `mean_absolute_difference` | complete |
| [`SD`](#metric-sd) | Standard Deviation of Residual | `standard_deviation_of_residual` | complete |
| [`U95`](#metric-u95) | Uncertainty at 95% | `uncertainty_95` | complete |
| [`RAE`](#metric-rae) | Relative Absolute Error | `relative_absolute_error` | complete |
| [`RED`](#metric-red) | Relative Euclidean Distance | `red` | complete |
| [`U2`](#metric-u2) | Theil's Inequality Coefficient | `theils_u2` | complete |
| [`iqRMSE`](#metric-iqrmse) | Inter-Quartile RMSE | `interquartile_rmse` | complete |
| [`NMAEp`](#metric-nmaep) | Normalized Mean Absolute p-Error | `nmaep` | complete |
| [`AIndex`](#metric-aindex) | A-Index | `a_index` | complete |
| [`A20`](#metric-a20) | A20 Index | `a20_index` | complete |
| [`MRAE`](#metric-mrae) | Mean Relative Absolute Error | `mean_relative_absolute_error` | complete |
| [`NMAEF`](#metric-nmaef) | Normalized Mean Absolute Error Factor | `nmaef` | complete |

## percentage error

| Abbreviation | Name | Method | Status |
| --- | --- | --- | --- |
| [`MAAPE`](#metric-maape) | Mean Arctangent Absolute Percentage Error | `mean_arctangent_absolute_percentage_error` | complete |
| [`FAC2`](#metric-fac2) | Factor of Observations 2 | `factor_of_observations2` | complete |
| [`MPE`](#metric-mpe) | Mean Percentage Error | `mean_percentage_error` | complete |
| [`MAPE`](#metric-mape) | Mean Absolute Percentage Error | `mean_absolute_percentage_error` | complete |
| [`sMAPE`](#metric-smape) | Symmetric Mean Absolute Percentage Error | `symmetric_mean_absolute_percentage_error` | complete |
| [`MSPE`](#metric-mspe) | Mean Square Percentage Error | `mean_square_percentage_error` | complete |
| [`RMSPE`](#metric-rmspe) | Root Mean Square Percentage Error | `root_mean_square_percentage_error` | complete |
| [`MdAPE`](#metric-mdape) | Median Absolute Percentage Error | `median_absolute_percentage_error` | complete |
| [`MSA`](#metric-msa) | Median Symmetric Accuracy | `median_symmetric_accuracy` | complete |

## distribution and statistical comparison

| Abbreviation | Name | Method | Status |
| --- | --- | --- | --- |
| [`KSI`](#metric-ksi) | Kolmogorov-Smirnov Test Integral | `ksi` | complete |
| [`PHI`](#metric-phi) | Percentage of Histogram Intersection | `phi` | complete |
| [`SUSE`](#metric-suse) | Scaled and Unscaled Shannon Entropy Difference | `suse` | complete |
| [`OVER`](#metric-over) | OVER Statistic | `over_metric` | complete |
| [`IQR`](#metric-iqr) | Interquartile Range | `IQR` | complete |
| [`STD`](#metric-std) | Standard Deviation | `STD` | complete |
| [`FoM`](#metric-fom) | Figure of Merit | `figure_of_merit` | complete |
| [`AD`](#metric-ad) | Anderson-Darling Distance | `anderson_darling_distance` | complete |
| [`KLD`](#metric-kld) | Kullback-Leibler Divergence | `kullback_leibler_divergence` | complete |
| [`MEAN`](#metric-mean) | Mean Values | `meann` | complete |
| [`MEDIAN`](#metric-median) | Median Values | `mediann` | complete |

## diagnostic and decomposition

| Abbreviation | Name | Method | Status |
| --- | --- | --- | --- |
| [`MSDdecomposition`](#metric-msddecomposition) | MSD Decomposition | `msd_decomposition` | complete |
| [`SMAdecomposition`](#metric-smadecomposition) | SMA Decomposition | `sma_decomposition` | complete |
| [`BVdecomposition`](#metric-bvdecomposition) | Bias-Variance Decomposition | `bias_variance_decomposition` | complete |
| [`BDSdecomposition`](#metric-bdsdecomposition) | Bias-Distribution-Sequence Decomposition | `bias_distribution_sequence_decomposition` | complete |
| [`QuantileDecomposition`](#metric-quantiledecomposition) | Quantile Decomposition | `quantile_decomposition` | complete |
| [`MAEdecomposition`](#metric-maedecomposition) | MAE Decomposition | `mae_decomposition` | complete |
| [`MSEsystematic`](#metric-msesystematic) | Systematic and Unsystematic MSE | `mse_systematic_unsystematic` | complete |
| [`KSdecomposition`](#metric-ksdecomposition) | Kobayashi-Salam MSD Decomposition | `kobayashi_salam_decomposition` | complete |
| [`NSEdecomposition`](#metric-nsedecomposition) | Murphy NSE Decomposition | `nse_decomposition` | complete |
| [`INE`](#metric-ine) | Information and Noise Error | `information_noise` | complete |
| [`EventScores`](#metric-eventscores) | Event Scores | `event_scores` | complete |
| [`ClassScores`](#metric-classscores) | Classification Scores | `class_scores` | complete |
| [`DiagRatios`](#metric-diagratios) | Diagnostic Ratios | `diagnostic_ratios` | complete |

## trend and direction

| Abbreviation | Name | Method | Status |
| --- | --- | --- | --- |
| [`PCD`](#metric-pcd) | Prediction of Change in Direction | `prediction_of_change_in_direction` | complete |
| [`PeakTiming`](#metric-peaktiming) | Peak Timing Error | `peak_timing` | complete |

## Detailed metric records

<a id="metric-mb"></a>
### `MB`: Mean Bias

- Registered method: `mean_bias`
- Category: bias
- Return shape: scalar
- Implemented range: (-infinity, infinity)
- Ideal value: 0

#### Implemented behavior

- Formula: mean(predictions) - mean(observations), equivalently mean(predictions - observations)
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy array conversion and finite-pair mask
  - Bottleneck nanmean when installed, otherwise NumPy nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before evaluation; remaining finite pairs determine the result.
- Zero inputs or denominators: No division occurs; all-zero paired inputs return 0.
- Negative inputs: Accepted; the signed result preserves the prediction-minus-observation direction.
- Constant series: Defined as the difference between the two constants.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: Mean signed prediction error, with the sign determined by the declared prediction-minus-observation convention.
- References:
  - [Reassessment of the Interagency Workgroup on Air Quality Modeling Phase 2 Summary Report](https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=P1004TD4.TXT), U.S. Environmental Protection Agency (2009), authoritative. Supports: Air-model evaluation uses prediction-minus-observation signed differences, supporting the implemented bias direction.
  - [permetrics v1.4.3 MBE page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/MBE.html), permetrics maintainers (2023), authoritative. Supports: Same formula: mean(pred - obs), sign prediction minus observation.
- Known variants:
  - Some fields define bias with observation minus prediction, reversing the sign.

#### Characterization and tests

- Ordinary case: For predictions [2, 4, 3] and observations [1, 2, 4], errors [1, 2, -1] have MB 2/3.
- Edge case: After dropping nonfinite pairs, [2, 4] versus [1, 2] returns MB 3/2; no finite pairs raise ValueError.
- Existing tests:
  - tests/test_error_metrics.py::test_zero_values
  - tests/test_error_metrics.py::test_negative_values
  - tests/test_error_metrics.py::test_metric_scale_dependence
- Characterization tests:
  - tests/audit/test_characterization_batch_1.py::test_foundational_errors_match_hand_calculations
  - tests/audit/test_characterization_batch_1.py::test_perfect_predictions_reach_implemented_ideal_values

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring now gives the formula mean(pred - obs) and says positive means predictions are higher than observations. It notes that some fields subtract the other way (obs - pred), which flips the sign.
  - Impact: Users who expect obs - pred must flip the sign. The docstring says so.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-mae"></a>
### `MAE`: Mean Absolute Error

- Registered method: `mean_absolute_error`
- Category: core error
- Return shape: scalar
- Implemented range: [0, infinity)
- Ideal value: 0

#### Implemented behavior

- Formula: mean(abs(predictions - observations))
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy absolute value
  - Bottleneck nanmean when installed, otherwise NumPy nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before evaluation.
- Zero inputs or denominators: No denominator; exact agreement, including zeros, returns 0.
- Negative inputs: Accepted because residual magnitudes are used.
- Constant series: Defined as the absolute difference between constants.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: The arithmetic mean of absolute paired residuals; a nonnegative loss minimized at zero.
- References:
  - [Metrics and scoring: Mean absolute error](https://scikit-learn.org/stable/modules/model_evaluation.html#mean-absolute-error), scikit-learn maintainers (unknown), authoritative. Supports: Defines MAE as the mean absolute residual with best value zero.
  - [permetrics v1.4.3 MAE page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/MAE.html), permetrics maintainers (2023), authoritative. Supports: Same formula: mean absolute error.
- Known variants:
  - Weighted and multioutput reductions are common; this implementation is scalar, and takes optional point weights (point_weights) that give the weighted mean.

#### Characterization and tests

- Ordinary case: Errors [1, 2, -1] have absolute errors [1, 2, 1], so MAE is 4/3.
- Edge case: Exact agreement returns 0; retained finite pairs alone contribute after complete-case filtering.
- Existing tests:
  - tests/test_error_metrics.py::test_zero_values
  - tests/test_error_metrics.py::test_metric_properties
  - tests/test_error_metrics.py::test_median_absolute_error_outliers
- Characterization tests:
  - tests/audit/test_characterization_batch_1.py::test_foundational_errors_match_hand_calculations
  - tests/audit/test_characterization_batch_1.py::test_nonfinite_pairs_are_dropped_before_batch_1_metrics_are_computed

#### Findings and recommended future action

- `consistent`
  - Evidence: The implementation directly evaluates the canonical scalar formula, as the weighted mean when point_weights is set.
  - Impact: Reported MAE has the expected original-unit interpretation.
  - Recommended future action: Retain the characterization baseline.

<a id="metric-medae"></a>
### `MedAE`: Median Absolute Error

- Registered method: `median_absolute_error`
- Category: core error
- Return shape: scalar
- Implemented range: [0, infinity)
- Ideal value: 0

#### Implemented behavior

- Formula: median(abs(predictions - observations))
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy absolute value
  - Bottleneck nanmedian when installed, otherwise NumPy nanmedian

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before evaluation.
- Zero inputs or denominators: No denominator; exact agreement returns 0.
- Negative inputs: Accepted because residual magnitudes are used.
- Constant series: Defined as the absolute difference between constants.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: The median of the absolute paired residuals; a nonnegative loss minimized at zero.
- References:
  - [median_absolute_error](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.median_absolute_error.html), scikit-learn maintainers (unknown), authoritative. Supports: Defines median absolute error as the median absolute residual and identifies zero as optimal.
  - [permetrics v1.4.3 MedAE page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/MedAE.html), permetrics maintainers (2023), authoritative. Supports: Same formula: median of absolute errors.
- Known variants:
  - For even sample counts, median implementations conventionally average the two middle ordered residual magnitudes.

#### Characterization and tests

- Ordinary case: Absolute errors [1, 2, 1] sort to [1, 1, 2], so MedAE is 1.
- Edge case: A single retained finite pair returns that pair's absolute residual; no retained pair raises ValueError.
- Existing tests:
  - tests/test_error_metrics.py::test_median_absolute_error
  - tests/test_error_metrics.py::test_median_absolute_error_perfect
  - tests/test_error_metrics.py::test_median_absolute_error_outliers
- Characterization tests:
  - tests/audit/test_characterization_batch_1.py::test_foundational_errors_match_hand_calculations
  - tests/audit/test_characterization_batch_1.py::test_perfect_predictions_reach_implemented_ideal_values

#### Findings and recommended future action

- `consistent`
  - Evidence: The implementation directly evaluates the canonical unweighted scalar formula.
  - Impact: Reported MedAE has the expected robust location-loss interpretation.
  - Recommended future action: Retain the characterization baseline.

<a id="metric-rmse"></a>
### `RMSE`: Root Mean Squared Error

- Registered method: `root_mean_squared_error`
- Category: core error
- Return shape: scalar
- Implemented range: [0, infinity), or NaN when the result is beyond the float range
- Ideal value: 0

#### Implemented behavior

- Formula: sqrt(mean((predictions - observations)^2))
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy square root
  - Bottleneck nanmean when installed, otherwise NumPy nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Input nonfinite pairs are removed. A sum of squares that overflows does not give NaN: obs [1e200, 2e200, 3e200] with pred [1.1e200, 2.1e200, 2.9e200] gives 1e199. A pair's difference that overflows, or a result beyond the float range, returns NaN with a MetricWarning, never infinity.
- Zero inputs or denominators: No denominator; exact agreement returns 0.
- Negative inputs: Accepted because residuals are squared.
- Constant series: Defined as the absolute difference between constants.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: The square root of the arithmetic mean of squared paired residuals; a nonnegative loss minimized at zero.
- References:
  - [root_mean_squared_error](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.root_mean_squared_error.html), scikit-learn maintainers (unknown), authoritative. Supports: Defines RMSE as a nonnegative regression loss with best value zero.
  - [permetrics v1.4.3 RMSE page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/RMSE.html), permetrics maintainers (2023), authoritative. Supports: Same formula: square root of the mean squared error.
- Known variants:
  - Weighted and multioutput reductions exist; this implementation is scalar, and takes optional point weights (point_weights) inside the mean squared error.

#### Characterization and tests

- Ordinary case: Squared errors [1, 4, 1] have mean 2, so RMSE is sqrt(2).
- Edge case: Exact agreement returns 0; finite-pair filtering occurs before residual squaring; residuals too large to square return NaN.
- Existing tests:
  - tests/test_error_metrics.py::test_zero_values
  - tests/test_error_metrics.py::test_metric_properties
  - tests/test_error_metrics.py::test_mae_rmse_relationship
- Characterization tests:
  - tests/audit/test_characterization_batch_1.py::test_foundational_errors_match_hand_calculations
  - tests/audit/test_characterization_batch_1.py::test_perfect_predictions_reach_implemented_ideal_values

#### Findings and recommended future action

- `consistent`
  - Evidence: The implementation directly evaluates the canonical scalar formula, with the weighted mean squared error when point_weights is set.
  - Impact: Reported RMSE has the expected original-unit, large-error-sensitive interpretation.
  - Recommended future action: Retain the characterization baseline.

<a id="metric-r"></a>
### `R`: Correlation Coefficient

- Registered method: `correlation_coefficient`
- Category: correlation and agreement
- Return shape: scalar
- Implemented range: [-1, 1] for defined finite data; NaN when undefined
- Ideal value: 1 (for perfect positive association)

#### Implemented behavior

- Formula: numpy.corrcoef(predictions, observations)[0, 1] for at least two retained pairs; otherwise NaN
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy corrcoef
  - Python cached_property

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before correlation; one retained pair returns NaN, or 1 when that single pair agrees exactly.
- Zero inputs or denominators: Zero variance in either input makes the standardized covariance undefined and returns NaN with a MetricWarning, except exact agreement, which returns 1 by the perfect-forecast rule.
- Negative inputs: Accepted; correlation depends on centered co-movement, not positivity.
- Constant series: Returns NaN with a MetricWarning when either retained series has zero variance; equal constant series (exact agreement) return 1 by rule.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: Pearson product-moment correlation is covariance divided by the product of standard deviations.
- References:
  - [numpy.corrcoef](https://numpy.org/doc/stable/reference/generated/numpy.corrcoef.html), NumPy maintainers (unknown), authoritative. Supports: Defines the delegated correlation calculation and its covariance-standardization formula.
  - [permetrics v1.4.3 R page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/R.html), permetrics maintainers (2023), authoritative. Supports: Same formula: Pearson correlation coefficient.
- Known variants:
  - Population and sample covariance divisors cancel in correlation when used consistently.

#### Characterization and tests

- Ordinary case: For centered covariance 1/3 and population variances 2/3 and 14/9, R is sqrt(3/28).
- Edge case: Equal nonzero constant series return 1 by the perfect-forecast rule (with a MetricWarning because the formula is 0/0); unequal constant series return NaN.
- Existing tests:
  - tests/test_error_metrics.py::test_correlation_metrics
  - tests/test_error_metrics.py::test_single_value_handling
  - tests/test_v2_robustness.py::test_pearson_calculation_is_cached
- Characterization tests:
  - tests/audit/test_characterization_batch_1.py::test_association_agreement_and_normalized_metrics_match_hand_calculations
  - tests/audit/test_characterization_batch_1.py::test_constant_series_characterizes_undefined_association_and_agreement

#### Findings and recommended future action

- `consistent`
  - Evidence: The method delegates the standard product-moment calculation to NumPy and explicitly handles fewer than two pairs.
  - Impact: Nondegenerate results have the expected linear-association interpretation.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-spearmanr"></a>
### `SpearmanR`: Spearman Rank Correlation

- Registered method: `spearman_r`
- Category: correlation and agreement
- Return shape: scalar
- Implemented range: [-1, 1] for defined finite data; NaN when undefined
- Ideal value: 1 (for identical rank order)

#### Implemented behavior

- Formula: scipy.stats.spearmanr(predictions, observations)[0] using SciPy default tie ranking
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - SciPy stats.spearmanr

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before SciPy evaluation; too few retained pairs return NaN.
- Zero inputs or denominators: Values of zero are ordinary ranks; zero rank variance is undefined and returns NaN with a MetricWarning, except exact agreement, which returns 1 by rule.
- Negative inputs: Accepted and ranked with all other values.
- Constant series: SciPy's constant-input NaN is returned with a MetricWarning from the package (SciPy's own RuntimeWarning is not forwarded); equal constant series return 1 by the perfect-forecast rule.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: A rank-based coefficient measuring monotonic association, reaching +1 or -1 for exact increasing or decreasing rank order.
- References:
  - [The Proof and Measurement of Association between Two Things](https://doi.org/10.2307/1412159), Charles Spearman (1904), primary. Supports: Introduces rank-based measurement of association.
  - [scipy.stats.spearmanr](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html), SciPy maintainers (unknown), authoritative. Supports: Defines the delegated coefficient, range, monotonic interpretation, tie handling dependency, and constant-input warning/NaN behavior.
- Known variants:
  - Tie-ranking and p-value algorithms vary; runtime follows the installed SciPy version.

#### Characterization and tests

- Ordinary case: Rank vectors [1, 3, 2] and [1, 2, 3] have SpearmanR 1 - 6(0^2+1^2+(-1)^2)/(3(3^2-1)) = 1/2.
- Edge case: Unequal constant series return NaN with a MetricWarning; equal constant series return 1 by the perfect-forecast rule.
- Existing tests:
  - tests/test_error_metrics.py::test_correlation_metrics
  - tests/test_error_metrics.py::test_metric_symmetry
  - tests/test_error_metrics.py::test_metric_scale_invariance
- Characterization tests:
  - tests/audit/test_characterization_batch_1.py::test_association_agreement_and_normalized_metrics_match_hand_calculations
  - tests/audit/test_characterization_batch_1.py::test_constant_series_characterizes_undefined_association_and_agreement

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring says ties follow the SciPy default of the installed version. It says the result is NaN with a warning when there are too few points or either series is constant.
  - Impact: Identical constants give NaN, not a perfect score. Tie handling can change with the SciPy version. The docstring says both.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-kendalltau"></a>
### `KendallTau`: Kendall Tau Correlation

- Registered method: `kendall_tau`
- Category: correlation and agreement
- Return shape: scalar
- Implemented range: [-1, 1] for defined finite data; NaN when undefined
- Ideal value: 1 (for identical order)

#### Implemented behavior

- Formula: scipy.stats.kendalltau(observations, predictions, nan_policy='omit') statistic using default variant='b'
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - SciPy stats.kendalltau

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Constructor filtering removes nonfinite pairs before SciPy's omit policy is applied.
- Zero inputs or denominators: Zero values are ordinary ranks; an all-tied denominator yields NaN with a MetricWarning, except exact agreement, which returns 1 by rule.
- Negative inputs: Accepted and ordered with all other values.
- Constant series: Returns NaN with a MetricWarning when either series is entirely tied; equal constant series return 1 by the perfect-forecast rule.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: Kendall rank association compares concordant and discordant pairs; tie-aware tau-b adjusts the denominator for ties.
- References:
  - [A New Measure of Rank Correlation](https://doi.org/10.1093/biomet/30.1-2.81), M. G. Kendall (1938), primary. Supports: Introduces concordant/discordant-pair rank correlation.
  - [scipy.stats.kendalltau](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kendalltau.html), SciPy maintainers (unknown), authoritative. Supports: Documents default tau-b, its tie-adjusted formula, and undefined constant-input behavior.
- Known variants:
  - Tau-a omits tie adjustments; tau-b is the implemented default and equals tau-a when there are no ties.
  - SciPy also supports tau-c for rectangular tables.

#### Characterization and tests

- Ordinary case: Among three untied pairs there are two concordant and one discordant pair, so tau is (2-1)/3 = 1/3.
- Edge case: For predictions [1, 1, 2] and observations [1, 2, 3], P=2, Q=0, T=1, U=0, so tau-b is 2/sqrt(6), not the no-ties 2/3; unequal constant series return NaN and equal constant series return 1 by rule.
- Existing tests:
  - tests/test_error_metrics.py::test_kendall_tau
  - tests/test_error_metrics.py::test_kendall_tau_perfect_correlations
  - tests/test_error_metrics.py::test_kendall_tau_partial_correlation
- Characterization tests:
  - tests/audit/test_characterization_batch_1.py::test_association_agreement_and_normalized_metrics_match_hand_calculations
  - tests/audit/test_characterization_batch_1.py::test_constant_series_characterizes_undefined_association_and_agreement
  - tests/audit/test_characterization_batch_1.py::test_kendall_tau_uses_tie_adjusted_tau_b

#### Findings and recommended future action

- `definition-variant`
  - Evidence: Runtime uses SciPy's default tau-b. The docstring names tau-b, describes its tie-adjusted pair count, and says it equals tau-a, (concordant - discordant) / total pairs, when there are no ties.
  - Impact: Results with ties differ from the untied tau-a formula even though tau-b is a standard variant. The docstring says so.
  - Recommended future action: None. Both forms are documented in the 0.2.0 docstring.

<a id="metric-lccc"></a>
### `LCCC`: Lin's Concordance Correlation

- Registered method: `lccc`
- Category: correlation and agreement
- Return shape: scalar
- Implemented range: [-1, 1] for defined finite data; NaN when undefined
- Ideal value: 1

#### Implemented behavior

- Formula: 2 * cov(predictions, observations) / (var(predictions) + var(observations) + (mean(predictions) - mean(observations))^2), using population moments (no Pearson R factor)
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Cached NumPy Pearson correlation
  - Bottleneck nanstd/nanmean when installed, otherwise NumPy

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before all moments are computed.
- Zero inputs or denominators: The denominator is zero only for exact constant agreement, which returns 1 by the perfect-forecast rule (with a MetricWarning).
- Negative inputs: Accepted; concordance evaluates location, scale, and association rather than positivity.
- Constant series: Constant series are defined: a flat series that misses returns 0 (zero covariance over a positive bias term); equal constants return 1 by rule.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: Lin's coefficient is 2 cov(prediction, observation) divided by the sum of their variances and squared mean difference, measuring agreement with the 45-degree identity line.
- References:
  - [A Concordance Correlation Coefficient to Evaluate Reproducibility](https://doi.org/10.2307/2532051), Lawrence I-Kuei Lin (1989), primary. Supports: Introduces concordance correlation as agreement with the identity line and provides its covariance/location-scale form.
- Known variants:
  - Equivalent expressions use Pearson R times an accuracy factor or twice the covariance directly.

#### Characterization and tests

- Ordinary case: Twice the population covariance is 2/3 and the variance-plus-location denominator is 8/3, so LCCC is 1/4.
- Edge case: A flat series that misses ([2, 2, 2] versus [1, 1, 1]) returns 0; identical [2, 2, 2] series return 1 by the perfect-forecast rule.
- Existing tests:
  - tests/test_error_metrics.py::test_correlation_metrics
  - tests/test_error_metrics.py::test_metric_symmetry
  - tests/test_v2_robustness.py::test_pearson_calculation_is_cached
- Characterization tests:
  - tests/audit/test_characterization_batch_1.py::test_association_agreement_and_normalized_metrics_match_hand_calculations
  - tests/audit/test_characterization_batch_1.py::test_constant_series_characterizes_undefined_association_and_agreement

#### Findings and recommended future action

- `consistent`
  - Evidence: The covariance form 2*cov/(var_p + var_o + bias^2) with population moments is Lin's coefficient.
  - Impact: The metric penalizes location and scale disagreement that Pearson correlation alone ignores.
  - Recommended future action: Retain the formula and document undefined constant-series behavior.

<a id="metric-ev"></a>
### `EV`: Explained Variance

- Registered method: `ev`
- Category: efficiency and environmental evaluation
- Return shape: scalar
- Implemented range: (-infinity, 1] for nonconstant observations; NaN for constant observations unless the forecast is exact (then 1)
- Ideal value: 1 (for zero residual variance)

#### Implemented behavior

- Formula: 1 - population_var(predictions - observations) / population_var(observations)
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nanvar when installed, otherwise NumPy nanvar
  - _safe_divide zero-denominator policy

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before variance calculation.
- Zero inputs or denominators: Zero observation variance makes the denominator zero. Perfect constant predictions and constant-offset predictions have zero residual variance (raw 0/0); varying imperfect predictions have positive residual variance (raw positive/0). The implementation returns NaN with a MetricWarning for all of these cases except exact agreement, which returns 1 by rule.
- Negative inputs: Accepted; only centered variances of observations and residuals enter.
- Constant series: Any constant observation series returns NaN under the package's zero-denominator policy, except exact constant agreement, which returns 1 by rule.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: Regression explained variance is one minus residual variance divided by target variance; best value is one and constant offsets are not penalized for nonconstant targets.
- References:
  - [Metrics and scoring: Explained variance score](https://scikit-learn.org/stable/modules/model_evaluation.html#explained-variance-score), scikit-learn maintainers (unknown), authoritative. Supports: Defines the variance-ratio score, best value, constant-offset property, and nonfinite constant-target raw cases.
  - [permetrics v1.4.3 EVS page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/EVS.html), permetrics maintainers (2023), authoritative. Supports: Same formula: 1 - Var(obs - pred)/Var(obs).
- Known variants:
  - For constant targets the raw formula is NaN when residual variance is zero, including perfect and constant-offset predictions, and negative infinity when residual variance is positive; some APIs map these cases to finite convenience scores, while this package returns NaN for every zero target variance.

#### Characterization and tests

- Ordinary case: Residual and observation population variances are both 14/9, so EV is 1 - 1 = 0.
- Edge case: Perfect equal constants produce 0/0 in the formula and return the ideal value 1 by the perfect-forecast rule (with a MetricWarning); constant observations with imperfect predictions return NaN.
- Existing tests:
  - tests/test_v2_robustness.py::test_zero_denominator_metrics_return_nan
- Characterization tests:
  - tests/audit/test_characterization_batch_1.py::test_association_agreement_and_normalized_metrics_match_hand_calculations
  - tests/audit/test_characterization_batch_1.py::test_constant_series_characterizes_undefined_association_and_agreement

#### Findings and recommended future action

- `definition-variant`
  - Evidence: The package's shared safe division maps all constant-target denominators to NaN. The raw formula is already NaN for zero residual variance (perfect or constant-offset predictions), but is negative infinity for positive residual variance; some APIs instead force finite scores. The docstring states that the result is NaN when the observations are constant and that some libraries return a finite score.
  - Impact: The implementation collapses raw negative-infinity varying-prediction cases into NaN, while raw 0/0 cases return NaN except exact agreement, which returns 1 by rule.
  - Recommended future action: None. Both forms are documented in the 0.2.0 docstring.

<a id="metric-nmse"></a>
### `NMSE`: Normalized Mean Square Error

- Registered method: `nmse`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: Context-dependent: nonnegative for same-sign nonzero means, negative for opposite-sign means, NaN for a zero mean
- Ideal value: 0 (for exact agreement when the product of means is nonzero)

#### Implemented behavior

- Formula: mean((predictions - observations)^2) / (mean(predictions) * mean(observations))
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nanmean when installed, otherwise NumPy nanmean
  - _safe_divide zero-denominator policy

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before means and mean square error are computed.
- Zero inputs or denominators: A zero prediction or observation mean (up to rounding) makes the product denominator zero and returns NaN with a MetricWarning, except exact agreement (including exact zero-mean agreement), which returns 0 by rule.
- Negative inputs: Accepted; opposite-sign means produce a negative value despite the squared numerator, with a MetricWarning.
- Constant series: Defined when both constants are nonzero; exact equal constants return 0, while an imperfect zero-mean constant denominator returns NaN with a MetricWarning.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: In air-quality model evaluation, one established NMSE is paired mean squared error normalized by the product of predicted and observed means.
- References:
  - [On the use of the normalized mean square error in evaluating dispersion model performance](https://doi.org/10.1016/0960-1686(93)90410-Z), A. A. Poli and M. C. Cirillo (1993), primary. Supports: Analyzes the implemented product-of-means NMSE and warns of counterintuitive behavior.
  - [Air quality model performance evaluation](https://doi.org/10.1007/s00703-003-0070-7), J. C. Chang and S. R. Hanna (2004), primary. Supports: Reviews NMSE as an air-quality model-performance measure.
- Known variants:
  - NMSE is also normalized by target variance, target energy, range, or other scale factors in other fields.
  - The implemented variant has a nonnegative error interpretation only when the two means have a positive product.

#### Characterization and tests

- Ordinary case: MSE is 2 and mean(predictions)*mean(observations) is 3*(7/3)=7, so NMSE is 2/7.
- Edge case: Observations [-1, 1] have zero mean, so predictions [1, 3] produce NaN despite finite nonzero squared error; exact agreement with zero mean returns 0 by rule.
- Existing tests:
  - tests/test_v2_robustness.py::test_zero_denominator_metrics_return_nan
- Characterization tests:
  - tests/audit/test_characterization_batch_1.py::test_association_agreement_and_normalized_metrics_match_hand_calculations
  - tests/audit/test_characterization_batch_1.py::test_nmse_zero_mean_denominator_returns_nan
  - tests/audit/test_characterization_batch_1.py::test_perfect_predictions_reach_implemented_ideal_values
  - tests/test_domain_warnings.py::test_nmse_opposite_sign_means_warn_and_keep_the_value
  - tests/test_domain_warnings.py::test_nmse_same_sign_and_perfect_do_not_warn

#### Findings and recommended future action

- `definition-variant`
  - Evidence: The generic name NMSE does not identify the implemented air-quality product-of-means normalization among several established normalizations. The docstring names the air-quality form, gives the product-of-means denominator, and says other fields normalize by variance, energy, or range.
  - Impact: Users can compare incompatible quantities under the same abbreviation.
  - Recommended future action: None. The exact denominator and application domain are documented in the 0.2.0 docstring.
- `consistent`
  - Evidence: Opposite-sign means give a negative NMSE. NMSE now warns: NMSE is negative because the prediction and observation means have opposite signs.
  - Impact: The value is unchanged. The warning flags a result that is not a nonnegative error.
  - Recommended future action: None. Warns since 0.2.0.

<a id="metric-crm"></a>
### `CRM`: Coefficient of Residual Mass

- Registered method: `coefficient_of_residual_mass`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: (-infinity, infinity), or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: (sum(predictions) - sum(observations)) / sum(observations); NaN when the prediction and observation means have different signs
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nansum
  - _safe_divide

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed.
- Zero inputs or denominators: A zero observation sum (up to rounding) returns NaN with a MetricWarning, except exact all-zero agreement, which returns 0 by rule.
- Negative inputs: Same-sign negative values are accepted; means with different signs return NaN with a MetricWarning.
- Constant series: Defined for nonzero observation constants.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: CRM equals Yu et al. (2006) NMB; Gustafson and Yu (2012) restrict NMB to means of the same sign. The published Loague and Green sign is observation - prediction.
- References:
  - [Statistical and graphical methods for evaluating solute transport models: Overview and application](https://doi.org/10.1016/0169-7722(91)90038-3), Loague and Green (1991), primary. Supports: Defines conventional CRM and its sign.
  - [New unbiased symmetric metrics for evaluation of air quality models](https://doi.org/10.1002/asl.125), Yu and coauthors (2006), primary. Supports: Table I defines NMB = sum(M - O)/sum(O), which CRM computes.
  - [Generalized approach for using unbiased symmetric metrics with negative values](https://doi.org/10.1002/asl.393), Gustafson and Yu (2012), primary. Supports: Eq 4 extends NMBF to same-sign negative means and excludes means with opposite signs; eq 5 gives NMAEF.
  - [permetrics v1.4.3 CRM page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/CRM.html), permetrics maintainers (2023), authoritative. Supports: Same formula; both have the opposite sign to Loague and Green.
- Known variants:
  - This library uses prediction - observation, so over-prediction is positive.

#### Characterization and tests

- Ordinary case: Sums 9 and 7 give implemented CRM 2/7.
- Edge case: All-zero observations with nonzero predictions return NaN; means with different signs return NaN; exact all-zero agreement returns 0 by rule.
- Existing tests:
  - tests/test_v2_robustness.py::test_zero_denominator_metrics_return_nan
- Characterization tests:
  - tests/audit/test_characterization_batch_2.py::test_batch_2_metrics_match_hand_calculations_and_return_scalars
  - tests/audit/test_characterization_batch_2.py::test_zero_observations_are_omitted_or_counted_as_documented_by_runtime
  - tests/test_formula_fixes.py::test_crm_is_undefined_for_means_with_different_signs

#### Findings and recommended future action

- `definition-variant`
  - Evidence: The numerator sign is opposite Loague and Green. The docstring says positive means over-prediction and that Loague and Green subtract the other way.
  - Impact: Bias direction is reversed.
  - Recommended future action: None. Both forms are documented in the 0.2.0 docstring.

<a id="metric-re"></a>
### `RE`: Relative Error

- Registered method: `relative_error`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: [0, infinity), or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: mean(abs(error) / abs(observation)), omitting zero observations
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy where and absolute
  - Bottleneck nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed.
- Zero inputs or denominators: Zero-observation pairs are omitted with a MetricWarning when some but not all are zero; all-zero observations return NaN with a MetricWarning, except exact all-zero agreement, which returns 0 by rule.
- Negative inputs: Accepted using absolute denominators.
- Constant series: Defined for nonzero constants.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Absolute relative error scales absolute residual by reference magnitude.
- References:
  - [mean_absolute_percentage_error](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_percentage_error.html), scikit-learn maintainers (unknown), authoritative. Supports: Documents mean absolute relative error and zero-reference sensitivity.
  - [permetrics v1.4.3 MRE page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/MRE.html), permetrics maintainers (2023), authoritative. Supports: Same formula: mean relative error.
- Known variants:
  - Relative error may be pointwise rather than mean; zero policies vary.

#### Characterization and tests

- Ordinary case: Ratios [1, 1, 1/4] average to 3/4.
- Edge case: For observations [0, 1], the zero pair is omitted; all-zero observations with nonzero predictions return NaN.
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_2.py::test_batch_2_metrics_match_hand_calculations_and_return_scalars
  - tests/audit/test_characterization_batch_2.py::test_zero_observations_are_omitted_or_counted_as_documented_by_runtime
  - tests/test_domain_warnings.py::test_skipped_zero_observations_warn_and_keep_the_value
  - tests/test_domain_warnings.py::test_all_zero_observations_keep_the_single_nan_warning

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring gives the formula mean(|pred - obs| / |obs|), skipping pairs where obs = 0. It says the result is NaN when every observation is 0.
  - Impact: Pairs with obs = 0 do not count, so the effective sample size can be smaller than N. The docstring says so.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-ec"></a>
### `EC`: Efficiency Coefficient

- Registered method: `efficiency_coefficient`
- Category: efficiency and environmental evaluation
- Return shape: scalar
- Implemented range: (-infinity, 1], or NaN
- Ideal value: 1

#### Implemented behavior

- Formula: 1 - SSE / sum((observations - mean(observations))^2)
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nansum
  - _safe_divide

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed.
- Zero inputs or denominators: Zero target variance returns NaN with a MetricWarning, except exact agreement, which returns 1 by rule.
- Negative inputs: Accepted.
- Constant series: Constant observations return NaN, except equal constants (exact agreement), which return 1 by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Nash-Sutcliffe efficiency compares SSE with observed deviations from their mean.
- References:
  - [River flow forecasting through conceptual models part I](https://doi.org/10.1016/0022-1694(70)90255-6), Nash and Sutcliffe (1970), primary. Supports: Introduces the implemented efficiency formula.
  - [permetrics v1.4.3 EC page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/EC.html), permetrics maintainers (2023), authoritative. Supports: Same formula: Nash-Sutcliffe efficiency, 1 - SSE/SST; shared engine with NSE and SS here.
- Known variants:
  - The same algebra is named NSE; EC shares one engine with NSE and SS here; R2 is the squared Pearson r since 0.2.0 and differs.

#### Characterization and tests

- Ordinary case: SSE 6 and target total 14/3 give -2/7.
- Edge case: Constant observations return NaN unless predictions equal them exactly, which returns 1 by rule.
- Existing tests:
  - tests/test_v2_robustness.py::test_zero_denominator_metrics_return_nan
- Characterization tests:
  - tests/audit/test_characterization_batch_2.py::test_batch_2_metrics_match_hand_calculations_and_return_scalars
  - tests/audit/test_characterization_batch_2.py::test_constant_observations_make_scaled_and_efficiency_denominators_undefined
  - tests/audit/test_characterization_batch_2.py::test_r2_is_squared_correlation_and_ec_is_nse

#### Findings and recommended future action

- `duplicate-or-overlap`
  - Evidence: EC, NSE and SS share one engine and return identical values. The EC, NSE and SS docstrings each name the shared engine.
  - Impact: Three identities return the same number.
  - Recommended future action: None. The overlap is documented in the 0.2.0 docstrings.

<a id="metric-mase"></a>
### `MASE`: Mean Absolute Scaled Error

- Registered method: `mean_absolute_scaled_error`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: [0, infinity), or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: MAE / mean(abs(observations[t] - observations[t-m])) for t = m+1..N, scaled with the evaluation series
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs, warning that spacing changed.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy slicing
  - Bottleneck nanmean
  - _safe_divide

#### Parameters

| Name | Default | Accepted types | Validation | Invalid behavior |
| --- | --- | --- | --- | --- |
| `m` | `1` | int excluding bool | Must be an integer >= 1 (bool and numpy bool are rejected). | Raises ValueError for any value that is not an integer >= 1; a valid m sets the lag of the scale. |

#### Edge cases

- NaN and infinity: Pairs are dropped and a MetricWarning is emitted. If a pair's difference, or the change between two observations m steps apart, overflows, for example obs 1e308 and -1e308 in consecutive steps, the result is NaN with a MetricWarning. A large sum of absolute errors or changes alone does not: pred [1e308, 1e308, 1] with obs [1, 2, 3] gives about 6.67e307.
- Zero inputs or denominators: A zero scale returns NaN with a MetricWarning, except exact agreement, which returns 0 by rule.
- Negative inputs: Accepted.
- Constant series: Returns NaN with a MetricWarning; exact constant agreement returns 0 by rule.
- No data after preprocessing: Construction raises ValueError; N <= m returns NaN with a MetricWarning.

#### Scientific basis

- Canonical or reference definition: MASE scales forecast MAE by the naive MAE at seasonal lag m (Hyndman and Koehler 2006).
- References:
  - [Another look at measures of forecast accuracy](https://doi.org/10.1016/j.ijforecast.2006.03.001), Hyndman and Koehler (2006), primary. Supports: Introduces MASE and seasonal scaling.
  - [permetrics v1.4.3 MASE page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/MASE.html), permetrics maintainers (2023), authoritative. Supports: Same formula: scaled by the evaluation series, as in permetrics.
- Known variants:
  - Scale uses the evaluation observations, as in permetrics v1.4.3, not a training series.

#### Characterization and tests

- Ordinary case: MAE 4/3 divided by scale 3/2 gives 8/9.
- Edge case: Observations 1, 3, 2, 4, 3, 5 with predictions one higher give 0.625 for m=1 and 1.0 for m=2; m=0, a negative m, a non-integer, a bool or a string raises ValueError.
- Existing tests:
  - tests/test_v2_robustness.py::test_time_ordered_metric_warns_after_pairs_are_dropped
- Characterization tests:
  - tests/audit/test_characterization_batch_2.py::test_batch_2_metrics_match_hand_calculations_and_return_scalars
  - tests/audit/test_characterization_batch_2.py::test_mase_seasonality_parameter_sets_the_lag
  - tests/audit/test_characterization_batch_2.py::test_nonfinite_pairs_are_removed_and_mase_warns_about_broken_spacing
  - tests/test_formula_fixes.py::test_mase_honors_m
  - tests/test_formula_fixes.py::test_mase_is_undefined_for_too_few_points_or_zero_scale

#### Findings and recommended future action

- `definition-variant`
  - Evidence: Scaling uses evaluation observations rather than a training series. The docstring says the scale averages over the evaluation series itself, not a training series.
  - Impact: Results can differ from forecast MASE.
  - Recommended future action: None. Both forms are documented in the 0.2.0 docstring.

<a id="metric-maape"></a>
### `MAAPE`: Mean Arctangent Absolute Percentage Error

- Registered method: `mean_arctangent_absolute_percentage_error`
- Category: percentage error
- Return shape: scalar
- Implemented range: [0, pi/2] radians
- Ideal value: 0

#### Implemented behavior

- Formula: mean(arctan(abs(error/observation)))
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy arctan
  - Bottleneck nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed. If a difference overflows, for example pred 1e308 with obs -1e308, the result is NaN with a MetricWarning.
- Zero inputs or denominators: A zero observation with nonzero error contributes pi/2; a zero-zero pair contributes 0.
- Negative inputs: Accepted.
- Constant series: Defined for nonzero constants.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Published MAAPE is mean(arctan(abs(error/actual))), bounded by pi/2.
- References:
  - [A new metric of absolute percentage error for intermittent demand forecasts](https://doi.org/10.1016/j.ijforecast.2015.12.003), Kim and Kim (2016), primary. Supports: Defines bounded MAAPE and zero-actual limits.
  - [permetrics v1.4.3 MAAPE page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/MAAPE.html), permetrics maintainers (2023), authoritative. Supports: Same formula; this library follows the permetrics code.
- Known variants:
  - None

#### Characterization and tests

- Ordinary case: (pi/4 + pi/4 + atan(1/4)) / 3
- Edge case: A zero observation with nonzero error contributes pi/2; a zero-zero pair contributes 0.
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_2.py::test_batch_2_metrics_match_hand_calculations_and_return_scalars
  - tests/audit/test_characterization_batch_2.py::test_maape_uses_canonical_zero_actual_contributions
  - tests/audit/test_characterization_batch_2.py::test_maape_is_bounded_for_large_errors

#### Findings and recommended future action

- `consistent`
  - Evidence: Runtime follows the MAAPE definition and zero-actual limits in Kim and Kim (2016).
  - Impact: The implementation is bounded and uses the published zero policy.
  - Recommended future action: Maintain the Kim and Kim (2016) behavior in future changes.

<a id="metric-a10"></a>
### `A10`: A10 Index

- Registered method: `a10_index`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: [0, 1]
- Ideal value: 1

#### Implemented behavior

- Formula: mean(1 - 0.1 <= observation/prediction <= 1 + 0.1), with (0, 0) a hit and a zero on one side only a miss
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy comparison
  - ErrorMetrics._a_index

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed.
- Zero inputs or denominators: A (0, 0) pair is a hit; a zero prediction with a nonzero observation, or the reverse, is a miss.
- Negative inputs: Accepted; a ratio below zero is a miss.
- Constant series: Exact constants return 1; unequal constants return the share inside the ratio band.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: The a-index is the share of points with observation/prediction in [1 - t, 1 + t]; A10 uses t = 0.10.
- References:
  - [Data-informed multi-scale prediction of compressive strength in concrete with ground recycled cement](https://doi.org/10.1016/j.mtcomm.2026.115277), Getachew and coauthors (2026), primary. Supports: Eq 7 defines the a-index as the share of observation/prediction ratios in [1 - t, 1 + t].
  - [Correlating the Unconfined Compressive Strength of Rock with the Compressional Wave Velocity Effective Porosity and Schmidt Hammer Rebound Number Using Artificial Neural Networks](https://doi.org/10.1007/s00603-022-02992-8), Le and coauthors (2022), primary. Supports: Eq 9 defines the same a-index; proposed by Apostolopoulou et al. 2019, 2020 and Asteris and Mokos 2019.
  - [permetrics v1.4.3 A10 page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/A10.html), permetrics maintainers (2023), authoritative. Supports: Permetrics code matches (obs/pred); its docs page formula does not.
- Known variants:
  - permetrics v1.4.3 code uses the same ratio band.

#### Characterization and tests

- Ordinary case: Observation 100 with prediction 111 gives ratio 0.901 and is a hit; prediction 90.5 gives 1.105 and is a miss.
- Edge case: Exact all-zero pairs are hits and return 1 without a warning; zero on one side only is a miss.
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_2.py::test_batch_2_metrics_match_hand_calculations_and_return_scalars
  - tests/audit/test_characterization_batch_2.py::test_zero_observations_are_omitted_or_counted_as_documented_by_runtime
  - tests/test_formula_fixes.py::test_a10_uses_the_observation_over_prediction_ratio_band

#### Findings and recommended future action

- No reviewed findings.

<a id="metric-ci"></a>
### `CI`: Confidence Index

- Registered method: `confidence_index`
- Category: correlation and agreement
- Return shape: scalar
- Implemented range: [-1, 1] for finite component results; NaN when Pearson correlation is undefined
- Ideal value: 1

#### Implemented behavior

- Formula: Pearson R * Willmott index of agreement
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Cached NumPy Pearson correlation
  - willmotts_index_of_agreement

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed.
- Zero inputs or denominators: Exact all-zero inputs return 1 by the perfect-forecast rule; WIA's zero denominator no longer raises.
- Negative inputs: Accepted.
- Constant series: Pearson R is NaN for constants, so CI is NaN with a MetricWarning; exact constant agreement (including zero constants) returns 1 by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Camargo-Sentelhas confidence index multiplies Pearson r by Willmott d.
- References:
  - [Avaliação do desempenho de diferentes métodos de estimativa da evapotranspiração potencial no Estado de São Paulo, Brasil](https://repositorio.usp.br/item/000977579), Camargo and Sentelhas (1997), primary. Supports: Conceição (2004) reports that this paper proposes the confidence coefficient c, the product of the correlation coefficient r and Willmott's accuracy coefficient d, and its rating criterion (English title: Performance evaluation of different methods of estimating potential evapotranspiration in the State of Sao Paulo, Brazil; Revista Brasileira de Agrometeorologia 5(1):89-97). No DOI exists. Only the repository metadata record was checked; the full text was not read.
  - [Conceição (2004), XXXIII Congresso Brasileiro de Engenharia Agrícola (CONBEA)](https://www.alice.cnptia.embrapa.br/alice/bitstream/doc/539628/1/ID5869.pdf), Conceição (2004), secondary. Supports: Read. Quotes the definition c = r * d, citing Camargo and Sentelhas (1997), and the rating bands: c > 0.85 optimal, 0.76-0.85 very good, 0.66-0.75 good, 0.51-0.65 fair, 0.41-0.50 poor, below 0.40 very poor (Portuguese: ótimo, muito bom, bom, regular, ruim, péssimo).
  - [permetrics v1.4.3 CI page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/CI.html), permetrics maintainers (2023), authoritative. Supports: Same formula: confidence index, the product of R and WIA.
- Known variants:
  - Interpretation bands are application-specific. Band labels vary between later papers; one 2024 source splits the 0.51-0.65 band into two.

#### Characterization and tests

- Ordinary case: R=sqrt(3/28), d=28/55, so CI is their product.
- Edge case: Exact all-zero inputs return 1 by the perfect-forecast rule (with a MetricWarning).
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_2.py::test_batch_2_metrics_match_hand_calculations_and_return_scalars
  - tests/audit/test_characterization_batch_2.py::test_zero_observations_are_omitted_or_counted_as_documented_by_runtime
  - tests/audit/test_characterization_batch_2.py::test_constant_observations_make_scaled_and_efficiency_denominators_undefined

#### Findings and recommended future action

- `consistent`
  - Evidence: The rating bands are now sourced: Conceição (2004) quotes them as the criterion of Camargo and Sentelhas (1997). One 2024 paper splits the 0.51-0.65 band in two.
  - Impact: Bands are documented as one source's convention, not a universal scale.
  - Recommended future action: Keep the bands qualified as source-specific.

<a id="metric-me"></a>
### `ME`: Max Error

- Registered method: `max_error`
- Category: core error
- Return shape: scalar
- Implemented range: [0, infinity)
- Ideal value: 0

#### Implemented behavior

- Formula: max(abs(predictions - observations))
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy absolute
  - Bottleneck nanmax

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed.
- Zero inputs or denominators: No denominator; exact zero agreement returns 0.
- Negative inputs: Accepted.
- Constant series: Absolute difference between constants.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Maximum error is the largest absolute paired residual.
- References:
  - [max_error](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.max_error.html), scikit-learn maintainers (unknown), authoritative. Supports: Defines scalar maximum absolute residual.
  - [permetrics v1.4.3 ME page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/ME.html), permetrics maintainers (2023), authoritative. Supports: Same formula: maximum absolute error.
- Known variants:
  - Multioutput APIs may return per-output values; inputs here are flattened.

#### Characterization and tests

- Ordinary case: Residual magnitudes [1,2,1] give 2.
- Edge case: Exact zero agreement returns 0.
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_2.py::test_batch_2_metrics_match_hand_calculations_and_return_scalars
  - tests/audit/test_characterization_batch_2.py::test_perfect_varying_predictions_reach_implemented_ideals

#### Findings and recommended future action

- `consistent`
  - Evidence: Runtime is scalar maximum absolute residual.
  - Impact: Behavior matches the authoritative definition.
  - Recommended future action: Retain behavior and coverage.

<a id="metric-r2"></a>
### `R2`: Coefficient of Determination

- Registered method: `coefficient_of_determination`
- Category: efficiency and environmental evaluation
- Return shape: scalar
- Implemented range: [0, 1], or NaN
- Ideal value: 1

#### Implemented behavior

- Formula: r^2, the squared Pearson correlation of predictions and observations
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - ErrorMetrics._pearson_r

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed.
- Zero inputs or denominators: A constant series makes the correlation undefined and returns NaN with a MetricWarning, except exact agreement, which returns 1 by rule.
- Negative inputs: Accepted.
- Constant series: Constant predictions or observations return NaN, except equal constants (exact agreement), which return 1 by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: R2 is the squared Pearson correlation coefficient (Moriasi et al. 2007).
- References:
  - [Model evaluation guidelines for systematic quantification of accuracy in watershed simulations](https://doi.org/10.13031/2013.23153), Moriasi and coauthors (2007), authoritative. Supports: Defines R2 as the squared Pearson correlation, range 0 to 1.
  - [permetrics v1.4.3 R2 page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/R2.html), permetrics maintainers (2023), authoritative. Supports: Differs: permetrics computes 1 - SSE/SST; this library uses the squared Pearson r since 0.2.0.
  - [A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects](https://doi.org/10.1016/j.rser.2014.07.117), Gueymard (2014), primary. Supports: Eq 5 defines R2 as the squared Pearson r (supporting). Class A indicators are in percent of the mean observation.
- Known variants:
  - scikit-learn r2_score computes 1 - SSE/SST, which is NSE in this library.

#### Characterization and tests

- Ordinary case: Observations 1 to 5 and predictions 2, 4, 6, 8, 10 are perfectly correlated and give 1.
- Edge case: Constant observations or predictions return NaN with a MetricWarning.
- Existing tests:
  - tests/test_error_metrics.py::test_correlation_metrics
- Characterization tests:
  - tests/audit/test_characterization_batch_2.py::test_batch_2_metrics_match_hand_calculations_and_return_scalars
  - tests/audit/test_characterization_batch_2.py::test_constant_observations_make_scaled_and_efficiency_denominators_undefined
  - tests/audit/test_characterization_batch_2.py::test_r2_is_squared_correlation_and_ec_is_nse
  - tests/test_formula_fixes.py::test_r2_is_squared_pearson_correlation

#### Findings and recommended future action

- `definition-variant`
  - Evidence: scikit-learn r2_score computes 1 - SSE/SST, which is NSE here; R2 is the squared correlation.
  - Impact: Values differ from scikit-learn whenever predictions are biased or scaled.
  - Recommended future action: None. Both forms are documented in the 0.2.0 docstring. Use NSE for the scikit-learn value.

<a id="metric-mnb"></a>
### `MNB`: Mean Normalized Bias

- Registered method: `mean_normalized_bias`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: (-infinity, infinity), or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: mean((prediction - observation) / observation), omitting zero observations
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy where
  - Bottleneck nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed.
- Zero inputs or denominators: Zero-observation pairs are omitted with a MetricWarning when some but not all are zero; all-zero observations return NaN with a MetricWarning, except exact all-zero agreement, which returns 0 by rule.
- Negative inputs: Accepted.
- Constant series: Defined for nonzero constants.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: MNB averages pointwise prediction-minus-observation residuals normalized by observations, often as percent.
- References:
  - [Reassessment of the Interagency Workgroup on Air Quality Modeling Phase 2 Summary Report](https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=P1004TD4.TXT), U.S. EPA (2009), authoritative. Supports: Documents air-quality MNB definition and percent reporting.
- Known variants:
  - Runtime returns a fraction; aggregate NMB uses ratio of sums.

#### Characterization and tests

- Ordinary case: Ratios [1,1,-1/4] average to 7/12.
- Edge case: For observations [0,1], the zero pair is omitted.
- Existing tests:
  - tests/test_error_metrics.py::test_zero_values
- Characterization tests:
  - tests/audit/test_characterization_batch_2.py::test_batch_2_metrics_match_hand_calculations_and_return_scalars
  - tests/audit/test_characterization_batch_2.py::test_zero_observations_are_omitted_or_counted_as_documented_by_runtime
  - tests/test_domain_warnings.py::test_skipped_zero_observations_warn_and_keep_the_value
  - tests/test_domain_warnings.py::test_all_zero_observations_keep_the_single_nan_warning

#### Findings and recommended future action

- `definition-variant`
  - Evidence: Runtime returns a fraction rather than percent units. The docstring gives the units as fraction and says to multiply by 100 for percent.
  - Impact: Values differ by factor 100 from percent reports.
  - Recommended future action: None. Documented in the 0.2.0 docstring.
- `consistent`
  - Evidence: Zero observations are skipped. MNB now warns when some are 0: MNB skipped 2 points where the observation is 0.
  - Impact: The value is unchanged. The warning shows that the averaging population shrank.
  - Recommended future action: None. Warns since 0.2.0.

<a id="metric-mnae"></a>
### `MNAE`: Mean Normalized Absolute Error

- Registered method: `mean_normalized_absolute_error`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: [0, +inf), or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: mean(abs(prediction - observation) / abs(observation)), omitting zero observations
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy where
  - Bottleneck nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed.
- Zero inputs or denominators: Zero-observation pairs are omitted with a MetricWarning when some but not all are zero; all-zero observations return NaN with a MetricWarning, except exact all-zero agreement, which returns 0 by rule.
- Negative inputs: Accepted. The denominator is |obs|, so every term is nonnegative.
- Constant series: Defined when the constant observation is nonzero.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Zheng et al. (2026, section 4.1.1) define MNAE by this name as (1/N) sum |(yhat - y) / y|, which divides by |obs|. The runtime computes this form. Zero ground truth is not discussed there. The runtime skips pairs where obs = 0, as RE and MAPE do.
- References:
  - [mean_absolute_percentage_error](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_percentage_error.html), scikit-learn maintainers (2026), authoritative. Supports: Provides only a nearby comparison: MAPE uses an absolute target denominator and relative output units; it does not establish a canonical MNAE definition.
  - [New unbiased symmetric metrics for evaluation of air quality models](https://doi.org/10.1002/asl.125), Yu and coauthors (2006), primary. Supports: Table I defines MNAE = (1/N) sum(|M - O|/O).
  - [Learning to count small and clustered objects with application to bacterial colonies](https://doi.org/10.48550/arXiv.2604.20030), Zheng, Helian, Lane, Sun and Donald (2026), primary. Supports: Defines MNAE by name, section 4.1.1, dividing by |obs|. Read.
- Known variants:
  - Before 0.2.0 this library divided by the signed observation, so a negative observation gave a negative term. Yu et al. (2006) Table I give that form for positive concentrations, where the two agree.
  - Normalization may use observations, an absolute mean, range, or ratio of sums.
  - Percent reporting multiplies a fractional result by 100.

#### Characterization and tests

- Ordinary case: For predictions [2,4,3] and observations [1,2,4], mean absolute normalized error is (1+1+1/4)/3 = 3/4.
- Edge case: A zero observation is omitted. Obs -2, 4 with pred -1, 5 give (1/2 + 1/4)/2 = 0.375.
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_3.py::test_batch_3_metrics_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_3.py::test_observation_normalized_metrics_omit_zeros_and_accept_negative_denominators
  - tests/test_formula_fixes.py::test_mnae_divides_by_absolute_observation
  - tests/test_formula_fixes.py::test_mnae_equals_re_and_the_numpy_reference
  - tests/test_formula_fixes.py::test_mnae_is_never_negative
  - tests/test_formula_fixes.py::test_mnae_all_zero_observations_is_nan_with_warning
  - tests/test_domain_warnings.py::test_skipped_zero_observations_warn_and_keep_the_value
  - tests/test_domain_warnings.py::test_all_zero_observations_keep_the_single_nan_warning

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring gives the formula mean(|pred - obs| / |obs|), skipping pairs where obs = 0. It cites Zheng et al. (2026, section 4.1.1) for the name MNAE and the formula.
  - Impact: The name has a source and the formula matches it. The docstring states the denominator and units.
  - Recommended future action: None. Documented in the 0.2.0 docstring.
- `consistent`
  - Evidence: MNAE now divides by |obs|, as Zheng et al. (2026) do. Obs -2, 4 with pred -1, 5 gives 0.375. It gave -0.125 before 0.2.0.
  - Impact: Every term is nonnegative and the range is [0, +inf). MNAE equals RE and shares its engine.
  - Recommended future action: None. Values for positive observations are unchanged.

<a id="metric-fb"></a>
### `FB`: Fractional Bias

- Registered method: `fb`
- Category: bias
- Return shape: scalar
- Implemented range: unbounded signed real with unrestricted signed inputs, or NaN; [-2, 2] for nonnegative inputs; NaN when a nonzero pair sum cancels or all pairs are (0,0) unless the forecast is exact (then 0)
- Ideal value: 0

#### Implemented behavior

- Formula: 2 * nanmean((prediction - observation) / (prediction + observation)); 0/0 pairs become NaN and are omitted, while a nonzero cancellation division gives an infinite term and the metric returns NaN with a MetricWarning
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite input pairs.
  - Raise ValueError if no finite input pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite input pairs are removed; an infinity created by the metric division is not returned, the result is NaN with a MetricWarning. If a sum or difference overflows, for example pred 1.5e308 with obs 1e308, the result is NaN with a MetricWarning.
- Zero inputs or denominators: Only 0/0 pairs such as (0,0) become NaN and are omitted. A nonzero prediction equal to negative observation yields an infinite term, so the result is NaN with a MetricWarning, also in mixed data. Exact all-zero agreement returns 0 by rule.
- Negative inputs: Accepted with a MetricWarning when any value is negative and the result is finite; signed cancellation denominators make the result NaN.
- Constant series: Equal zero constants are exact agreement and return 0 by rule; nonzero prediction and observation constants that cancel return NaN; other constant pairs are defined.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Air-dispersion FB compares predicted and observed means as 2(mean observation - mean prediction)/(mean observation + mean prediction).
- References:
  - [Air quality model performance evaluation](https://doi.org/10.1007/s00703-003-0070-7), Chang and Hanna (2004), primary. Supports: Defines ratio-of-means fractional bias with observation-minus-prediction sign.
  - [New unbiased symmetric metrics for evaluation of air quality models](https://doi.org/10.1002/asl.125), Yu and coauthors (2006), primary. Supports: Table I defines FB as the pointwise mean of 2(M-O)/(M+O), citing Seigneur et al. 2000; matches the implemented model-minus-observation sign.
- Known variants:
  - Chang and Hanna 2004 eq 1 is the ratio-of-means form with observation-minus-prediction sign; the implementation follows Yu et al. 2006 Table I instead.
  - Pointwise mean fractional bias averages per-pair fractions.
  - Sign orientation can be reversed by swapping model and observation.

#### Characterization and tests

- Ordinary case: Pointwise terms [2/3,2/3,-2/7] average to 22/63.
- Edge case: A (0,0) term is omitted, but (1,-1) or (-1,1) gives an infinite term and the result is NaN with a MetricWarning, also in mixed data.
- Existing tests:
  - tests/test_v5_metrics.py::test_existing_fb_fae_and_new_registry_mappings_are_distinct
- Characterization tests:
  - tests/audit/test_characterization_batch_3.py::test_batch_3_metrics_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_3.py::test_fractional_metrics_distinguish_zero_pair_and_negative_policies
  - tests/audit/test_characterization_batch_3.py::test_fb_and_fae_retain_nonzero_cancellation_infinities
  - tests/test_domain_warnings.py::test_negative_values_warn_and_keep_the_value
  - tests/test_domain_warnings.py::test_fb_worked_example_from_the_changelog

#### Findings and recommended future action

- `consistent`
  - Evidence: Negative values are accepted. FB now warns: FB got negative values. FB is meant for values of 0 or more, where it lies in [-2, 2].
  - Impact: The value is unchanged. The warning flags values that can leave [-2, 2].
  - Recommended future action: None. Warns since 0.2.0.
- `definition-variant`
  - Evidence: Runtime follows Yu et al. 2006 Table I (pointwise mean of 2(M-O)/(M+O), model minus observation). Chang and Hanna 2004 eq 1 is the other published version (ratio of means, observation minus prediction).
  - Impact: Aggregation and sign differ between the two published definitions.
  - Recommended future action: None. Both forms are documented in the 0.2.0 docstring.

<a id="metric-fae"></a>
### `FAE`: Fractional Absolute Error

- Registered method: `fae`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: unbounded, possibly negative, with unrestricted signed inputs, or NaN; [0, 2] for nonnegative inputs; NaN when a nonzero pair sum cancels or all pairs are (0,0) unless the forecast is exact (then 0)
- Ideal value: 0

#### Implemented behavior

- Formula: 2 * nanmean(abs(prediction - observation) / (prediction + observation)); 0/0 pairs become NaN and are omitted, while a nonzero cancellation division gives an infinite term and the metric returns NaN with a MetricWarning
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite input pairs.
  - Raise ValueError if no finite input pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite input pairs are removed; an infinity created by the metric division is not returned, the result is NaN with a MetricWarning. If a sum or difference overflows, for example pred 1.5e308 with obs 1e308, the result is NaN with a MetricWarning.
- Zero inputs or denominators: Only 0/0 pairs such as (0,0) become NaN and are omitted. A nonzero prediction equal to negative observation yields an infinite term, so the result is NaN with a MetricWarning, also in mixed data. Exact all-zero agreement returns 0 by rule.
- Negative inputs: Accepted with a MetricWarning when any value is negative and the result is finite; a negative pair sum can produce negative finite terms, while a nonzero cancellation makes the result NaN.
- Constant series: Equal zero constants are exact agreement and return 0 by rule; nonzero prediction and observation constants that cancel return NaN; other constant pairs are defined.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Fractional absolute/gross error averages twice the absolute paired difference divided by the pair sum for nonnegative concentrations.
- References:
  - [PM and light extinction model performance metrics, goals, and criteria for three-dimensional air quality models](https://doi.org/10.1016/j.atmosenv.2005.09.087), Boylan and Russell (2006), primary. Supports: Defines the pointwise mean fractional error expression and percentage reporting.
- Known variants:
  - The statistic is also abbreviated FE, MFE, or called fractional gross error.

#### Characterization and tests

- Ordinary case: Pointwise absolute terms [2/3,2/3,2/7] average to 34/63.
- Edge case: A (0,0) term is omitted, but either nonzero cancellation orientation gives an infinite term and the result is NaN with a MetricWarning, also in mixed data.
- Existing tests:
  - tests/test_v5_metrics.py::test_existing_fb_fae_and_new_registry_mappings_are_distinct
- Characterization tests:
  - tests/audit/test_characterization_batch_3.py::test_batch_3_metrics_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_3.py::test_fractional_metrics_distinguish_zero_pair_and_negative_policies
  - tests/audit/test_characterization_batch_3.py::test_fb_and_fae_retain_nonzero_cancellation_infinities
  - tests/test_domain_warnings.py::test_negative_values_warn_and_keep_the_value
  - tests/test_domain_warnings.py::test_fb_and_fae_give_one_warning_only_when_mixed_signs_make_them_nan

#### Findings and recommended future action

- `consistent`
  - Evidence: Negative values are accepted. FAE now warns: FAE got negative values. FAE is meant for values of 0 or more, where it lies in [0, 2].
  - Impact: The value is unchanged. The warning flags values that can be negative or exceed 2.
  - Recommended future action: None. Warns since 0.2.0.

<a id="metric-mfb"></a>
### `MFB`: Mean Fractional Bias

- Registered method: `mean_fractional_bias`
- Category: bias
- Return shape: scalar
- Implemented range: [-2, 2], or NaN for negative inputs
- Ideal value: 0

#### Implemented behavior

- Formula: mean(2 * (prediction - observation) / (prediction + observation)); a (0,0) pair contributes 0
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Return NaN with a MetricWarning when any retained value is negative.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy divide
  - Bottleneck nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before validation. If a pair's sum overflows, for example pred 1.5e308 with obs 1e308, the result is NaN with a MetricWarning. The factor 2 does not cause overflow.
- Zero inputs or denominators: The only permitted zero denominator is (0,0), which contributes zero and remains in the averaging count.
- Negative inputs: Any retained negative prediction or observation returns NaN with a MetricWarning; ValueError is no longer raised.
- Constant series: Defined for nonnegative constants, including all-zero pairs.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Mean fractional bias averages the symmetric paired fractional bias over nonnegative model-observation pairs.
- References:
  - [PM and light extinction model performance metrics, goals, and criteria for three-dimensional air quality models](https://doi.org/10.1016/j.atmosenv.2005.09.087), Boylan and Russell (2006), primary. Supports: Defines pointwise mean fractional bias and percentage performance thresholds.
- Known variants:
  - Some sources use FB for related ratio-of-means bias.
  - Percent form multiplies runtime fractions by 100.

#### Characterization and tests

- Ordinary case: Pointwise terms [2/3,2/3,-2/7] average to 22/63.
- Edge case: For [(0,0),(2,1)], terms [0,2/3] average to 1/3; a retained negative value returns NaN with a MetricWarning.
- Existing tests:
  - tests/test_v5_metrics.py::test_mean_fractional_metrics_match_hand_calculation
  - tests/test_v5_metrics.py::test_mean_fractional_metrics_handle_identical_zero_pair
  - tests/test_v5_metrics.py::test_mean_fractional_metrics_reject_negatives_without_mutation
- Characterization tests:
  - tests/audit/test_characterization_batch_3.py::test_fractional_metrics_distinguish_zero_pair_and_negative_policies

#### Findings and recommended future action

- `definition-variant`
  - Evidence: A (0,0) pair contributes zero and remains in N, unlike legacy FB which omits it. The docstring says a (0, 0) pair contributes 0 and stays in the count, unlike FB.
  - Impact: MFB and FB differ when zero pairs occur despite sharing the ordinary-data formula.
  - Recommended future action: None. The distinction is documented in the 0.2.0 docstring.

<a id="metric-mfe"></a>
### `MFE`: Mean Fractional Error

- Registered method: `mean_fractional_error`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: [0, 2], or NaN for negative inputs
- Ideal value: 0

#### Implemented behavior

- Formula: mean(2 * abs(prediction - observation) / (prediction + observation)); a (0,0) pair contributes 0
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Return NaN with a MetricWarning when any retained value is negative.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy divide
  - Bottleneck nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before validation. If a pair's sum overflows, for example pred 1.5e308 with obs 1e308, the result is NaN with a MetricWarning. The factor 2 does not cause overflow.
- Zero inputs or denominators: A (0,0) pair contributes zero and remains in the averaging count.
- Negative inputs: Any retained negative prediction or observation returns NaN with a MetricWarning; ValueError is no longer raised.
- Constant series: Defined for nonnegative constants, including all-zero pairs.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Mean fractional error averages twice the absolute paired difference divided by the pair sum for nonnegative data.
- References:
  - [PM and light extinction model performance metrics, goals, and criteria for three-dimensional air quality models](https://doi.org/10.1016/j.atmosenv.2005.09.087), Boylan and Russell (2006), primary. Supports: Defines pointwise mean fractional error and percentage performance thresholds.
- Known variants:
  - The same expression is often abbreviated FE or FAE.
  - Percent form multiplies runtime fractions by 100.

#### Characterization and tests

- Ordinary case: Pointwise terms [2/3,2/3,2/7] average to 34/63.
- Edge case: For [(0,0),(2,1)], terms [0,2/3] average to 1/3; a retained negative value returns NaN with a MetricWarning.
- Existing tests:
  - tests/test_v5_metrics.py::test_mean_fractional_metrics_match_hand_calculation
  - tests/test_v5_metrics.py::test_mean_fractional_metrics_handle_identical_zero_pair
  - tests/test_v5_metrics.py::test_mean_fractional_metrics_reject_negatives_without_mutation
- Characterization tests:
  - tests/audit/test_characterization_batch_3.py::test_fractional_metrics_distinguish_zero_pair_and_negative_policies

#### Findings and recommended future action

- `definition-variant`
  - Evidence: A (0,0) pair counts as zero, whereas FAE omits it. The docstring says a (0, 0) pair contributes 0 and stays in the count, unlike FAE.
  - Impact: MFE and FAE differ only for zero pairs or negative-domain validation.
  - Recommended future action: None. The distinction is documented in the 0.2.0 docstring.

<a id="metric-mage"></a>
### `MAGE`: Mean Absolute Gross Error

- Registered method: `mean_absolute_gross_error`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: [0, infinity), or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: mean(abs(prediction - observation)), computed by the MAE engine
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - mean_absolute_error

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed.
- Zero inputs or denominators: No division occurs; all-zero exact agreement returns 0.
- Negative inputs: Accepted; the absolute residual is nonnegative.
- Constant series: Defined.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: MAGE = mean(|prediction - observation|) in data units (Yu et al. 2006 Table I; US EPA).
- References:
  - [New unbiased symmetric metrics for evaluation of air quality models](https://doi.org/10.1002/asl.125), Yu and coauthors (2006), primary. Supports: Defines MAGE as mean absolute gross error in data units (Table I) and the piecewise symmetric NMBF with zero ideal.
  - [Meteorological Model Evaluation Protocol](https://www.epa.gov/sites/default/files/2020-10/documents/tesche_2002_evaluation_protocol.pdf), U.S. EPA (2002), authoritative. Supports: Defines dimensional MAGE separately from mean absolute normalized gross error.
- Known variants:
  - Normalized gross-error metrics use an observation denominator and may report percent; see MNAE.

#### Characterization and tests

- Ordinary case: Observations 1, 2, 4 and predictions 2, 2, 2 give residuals 1, 0, 2 and MAGE 1.
- Edge case: Zero observations are no longer omitted; the value equals MAE.
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_3.py::test_batch_3_metrics_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_3.py::test_mage_is_mean_absolute_error_including_zero_observations
  - tests/test_formula_fixes.py::test_mage_is_mean_absolute_error

#### Findings and recommended future action

- No reviewed findings.

<a id="metric-gmb"></a>
### `GMB`: Geometric Mean Bias

- Registered method: `geometric_mean_bias`
- Category: bias
- Return shape: scalar
- Implemented range: (0, infinity), or NaN
- Ideal value: 1

#### Implemented behavior

- Formula: exp(mean(log(prediction / observation))) over strictly positive pairs
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Warn (MetricWarning) and replace every nonpositive pair with NaN.
  - Raise ValueError if no finite pair remains before metric-specific filtering.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy log and exp
  - Bottleneck nanmean
  - warnings

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before evaluation.
- Zero inputs or denominators: Any pair containing zero is warned about with a MetricWarning and omitted; if no positive pair remains the result is NaN with a MetricWarning, except exact agreement, which returns 1 by rule.
- Negative inputs: Any pair containing a negative value is warned about with a MetricWarning and omitted.
- Constant series: Positive constants are defined; exact positive agreement returns 1; exact zero or negative agreement returns 1 by the perfect-forecast rule with a MetricWarning.
- No data after preprocessing: Construction raises ValueError; metric-specific removal of every pair instead returns NaN with warnings.

#### Scientific basis

- Canonical or reference definition: Geometric mean bias is the exponential of the mean log prediction-to-observation ratio and requires strictly positive included pairs.
- References:
  - [Atmospheric Dispersion in Nuclear Power Plant Siting and Emergency Planning](https://www-pub.iaea.org/MTCD/Publications/PDF/TE-1738_web.pdf), International Atomic Energy Agency (2014), authoritative. Supports: Defines the geometric mean bias/log-ratio statistic and ideal agreement.
- Known variants:
  - Some air-dispersion sources use MG and reverse the ratio orientation.

#### Characterization and tests

- Ordinary case: Ratios [2,2,3/4] have product 3, so GMB is cube root of 3.
- Edge case: With ratios [2, invalid, invalid], the two nonpositive pairs are omitted and GMB is 2.
- Existing tests:
  - tests/test_error_metrics.py::test_geometric_mean_bias
- Characterization tests:
  - tests/audit/test_characterization_batch_3.py::test_batch_3_metrics_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_3.py::test_gmb_omits_nonpositive_pairs_and_requires_one_positive_pair

#### Findings and recommended future action

- `consistent`
  - Evidence: Nonpositive pairs are omitted with a warning. GMB already warns: GMB skipped 2 points with a value of 0 or less.
  - Impact: The value is unchanged. The warning shows that the statistic describes only a subset of the pairs.
  - Recommended future action: None. Warns since 0.2.0.

<a id="metric-fac2"></a>
### `FAC2`: Factor of Observations 2

- Registered method: `factor_of_observations2`
- Category: percentage error
- Return shape: scalar
- Implemented range: [0, 1]
- Ideal value: 1

#### Implemented behavior

- Formula: count(0.5 <= observation / prediction <= 2) / N, with (0, 0) a hit and a zero on one side only a miss
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy comparison
  - ErrorMetrics._ratio_share

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite input pairs are removed.
- Zero inputs or denominators: A (0, 0) pair is a hit; a zero on one side only is a miss; a fully exact forecast, including all zeros, returns 1.
- Negative inputs: Accepted with a MetricWarning; a negative ratio is a miss.
- Constant series: Defined, including constant-zero series; unequal constants return the share inside the ratio band.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: FAC2 is the fraction of predictions satisfying the inclusive factor-of-two ratio interval 0.5 through 2.
- References:
  - [Air quality model performance evaluation](https://doi.org/10.1007/s00703-003-0070-7), Chang and Hanna (2004), primary. Supports: Defines FAC2 with Cp/Co in [0.5, 2] (eq 6); the band is closed under inversion, so obs/pred gives the same count.
  - [Atmospheric Dispersion in Nuclear Power Plant Siting and Emergency Planning](https://www-pub.iaea.org/MTCD/Publications/PDF/TE-1738_web.pdf), International Atomic Energy Agency (2014), authoritative. Supports: States the inclusive factor-of-two condition and fractional ideal of 1.
- Known variants:
  - Versions before 0.2.0 multiplied by 100 and counted (0, 0) as a miss.

#### Characterization and tests

- Ordinary case: Observations [1,2,4,0] with predictions [2,5,4,0] give ratios 0.5, 0.4, 1 and a (0, 0) hit, producing 0.75.
- Edge case: Ratios exactly 0.5 and 2 pass; 0.49 and 2.01 fail, producing 0.5.
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_3.py::test_fac2_includes_boundaries_and_counts_zero_divisions_as_failures
  - tests/audit/test_characterization_batch_3.py::test_perfect_positive_predictions_reach_implemented_ideals
  - tests/test_domain_warnings.py::test_negative_values_warn_and_keep_the_value
  - tests/test_domain_warnings.py::test_fac2_zeros_keep_their_rule_without_warning

#### Findings and recommended future action

- `consistent`
  - Evidence: Negative values are accepted. FAC2 now warns: FAC2 got negative values. FAC2 is meant for values of 0 or more.
  - Impact: The value is unchanged. The warning flags pairs that count as misses because their ratio is negative.
  - Recommended future action: None. Warns since 0.2.0.

<a id="metric-mbd"></a>
### `MBD`: Mean Bias Difference

- Registered method: `mean_bias_difference`
- Category: bias
- Return shape: scalar
- Implemented range: (-infinity, infinity), or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: 100 * mean(prediction - observation) / mean(observation)
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nanmean
  - _safe_divide

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed.
- Zero inputs or denominators: An observation mean of zero up to rounding returns NaN with a MetricWarning, except exact all-zero agreement, which returns 0 by rule.
- Negative inputs: Accepted; a negative observation mean reverses the normalized sign interpretation.
- Constant series: Defined for nonzero observation constants.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Dimensional MBD is the mean prediction-minus-observation difference; relative MBD divides by mean reference observation and is commonly expressed in percent.
- References:
  - [Validation of the SARAH-E Satellite-Based Surface Solar Radiation Estimates over India](https://doi.org/10.3390/rs10030392), Riihelä and coauthors (2018), primary. Supports: Defines dimensional MBD and its percentage relative variant.
  - [A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects](https://doi.org/10.1016/j.rser.2014.07.117), Gueymard (2014), primary. Supports: Eq 1 defines MBD. Class A indicators are in percent of the mean observation.
- Known variants:
  - Sign orientation may be observation minus prediction.
  - Unqualified MBD is dimensional rather than percent-normalized.

#### Characterization and tests

- Ordinary case: Mean residual 2/3 divided by observation mean 7/3 and multiplied by 100 gives 200/7.
- Edge case: An observation mean of zero returns NaN; a negative mean reverses the normalized sign.
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_3.py::test_batch_3_metrics_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_3.py::test_percent_normalized_differences_follow_signed_observation_mean

#### Findings and recommended future action

- `definition-variant`
  - Evidence: The implementation is percentage relative MBD despite the unqualified dimensional name.
  - Impact: Output units and scale differ from MBD by division by the observation mean and factor 100.
  - Recommended future action: None. The 0.2.0 docstring documents the percent units. The name is kept, as in Gueymard (2014) (user decision 2026-11-28).

<a id="metric-rmsd"></a>
### `RMSD`: Root Mean Square Difference

- Registered method: `root_mean_square_difference`
- Category: core error
- Return shape: scalar
- Implemented range: (-infinity, infinity), or NaN; nonnegative for positive observation means
- Ideal value: 0

#### Implemented behavior

- Formula: 100 * sqrt(mean((prediction - observation)^2)) / mean(observation)
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy sqrt
  - Bottleneck nanmean
  - _safe_divide

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed.
- Zero inputs or denominators: An observation mean of zero up to rounding returns NaN with a MetricWarning, except exact all-zero agreement, which returns 0 by rule.
- Negative inputs: Accepted; a negative observation mean makes the result negative, with a MetricWarning.
- Constant series: Defined for nonzero observation constants.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Dimensional RMSD is the square root of mean squared paired differences; relative RMSD divides by mean reference observation and is often expressed in percent.
- References:
  - [Validation of the SARAH-E Satellite-Based Surface Solar Radiation Estimates over India](https://doi.org/10.3390/rs10030392), Riihelä and coauthors (2018), primary. Supports: Defines dimensional RMSD and its percentage relative variant.
  - [A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects](https://doi.org/10.1016/j.rser.2014.07.117), Gueymard (2014), primary. Supports: Eq 2 defines RMSD. Class A indicators are in percent of the mean observation.
- Known variants:
  - Normalization may use an absolute mean or another scale.

#### Characterization and tests

- Ordinary case: RMSE sqrt(2) divided by observation mean 7/3 and multiplied by 100 gives 300 sqrt(2)/7.
- Edge case: A negative observation mean produces a negative RMSD; a zero mean returns NaN.
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_3.py::test_batch_3_metrics_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_3.py::test_percent_normalized_differences_follow_signed_observation_mean
  - tests/test_domain_warnings.py::test_negative_observation_mean_warns_and_keeps_the_value
  - tests/test_domain_warnings.py::test_positive_observation_mean_does_not_warn

#### Findings and recommended future action

- `definition-variant`
  - Evidence: The implementation returns percentage relative RMSD despite the unqualified dimensional name.
  - Impact: Scale and units differ from canonical RMSD.
  - Recommended future action: None. The 0.2.0 docstring documents the percent units. The name is kept, as in Gueymard (2014) (user decision 2026-11-28).
- `consistent`
  - Evidence: The denominator is the signed observation mean. RMSD now warns: RMSD is negative because the observation mean is negative.
  - Impact: The value is unchanged. The warning flags a negative error magnitude.
  - Recommended future action: None. Warns since 0.2.0.

<a id="metric-mad"></a>
### `MAD`: Mean Absolute Difference

- Registered method: `mean_absolute_difference`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: (-infinity, infinity), or NaN; nonnegative for positive observation means
- Ideal value: 0

#### Implemented behavior

- Formula: 100 * mean(abs(prediction - observation)) / mean(observation)
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nanmean
  - _safe_divide

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite input pairs are removed.
- Zero inputs or denominators: An observation mean of zero up to rounding returns NaN with a MetricWarning, except exact all-zero agreement, which returns 0 by rule.
- Negative inputs: Accepted; a negative observation mean makes the result negative, with a MetricWarning.
- Constant series: Defined for a nonzero observation constant.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Mean absolute difference is the dimensional mean of absolute paired differences.
- References:
  - [Motivation: How do we Construct a Goodness-of-fit Metric for a Model?](https://www.itl.nist.gov/div898/handbook/pri/section5/pri5992.htm), NIST/SEMATECH (2012), authoritative. Supports: Defines average absolute residual in response-variable units.
  - [A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects](https://doi.org/10.1016/j.rser.2014.07.117), Gueymard (2014), primary. Supports: Eq 3 defines MAD. Class A indicators are in percent of the mean observation.
- Known variants:
  - MAD can instead abbreviate median absolute deviation.
  - Relative variants divide by an observation scale and may report percent.

#### Characterization and tests

- Ordinary case: Mean absolute residual 4/3 divided by observation mean 7/3 and multiplied by 100 gives 400/7.
- Edge case: A negative observation mean produces a negative value; a zero mean returns NaN.
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_4.py::test_batch_4_metrics_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_4.py::test_percent_residual_metrics_use_signed_observation_mean
  - tests/test_domain_warnings.py::test_negative_observation_mean_warns_and_keeps_the_value
  - tests/test_domain_warnings.py::test_positive_observation_mean_does_not_warn

#### Findings and recommended future action

- `definition-variant`
  - Evidence: Runtime adds signed-mean normalization and factor 100 to dimensional mean absolute difference.
  - Impact: Output units, scale, and range differ from the registered name.
  - Recommended future action: None. The 0.2.0 docstring documents the percent units. The name is kept, as in Gueymard (2014) (user decision 2026-11-28).
- `consistent`
  - Evidence: The denominator is the signed observation mean. MAD now warns: MAD is negative because the observation mean is negative.
  - Impact: The value is unchanged. The warning flags a negative error magnitude.
  - Recommended future action: None. Warns since 0.2.0.

<a id="metric-sd"></a>
### `SD`: Standard Deviation of Residual

- Registered method: `standard_deviation_of_residual`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: (-infinity, infinity), or NaN; nonnegative for positive observation means
- Ideal value: 0

#### Implemented behavior

- Formula: 100 * s / mean(observation), where s is the two-pass population standard deviation of the residual, sqrt(mean((residual - mean(residual))^2))
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy sqrt
  - Bottleneck nanmean
  - _safe_divide

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite input pairs are removed.
- Zero inputs or denominators: An observation mean of zero up to rounding returns NaN with a MetricWarning, except exact all-zero agreement, which returns 0 by rule.
- Negative inputs: Accepted. A negative observation mean reverses the sign, with a MetricWarning when the result is below 0.
- Constant series: Constant residuals have zero spread because the two-pass formula does not cancel a constant offset (up to rounding of the residuals themselves) when the observation mean is nonzero.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Population residual standard deviation is the square root of the mean squared centered residual; regression residual standard error instead uses residual degrees of freedom.
- References:
  - [numpy.std](https://numpy.org/doc/stable/reference/generated/numpy.std.html), NumPy maintainers (2026), authoritative. Supports: Defines population standard deviation with divisor N when ddof is zero.
  - [Cumulative residual standard deviation plot](https://www.itl.nist.gov/div898/handbook/pri/section5/pri599.htm), NIST/SEMATECH (2012), authoritative. Supports: Defines fitted-model residual standard deviation with degrees-of-freedom adjustment.
  - [A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects](https://doi.org/10.1016/j.rser.2014.07.117), Gueymard (2014), primary. Supports: Eq 4 defines SD. Class A indicators are in percent of the mean observation.
- Known variants:
  - Regression residual SD may be uncentered and degrees-of-freedom adjusted.

#### Characterization and tests

- Ordinary case: Residual population SD sqrt(14)/3 divided by 7/3 and multiplied by 100 gives 100 sqrt(14)/7.
- Edge case: Residuals [3,7] have population SD 2; division by observation mean -2 gives -100.
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_4.py::test_batch_4_metrics_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_4.py::test_percent_residual_metrics_use_signed_observation_mean
  - tests/test_domain_warnings.py::test_negative_observation_mean_warns_and_keeps_the_value
  - tests/test_domain_warnings.py::test_sd_of_constant_offset_with_negative_mean_gives_no_warning

#### Findings and recommended future action

- `definition-variant`
  - Evidence: Runtime computes percent-normalized population residual spread without a degrees-of-freedom correction. The docstring says the divisor is N and that the NIST regression residual SD divides by the degrees of freedom.
  - Impact: It differs from fitted-model residual standard deviation and is insensitive to constant bias.
  - Recommended future action: None. Both forms are documented in the 0.2.0 docstring.
- `consistent`
  - Evidence: The denominator is the signed observation mean. SD now warns: SD is negative because the observation mean is negative.
  - Impact: The value is unchanged. The warning flags a negative spread.
  - Recommended future action: None. Warns since 0.2.0.

<a id="metric-sbf"></a>
### `SBF`: Slope of Best-Fit Line

- Registered method: `slope_of_best_fit_line`
- Category: correlation and agreement
- Return shape: scalar
- Implemented range: (-infinity, infinity), or NaN
- Ideal value: 1

#### Implemented behavior

- Formula: sum((prediction - mean(prediction)) * (observation - mean(observation))) / sum((observation - mean(observation))^2)
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nansum
  - _safe_divide

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite input pairs are removed.
- Zero inputs or denominators: Constant observations make the centered denominator zero and return NaN with a MetricWarning, except exact agreement, which returns 1 by rule.
- Negative inputs: Accepted; negative association can produce a negative slope.
- Constant series: Constant observations return NaN, except equal constants (exact agreement), which return 1 by rule; constant predictions with varying observations return zero.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: The OLS-with-intercept slope of predictions on observations is centered cross-product divided by centered observation sum of squares.
- References:
  - [Linear Least Squares Regression](https://www.itl.nist.gov/div898/handbook/pmd/section1/pmd141.htm), NIST/SEMATECH (2012), authoritative. Supports: Derives least-squares line estimates by minimizing squared residuals.
  - [A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects](https://doi.org/10.1016/j.rser.2014.07.117), Gueymard (2014), primary. Supports: Eq 6 defines SBF. Class A indicators are in percent of the mean observation.
- Known variants:
  - Axis orientation and whether an intercept is fitted vary.

#### Characterization and tests

- Ordinary case: Centered cross-product 1 divided by observation sum of squares 14/3 gives 3/14.
- Edge case: Constant observations make regression slope undefined and return NaN; exact constant agreement returns 1 by rule.
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_4.py::test_batch_4_metrics_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_4.py::test_constant_observations_make_centered_denominators_undefined

#### Findings and recommended future action

- `consistent`
  - Evidence: Runtime matches the OLS-with-intercept slope with observations as x and predictions as y.
  - Impact: Ordinary slope values have the expected interpretation.
  - Recommended future action: None. Documented in the 0.2.0 docstring.
- `consistent`
  - Evidence: The docstring says a slope of 1 shows that the predictions change one for one with the observations, not that they agree. It says the intercept can be nonzero and gives pred = obs + 10 as an example.
  - Impact: Users are told not to read a slope of 1 as agreement.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-u95"></a>
### `U95`: Uncertainty at 95%

- Registered method: `uncertainty_95`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: [0, infinity), or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: 1.96 * sqrt(SD^2 + RMSD^2), using this package's percentage-normalized SD and RMSD
- Preprocessing:
  - Use shared finite-pair preprocessing.
  - Call standard_deviation_of_residual and root_mean_square_difference.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - SD
  - RMSD
  - NumPy sqrt

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite input pairs are removed before component evaluation.
- Zero inputs or denominators: An observation mean of zero up to rounding makes both components and U95 NaN with a MetricWarning, except exact all-zero agreement, which returns 0 by rule.
- Negative inputs: Accepted; squared signed components yield a nonnegative result when finite.
- Constant series: Defined for nonzero observation constants; exact agreement gives zero.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: A model-evaluation convention defines U95 as 1.96 times the square root of SD squared plus RMSE squared; it is a composite index, not a general calibrated confidence interval.
- References:
  - [Machine learning models for mechanical properties prediction of basalt fiber-reinforced concrete incorporating graphical user interface](https://doi.org/10.1038/s41598-025-20304-2), Haque and coauthors (2025), primary. Supports: Uses U95 = 1.96 sqrt(SD^2 + RMSE^2) and describes 1.96 as the normal 95% factor. Unverified: the title was corrected from Crossref and this claim was not re-checked against the paper.
  - [A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects](https://doi.org/10.1016/j.rser.2014.07.117), Gueymard (2014), primary. Supports: Eq 7 defines U95. Class A indicators are in percent of the mean observation.
- Known variants:
  - Components may be dimensional rather than percentage normalized.

#### Characterization and tests

- Ordinary case: Combining SD 100 sqrt(14)/7 and RMSD 300 sqrt(2)/7 gives 112 sqrt(2).
- Edge case: A negative observation mean makes signed components negative, but squaring produces finite nonnegative U95.
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_4.py::test_batch_4_metrics_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_4.py::test_uncertainty_and_t_statistic_follow_composed_percent_formulas

#### Findings and recommended future action

- `definition-variant`
  - Evidence: Runtime uses percentage-normalized components rather than dimensional SD and RMSE. The docstring gives the formula 1.96 * sqrt(SD^2 + RMSD^2) and says SD and RMSD are the percent forms.
  - Impact: Output is a relative percent composite rather than data-unit uncertainty.
  - Recommended future action: None. Documented in the 0.2.0 docstring.
- `consistent`
  - Evidence: The docstring says RMSD^2 = SD^2 + MBD^2, so the spread is counted twice. It gives about 2.77 standard deviations and about 99.4 percent coverage for unbiased normal errors. It calls U95 a summary score for comparing models, not a 95 percent interval.
  - Impact: Users are told not to read U95 as a calibrated interval.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-ts"></a>
### `TS`: t-Statistic

- Registered method: `t_statistic`
- Category: bias
- Return shape: scalar
- Implemented range: [0, infinity), or NaN
- Ideal value: 0 (exact agreement returns 0 by the perfect-forecast rule)

#### Implemented behavior

- Formula: sqrt(N - 1) * abs(MBD) / abs(SD), using package percentage MBD and two-pass SD (algebraically sqrt((N - 1) * MBD^2 / (RMSD^2 - MBD^2)))
- Preprocessing:
  - Use shared finite-pair preprocessing.
  - Call mean_bias_difference and root_mean_square_difference.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - MBD
  - RMSD
  - _safe_divide
  - NumPy sqrt

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite input pairs are removed before component evaluation.
- Zero inputs or denominators: A zero observation mean, one pair, or residual spread that is zero relative to the bias returns NaN with a MetricWarning; exact agreement returns 0 by the perfect-forecast rule.
- Negative inputs: Accepted; common signed normalization cancels when finite.
- Constant series: Constant nonzero residuals have zero spread relative to the bias and return NaN with a MetricWarning.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: A specialized model-evaluation t statistic is sqrt((n-1) MBE^2 / (RMSE^2-MBE^2)).
- References:
  - [Statistical procedures for the evaluation of evapotranspiration computing models](https://doi.org/10.1016/0378-3774(95)01152-9), Jacovides and Kontoyiannis (1995), primary. Supports: Proposes the MBE/RMSE t-statistic formula for model evaluation.
  - [A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects](https://doi.org/10.1016/j.rser.2014.07.117), Gueymard (2014), primary. Supports: Eq 8 defines TS. Class A indicators are in percent of the mean observation.
- Known variants:
  - Generic t-statistics use other estimators and standard errors.

#### Characterization and tests

- Ordinary case: With N=3, MBD^2=40000/49 and RMSD^2-MBD^2=140000/49, TS is 2/sqrt(7).
- Edge case: Exact agreement returns the ideal 0 by the perfect-forecast rule (with a MetricWarning because the formula is 0/0); a constant nonzero offset returns NaN.
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_4.py::test_batch_4_metrics_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_4.py::test_perfect_varying_series_reach_implemented_ideals
  - tests/audit/test_characterization_batch_4.py::test_uncertainty_and_t_statistic_follow_composed_percent_formulas

#### Findings and recommended future action

- `consistent`
  - Evidence: Runtime algebra matches the cited specialized MBE/RMSE statistic when components are finite.
  - Impact: Ordinary values follow the published convention.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-nse"></a>
### `NSE`: Nash-Sutcliffe Efficiency

- Registered method: `nash_sutcliffe_efficiency`
- Category: efficiency and environmental evaluation
- Return shape: scalar
- Implemented range: (-infinity, 1], or NaN
- Ideal value: 1

#### Implemented behavior

- Formula: 1 - sum((prediction - observation)^2) / sum((observation - mean(observation))^2)
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nansum
  - _safe_divide

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite input pairs are removed.
- Zero inputs or denominators: Constant observations make the efficiency denominator zero and return NaN with a MetricWarning, except exact agreement, which returns 1 by rule. Both series are scaled by the largest absolute value first, so huge or tiny values do not overflow or underflow. The ratio is unchanged.
- Negative inputs: Accepted without domain restriction.
- Constant series: Constant observations return NaN; exact constant agreement returns 1 by the perfect-forecast rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: NSE is one minus residual sum of squares divided by observed deviations from their mean.
- References:
  - [River flow forecasting through conceptual models part I](https://doi.org/10.1016/0022-1694(70)90255-6), Nash and Sutcliffe (1970), primary. Supports: Introduces the efficiency based on squared model errors relative to observed variance.
  - [permetrics v1.4.3 NSE page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/NSE.html), permetrics maintainers (2023), authoritative. Supports: Same formula: Nash-Sutcliffe efficiency.
- Known variants:
  - None

#### Characterization and tests

- Ordinary case: Residual sum of squares 6 divided by observed centered sum 14/3 gives NSE -2/7.
- Edge case: Constant observations make the reference denominator zero and return NaN; exact constant agreement returns 1 by rule.
- Existing tests:
  - tests/test_error_metrics.py::test_efficiency_metrics
  - tests/test_error_metrics.py::test_metric_bounds
- Characterization tests:
  - tests/audit/test_characterization_batch_4.py::test_batch_4_metrics_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_4.py::test_constant_observations_make_centered_denominators_undefined

#### Findings and recommended future action

- `consistent`
  - Evidence: Runtime matches the Nash-Sutcliffe squared-error efficiency formula.
  - Impact: Ordinary behavior and range are canonical.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-nnse"></a>
### `NNSE`: Normalized NSE

- Registered method: `normalized_nse`
- Category: efficiency and environmental evaluation
- Return shape: scalar
- Implemented range: (0, 1], or NaN for canonical finite NSE inputs
- Ideal value: 1

#### Implemented behavior

- Formula: 1 / (2 - NSE)
- Preprocessing:
  - Use shared finite-pair preprocessing.
  - Call nash_sutcliffe_efficiency.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NSE
  - _safe_divide

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite input pairs are removed before NSE evaluation.
- Zero inputs or denominators: Undefined NSE from constant observations propagates NaN, except exact agreement, which returns 1 by rule.
- Negative inputs: Accepted without domain restriction.
- Constant series: Constant observations return NaN; exact constant agreement returns 1 by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: NNSE is the monotone transform 1/(2-NSE), mapping finite NSE at most one into (0,1].
- References:
  - [Hyper Resolution Modeling of Urban Flood Inundation](https://doi.org/10.25923/9t55-tn77), Michael Smith, Nathan Patrick, Nels Frazier, Jongkwan Kim, Trey Flowers, and Fred Ogden; United States National Weather Service (2020), authoritative. Supports: NOAA Technical Report NWS 56, section 8.2 on report pages 13-14 (PDF pages 18-19), explicitly defines NNSE as 1/(2-NSE), states its 0-to-1 range, and maps NSE=0 to NNSE=0.5.
  - [permetrics v1.4.3 NNSE page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/NNSE.html), permetrics maintainers (2023), authoritative. Supports: Same formula: normalized NSE, 1/(2 - NSE).
- Known variants:
  - Other normalizations of efficiency exist.

#### Characterization and tests

- Ordinary case: NSE -2/7 transforms to 1/(2+2/7)=7/16.
- Edge case: Undefined NSE on constant observations propagates NaN; exact constant agreement returns 1 by rule.
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_4.py::test_batch_4_metrics_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_4.py::test_constant_observations_make_centered_denominators_undefined

#### Findings and recommended future action

- `consistent`
  - Evidence: Runtime exactly applies the published monotone NSE transform.
  - Impact: Finite canonical NSE values map to the stated normalized interval.
  - Recommended future action: None. Documented in the 0.2.0 docstring.
- `consistent`
  - Evidence: The docstring no longer calls the transformation more objective. It describes NNSE as NSE mapped onto (0, 1] with the formula 1 / (2 - NSE) and cites Smith and coauthors (2020) section 8.2.
  - Impact: NNSE is a remapping of NSE. The docstring makes no claim that it is a better criterion.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-rae"></a>
### `RAE`: Relative Absolute Error

- Registered method: `relative_absolute_error`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: [0, infinity), or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: sum(abs(prediction - observation)) / sum(abs(observation - mean(observation)))
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nansum
  - _safe_divide

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite input pairs are removed. If a pair's sum or difference overflows, the result is NaN with a MetricWarning. A sum over all pairs that overflows does not: obs [1, 2, 3] with pred [1e308, 1e308, 1] gives 1e308.
- Zero inputs or denominators: Constant observations make the denominator zero and return NaN with a MetricWarning, except exact agreement, which returns 0 by rule.
- Negative inputs: Accepted; absolute values remove sign.
- Constant series: Constant observations are undefined (NaN with a MetricWarning), as in mlr3measures; exact constant agreement returns 0 by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Conventional RAE is sum of absolute errors divided by sum of absolute deviations of observations from their mean.
- References:
  - [Relative Absolute Error](https://mlr3measures.mlr-org.com/reference/rae.html), mlr3measures maintainers (2026), authoritative. Supports: Defines RAE relative to the absolute-error baseline that predicts the observation mean.
  - [permetrics v1.4.3 RAE page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/RAE.html), permetrics maintainers (2023), authoritative. Supports: Differs: permetrics uses sqrt(sum d^2)/sqrt(sum y^2); this library uses sum|d|/sum|y - ybar| since 0.2.0.
- Known variants:
  - Relative L2 error uses Euclidean norms instead of absolute-error sums; earlier versions of this library and permetrics v1.4.3 used it.

#### Characterization and tests

- Ordinary case: Absolute errors sum to 4 and absolute deviations from the observation mean sum to 10/3, giving 6/5.
- Edge case: Constant observations return NaN; exact constant agreement returns 0.
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_4.py::test_batch_4_metrics_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_4.py::test_efficiency_and_relative_error_denominator_failures
  - tests/test_formula_fixes.py::test_rae_is_sum_abs_error_over_sum_abs_deviation

#### Findings and recommended future action

- No reviewed findings.

<a id="metric-vaf"></a>
### `VAF`: Variance Accounted For

- Registered method: `variance_accounted_for`
- Category: efficiency and environmental evaluation
- Return shape: scalar
- Implemented range: (-infinity, 100], or NaN
- Ideal value: 100

#### Implemented behavior

- Formula: 100 * (1 - Var(observation - prediction) / Var(observation)); shares one helper with EV
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 100, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nanvar and nanmean
  - _safe_divide
  - ErrorMetrics._explained_variance_ratio

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite input pairs are removed.
- Zero inputs or denominators: Constant observations make the variance zero and return NaN with a MetricWarning, except exact agreement, which returns 100 by rule.
- Negative inputs: Accepted.
- Constant series: Constant observations return NaN, except equal constants (exact agreement), which return 100 by rule; constant predictions with varying observations give 100 * (1 - (Var(obs) + Var(pred) - 2 Cov) / Var(obs)).
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: VAF = 100 * (1 - Var(observation - prediction) / Var(observation)), identical to 100 * EV.
- References:
  - [permetrics v1.4.3 regression.py (VAF)](https://github.com/thieu1995/permetrics), permetrics maintainers (2025), authoritative. Supports: The code computes 1 - Var(error) / Var(observation) times 100; its documentation page shows a different formula and the code is followed.
  - [permetrics v1.4.3 VAF page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/VAF.html), permetrics maintainers (2023), authoritative. Supports: Permetrics code matches this library; its docs page formula does not.
- Known variants:
  - Some fields use squared-correlation definitions.

#### Characterization and tests

- Ordinary case: Observations 1 to 5 and predictions 2, 4, 6, 8, 10 give error variance equal to observation variance and VAF 0.
- Edge case: Constant observations make the denominator zero and return NaN; exact constant agreement returns 100 by rule.
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_4.py::test_batch_4_metrics_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_4.py::test_constant_observations_make_centered_denominators_undefined
  - tests/test_formula_fixes.py::test_vaf_is_100_times_explained_variance

#### Findings and recommended future action

- No reviewed findings.

<a id="metric-rse"></a>
### `RSE`: Residual Standard Error

- Registered method: `residual_standard_error`
- Category: core error
- Return shape: scalar
- Implemented range: [0, infinity) for positive degrees of freedom; NaN with a MetricWarning for zero or negative degrees of freedom
- Ideal value: 0 (when degrees of freedom are positive)

#### Implemented behavior

- Formula: sqrt(sum((prediction - observation)^2) / (N - p - 1))
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nansum
  - NumPy sqrt

#### Parameters

| Name | Default | Accepted types | Validation | Invalid behavior |
| --- | --- | --- | --- | --- |
| `p` | `1` | int excluding bool | Must be an integer >= 0 (bool and numpy bool are rejected). | Raises ValueError for a negative, non-integer or bool p; zero or negative degrees of freedom return NaN with a MetricWarning. |

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed and N is the surviving count.
- Zero inputs or denominators: Zero or negative degrees of freedom (N - p - 1 <= 0) return NaN with a MetricWarning; no arithmetic exception is raised. Exact agreement returns 0 by rule even then.
- Negative inputs: Negative data are accepted; a negative p raises ValueError.
- Constant series: Defined when degrees of freedom are positive; exact agreement gives zero.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Residual standard error is sqrt(RSS/(n-k)); with p predictors and an intercept, k=p+1.
- References:
  - [Residual standard deviation](https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd431.htm), NIST/SEMATECH (2012), authoritative. Supports: Defines residual standard deviation using residual sum of squares and n minus fitted coefficients.
  - [permetrics v1.4.3 RSE page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/RSE.html), permetrics maintainers (2023), authoritative. Supports: Differs: permetrics default p = N/2, this library uses p = 1.
- Known variants:
  - Some APIs define p as total fitted coefficients rather than predictors excluding intercept.

#### Characterization and tests

- Ordinary case: RSS 6 divided by N-p-1 = 1 at default p=1 gives sqrt(6).
- Edge case: For N=3, both p=2 and p=3 return NaN with a MetricWarning; p=-1, p=1.5 and p=True raise ValueError.
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_4.py::test_batch_4_metrics_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_4.py::test_residual_standard_error_degrees_of_freedom_are_unvalidated

#### Findings and recommended future action

- `consistent`
  - Evidence: For valid predictor count and same-sample fitted predictions, runtime matches sqrt(RSS/(n-p-1)).
  - Impact: Ordinary values follow the standard regression formula.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-kge"></a>
### `KGE`: Kling-Gupta Efficiency

- Registered method: `kling_gupta_efficiency`
- Category: efficiency and environmental evaluation
- Return shape: 4-tuple (score, correlation, standard-deviation ratio, mean ratio)
- Implemented range: score (-infinity, 1] when defined; undefined components are NaN
- Ideal value: (1, 1, 1, 1)

#### Implemented behavior

- Formula: 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2), alpha=std(prediction)/std(observation), beta=mean(prediction)/mean(observation)
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the ideal tuple (1, 1, 1, 1), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy corrcoef and sqrt
  - Bottleneck nanstd
  - _safe_divide

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite input pairs are removed; computed nonfinite components propagate.
- Zero inputs or denominators: Zero observed standard deviation or mean makes alpha or beta NaN through _safe_divide.
- Negative inputs: Accepted; a negative or zero observed mean can make beta negative or undefined.
- Constant series: Correlation and alpha are NaN for constant series, so the score is NaN with a MetricWarning; exact constant agreement returns (1, 1, 1, 1) by the perfect-forecast rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: The 2009 KGE uses correlation r, variability ratio alpha=sigma_s/sigma_o, and bias ratio beta=mu_s/mu_o in Euclidean distance from (1,1,1).
- References:
  - [Decomposition of the mean squared error and NSE performance criteria: Implications for improving hydrological modelling](https://doi.org/10.1016/j.jhydrol.2009.08.003), Gupta, Kling, Yilmaz, and Martinez (2009), primary. Supports: Introduces the three-component KGE construction.
  - [permetrics v1.4.3 KGE page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/KGE.html), permetrics maintainers (2023), authoritative. Supports: Same formula: permetrics KGE is the 2012 form, which is KGE2012 in this library; this KGE is the 2009 form.
- Known variants:
  - KGE2012 replaces the standard-deviation ratio with a coefficient-of-variation ratio; KGE double prime replaces the mean ratio with normalized additive bias.
  - RED is the distance term and KGE = 1 - RED; both share one private engine here.

#### Characterization and tests

- Ordinary case: For prediction [2,4,6] and observation [1,3,5], r=1, alpha=1, beta=4/3, and KGE=2/3.
- Edge case: Exact constant agreement returns the ideal tuple (1, 1, 1, 1) by rule; unequal constants return a NaN score because correlation and alpha are undefined.
- Existing tests:
  - tests/test_error_metrics.py::test_efficiency_metrics
- Characterization tests:
  - tests/audit/test_characterization_batch_5.py::test_kge_family_distinguishes_component_definitions
  - tests/audit/test_characterization_batch_5.py::test_constant_identical_series_expose_denominator_failures

#### Findings and recommended future action

- `consistent`
  - Evidence: The returned components and score match the original 2009 definition for nondegenerate data.
  - Impact: The tuple makes each diagnostic component visible.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-kge2012"></a>
### `KGE2012`: Modified Kling-Gupta Efficiency

- Registered method: `modified_kling_gupta_efficiency`
- Category: efficiency and environmental evaluation
- Return shape: 4-tuple (score, correlation, coefficient-of-variation ratio, mean ratio)
- Implemented range: score (-infinity, 1] when defined; undefined components are NaN
- Ideal value: (1, 1, 1, 1)

#### Implemented behavior

- Formula: 1 - sqrt((r-1)^2 + (gamma-1)^2 + (beta-1)^2), gamma=(std(prediction)/mean(prediction))/(std(observation)/mean(observation)), beta=mean(prediction)/mean(observation)
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the ideal tuple (1, 1, 1, 1), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy corrcoef and sqrt
  - Bottleneck nanstd

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed; computed NaN propagates.
- Zero inputs or denominators: A zero observed mean (up to rounding) makes beta and alpha NaN, so the score is NaN with a MetricWarning; no arithmetic exception is raised.
- Negative inputs: Accepted; signed means affect both gamma and beta.
- Constant series: Correlation is NaN for constant series, so the score is NaN with a MetricWarning; exact constant agreement returns (1, 1, 1, 1) by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: KGE prime retains r and beta but uses gamma=CV_s/CV_o as its variability component.
- References:
  - [Runoff conditions in the upper Danube basin under an ensemble of climate change scenarios](https://doi.org/10.1016/j.jhydrol.2012.01.011), Kling, Fuchs, and Paulin (2012), primary. Supports: Defines modified KGE with coefficient-of-variation ratio gamma.
  - [permetrics v1.4.3 KGE page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/KGE.html), permetrics maintainers (2023), authoritative. Supports: Same formula: the permetrics KGE page is the 2012 form (variability ratio of coefficients of variation).
- Known variants:
  - The implementation calls the third tuple member alpha although the source commonly denotes this CV ratio gamma.

#### Characterization and tests

- Ordinary case: The ordinary sample has r=1, gamma=3/4, beta=4/3, and score 7/12.
- Edge case: A zero observation mean returns NaN alpha, beta and score (correlation is kept when defined) with a MetricWarning instead of raising.
- Existing tests:
  - tests/test_error_metrics.py::test_efficiency_metrics
- Characterization tests:
  - tests/audit/test_characterization_batch_5.py::test_kge_family_distinguishes_component_definitions
  - tests/audit/test_characterization_batch_5.py::test_zero_observation_mean_distinguishes_ratio_and_normalized_bias_variants

#### Findings and recommended future action

- `consistent`
  - Evidence: The ordinary formula uses the published CV ratio and mean ratio.
  - Impact: It is distinct from KGE 2009 despite the local alpha variable name.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-kgedp"></a>
### `KGEdp`: Kling-Gupta Efficiency Double Prime

- Registered method: `kling_gupta_efficiency_double_prime`
- Category: efficiency and environmental evaluation
- Return shape: 4-tuple (score, correlation, standard-deviation ratio, normalized bias)
- Implemented range: score (-infinity, 1] when defined; undefined components are NaN
- Ideal value: (1, 1, 1, 0)

#### Implemented behavior

- Formula: 1 - sqrt((r-1)^2 + (alpha-1)^2 + beta_n^2), alpha=std(prediction)/std(observation), beta_n=(mean(prediction)-mean(observation))/std(observation)
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the ideal tuple (1, 1, 1, 0), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy corrcoef and sqrt
  - Bottleneck nanstd

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed.
- Zero inputs or denominators: Zero observed standard deviation makes alpha and beta_n NaN, so the score is NaN with a MetricWarning; zero observed mean alone is supported.
- Negative inputs: Accepted without a mean-ratio singularity.
- Constant series: Zero observed spread returns NaN components with a MetricWarning; exact constant agreement returns (1, 1, 1, 0) by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: KGE double prime uses r, standard-deviation ratio alpha, and normalized additive bias beta_n whose ideal is zero.
- References:
  - [SC-Earth: A Station-Based Serially Complete Earth Dataset from 1950 to 2019](https://doi.org/10.1175/JCLI-D-21-0067.1), Tang, Clark, and Papalexiou (2021), primary. Supports: Defines the 2021 KGE double-prime components, including normalized bias.
- Known variants:
  - Unlike KGE and KGE prime, beta_n is squared directly because its ideal is zero.

#### Characterization and tests

- Ordinary case: The ordinary sample gives r=alpha=1, beta_n=sqrt(3/8), and score 1-sqrt(3/8).
- Edge case: With observation mean zero but nonzero spread, the score remains defined; constant observations return NaN components with a MetricWarning.
- Existing tests:
  - tests/test_error_metrics.py::test_efficiency_metrics
- Characterization tests:
  - tests/audit/test_characterization_batch_5.py::test_kge_family_distinguishes_component_definitions
  - tests/audit/test_characterization_batch_5.py::test_zero_observation_mean_distinguishes_ratio_and_normalized_bias_variants

#### Findings and recommended future action

- `consistent`
  - Evidence: Runtime uses additive normalized bias with ideal zero, distinct from both earlier KGE variants.
  - Impact: Zero-mean observations can be evaluated when their spread is nonzero.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-de"></a>
### `DE`: Diagnostic Efficiency

- Registered method: `diagnostic_efficiency`
- Category: efficiency and environmental evaluation
- Return shape: 4-tuple (score, correlation, dynamic FDC bias, mean FDC bias)
- Implemented range: [0, infinity) score, or NaN
- Ideal value: (0, 1, 0, 0)

#### Implemented behavior

- Formula: sqrt(B_rel_mean^2 + B_area^2 + (r-1)^2), with independently descending positive-observation FDCs and trapezoidal integration of absolute residual relative bias (np.trapezoid, falling back to np.trapz on older NumPy)
- Preprocessing:
  - Shared finite-pair filtering.
  - Keep only positions with positive observations for FDC components.
  - Sort retained predictions and observations independently descending.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the ideal tuple (0, 1, 0, 0), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy corrcoef, sort, linspace, trapz

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before all calculations.
- Zero inputs or denominators: Observations of 0 or less are dropped before the FDCs are built, with a MetricWarning that gives the count (eq 3 of the paper covers perennial flow only and has no zero-flow rule); fewer than two positive observations returns NaN components except r.
- Negative inputs: Negative observations are excluded from FDC components but remain in timing correlation.
- Constant series: A constant input makes r NaN and therefore the score NaN with a MetricWarning; exact constant agreement returns (0, 1, 0, 0) by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: DE = sqrt(B_rel_mean^2 + |B_area|^2 + (r-1)^2), the unbounded Euclidean distance of constant, dynamic and timing errors; ideal 0 (Schwemmle et al. 2021 eq 1-6).
- References:
  - [Technical note: Diagnostic efficiency – specific evaluation of model performance](https://doi.org/10.5194/hess-25-2187-2021), Schwemmle, Demand, and Weiler (2021), primary. Supports: Defines DE, its FDC components, unbounded error range, and zero optimum.
- Known variants:
  - Some users report 1 - DE; this library returns DE itself.

#### Characterization and tests

- Ordinary case: The ordinary sample gives B_rel_mean=23/45, B_area=13/45, r=1, and DE sqrt((23/45)^2+(13/45)^2).
- Edge case: Only one positive observation returns (NaN, r, NaN, NaN).
- Existing tests:
  - tests/test_error_metrics.py::test_efficiency_metrics
- Characterization tests:
  - tests/audit/test_characterization_batch_5.py::test_composite_efficiencies_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_5.py::test_diagnostic_efficiency_requires_two_positive_observations
  - tests/test_formula_fixes.py::test_de_is_the_euclidean_distance_with_zero_ideal

#### Findings and recommended future action

- No reviewed findings.

<a id="metric-lme"></a>
### `LME`: Liu Model Efficiency

- Registered method: `liu_model_efficiency`
- Category: efficiency and environmental evaluation
- Return shape: 5-tuple (score, correlation, variability ratio, bias ratio, forward slope)
- Implemented range: (-infinity, 1] score, or NaN
- Ideal value: (1, 1, 1, 1, 1)

#### Implemented behavior

- Formula: 1 - sqrt((r*alpha-1)^2 + (beta-1)^2)
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the ideal tuple (1, 1, 1, 1, 1), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy corrcoef and sqrt
  - Bottleneck nanstd

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed; undefined components are NaN and infinity is never returned.
- Zero inputs or denominators: A zero observed mean (up to rounding) makes beta NaN and zero observed spread makes alpha NaN, so the score is NaN with a MetricWarning.
- Negative inputs: Accepted; signed mean ratio affects beta.
- Constant series: Correlation is NaN for constant series, so the score is NaN; exact constant agreement returns (1, 1, 1, 1, 1) by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Liu mean efficiency combines forward least-squares slope r*alpha and mean ratio beta.
- References:
  - [A rational performance criterion for hydrological model](https://doi.org/10.1016/j.jhydrol.2020.125488), Dedi Liu (2020), primary. Supports: Introduces Liu mean efficiency and its combined slope/bias formula.
- Known variants:
  - None

#### Characterization and tests

- Ordinary case: r=alpha=slope=1 and beta=4/3 give LME=2/3.
- Edge case: A nonzero prediction mean with zero observation mean makes beta and the score NaN instead of negative infinity.
- Existing tests:
  - tests/test_error_metrics.py::test_efficiency_metrics
- Characterization tests:
  - tests/audit/test_characterization_batch_5.py::test_composite_efficiencies_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_5.py::test_zero_observation_mean_distinguishes_ratio_and_normalized_bias_variants

#### Findings and recommended future action

- `consistent`
  - Evidence: Ordinary behavior matches the published combined forward-slope and bias formula.
  - Impact: Five returned values expose the calculation.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-lcef"></a>
### `LCEf`: Least-squares Combined Efficiency

- Registered method: `least_squares_combined_efficiency`
- Category: efficiency and environmental evaluation
- Return shape: 6-tuple (score, correlation, variability ratio, bias ratio, forward slope, reverse slope)
- Implemented range: (-infinity, 1] score, or NaN
- Ideal value: (1, 1, 1, 1, 1, 1)

#### Implemented behavior

- Formula: 1 - sqrt((r*alpha-1)^2 + (r/alpha-1)^2 + (beta-1)^2)
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the ideal tuple (1, 1, 1, 1, 1, 1), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy corrcoef and sqrt
  - Bottleneck nanstd

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed; computed NaN remains.
- Zero inputs or denominators: A zero observed mean (up to rounding) makes beta NaN; zero observed spread makes alpha NaN; a zero predicted spread makes the reverse slope NaN; the score is then NaN with a MetricWarning.
- Negative inputs: Accepted; signed mean ratio affects beta.
- Constant series: Correlation and both slopes are NaN for constant series; exact constant agreement returns (1, 1, 1, 1, 1, 1) by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Least-squares combined efficiency adds forward and reverse regression slope distances to mean-ratio distance.
- References:
  - [A rebalanced performance criterion for hydrological model calibration](https://doi.org/10.1016/j.jhydrol.2021.127372), Lee and Choi (2022), primary. Supports: Introduces LCE using r*alpha, r/alpha, and beta.
- Known variants:
  - The paper calls the metric LCE; this registry uses LCEf to avoid collision with its Legates metric abbreviation.

#### Characterization and tests

- Ordinary case: Both slopes equal one and beta=4/3, giving score 2/3.
- Edge case: Unequal constants return NaN score and slopes; exact constant agreement returns the ideal tuple of ones by rule.
- Existing tests:
  - tests/test_error_metrics.py::test_efficiency_metrics
- Characterization tests:
  - tests/audit/test_characterization_batch_5.py::test_composite_efficiencies_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_5.py::test_constant_identical_series_expose_denominator_failures

#### Findings and recommended future action

- `consistent`
  - Evidence: Ordinary runtime matches Lee and Choi's bidirectional-slope formula.
  - Impact: The local abbreviation differs only to disambiguate registry identities.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-wia"></a>
### `WIA`: Willmott's Index of Agreement

- Registered method: `willmotts_index_of_agreement`
- Category: efficiency and environmental evaluation
- Return shape: scalar
- Implemented range: [0, 1] for defined finite data
- Ideal value: 1

#### Implemented behavior

- Formula: 1 - sum((prediction-observation)^2) / sum((abs(prediction-mean(observation))+abs(observation-mean(observation)))^2)
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nansum

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed.
- Zero inputs or denominators: A zero potential-error denominator occurs only for exact constant agreement, which returns 1 by the perfect-forecast rule (with a MetricWarning); no arithmetic exception is raised.
- Negative inputs: Accepted without domain restriction.
- Constant series: Exact constant agreement returns 1 by rule; imperfect constants have a positive denominator and are defined.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Willmott's original d is one minus squared error divided by squared potential error about the observed mean.
- References:
  - [On the validation of models](https://doi.org/10.1080/02723646.1981.10642213), Willmott (1981), primary. Supports: Introduces the index of agreement and potential-error denominator.
  - [permetrics v1.4.3 WI page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/WI.html), permetrics maintainers (2023), authoritative. Supports: Same formula: Willmott index of agreement.
- Known variants:
  - Absolute-error modified and refined indices reduce squared-error sensitivity.

#### Characterization and tests

- Ordinary case: Squared error 3 and potential-error sum 35 give d=32/35.
- Edge case: Exact constant agreement returns the ideal 1 by the perfect-forecast rule (the formula is 0/0).
- Existing tests:
  - tests/test_error_metrics.py::test_efficiency_metrics
  - tests/test_error_metrics.py::test_metric_bounds
- Characterization tests:
  - tests/audit/test_characterization_batch_5.py::test_agreement_efficiencies_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_5.py::test_constant_identical_series_expose_denominator_failures

#### Findings and recommended future action

- `consistent`
  - Evidence: The nondegenerate formula matches the original squared index of agreement.
  - Impact: Ordinary values have the established interpretation.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-wiar"></a>
### `WIAr`: Refined Index of Agreement

- Registered method: `refined_index_of_agreement`
- Category: efficiency and environmental evaluation
- Return shape: scalar
- Implemented range: [-1, 1] for finite nondegenerate data
- Ideal value: 1

#### Implemented behavior

- Formula: A=sum(abs(prediction-observation)); B=2*sum(abs(observation-mean(observation))); if A<=B return 1-A/B, else return B/A-1
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nansum

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed. If a pair's sum or difference overflows, the result is NaN with a MetricWarning. A sum over all pairs that overflows does not: obs [1, 2, 3] with pred [1e308, 1e308, 1] gives -1.
- Zero inputs or denominators: A=B=0 occurs only for exact constant agreement, which returns 1 by the perfect-forecast rule (with a MetricWarning); no arithmetic exception is raised.
- Negative inputs: Accepted without domain restriction.
- Constant series: Exact constant agreement returns 1 by rule; imperfect constants enter the second branch and return -1.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Refined d_r returns 1-A/B when A<=B and B/A-1 when A>B, yielding range [-1,1].
- References:
  - [A refined index of model performance](https://doi.org/10.1002/joc.2419), Willmott, Robeson, and Matsuura (2012), primary. Supports: Defines the piecewise refined index and its negative second branch.
- Known variants:
  - None

#### Characterization and tests

- Ordinary case: A=3 and B=8 use the first branch and return 5/8; A=6 and B=4 return -1/3.
- Edge case: Exact constant agreement returns 1 by the perfect-forecast rule; A>B cases are negative as in the source formula.
- Existing tests:
  - tests/test_error_metrics.py::test_msd_decomposition
- Characterization tests:
  - tests/audit/test_characterization_batch_5.py::test_agreement_efficiencies_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_5.py::test_refined_index_poor_fit_branch_has_published_negative_sign
  - tests/audit/test_characterization_batch_5.py::test_constant_identical_series_expose_denominator_failures
  - tests/test_formula_fixes.py::test_wiar_poor_fit_branch_is_negative

#### Findings and recommended future action

- No reviewed findings.

<a id="metric-lce"></a>
### `LCE`: Legates Coefficient of Efficiency

- Registered method: `legates_coefficient_of_efficiency`
- Category: efficiency and environmental evaluation
- Return shape: scalar
- Implemented range: (-infinity, 1], or NaN
- Ideal value: 1

#### Implemented behavior

- Formula: 1 - sum(abs(prediction-observation)) / sum(abs(observation-mean(observation)))
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nansum
  - _safe_divide

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed. If a pair's sum or difference overflows, the result is NaN with a MetricWarning. A sum over all pairs that overflows does not: obs [1, 2, 3] with pred [1e308, 1e308, 1] gives -1e308.
- Zero inputs or denominators: Zero observed absolute-deviation denominator returns NaN with a MetricWarning, except exact agreement, which returns 1 by rule.
- Negative inputs: Accepted without domain restriction.
- Constant series: Constant observations return NaN, except exact constant agreement, which returns 1 by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: The modified coefficient E1 uses absolute residuals relative to absolute deviations from the observed mean.
- References:
  - [Evaluating the use of goodness-of-fit measures in hydrologic and hydroclimatic model validation](https://doi.org/10.1029/1998WR900018), Legates and McCabe (1999), primary. Supports: Presents the absolute-error modified coefficient of efficiency.
- Known variants:
  - Published notation is commonly E1 rather than LCE; LCE also names Lee and Choi's different least-squares metric.

#### Characterization and tests

- Ordinary case: Absolute error 3 divided by observed absolute deviation 4 gives 1/4.
- Edge case: Constant observations make the reference denominator zero and return NaN; exact constant agreement returns 1 by rule.
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_5.py::test_agreement_efficiencies_match_ordinary_hand_calculations
  - tests/audit/test_characterization_batch_5.py::test_constant_identical_series_expose_denominator_failures

#### Findings and recommended future action

- `consistent`
  - Evidence: Runtime matches the Legates-McCabe absolute-error efficiency formula.
  - Impact: It is less outlier-sensitive than squared NSE.
  - Recommended future action: None. Documented in the 0.2.0 docstring.
- `consistent`
  - Evidence: The abbreviation LCE is not the paper's standard notation and overlaps conceptually with published least-squares combined efficiency. The docstring names E1 as the literature name and says the paper by Lee and Choi uses LCE for a different metric, which is LCEf here.
  - Impact: Users are told that LCE here is not the Lee and Choi LCE.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-ksi"></a>
### `KSI`: Kolmogorov-Smirnov Test Integral

- Registered method: `ksi`
- Category: distribution and statistical comparison
- Return shape: scalar
- Implemented range: [0, infinity) raw; [0, infinity) percent when normalization is defined; NaN on zero range
- Ideal value: 0

#### Implemented behavior

- Formula: sum(abs(ECDF_observation(x_i)-ECDF_prediction(x_i)) * (x_(i+1)-x_i)) over the sorted unique pooled grid; normalized value is 100*KSI/(1.63/sqrt(N)*(max(x)-min(x)))
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Build ECDFs on filtered samples.
  - Use sorted unique pooled sample values as the integration grid.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy empirical CDF (_ecdf)
  - NumPy unique and diff
  - _safe_divide

#### Parameters

| Name | Default | Accepted types | Validation | Invalid behavior |
| --- | --- | --- | --- | --- |
| `normed` | `True` | bool or numpy.bool_ | Must be a bool or numpy bool. | Any other value raises ValueError. |

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before constructing ECDFs.
- Zero inputs or denominators: A zero pooled range makes the normalized critical area zero and returns NaN with a MetricWarning; raw KSI is zero; exact agreement returns 0 by rule.
- Negative inputs: Accepted; only pooled spacing and ranks matter.
- Constant series: Normalized output for a common constant (exact agreement) returns 0 by rule; distinct constants have positive range and finite output.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: KSI integrates absolute separation between two empirical CDFs; percent KSI divides by a Kolmogorov-Smirnov critical area.
- References:
  - [Analysis of different comparison parameters applied to solar radiation data from satellite and German radiometric stations](https://doi.org/10.1016/j.solener.2008.07.009), Espinar and coauthors (2009), primary. Supports: Introduces KSI as integrated ECDF separation and normalized critical-area percentage.
  - [A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects](https://doi.org/10.1016/j.rser.2014.07.117), Gueymard (2014), primary. Supports: Eq 12-14 define KSI. Class A indicators are in percent of the mean observation.
  - [Solar Forecast Arbiter core 1.0.1, solarforecastarbiter/metrics/deterministic.py (MIT license)](https://solarforecastarbiter-core.readthedocs.io/en/1.0.1/_modules/solarforecastarbiter/metrics/deterministic.html), Solar Forecast Arbiter (2020), authoritative. Supports: kolmogorov_smirnov_integral is the KSI implementation of the same library.
- Known variants:
  - Critical constants vary with confidence level and sample-size convention; runtime fixes 1.63 and uses only observation N.

#### Characterization and tests

- Ordinary case: On pooled grid [1,2,3,4,5,6], left-rectangle ECDF gaps integrate to raw KSI 1 and normalized KSI 100/(1.63*5/sqrt(3)).
- Edge case: Identical constants have raw area zero and return 0 when normalized by the perfect-forecast rule (with a MetricWarning); distinct constants give raw area 1 and finite normalized output; a non-bool normed raises ValueError.
- Existing tests:
  - tests/test_error_metrics.py::test_distribution_metrics
- Characterization tests:
  - tests/audit/test_characterization_batch_5.py::test_ksi_integrates_only_over_unique_sample_grid
  - tests/audit/test_characterization_batch_5.py::test_ksi_distinct_constants_and_truthy_non_boolean_normed
  - tests/audit/test_characterization_batch_5.py::test_constant_identical_series_expose_denominator_failures

#### Findings and recommended future action

- `definition-variant`
  - Evidence: Runtime uses a left-rectangle sum on the pooled discontinuity grid and fixed 1.63 critical factor. Source presentations describe the integral and commonly trapezoidal numerical evaluation. The docstring gives sum(D * dx) on the pooled grid and Ac = 1.63 / sqrt(N) * (x_max - x_min).
  - Impact: Discrete numerical values and normalization depend on grid and convention.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-phi"></a>
### `PHI`: Percentage of Histogram Intersection

- Registered method: `phi`
- Category: distribution and statistical comparison
- Return shape: scalar
- Implemented range: [0, 1]
- Ideal value: 1

#### Implemented behavior

- Formula: Sum over common pooled-range bins of min(prediction relative frequency, observation relative frequency).
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Construct equal-width common edges from pooled filtered values.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy histogram_bin_edges and histogram

#### Parameters

| Name | Default | Accepted types | Validation | Invalid behavior |
| --- | --- | --- | --- | --- |
| `n_bins` | `10` | int excluding bool, numpy integer | Must be an integer >= 1 (bool and numpy bool are rejected). | Raises ValueError. |

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before binning.
- Zero inputs or denominators: Filtered nonempty samples make both count sums positive. Fewer points than bins gives a MetricWarning.
- Negative inputs: Accepted; pooled edges span signed values.
- Constant series: Identical constants return one; separated constants can return zero depending on bins.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Histogram intersection sums the componentwise minima of two normalized histograms.
- References:
  - [Color indexing](https://doi.org/10.1007/BF00130487), Swain and Ballard (1991), primary. Supports: Introduces histogram intersection for distribution similarity.
  - [Introducing the Model Fidelity Metric (MFM) for robust and diagnostic land surface model evaluation](https://doi.org/10.5194/hess-30-2651-2026), Wu, Wei, Lu, Wei, Li, Zhang, Yuan, Liu and Dai (2026), primary. Supports: Eq 11 defines PHI as the sum over n_PHI bins of min(P_S,k, P_O,k), with range 0 (no overlap) to 1 (identical distributions).
- Known variants:
  - Some presentations multiply the normalized fraction by 100; runtime returns a fraction despite Percentage in its name.

#### Characterization and tests

- Ordinary case: Counts [3,0,0,1] versus [1,1,1,1] normalize to overlap 1/2.
- Edge case: A common constant distribution returns one; invalid bin counts raise ValueError.
- Existing tests:
  - tests/test_v5_metrics.py::test_phi_identical_and_separated_histograms
  - tests/test_v5_metrics.py::test_phi_bounds_validation_and_registry
- Characterization tests:
  - tests/audit/test_characterization_batch_6.py::test_histogram_metrics_match_hand_calculation_and_validate_bins
  - tests/audit/test_characterization_batch_6.py::test_constant_distributions_expose_metric_specific_behavior
  - tests/test_domain_warnings.py::test_phi_fewer_points_than_bins_warns_and_keeps_the_value
  - tests/test_domain_warnings.py::test_phi_enough_points_does_not_warn

#### Findings and recommended future action

- `consistent`
  - Evidence: The registered name says Percentage although runtime returns the conventional normalized fraction without multiplying by 100. The docstring says so. It also says the value depends on n_bins and that PHI values are comparable only for the same n_bins.
  - Impact: Users are told that 0.5 means 50 percent and that the bin count changes the value.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-suse"></a>
### `SUSE`: Scaled and Unscaled Shannon Entropy Difference

- Registered method: `suse`
- Category: distribution and statistical comparison
- Return shape: scalar
- Implemented range: [0, log(n_bins)]
- Ideal value: 0

#### Implemented behavior

- Formula: max(abs(H_prediction-H_observation) on common pooled edges, abs(H_prediction-H_observation) on separate per-series edges), where H=-sum(p*ln(p)).
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Discard zero-probability bins before logarithms.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy histogram_bin_edges, histogram, and log

#### Parameters

| Name | Default | Accepted types | Validation | Invalid behavior |
| --- | --- | --- | --- | --- |
| `n_bins` | `10` | int excluding bool, numpy integer | Must be an integer >= 1 (bool and numpy bool are rejected). | Raises ValueError. |

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before entropy calculation.
- Zero inputs or denominators: Nonempty count totals prevent division by zero. Fewer points than bins gives a MetricWarning.
- Negative inputs: Accepted; entropy depends on bin occupancy.
- Constant series: Each constant series has entropy zero, so even distinct constants return zero.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: SUSE is the maximum of common-range scaled and separate-range unscaled Shannon entropy differences. Wu et al. (2026) credit SUSE to Pechlivanidis, Jackson and McMillan (2010), a conference paper not checked here.
- References:
  - [Introducing the Model Fidelity Metric (MFM) for robust and diagnostic land surface model evaluation](https://doi.org/10.5194/hess-30-2651-2026), Wu, Wei, Lu, Wei, Li, Zhang, Yuan, Liu and Dai (2026), primary. Supports: Eq 7-10 define SUSE as the larger of two absolute entropy differences, H = -sum(p log p) over n_SUSE bins (default 10): scaled on a common range min(S, O) to max(S, O), unscaled with each series binned over its own range. The paper also allows normalizing each series first. The paper writes log without a base. The authors code (github.com/wuzezhen5577/Model-Fidelity-Metric, mfm.py, no license file) uses np.log, the natural log. Nothing is divided by log(n_bins).
  - [Use of an entropy-based metric in multiobjective calibration to improve model performance](https://doi.org/10.1002/2013WR014537), Pechlivanidis and coauthors (2014), primary. Supports: Full text not read. Wu et al. (2026) state that this paper combined SUSE with other metrics in multiobjective calibration.
  - [Robust informational entropy-based descriptors of flow in catchment hydrology](https://doi.org/10.1080/02626667.2014.983516), Pechlivanidis and coauthors (2016), primary. Supports: Full text not read. Wu et al. (2026) do not cite it.
  - [A Mathematical Theory of Communication](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x), Claude E. Shannon (1948), primary. Supports: Defines discrete entropy as the negative probability-weighted logarithm sum.
- Known variants:
  - Wu et al. (2026) write log without a base. Their code uses the natural log, as this library does.
  - Logarithm base and bin estimator change the numerical scale.

#### Characterization and tests

- Ordinary case: A [3,0,0,1] occupancy versus four equal occupancies gives entropy difference log(4)-(log(4)-3/4*log(3)).
- Edge case: Distinct constant series both have zero entropy and therefore return zero.
- Existing tests:
  - tests/test_v5_metrics.py::test_suse_behavior_validation_and_registry
- Characterization tests:
  - tests/audit/test_characterization_batch_6.py::test_histogram_metrics_match_hand_calculation_and_validate_bins
  - tests/audit/test_characterization_batch_6.py::test_histogram_entropy_distinguishes_common_and_separate_edges
  - tests/test_domain_warnings.py::test_suse_fewer_points_than_bins_warns_and_keeps_the_value
  - tests/test_domain_warnings.py::test_suse_enough_points_does_not_warn

#### Findings and recommended future action

- `definition-variant`
  - Evidence: Runtime uses the natural log and equal-width bins, as the authors code does. Wu et al. (2026) treat the number of bins as a sensitivity parameter, with 10 as the default. The docstring gives nats, common bins spanning all values, and separate bins over each series' own range.
  - Impact: Values are resolution- and convention-dependent.
  - Recommended future action: None. Documented in the 0.2.0 docstring.
- `consistent`
  - Evidence: There is no sample-size rule for the bins. SUSE now warns: SUSE has 5 points but 10 bins, so at least 5 bins are empty.
  - Impact: The value is unchanged. The warning flags entropies that rest on mostly empty bins.
  - Recommended future action: None. Warns since 0.2.0.

<a id="metric-over"></a>
### `OVER`: OVER Statistic

- Registered method: `over_metric`
- Category: distribution and statistical comparison
- Return shape: scalar
- Implemented range: [0, infinity) raw or normalized percent; best value 0
- Ideal value: 0

#### Implemented behavior

- Formula: Over the pooled unique grid, D=|ECDF_observation-ECDF_prediction|, Vc=1.63/sqrt(N), Dstar=D-Vc where D>Vc else 0, and raw OVER=sum(Dstar[:-1]*diff(x)). normed=True returns 100*raw/(Vc*pooled range) (Gueymard 2014 eq 15); normed=False returns the raw area (Solar Forecast Arbiter form).
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Construct paired-sample marginal ECDFs.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy empirical CDF (_ecdf)
  - NumPy unique and diff

#### Parameters

| Name | Default | Accepted types | Validation | Invalid behavior |
| --- | --- | --- | --- | --- |
| `normed` | `True` | bool or numpy.bool_ | Must be a bool or numpy bool. | Any other value raises ValueError. |

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before ECDF construction.
- Zero inputs or denominators: A zero pooled range means all values are equal, which is exact agreement, so the result is 0 by rule. The normalized path raises an undefined result for a zero critical area, which cannot occur without exact agreement.
- Negative inputs: Accepted; only ECDF ordering and spacing matter.
- Constant series: Identical constants (exact agreement) return 0 by rule. Distinct constants have one ECDF step of size 1 and return a positive area.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: OVER integrates max(abs(F_prediction-F_observation)-1.63/sqrt(N),0) over the pooled grid and, in percent, normalizes by the KS critical area Vc*(Xmax-Xmin).
- References:
  - [Analysis of different comparison parameters applied to solar radiation data from satellite and German radiometric stations](https://doi.org/10.1016/j.solener.2008.07.009), Espinar and coauthors (2009), primary. Supports: Introduced KSI and OVER with the 1.63/sqrt(N) critical value.
  - [A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects](https://doi.org/10.1016/j.rser.2014.07.117), Gueymard (2014), primary. Supports: Eq 15 defines OVER in percent as (100/Ac) times the integral of max(Dn-Dc,0), with Ac=Dc*(Xmax-Xmin) and Dc=1.63/sqrt(N).
  - [Solar Forecast Arbiter core 1.0.1, solarforecastarbiter/metrics/deterministic.py (MIT license)](https://solarforecastarbiter-core.readthedocs.io/en/1.0.1/_modules/solarforecastarbiter/metrics/deterministic.html), Solar Forecast Arbiter (2020), authoritative. Supports: over(obs, fx) returns the raw area sum(Dstar[:-1]*diff(x)) with no normalization; this is the normed=False form.
- Known variants:
  - The registry name and the old docstring called OVER an over-estimation metric. It is not: it measures where the ECDF gap exceeds the critical value, in either direction.

#### Characterization and tests

- Ordinary case: Predictions [11,12,13,14] and observations [1,2,3,4] give raw OVER 1.295 and normalized 12.2227 percent. Predictions [0,2,4] and observations [1,3,5] have every ECDF gap (1/3) below Vc=1.63/sqrt(3), so OVER is zero in both orientations.
- Edge case: Identical constants give raw 0 and normalized 0 by the perfect-forecast rule (with a MetricWarning); a non-bool normed raises ValueError.
- Existing tests:
  - tests/test_error_metrics.py::test_distribution_metrics
  - tests/test_formula_fixes.py::test_over_integrates_ecdf_gap_above_critical_value
  - tests/test_formula_fixes.py::test_over_raw_matches_solar_forecast_arbiter_reference
- Characterization tests:
  - tests/audit/test_characterization_batch_6.py::test_over_integrates_gap_above_critical_value_and_normalizes_by_critical_area
  - tests/audit/test_characterization_batch_6.py::test_over_is_zero_when_every_gap_is_below_the_critical_value
  - tests/audit/test_characterization_batch_6.py::test_constant_distributions_expose_metric_specific_behavior

#### Findings and recommended future action

- No reviewed findings.

<a id="metric-iqr"></a>
### `IQR`: Interquartile Range

- Registered method: `IQR`
- Category: distribution and statistical comparison
- Return shape: scalar
- Implemented range: [0, infinity)
- Ideal value: No fixed ideal (context-dependent)

#### Implemented behavior

- Formula: NumPy percentile(observations,75) - percentile(observations,25), using the installed default linear percentile method.
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Ignore predictions after pair filtering.
  - Apply the package edge-case rule: this metric has no fixed ideal, so no perfect-forecast value applies; an undefined result returns NaN with a MetricWarning; infinity is never returned.
- Dependencies:
  - NumPy percentile

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed, including their paired finite observations.
- Zero inputs or denominators: No division; all-zero observations return zero.
- Negative inputs: Accepted.
- Constant series: Returns zero.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: IQR is the 75th percentile minus the 25th percentile.
- References:
  - [numpy.percentile documentation](https://numpy.org/doc/stable/reference/generated/numpy.percentile.html), NumPy developers (2026), authoritative. Supports: Defines percentile calculation and the default linear method used by runtime.
- Known variants:
  - Sample quantile interpolation methods differ for finite samples.

#### Characterization and tests

- Ordinary case: Observations [1,2,3,4] have linearly interpolated quartiles 1.75 and 3.25, hence IQR 1.5.
- Edge case: Constant observations return zero.
- Existing tests:
  - tests/test_error_metrics.py::test_distribution_metrics
- Characterization tests:
  - tests/audit/test_characterization_batch_6.py::test_distribution_summary_and_moments_match_hand_calculations
  - tests/audit/test_characterization_batch_6.py::test_constant_distributions_expose_metric_specific_behavior

#### Findings and recommended future action

- `definition-variant`
  - Evidence: Runtime inherits NumPy's installed default quantile interpolation, one of multiple accepted sample-quantile conventions. The docstring says linear interpolation between ranks and that other interpolation methods give different values for small samples.
  - Impact: Small-sample IQR can vary across conventions or dependency-era defaults.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-std"></a>
### `STD`: Standard Deviation

- Registered method: `STD`
- Category: distribution and statistical comparison
- Return shape: scalar
- Implemented range: [0, infinity)
- Ideal value: No fixed ideal (context-dependent)

#### Implemented behavior

- Formula: Population standard deviation of filtered observations with divisor N (ddof=0).
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Ignore predictions after pair filtering.
  - Apply the package edge-case rule: this metric has no fixed ideal, so no perfect-forecast value applies; an undefined result returns NaN with a MetricWarning; infinity is never returned.
- Dependencies:
  - Bottleneck nanstd, or NumPy nanstd fallback

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before calculation.
- Zero inputs or denominators: A one-element or all-zero observation series returns zero.
- Negative inputs: Accepted.
- Constant series: Returns zero.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Standard deviation is the square root of the mean squared deviation; population and sample divisor conventions differ.
- References:
  - [numpy.std documentation](https://numpy.org/doc/stable/reference/generated/numpy.std.html), NumPy developers (2026), authoritative. Supports: Defines the ddof=0 population normalization used by the compatible implementation.
- Known variants:
  - Sample standard deviation uses N-1 rather than runtime's population divisor N.

#### Characterization and tests

- Ordinary case: Observations [1,2,3,4] have population variance 5/4 and STD sqrt(5/4).
- Edge case: Constant observations return zero.
- Existing tests:
  - tests/test_error_metrics.py::test_distribution_metrics
- Characterization tests:
  - tests/audit/test_characterization_batch_6.py::test_distribution_summary_and_moments_match_hand_calculations
  - tests/audit/test_characterization_batch_6.py::test_constant_distributions_expose_metric_specific_behavior

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring says the formula is sqrt(mean((obs - mean(obs))^2)), the population form with divisor N. It says the metric ignores prediction values but drops observations whose paired prediction is NaN or infinite.
  - Impact: The sample form with divisor N - 1 gives a larger value. The docstring says so.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-mbf"></a>
### `MBF`: Mean Bias Factor

- Registered method: `mean_bias_factor`
- Category: bias
- Return shape: scalar
- Implemented range: (0, infinity), or NaN
- Ideal value: 1

#### Implemented behavior

- Formula: mean(predictions)/mean(observations), after requiring both means strictly positive.
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Compute arithmetic means on filtered pairs.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before means.
- Zero inputs or denominators: A nonpositive mean (zero up to rounding included) returns NaN with a MetricWarning instead of raising ValueError.
- Negative inputs: Individual negatives are accepted only when both final means remain positive; otherwise the result is NaN.
- Constant series: Positive constants return their ratio; zero or negative constants return NaN with a MetricWarning, except exact agreement, which returns 1 by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Mean bias factor is a ratio of modeled and observed arithmetic means, with unity indicating equal means; orientation varies by source.
- References:
  - [Assessing precipitation event characteristics throughout North Carolina derived from GPM IMERG data products](https://doi.org/10.3389/frwa.2024.1296586), Bartuska and Beighley (2024), primary. Supports: Defines the reciprocal observation/prediction MBF orientation, demonstrating that orientation must be explicit.
  - [Air quality model performance evaluation](https://doi.org/10.1007/s00703-003-0070-7), Chang and Hanna (2004), primary. Supports: Eq 10 defines the mean bias factor as a ratio of means.
- Known variants:
  - Runtime uses prediction/observation, the reciprocal of the cited precipitation convention.
  - Runtime deliberately restricts both means to positive values.

#### Characterization and tests

- Ordinary case: Prediction mean 3 divided by observation mean 1.5 gives MBF 2; reciprocal twofold underprediction gives MBF 1/2.
- Edge case: Both-negative means (-1.5 and -3) return NaN with a MetricWarning, although their raw mean ratio is 1/2.
- Existing tests:
  - tests/test_v5_metrics.py::test_mean_bias_factors_match_hand_calculation
  - tests/test_v5_metrics.py::test_mean_bias_factors_require_positive_means
- Characterization tests:
  - tests/audit/test_characterization_batch_6.py::test_bias_factors_distinguish_positive_domain_from_unrestricted_ratio
  - tests/audit/test_characterization_batch_6.py::test_bias_factors_pin_reciprocal_underprediction_and_same_sign_negative_means

#### Findings and recommended future action

- `definition-variant`
  - Evidence: Runtime computes prediction mean divided by observation mean; the cited MBF source uses the reciprocal orientation. The docstring gives the ratio of means, says the cited precipitation paper uses the reciprocal, and says the result is NaN when either mean is 0 or negative.
  - Impact: Over- and underprediction interpretation reverses across otherwise recognizable MBF definitions.
  - Recommended future action: None. Both forms are documented in the 0.2.0 docstring.

<a id="metric-nmbf"></a>
### `NMBF`: Normalized Mean Bias Factor

- Registered method: `nmbf`
- Category: bias
- Return shape: scalar
- Implemented range: (-infinity, infinity), or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: M = mean(predictions), O = mean(observations): |M|/|O| - 1 if |M| >= |O| and M*O > 0; 1 - |O|/|M| if |M| < |O| and M*O > 0; NaN if M*O < 0 (Gustafson and Yu 2012 eq 4)
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Compute arithmetic means on filtered pairs.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nanmean
  - ErrorMetrics._nmbf_value

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before means.
- Zero inputs or denominators: A zero divisor mean (up to rounding) returns NaN with a MetricWarning, except exact all-zero agreement, which returns 0 by rule.
- Negative inputs: Same-sign negative means are accepted through absolute values; means with different signs return NaN with a MetricWarning.
- Constant series: Defined for nonzero same-sign constants; exact agreement returns 0 by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Gustafson and Yu NMBF is piecewise symmetric with ideal zero: |M|/|O| - 1 for overprediction and 1 - |O|/|M| for underprediction, for means of the same sign.
- References:
  - [New unbiased symmetric metrics for evaluation of air quality models](https://doi.org/10.1002/asl.125), Yu and coauthors (2006), primary. Supports: Defines the piecewise symmetric NMBF and its zero ideal.
  - [Generalized approach for using unbiased symmetric metrics with negative values](https://doi.org/10.1002/asl.393), Gustafson and Yu (2012), primary. Supports: Extends the original positive-domain metric to same-sign negative means and excludes opposite signs.
- Known variants:
  - Yu et al. 2006 eq 3 is the positive-mean case.

#### Characterization and tests

- Ordinary case: Prediction mean 5 and observation mean 1 give 4; mean 1 and 5 give -4; means -5 and -1 give 4.
- Edge case: Means 1 and -5 return NaN with a MetricWarning; a zero divisor mean returns NaN with a MetricWarning.
- Existing tests:
  - tests/test_v2_robustness.py::test_duplicate_abbreviations_use_documented_scalar_methods
  - tests/test_v2_robustness.py::test_zero_denominator_metrics_return_nan
- Characterization tests:
  - tests/audit/test_characterization_batch_6.py::test_bias_factors_distinguish_positive_domain_from_unrestricted_ratio
  - tests/audit/test_characterization_batch_6.py::test_bias_factors_pin_reciprocal_underprediction_and_same_sign_negative_means
  - tests/test_formula_fixes.py::test_nmbf_follows_gustafson_and_yu_eq4
  - tests/test_formula_fixes.py::test_nmbf_is_undefined_for_means_with_different_signs
  - tests/test_formula_fixes.py::test_nmbf_is_undefined_when_the_divisor_mean_is_zero

#### Findings and recommended future action

- `duplicate-or-overlap`
  - Evidence: For positive means NMBF is MBF - 1 when MBF >= 1 and 1 - 1/MBF otherwise. The NMBF docstring gives the formula, the sign rule and the NaN domain. It calls NMBF a symmetric bias factor but does not name MBF.
  - Impact: NMBF and MBF carry related information with different symmetry and domain handling.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-cpi"></a>
### `CPI`: Combined Performance Index

- Registered method: `cpi`
- Category: efficiency and environmental evaluation
- Return shape: scalar
- Implemented range: [0, infinity) for finite ordinary inputs
- Ideal value: 0

#### Implemented behavior

- Formula: (KSI(normed=False)+OVER(normed=False)+2*RMSE)/4, with OVER the Gueymard 2014 eq 15 statistic (gap above 1.63/sqrt(N)) in raw data units.
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Evaluate KSI and OVER on the pooled empirical-CDF grid.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - ksi(normed=False)
  - over_metric(normed=False)
  - root_mean_squared_error

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed first.
- Zero inputs or denominators: Unnormalized dependencies avoid their normalization denominators; all-zero identical series return zero.
- Negative inputs: Accepted, but the component sum is scale- and unit-dependent.
- Constant series: Identical constants return zero.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Gueymard 2014 eq 16: CPI=(KSI+OVER+2 RMSE)/4 where all values are expressed in percent. Solar Forecast Arbiter core 1.0.1 uses the raw-unit form.
- References:
  - [A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects](https://doi.org/10.1016/j.rser.2014.07.117), Gueymard (2014), primary. Supports: Eq 16 defines CPI=(KSI+OVER+2 RMSE)/4 with all values in percent.
  - [Site-Adaptation of Modeled Solar Radiation Data: The SiteAdapt Procedure](https://doi.org/10.3390/rs12132127), Fernández-Peruchena and coauthors (2020), primary. Supports: Defines CPI=(KSI+OVER+2 relRMSD)/4 with normalized components. Unverified: the title was corrected from Crossref and this claim was not re-checked against the paper.
  - [Solar Forecast Arbiter core 1.0.1, solarforecastarbiter/metrics/deterministic.py (MIT license)](https://solarforecastarbiter-core.readthedocs.io/en/1.0.1/_modules/solarforecastarbiter/metrics/deterministic.html), Solar Forecast Arbiter (2020), authoritative. Supports: combined_performance_index returns (ksi_raw+over_raw+2*rmse)/4.
- Known variants:
  - Runtime uses the Solar Forecast Arbiter raw-unit form (raw KSI, raw OVER, RMSE in data units), not the all-percent Gueymard eq 16 form.

#### Characterization and tests

- Ordinary case: Stubbed KSI=2, OVER=4, RMSE=3 yields CPI=(2+4+6)/4=3 and proves both distribution components receive normed=False. Predictions [11,12,13,14] and observations [1,2,3,4] give KSI raw 10.0, OVER raw 1.295, RMSE 10.0 and CPI 7.82375 (was 7.5 when OVER was 0).
- Edge case: Identical all-zero and identical nonzero constant series yield zero because all three unnormalized dependencies are zero.
- Existing tests:
  - tests/test_formula_fixes.py::test_cpi_includes_the_over_area
- Characterization tests:
  - tests/audit/test_characterization_batch_7.py::test_cpi_is_unscaled_average_of_ksi_over_and_double_rmse
  - tests/audit/test_characterization_batch_7.py::test_reviewed_edge_behaviors_are_executable

#### Findings and recommended future action

- `definition-variant`
  - Evidence: Gueymard 2014 eq 16 expresses KSI, OVER and RMSE in percent; runtime requests raw KSI and raw OVER and uses raw RMSE (Solar Forecast Arbiter form).
  - Impact: Runtime CPI has data units and is not comparable to the all-percent index.
  - Recommended future action: Document the raw-unit variant (done in the docstring). Any change to the percent form needs separate approval.

<a id="metric-red"></a>
### `RED`: Relative Euclidean Distance

- Registered method: `red`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: [0, infinity) or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: sqrt(((mean(pred)-mean(obs))/mean(obs))^2 + ((std(pred)-std(obs))/std(obs))^2 + (r-1)^2), with r the Pearson correlation and std the population standard deviation. Equals 1 - KGE.
- Preprocessing:
  - Drop nonfinite pairs.
  - Compute through the private KGE engine _kge_distance.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - _kge_distance (shared with KGE)
  - NumPy corrcoef and sqrt
  - _safe_divide
  - _over_obs_mean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite input pairs are removed.
- Zero inputs or denominators: A zero observation mean or a zero observation standard deviation gives NaN with a MetricWarning. Points with obs = 0 are kept. Exact agreement returns 0 by rule.
- Negative inputs: Accepted. The squared terms do not depend on the sign of the observation mean.
- Constant series: A constant observation series or a constant prediction series gives NaN with a MetricWarning; equal constants (exact agreement) return 0 by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Wu, Liu and Betts (2012) and Liu, Liu and Endo (2013) define the relative Euclidean distance D from the relative mean difference, the relative standard deviation difference and the correlation discrepancy, both relative terms divided by the observation. D is 0 for perfect agreement. Solar Forecast Arbiter implements it with population standard deviation. It equals 1 - KGE (2009 form).
- References:
  - [Observationally based evaluation of NWP reanalyses in modeling cloud properties over the Southern Great Plains](https://doi.org/10.1029/2011JD016971), Wu, Liu and Betts (2012), primary. Supports: Names the relative Euclidean distance metric. Crossref verified; full text not read.
  - [Evaluation of Surface Flux Parameterizations with Long-Term ARM Observations](https://doi.org/10.1175/MWR-D-12-00095.1), Liu, Liu and Endo (2013), primary. Supports: Subsection on the relative Euclidean distance gives the equation with x the model and y the observation, both relative terms divided by the observation, and D equal to 0 for perfect agreement.
  - [Solar Forecast Arbiter metric documentation](https://forecastarbiter.epri.com/metrics/), Electric Power Research Institute (2026), authoritative. Supports: Defines RED from mean bias, spread difference, and correlation components.
  - [Solar Forecast Arbiter core 1.0.1, solarforecastarbiter/metrics/deterministic.py, relative_euclidean_distance (MIT license)](https://solarforecastarbiter-core.readthedocs.io/en/1.0.1/_modules/solarforecastarbiter/metrics/deterministic.html), Solar Forecast Arbiter (2020), authoritative. Supports: Computes the three-term distance with population standard deviation and sets the mean term to 0 when both means are 0.
- Known variants:
  - Solar Forecast Arbiter sets the mean term to 0 when both means are 0 (obs [-2, 2], pred [3, -3] gives 2.0616). This library returns NaN with a MetricWarning, as KGE does, because 0/0 is undefined.
  - RED = 1 - KGE (2009 form); both share one private engine here.

#### Characterization and tests

- Ordinary case: [2,6] versus [1,3] has mean term 1, spread term 1 and r = 1, so RED is sqrt(2) = 1.4142 (it was 1.0).
- Edge case: Obs [0, 1] with pred [1, 2] keeps the zero observation and gives 2.0. Obs [-2, 2] with pred [3, -3] has observation mean 0 and gives NaN with a MetricWarning.
- Existing tests:
  - tests/test_formula_fixes.py::test_red_is_the_relative_euclidean_distance
  - tests/test_formula_fixes.py::test_red_keeps_zero_observations_and_matches_the_sfa_docstring_example
  - tests/test_formula_fixes.py::test_red_is_nan_when_the_observation_mean_is_zero
  - tests/test_formula_fixes.py::test_red_equals_one_minus_kge
  - tests/test_formula_fixes.py::test_red_matches_an_independent_numpy_reference
- Characterization tests:
  - tests/audit/test_characterization_batch_7.py::test_bias_distance_overlap_and_percentage_metrics_match_hand_calculations
  - tests/audit/test_characterization_batch_7.py::test_red_is_the_relative_euclidean_distance_and_keeps_zero_observations

#### Findings and recommended future action

- `consistent`
  - Evidence: The runtime formula matches the published relative Euclidean distance and equals 1 - KGE.
  - Impact: RED and KGE share one engine and differ only by 1 minus.
  - Recommended future action: None.

<a id="metric-fom"></a>
### `FoM`: Figure of Merit

- Registered method: `figure_of_merit`
- Category: distribution and statistical comparison
- Return shape: scalar
- Implemented range: nominally [0, 100] for nonnegative inputs; otherwise unbounded or NaN
- Ideal value: 100

#### Implemented behavior

- Formula: 100*sum(min(observation,prediction))/sum(max(observation,prediction)).
- Preprocessing:
  - Drop nonfinite pairs.
  - Compute elementwise overlap, false-negative, and false-positive areas.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 100, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy minimum and maximum
  - Bottleneck nansum
  - _safe_divide

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed first. If a pair's sum or difference overflows, the result is NaN with a MetricWarning. A sum over all pairs that overflows does not: obs [1, 2, 3] with pred [1e308, 1e308, 1] gives 2e-306.
- Zero inputs or denominators: All-zero inputs have a zero union and return NaN with a MetricWarning formula result, but exact all-zero agreement returns 100 by rule.
- Negative inputs: Accepted with a MetricWarning, but violate the area interpretation and can leave the nominal range.
- Constant series: Positive constants return the smaller/larger ratio times 100.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: For nonnegative spatial fields, figure of merit in space is intersection area divided by union area, commonly expressed as a percentage.
- References:
  - [User-Oriented Two-Dimensional Measure of Effectiveness for the Evaluation of Transport and Dispersion Models](https://doi.org/10.1175/1520-0450(2004)043<0058:UTMOEF>2.0.CO;2), Warner and coauthors (2004), primary. Supports: Defines intersection-over-union Figure of Merit in Space and discusses concentration-weighted generalization.
- Known variants:
  - Binary-set overlap and continuous nonnegative min/max overlap are distinct variants.

#### Characterization and tests

- Ordinary case: [1,1,4] versus [1,3,2] has min sum 4 and max sum 8, giving 50 percent.
- Edge case: All-zero fields (exact agreement) return 100 by the perfect-forecast rule; signed constants [-3,-3] versus [-3,-2] return 120, outside the nominal range.
- Existing tests:
  - tests/test_error_metrics.py::test_additional_metrics
- Characterization tests:
  - tests/audit/test_characterization_batch_7.py::test_bias_distance_overlap_and_percentage_metrics_match_hand_calculations
  - tests/audit/test_characterization_batch_7.py::test_reviewed_edge_behaviors_are_executable
  - tests/test_domain_warnings.py::test_negative_values_warn_and_keep_the_value
  - tests/test_domain_warnings.py::test_non_negative_values_do_not_warn

#### Findings and recommended future action

- `consistent`
  - Evidence: Negative values are accepted. FoM now warns: FoM got negative values. FoM is meant for values of 0 or more, where it lies in [0, 100].
  - Impact: The value is unchanged. The warning flags values that can leave [0, 100].
  - Recommended future action: None. Warns since 0.2.0.

<a id="metric-msddecomposition"></a>
### `MSDdecomposition`: MSD Decomposition

- Registered method: `msd_decomposition`
- Category: diagnostic and decomposition
- Return shape: 4-tuple (MSD, SB, NU, LC)
- Implemented range: four nominally nonnegative scalars; components may be NaN
- Ideal value: (0, 0, 0, 0)

#### Implemented behavior

- Formula: MSD=mean(error^2); SB=mean(error)^2; NU=(1-slope(observation on prediction))^2*variance(prediction); LC=(1-R2)*variance(observation).
- Preprocessing:
  - Drop nonfinite pairs.
  - Fit observation as a linear function of prediction with intercept.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the ideal tuple (0, 0, 0, 0), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - msd
  - sb
  - nu
  - lc
  - linear_regression

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed first.
- Zero inputs or denominators: Perfect all-zero series return (0, 0, 0, 0) by the perfect-forecast rule; the formula's regression-derived components are NaN there.
- Negative inputs: Accepted.
- Constant series: Constant predictions make slope and R2 undefined, so NU and LC are NaN with a MetricWarning; exact constant agreement returns (0, 0, 0, 0) by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Gauch and coauthors decompose mean squared deviation into squared bias, nonunity slope, and lack-of-correlation components that add to MSD.
- References:
  - [Model evaluation by comparison of model-based predictions and measured values](https://doi.org/10.2134/agronj2003.1442), Gauch, Hwang, and Fick (2003), primary. Supports: Defines the three-component MSD decomposition and additivity.
- Known variants:
  - Regression orientation and component labels must be explicit; runtime regresses observation on prediction.

#### Characterization and tests

- Ordinary case: [1,3,5] versus [2,3,4] returns (2/3,0,2/3,0), in the documented tuple order and with additive components.
- Edge case: Constant predictions [2,2,2] against varying observations leave NU and LC NaN (MetricWarning) while MSD and SB stay finite.
- Existing tests:
  - tests/test_error_metrics.py::test_msd_decomposition
- Characterization tests:
  - tests/audit/test_characterization_batch_7.py::test_msd_decomposition_returns_runtime_components_in_documented_tuple_order
  - tests/audit/test_characterization_batch_7.py::test_reviewed_edge_behaviors_are_executable

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring gives the returned tuple in order, (MSD, SB, NU, LC). It states that b is the slope of the regression of obs on pred.
  - Impact: Callers can read the component order and the regression orientation from the docstring.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-ss"></a>
### `SS`: Skill Score vs Climatology

- Registered method: `skill_score_against_climatology`
- Category: efficiency and environmental evaluation
- Return shape: scalar
- Implemented range: (-infinity, 1] or NaN
- Ideal value: 1

#### Implemented behavior

- Formula: 1-sum((prediction-observation)^2)/sum((observation-mean(observation))^2).
- Preprocessing:
  - Drop nonfinite pairs.
  - Construct in-sample observation-mean climatology.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nanmean and nansum
  - _safe_divide

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before climatology.
- Zero inputs or denominators: Constant observations give zero climatology error and return NaN with a MetricWarning, except exact agreement, which returns 1 by rule.
- Negative inputs: Accepted.
- Constant series: Constant observations make the score undefined (NaN), except exact constant agreement, which returns 1 by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: A skill score compares forecast score to a reference score as 1-score_forecast/score_reference; with squared error and mean climatology this equals Nash-Sutcliffe efficiency.
- References:
  - [River flow forecasting through conceptual models part I — A discussion of principles](https://doi.org/10.1016/0022-1694(70)90255-6), Nash and Sutcliffe (1970), primary. Supports: Defines the same squared-error ratio against deviations from the observed mean.
- Known variants:
  - Forecast skill scores may use out-of-sample or seasonal climatology and other proper scores.

#### Characterization and tests

- Ordinary case: [1,2,6] versus [1,3,5] has squared error 2 and climatology squared error 8, giving 0.75.
- Edge case: A constant observation series has a zero climatology denominator and returns NaN; exact constant agreement returns 1 by rule.
- Existing tests:
  - tests/test_error_metrics.py::test_additional_metrics
- Characterization tests:
  - tests/audit/test_characterization_batch_7.py::test_skill_score_uses_observation_mean_climatology_and_squared_error

#### Findings and recommended future action

- No reviewed findings.

<a id="metric-ad"></a>
### `AD`: Anderson-Darling Distance

- Registered method: `anderson_darling_distance`
- Category: distribution and statistical comparison
- Return shape: scalar
- Implemented range: [0, infinity); best value 0
- Ideal value: 0

#### Implemented behavior

- Formula: Scholz and Stephens 1987 eq 7 (A2akN, midrank ECDF) with k=2 samples (observations, predictions): (N-1)/N * sum_i (1/n_i) * sum_j (l_j/N)*(N*M_ij-n_i*B_j)^2/(B_j*(N-B_j)-N*l_j/4), over the distinct pooled values z*_j, with l_j the pooled count equal to z*_j, B_j the pooled count below z*_j plus l_j/2, and M_ij the sample-i count below z*_j plus half the count equal to z*_j. The unstandardized rank statistic; scipy.stats.anderson_ksamp reports the standardized T=(A2-(k-1))/sigma_N.
- Preprocessing:
  - Drop nonfinite pairs.
  - Sort the pooled values and compute the midrank statistic with NumPy (private engine _ad_ksamp, which also gives the eq 6 right-continuous version).
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy sort, unique, and searchsorted

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed first.
- Zero inputs or denominators: No stabilizer. The denominator B_j*(N-B_j)-N*l_j/4 is positive whenever the pooled values are not all equal. If all pooled values are equal the statistic is undefined (NaN with a MetricWarning), except exact agreement, which returns 0 by rule.
- Negative inputs: Accepted as ordered sample values.
- Constant series: Identical constants (exact agreement) return 0 by rule. Separated constants give a finite value (3.0 for two points each).
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: The k-sample Anderson-Darling statistic A2akN (eq 7) is a rank-based sum over the distinct pooled values of squared differences between each sample midrank ECDF and the pooled one, weighted by the pooled variance term and scaled by sample size.
- References:
  - [K-Sample Anderson-Darling Tests](https://doi.org/10.1080/01621459.1987.10478517), Scholz and Stephens (1987), primary. Supports: Eq 6 defines A2kN (right-continuous ECDF) and eq 7 defines A2akN (midrank ECDF); Table 4 gives 8.3559 and 8.3926 for four samples of eight.
  - [scipy.stats.anderson_ksamp (SciPy, BSD-3-Clause), _anderson_ksamp_midrank and _anderson_ksamp_right in scipy/stats/_morestats.py](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.anderson_ksamp.html), SciPy developers (2026), authoritative. Supports: Reference computing form of eq 6 and eq 7; midrank=True is the default; reports the standardized T.
- Known variants:
  - scipy.stats.anderson_ksamp reports the standardized T=(A2-(k-1))/sigma_N, which can be negative; runtime returns A2 itself.
  - Eq 6 (A2kN, right-continuous ECDF) differs from eq 7 only when values tie; runtime uses eq 7.
  - The registry name keeps the word Distance, but the value is a rank statistic comparing two distributions, not the pairs.

#### Characterization and tests

- Ordinary case: [0,1,3] versus [0,2,4] returns 0.2638204707170224 in either argument order. Four samples of eight (Scholz and Stephens Table 4) give 8.3926 (eq 7) and 8.3559 (eq 6).
- Edge case: Swapping prediction and observation gives the same value. Separated constants [1,1] versus [0,0] return 3.0. Identical samples return 0. Constant equal series return 0 by the perfect-forecast rule (with a MetricWarning, since the formula alone is NaN).
- Existing tests:
  - tests/test_error_metrics.py::test_distribution_metrics
  - tests/test_formula_fixes.py::test_ad_ksamp_reproduces_scholz_stephens_table_4
  - tests/test_formula_fixes.py::test_ad_matches_scipy_midrank_for_two_samples
  - tests/test_formula_fixes.py::test_ad_identical_samples_give_zero
- Characterization tests:
  - tests/audit/test_characterization_batch_7.py::test_ad_is_the_symmetric_two_sample_rank_statistic
  - tests/audit/test_characterization_batch_7.py::test_reviewed_edge_behaviors_are_executable

#### Findings and recommended future action

- No reviewed findings.

<a id="metric-kld"></a>
### `KLD`: Kullback-Leibler Divergence

- Registered method: `kullback_leibler_divergence`
- Category: distribution and statistical comparison
- Return shape: scalar
- Implemented range: [0, infinity) in the probability domain; NaN (never infinity) when a vector sums to zero or observation mass sits where prediction mass is zero
- Ideal value: 0

#### Implemented behavior

- Formula: sum(rel_entr(abs(observation)/sum(abs(observation)), abs(prediction)/sum(abs(prediction)))).
- Preprocessing:
  - Drop nonfinite pairs.
  - Take absolute element magnitudes and independently normalize each vector to unit sum.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - SciPy special.rel_entr
  - Bottleneck nansum

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Input nonfinite pairs are removed; a zero total in either vector returns NaN with a MetricWarning.
- Zero inputs or denominators: Positive observation mass where prediction mass is zero gives an infinite value, which is returned as NaN with a MetricWarning; an all-zero vector returns NaN, except exact all-zero agreement, which returns 0 by rule.
- Negative inputs: Signs are discarded before normalization, with a MetricWarning.
- Constant series: Nonzero constants normalize uniformly and return zero even when magnitudes differ.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Relative entropy D(P||Q)=sum P log(P/Q) is directional and defined for probability distributions, with infinite divergence where P has mass and Q has none.
- References:
  - [On information and sufficiency](https://doi.org/10.1214/aoms/1177729694), Kullback and Leibler (1951), primary. Supports: Introduces the directional information divergence.
  - [scipy.special.rel_entr documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.rel_entr.html), SciPy developers (2026), authoritative. Supports: Defines elementwise x*log(x/y) and boundary behavior used by runtime.
  - [permetrics v1.4.3 KLD page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/KLD.html), permetrics maintainers (2023), authoritative. Supports: Differs: permetrics uses raw arrays and log base 2; this library normalizes each vector and uses the natural log.
- Known variants:
  - Raw samples normally require density estimation or binning before KLD; runtime treats array positions as categories and discards signs.

#### Characterization and tests

- Ordinary case: Absolute prediction [1,3] and observation [2,2] normalize to Q=[.25,.75], P=[.5,.5], giving .5 ln 2 + .5 ln(2/3).
- Edge case: Observation mass aligned with zero prediction mass returns NaN rather than +infinity; an all-zero vector returns NaN rather than 0, except exact all-zero agreement (0 by rule).
- Existing tests:
  - tests/test_error_metrics.py::test_distribution_metrics
- Characterization tests:
  - tests/audit/test_characterization_batch_7.py::test_kld_normalizes_absolute_magnitudes_and_orders_observations_first
  - tests/audit/test_characterization_batch_7.py::test_reviewed_edge_behaviors_are_executable
  - tests/test_domain_warnings.py::test_negative_values_warn_and_keep_the_value
  - tests/test_domain_warnings.py::test_non_negative_values_do_not_warn

#### Findings and recommended future action

- `consistent`
  - Evidence: Signs are discarded by the absolute-value conversion. KLD now warns: KLD got negative values. KLD uses their absolute values, so the signs are lost.
  - Impact: The value is unchanged. The warning shows that sign information was dropped.
  - Recommended future action: None. Warns since 0.2.0.

<a id="metric-mpe"></a>
### `MPE`: Mean Percentage Error

- Registered method: `mean_percentage_error`
- Category: percentage error
- Return shape: scalar
- Implemented range: unbounded signed percentage or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: 100*mean((prediction-observation)/observation) over nonzero observations.
- Preprocessing:
  - Drop nonfinite pairs.
  - Replace exactly zero observations with NaN and omit those ratios.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy where
  - Bottleneck nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed and zero-observation ratios omitted.
- Zero inputs or denominators: Zero observations are omitted with a MetricWarning when some but not all are zero; all-zero observations return NaN with a MetricWarning, except exact all-zero agreement, which returns 0 by rule.
- Negative inputs: Accepted; denominator sign affects error direction.
- Constant series: Returns the constant relative bias percentage when observation is nonzero.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Mean percentage error averages signed forecast error divided by actual value and is undefined when an actual value is zero.
- References:
  - [Another look at measures of forecast accuracy](https://doi.org/10.1016/j.ijforecast.2006.03.001), Hyndman and Koehler (2006), primary. Supports: Reviews percentage-error measures and their degeneracy at zero actual values.
  - [permetrics v1.4.3 MPE page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/MPE.html), permetrics maintainers (2023), authoritative. Supports: Differs in sign: permetrics uses obs - pred, this library uses pred - obs.
- Known variants:
  - Libraries may raise, return infinity, add an epsilon, or omit zero actuals; runtime omits them.

#### Characterization and tests

- Ordinary case: Two 100-percent overpredictions average to MPE 100.
- Edge case: For [100,4,1] versus [0,2,2], the zero-observation pair is omitted and (+100%-50%)/2=25%; all-zero observations return NaN.
- Existing tests:
  - tests/test_error_metrics.py::test_percentage_metrics
- Characterization tests:
  - tests/audit/test_characterization_batch_7.py::test_bias_distance_overlap_and_percentage_metrics_match_hand_calculations
  - tests/audit/test_characterization_batch_7.py::test_zero_observations_are_omitted_from_mpe_and_mape
  - tests/test_domain_warnings.py::test_skipped_zero_observations_warn_and_keep_the_value
  - tests/test_domain_warnings.py::test_all_zero_observations_keep_the_single_nan_warning

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring gives the formula over the pairs with obs != 0. It says pairs with obs = 0 are dropped and the result is NaN when every observation is 0.
  - Impact: Large errors at zero observations do not count. The docstring says those pairs are dropped.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-mape"></a>
### `MAPE`: Mean Absolute Percentage Error

- Registered method: `mean_absolute_percentage_error`
- Category: percentage error
- Return shape: scalar
- Implemented range: [0, infinity) percentage or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: 100*mean(abs((prediction-observation)/observation)) over nonzero observations.
- Preprocessing:
  - Drop nonfinite pairs.
  - Replace exactly zero observations with NaN and omit those ratios.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy where and abs
  - Bottleneck nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed and zero-observation ratios omitted.
- Zero inputs or denominators: Zero observations are omitted with a MetricWarning when some but not all are zero; all-zero observations return NaN with a MetricWarning, except exact all-zero agreement, which returns 0 by rule.
- Negative inputs: Accepted; absolute value makes each contribution nonnegative but negative actuals retain magnitude scaling.
- Constant series: Returns the absolute constant relative error percentage when observation is nonzero.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: MAPE is the arithmetic mean of absolute errors divided by actual values, usually multiplied by 100; it is undefined for zero actuals and asymmetric under over/underforecasting.
- References:
  - [Another look at measures of forecast accuracy](https://doi.org/10.1016/j.ijforecast.2006.03.001), Hyndman and Koehler (2006), primary. Supports: Reviews MAPE, its zero-value undefinedness, and asymmetry limitations.
  - [permetrics v1.4.3 MAPE page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/MAPE.html), permetrics maintainers (2023), authoritative. Supports: Same formula; this library follows the docs page and reports percent (x100).
- Known variants:
  - Zero actuals may be rejected, omitted, epsilon-clipped, or handled by symmetric alternatives; runtime omits them.

#### Characterization and tests

- Ordinary case: Two 100-percent overpredictions give MAPE 100.
- Edge case: For [100,4,1] versus [0,2,2], the zero-observation pair is omitted and (100%+50%)/2=75%; all-zero observations return NaN.
- Existing tests:
  - tests/test_error_metrics.py::test_percentage_metrics
- Characterization tests:
  - tests/audit/test_characterization_batch_7.py::test_bias_distance_overlap_and_percentage_metrics_match_hand_calculations
  - tests/audit/test_characterization_batch_7.py::test_zero_observations_are_omitted_from_mpe_and_mape
  - tests/test_domain_warnings.py::test_skipped_zero_observations_warn_and_keep_the_value
  - tests/test_domain_warnings.py::test_all_zero_observations_keep_the_single_nan_warning

#### Findings and recommended future action

- `consistent`
  - Evidence: Zero observations are skipped. MAPE now warns when some are 0: MAPE skipped 2 points where the observation is 0. RE, MNAE, MPE and MNB warn the same way.
  - Impact: The value is unchanged. The warning shows that the averaging population shrank.
  - Recommended future action: None. Warns since 0.2.0.

<a id="metric-smape"></a>
### `sMAPE`: Symmetric Mean Absolute Percentage Error

- Registered method: `symmetric_mean_absolute_percentage_error`
- Category: percentage error
- Return shape: scalar
- Implemented range: [0, 200] percentage or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: 100*mean(|prediction-observation|/((|observation|+|prediction|)/2)), omitting zero denominators.
- Preprocessing:
  - Drop nonfinite pairs.
  - Replace pairs where both values are zero with NaN contributions.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy abs and where
  - Bottleneck nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed first. If a sum or difference overflows, the result is NaN with a MetricWarning.
- Zero inputs or denominators: Pairs that are both zero are omitted; an all-zero pair set returns NaN with a MetricWarning, except exact all-zero agreement, which returns 0 by rule.
- Negative inputs: Accepted; absolute magnitudes keep each finite contribution in [0,2].
- Constant series: Equal nonzero constants return zero; unequal constants return their symmetric percentage difference.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: The common sMAPE form averages 2|forecast-actual|/(|actual|+|forecast|), usually as a percentage, but published naming and scaling conventions vary.
- References:
  - [The M3-Competition: results, conclusions and implications](https://doi.org/10.1016/S0169-2070(00)00057-1), Makridakis and Hibon (2000), primary. Supports: Uses symmetric absolute percentage error in forecast-comparison practice.
  - [permetrics v1.4.3 SMAPE page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/SMAPE.html), permetrics maintainers (2023), authoritative. Supports: Same formula; this library follows the docs page and reports percent (x100).
- Known variants:
  - Factors of 100 versus 200 and signed versus absolute denominators occur in the literature.
  - Undefined 0/0 pairs may be rejected, assigned zero, or omitted; runtime omits them.

#### Characterization and tests

- Ordinary case: [2,4] versus [1,3] gives 100*((1/1.5)+(1/3.5))/2 = 47.6190476.
- Edge case: Two all-zero pairs have only omitted 0/0 contributions and return NaN.
- Existing tests:
  - tests/test_error_metrics.py::test_metrics_not_nan
- Characterization tests:
  - tests/audit/test_characterization_batch_8.py::test_percentage_probabilistic_trend_and_scale_metrics_match_hand_calculations
  - tests/audit/test_characterization_batch_8.py::test_zero_short_constant_and_regression_failure_behaviors

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring gives the formula over the pairs where obs and pred are not both 0, and the range [0, 200]. It says the result is NaN when every pair is (0, 0) and that exact all-zero agreement returns 0.
  - Impact: The effective sample count changes and zero-zero pairs in mixed data do not contribute zero error. The docstring says those pairs are skipped.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-crps"></a>
### `CRPS`: Continuous Ranked Probability Score

- Registered method: `continuous_ranked_probability_score`
- Category: core error
- Return shape: scalar
- Implemented range: [0, infinity)
- Ideal value: 0

#### Implemented behavior

- Formula: mean(|prediction-observation|); deterministic CRPS is delegated exactly to MAE.
- Preprocessing:
  - Drop nonfinite pairs.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - mean_absolute_error

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed first.
- Zero inputs or denominators: All-zero finite pairs return zero.
- Negative inputs: Accepted.
- Constant series: Returns the absolute difference between constants.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: CRPS is the integral over thresholds of the squared difference between a predictive CDF and the observation step CDF; for a point-mass forecast it equals absolute error.
- References:
  - [Strictly proper scoring rules, prediction, and estimation](https://doi.org/10.1198/016214506000001437), Gneiting and Raftery (2007), primary. Supports: Defines CRPS and its deterministic absolute-error reduction.
- Known variants:
  - Ensemble and parametric-distribution CRPS require forecast-distribution input not represented by this API.

#### Characterization and tests

- Ordinary case: Deterministic forecasts [2,4] versus [1,3] reduce to MAE=(1+1)/2=1.
- Edge case: Identical all-zero deterministic forecasts return zero.
- Existing tests:
  - tests/test_error_metrics.py::test_metrics_not_nan
- Characterization tests:
  - tests/audit/test_characterization_batch_8.py::test_percentage_probabilistic_trend_and_scale_metrics_match_hand_calculations
  - tests/audit/test_characterization_batch_8.py::test_zero_short_constant_and_regression_failure_behaviors

#### Findings and recommended future action

- `consistent`
  - Evidence: The registered probabilistic name accepts only one scalar prediction per observation and computes MAE. The docstring says a single-valued forecast reduces CRPS to the mean absolute error and that this library computes only that case.
  - Impact: Ensemble or distribution forecasts are not supported. The docstring says only the single-valued case is computed.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-u2"></a>
### `U2`: Theil's Inequality Coefficient

- Registered method: `theils_u2`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: [0, infinity) or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: sqrt(sum((pred_t - obs_t)^2)) / sqrt(sum((obs_t - obs_(t-1))^2)) for t = 2 to N. The data must be in time order.
- Preprocessing:
  - Drop nonfinite pairs, which can make distant points neighbors. A MetricWarning reports the removal.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed first, with a MetricWarning. A difference that overflows gives NaN with a MetricWarning.
- Zero inputs or denominators: Constant observations make every observed change 0, so U2 is NaN with a MetricWarning, except exact agreement, which returns 0 by rule. Fewer than 2 points also gives NaN.
- Negative inputs: Accepted.
- Constant series: Constant observations are undefined, including nonzero constants. Point 1 is not used.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Theil (1966, chapter 2) defined U2 on predicted and observed changes (as quoted by DescTools). The predicted change is pred_t - obs_(t-1) and the observed change is obs_t - obs_(t-1). DescTools TheilU(type = 2) computes sqrt(sum((a - p)^2)) / sqrt(sum(a^2)) on the vectors passed. Given these changes it equals this library's U2. A forecast that repeats the previous observation scores 1.
- References:
  - [Applied Economic Forecasting](https://archive.org/details/appliedeconomicf0000thei), Henri Theil (1966), primary. Supports: Introduces Theil inequality coefficients for forecast evaluation.
  - [DescTools TheilU help page](https://search.r-project.org/CRAN/refmans/DescTools/html/TheilU.html), DescTools maintainers (unknown), authoritative. Supports: Read. Says Theil proposed two error measures under the same symbol U, and that Theil (1966, chapter 2) proposed type 2 on predicted and observed changes. Its type 2 formula, given the observed and predicted changes, equals this library's U2.
  - [New Statistical Indices for Evaluating Model Forecasting Performance](https://www.researchgate.net/publication/301542011_New_Statistical_Indices_for_Evaluating_Model_Forecasting_Performance), Kyriakidis, Kukkonen, Karatzas, Papadourakis and Ware (2015), secondary. Supports: Read. Conference paper, Skiathos Island, Greece, pp. 105-118. Its eq 3 is U2 = sqrt((1/n) sum (A_i - F_i)^2) / sqrt((1/n) sum A_i^2) on raw values, citing Theil (1966). This is the formula this library used before 0.2.0.
  - [Theil's Forecast Accuracy Coefficient: A Clarification](https://doi.org/10.1177/002224377301000413), Bliemel (1973), primary. Supports: Journal of Marketing Research 10(4):444-446. Paywalled; not read.
- Known variants:
  - Kyriakidis et al. (2015) eq 3 apply the same ratio to raw values (the formula here before 0.2.0). With raw values a no-change forecast does not score 1: obs 10, 11, 12, pred 10, 10, 11 gives 0.074.
  - The R forecast package accuracy() divides each change by the previous observation (relative changes). A no-change forecast also scores 1 there, but other values differ.

#### Characterization and tests

- Ordinary case: Obs 10, 11, 12 with pred 10, 10, 11: the error over points 2 and 3 is sqrt(2) and the no-change error is sqrt(2), so U2 is 1.
- Edge case: Constant observations have no observed change and return NaN with a MetricWarning.
- Existing tests:
  - tests/test_error_metrics.py::test_theils_u2_and_berry_mielke
- Characterization tests:
  - tests/audit/test_characterization_batch_8.py::test_percentage_probabilistic_trend_and_scale_metrics_match_hand_calculations
  - tests/audit/test_characterization_batch_8.py::test_zero_short_constant_and_regression_failure_behaviors
  - tests/test_formula_fixes.py::test_u2_theil_form_on_changes

#### Findings and recommended future action

- `consistent`
  - Evidence: U2 now computes Theil's (1966) ratio on changes, as DescTools TheilU(type = 2) does for changes. A forecast that repeats the previous observation scores 1: obs 10, 11, 12 with pred 10, 10, 11 gives 1.
  - Impact: Zero is a perfect forecast and 1 is parity with the no-change forecast.
  - Recommended future action: Keep the time-order requirement documented.

<a id="metric-bm"></a>
### `BM`: Berry-Mielke Index

- Registered method: `berry_mielke_score`
- Category: correlation and agreement
- Return shape: scalar
- Implemented range: [-1, 1]
- Ideal value: 1

#### Implemented behavior

- Formula: 1 - delta / mu, with delta = (1/N) sum_i |pred_i - obs_i| and mu = (1/N^2) sum_i sum_j |pred_j - obs_i|. There is no constant in mu. mu equals the average of delta over all N! pairings of the predictions with the observations, so 0 means no better than random pairing.
- Preprocessing:
  - Drop nonfinite pairs.
  - Scale both series by the largest absolute value, which leaves the ratio unchanged.
  - Compute mu by sorting the predictions and using prefix sums, in O(N log N) time and O(N) memory.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy sort, cumsum and searchsorted
  - NumPy mean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed first.
- Zero inputs or denominators: mu is 0 only when every value is the same number. That is a perfect forecast and returns 1 by rule. Both series are scaled by the largest absolute value first, so huge or tiny values do not overflow or underflow and the ratio is unchanged.
- Negative inputs: Accepted because distances are absolute.
- Constant series: Identical constants return 1 by rule; unequal constants (all pred = a, all obs = b, a != b) return 0.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Kyriakidis et al. (2015) eq 4-6 define BM = 1 - delta / mu, with delta the mean paired absolute difference and mu the mean absolute difference over all N^2 prediction-observation pairs. There is no constant in mu. mu equals the average of delta over all N! pairings of the predictions with the observations. So 0 means no better than random pairing, 1 is perfect, and below 0 is worse than random pairing.
- References:
  - [A generalization of Cohen's kappa agreement measure to interval measurement and multiple raters](https://doi.org/10.1177/0013164488484007), Berry and Mielke (1988), primary. Supports: Educational and Psychological Measurement 48:921-933. Full text not read in this audit (Crossref metadata only). Its title names the measure.
  - [New Statistical Indices for Evaluating Model Forecasting Performance](https://www.researchgate.net/publication/301542011_New_Statistical_Indices_for_Evaluating_Model_Forecasting_Performance), Kyriakidis, Kukkonen, Karatzas, Papadourakis and Ware (2015), secondary. Supports: Read. Conference paper, Skiathos Island, Greece, pp. 105-118. Its eq 4-6 define BM = 1 - delta / mu with no constant in mu. The paper cites Berry and Mielke (1992) for it (text only, no reference entry). Its note "c = 2" belongs to the index of agreement d_r.
- Known variants:
  - This library used mu = (c / N^2) sum_i sum_j |pred_j - obs_i| with c = 2 before 0.2.0, and exposed c as an argument. No source supports the factor. It shifts "no better than random" from 0 to 0.5. Obs 1, 2 with pred 2, 1 gave 0 there and gives -1 here.

#### Characterization and tests

- Ordinary case: Obs 1, 2, 3 with pred 1, 3, 2: delta is 2/3, mu is 8/9, so BM is 0.25.
- Edge case: Obs 0, 0, 1, 1 with pred 1, 1, 0, 0 give -1. Pred 0, 0 with obs -6e307, 6e307 gives 0 with no overflow. Identical constant series return 1 by the perfect-forecast rule.
- Existing tests:
  - tests/test_error_metrics.py::test_theils_u2_and_berry_mielke
- Characterization tests:
  - tests/audit/test_characterization_batch_8.py::test_berry_mielke_uses_cross_distance_matrix
  - tests/audit/test_characterization_batch_8.py::test_zero_short_constant_and_regression_failure_behaviors
  - tests/test_formula_fixes.py::test_bm_has_no_factor_two_in_mu
  - tests/test_formula_fixes.py::test_bm_mu_is_the_average_over_all_pairings
  - tests/test_formula_fixes.py::test_bm_lower_bound_is_minus_one
  - tests/test_formula_fixes.py::test_bm_huge_and_tiny_values_do_not_overflow
  - tests/test_formula_fixes.py::test_bm_argument_c_is_removed

#### Findings and recommended future action

- `consistent`
  - Evidence: BM now computes 1 - delta / mu as in Kyriakidis et al. (2015) eq 4-6, with no constant in mu. The argument c is removed. Obs 1, 2 with pred 2, 1 gives -1, where the factor 2 gave 0.
  - Impact: Zero means no better than random pairing and the range is [-1, 1]. Values from before 0.2.0 are higher.
  - Recommended future action: None. Verified from Kyriakidis et al. (2015), a secondary source. Berry and Mielke (1988) is not read; reopen if its full text becomes available (user decision 2026-11-30).

<a id="metric-dcor"></a>
### `dCor`: Distance Correlation

- Registered method: `distance_correlation`
- Category: correlation and agreement
- Return shape: scalar
- Implemented range: [0, 1] or NaN
- Ideal value: 1 (for perfect dependence)

#### Implemented behavior

- Formula: Biased (V-statistic) sample distance correlation of the double-centered pairwise Euclidean distance matrices, computed without building them.
- Preprocessing:
  - Drop nonfinite pairs.
  - Shift each series by its mean and scale it by a power of 2 (dCor is invariant to both), so squares and sums cannot overflow or underflow.
  - Compute dCov^2 = mean(a_ij b_ij) - 2 sum_i a_i b_i / N^3 + mean(a) mean(b) by sorting, prefix sums and a merge-sort pass, in O(N log N) time and O(N) memory (Huo and Szekely 2016; Chaudhuri and Hu 2019).
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy argsort, cumsum and ldexp

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed first.
- Zero inputs or denominators: If either centered distance variance is zero, the result is NaN with a MetricWarning, except exact agreement, which returns 1 by rule.
- Negative inputs: Accepted; Euclidean distances are translation and reflection invariant.
- Constant series: Returns NaN if either series is constant; equal constants return 1 by the perfect-forecast rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Distance correlation normalizes distance covariance by the two distance variances and detects general dependence; the empirical biased version uses double-centered pairwise distance matrices. The fast algorithm gives the same value in O(N log N) time (Huo and Szekely 2016; Chaudhuri and Hu 2019).
- References:
  - [Measuring and testing dependence by correlation of distances](https://doi.org/10.1214/009053607000000505), Székely, Rizzo, and Bakirov (2007), primary. Supports: Introduces distance covariance/correlation and empirical distance-matrix computation.
- Known variants:
  - Bias-corrected/U-centered estimators differ at finite sample sizes.

#### Characterization and tests

- Ordinary case: For [0,1,4] versus [0,1,2], the test independently double-centers both 3x3 distance matrices and reproduces runtime normalization.
- Edge case: One pair returns NaN by explicit length guard (1 if exact); any constant input at length at least two returns NaN unless the forecast is exact.
- Existing tests:
  - tests/test_error_metrics.py::test_distance_correlation_metric
- Characterization tests:
  - tests/audit/test_characterization_batch_8.py::test_distance_correlation_matches_biased_double_centered_distance_matrices
  - tests/audit/test_characterization_batch_8.py::test_zero_short_constant_and_regression_failure_behaviors

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring says this is the sample estimator of Szekely, Rizzo and Bakirov (2007). It says the estimator is biased upward in small samples for unrelated data. It says 10 unrelated random points give about 0.5, not 0.
  - Impact: Users are told that small samples give inflated values.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-lambda"></a>
### `lambda`: Duveiller Agreement Coefficient

- Registered method: `duveiller_agreement_coefficient`
- Category: correlation and agreement
- Return shape: scalar
- Implemented range: [0, 1]
- Ideal value: 1

#### Implemented behavior

- Formula: 1-MSE/(population variance(observation)+population variance(prediction)+(mean(observation)-mean(prediction))^2+kappa), kappa = 0 if the population covariance >= 0, otherwise 2|covariance|; exactly 0 when the covariance is negative.
- Preprocessing:
  - Drop nonfinite pairs.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed first.
- Zero inputs or denominators: If the entire denominator is exactly zero, return one.
- Negative inputs: Accepted; common translation and sign reversal preserve agreement.
- Constant series: Equal constants return one; unequal constants return zero.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Duveiller's corrected symmetric lambda adds a nonnegative-covariance correction kappa to the variance-and-bias denominator, making lambda equal CCC for nonnegative covariance and zero rather than negative for negative covariance.
- References:
  - [Revisiting the concept of a symmetric index of agreement for continuous datasets](https://doi.org/10.1038/srep19401), Duveiller, Fasbender, and Meroni (2016), primary. Supports: Defines the symmetric lambda agreement coefficient including the negative-covariance correction.
  - [Author Correction: Revisiting the concept of a symmetric index of agreement for continuous datasets](https://doi.org/10.1038/s41598-022-23771-z), Duveiller, Fasbender, and Meroni (2022), primary. Supports: Corrects the published kappa equation and confirms that kappa is not divided by sample size.
- Known variants:
  - With nonnegative covariance lambda equals Lin's CCC (LCCC); with negative covariance lambda is 0 and LCCC is negative. Versions before 0.2.0 omitted kappa.

#### Characterization and tests

- Ordinary case: [1,3,5] versus [2,3,4] has MSE 2/3, variance sum 10/3, zero bias, and lambda 0.8.
- Edge case: Perfect negative association [1,2,3] versus [3,2,1] returns exactly 0 (LCCC returns -1); identical constants return one.
- Existing tests:
  - tests/test_error_metrics.py::test_duveiller_agreement_coefficient
- Characterization tests:
  - tests/audit/test_characterization_batch_8.py::test_duveiller_coefficient_uses_population_variances_and_bias
  - tests/audit/test_characterization_batch_8.py::test_zero_short_constant_and_regression_failure_behaviors
  - tests/test_formula_fixes.py::test_lambda_adds_kappa_and_is_zero_for_negative_covariance
  - tests/test_formula_fixes.py::test_lambda_equals_lccc_for_nonnegative_covariance

#### Findings and recommended future action

- No reviewed findings.

<a id="metric-iqrmse"></a>
### `iqRMSE`: Inter-Quartile RMSE

- Registered method: `interquartile_rmse`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: [0, infinity), or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: RMSE/(75th percentile(observation)-25th percentile(observation)).
- Preprocessing:
  - Drop nonfinite pairs.
  - Use NumPy's default linear percentile interpolation.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - root_mean_squared_error
  - NumPy percentile

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed first.
- Zero inputs or denominators: A zero observation IQR returns NaN with a MetricWarning (never infinity), except exact agreement, which returns 0 by rule.
- Negative inputs: Accepted; IQR is translation invariant and nonnegative.
- Constant series: Constant observations return NaN, except exact constant agreement, which returns 0 by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: iqRMSE normalizes root mean squared error by the observed interquartile range. The metrica vignette and HydroErr define it this way. No paper read here defines iqRMSE.
- References:
  - [Revisiting linear regression to test agreement in continuous predicted-observed datasets](https://doi.org/10.1016/j.agsy.2021.103194), Correndo and coauthors (2021), primary. Supports: Unverified: closed access, full text not read. The metrica vignette does not cite it for iqRMSE.
  - [metrica R package vignette: available_metrics_regression](https://cran.r-project.org/web/packages/metrica/vignettes/available_metrics_regression.html), metrica maintainers (unknown), authoritative. Supports: Read. Defines iqRMSE as 'RMSE normalized by the interquartile range length (between percentiles 25th and 75th)'. Its iqRMSE entry cites no paper.
  - [metrica R package documentation](https://adriancorrendo.github.io/metrica/), Correndo (unknown), authoritative. Supports: Package home page for the metrica implementation.
  - [HydroErr nrmse_iqr](https://hydroerr.readthedocs.io/en/stable/api/HydroErr.HydroErr.nrmse_iqr.html), HydroErr maintainers (unknown), authoritative. Supports: Read. Same formula: RMSE / (Q3 - Q1). Its page cites Pontius, Thontteh and Chen (2008).
  - [Components of information for multiple resolution comparison between maps that share a real variable](https://doi.org/10.1007/s10651-007-0043-y), Pontius, Thontteh and Chen (2008), primary. Supports: Environmental and Ecological Statistics 15:111-142. Cited by HydroErr for nrmse_iqr. Full text not read.
- Known variants:
  - Quantile interpolation conventions differ for small samples.
  - Undefined zero-IQR cases may return NaN rather than infinity.

#### Characterization and tests

- Ordinary case: For [2,4] versus [1,3], RMSE is 1 and NumPy's two-point IQR is 1, giving one.
- Edge case: Constant observations have IQR zero and return NaN with a MetricWarning; a perfect forecast, including all zeros, returns 0 by rule.
- Existing tests:
  - tests/test_error_metrics.py::test_interquartile_rmse
- Characterization tests:
  - tests/audit/test_characterization_batch_8.py::test_percentage_probabilistic_trend_and_scale_metrics_match_hand_calculations
  - tests/audit/test_characterization_batch_8.py::test_zero_short_constant_and_regression_failure_behaviors

#### Findings and recommended future action

- `consistent`
  - Evidence: Runtime divides RMSE by the observed interquartile range and reports a zero range as NaN, with a perfect forecast returning 0 by rule.
  - Impact: Values are finite or explicitly undefined, never infinite.
  - Recommended future action: Maintain the NaN-for-zero-IQR behavior in future changes.

<a id="metric-smadecomposition"></a>
### `SMAdecomposition`: SMA Decomposition

- Registered method: `sma_decomposition`
- Category: diagnostic and decomposition
- Return shape: 7-tuple (slope, intercept, MSE, MLA, MLP, PLA%, PLP%)
- Implemented range: mixed signed/nonnegative components; NaNs possible
- Ideal value: (1, 0, 0, 0, 0, 0, 0) (for a perfect nonconstant fit)

#### Implemented behavior

- Formula: slope=sign(r)*population SD(prediction)/population SD(observation); intercept=mean(prediction)-slope*mean(observation); MLA=(mean difference)^2+(SD difference)^2; MLP=2*SDpred*SDobs*(1-r); percentages divide each component by MSE.
- Preprocessing:
  - Drop nonfinite pairs.
  - Replace NaN Pearson correlation with zero.
  - Set the slope to NaN when the observation SD is zero or the correlation is undefined.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the ideal tuple (1, 0, 0, 0, 0, 0, 0), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - correlation_coefficient
  - Bottleneck nanmean and nanstd

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed; an undefined correlation gives NaN slope, intercept and MLP.
- Zero inputs or denominators: Exact agreement, including all zeros, returns (1, 0, 0, 0, 0, 0, 0) by rule.
- Negative inputs: Accepted; correlation sign controls slope sign.
- Constant series: Constant observations or an undefined correlation make slope, intercept and MLP NaN (MetricWarning); MSE, MLA and percentage components can remain finite.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Standardized major axis regression uses the sign of correlation times the response-to-predictor standard-deviation ratio; the reported MLA/MLP decomposition separates accuracy and precision contributions to MSE.
- References:
  - [Revisiting linear regression to test agreement in continuous predicted-observed datasets](https://doi.org/10.1016/j.agsy.2021.103194), Correndo and coauthors (2021), primary. Supports: Uses SMA-based accuracy/precision decomposition for model evaluation. Unverified: the title was corrected from Crossref and this claim was not re-checked against the paper.
- Known variants:
  - Regression orientation determines which standard-deviation ratio is the slope; runtime models prediction as a function of observation.

#### Characterization and tests

- Ordinary case: [1,3,5] versus [2,3,4] returns (2,-3,2/3,2/3,0,100,0), and MLA+MLP=MSE.
- Edge case: Constant predictions 2 versus constant observations 1 return (NaN, NaN, 1, 1, NaN, 100, NaN) with a MetricWarning.
- Existing tests:
  - tests/test_error_metrics.py::test_sma_metrics
- Characterization tests:
  - tests/audit/test_characterization_batch_8.py::test_sma_tuple_order_and_component_meanings_are_executable
  - tests/audit/test_characterization_batch_8.py::test_constant_regression_and_rnp_components_preserve_runtime_nans

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring lists the seven returned components in order: slope, intercept, MSE, MLA, MLP, PLA, PLP. It states the regression of predictions on observations, population standard deviations, and which components are NaN when r is undefined or the observations are constant.
  - Impact: Callers can read the tuple order, the regression orientation and the NaN components from the docstring.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-rnp"></a>
### `RNP`: Non-parametric KGE

- Registered method: `rnp`
- Category: efficiency and environmental evaluation
- Return shape: 4-tuple (RNP, Spearman r, FDC alpha, mean-ratio beta)
- Implemented range: score unbounded below through 1; components may be NaN
- Ideal value: (1, 1, 1, 1)

#### Implemented behavior

- Formula: alpha=1-0.5*sum(|sort(pred/(mean(pred)*N))-sort(obs/(mean(obs)*N))|); beta=mean(pred)/mean(obs); r=Spearman(pred,obs); RNP=1-Euclidean distance of (alpha,beta,r) from (1,1,1).
- Preprocessing:
  - Drop nonfinite pairs.
  - Sort separately normalized flow-duration vectors for alpha while retaining original pairing for Spearman correlation.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the ideal tuple (1, 1, 1, 1), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - SciPy spearmanr
  - Bottleneck nanmean and nansum
  - _safe_divide

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed first.
- Zero inputs or denominators: A zero observation mean (up to rounding) makes alpha and beta NaN; a zero prediction mean makes alpha NaN and beta 0. In both cases the score is NaN with a MetricWarning.
- Negative inputs: Accepted algebraically, though zero/canceling means remain singular.
- Constant series: Spearman r and the overall score are NaN; alpha can be one and beta finite; exact constant agreement returns (1, 1, 1, 1) by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Non-parametric KGE combines Spearman rank correlation, normalized flow-duration-curve similarity, and mean-flow bias in Euclidean component space.
- References:
  - [Evaluating model performance: towards a non-parametric variant of the Kling-Gupta efficiency](https://doi.org/10.1080/02626667.2018.1552002), Pool, Vis, Knight, and Seibert (2018), primary. Supports: Defines the non-parametric KGE components based on Spearman correlation, flow-duration curves, and bias.
- Known variants:
  - Component labels and ordering differ across software; runtime returns score, r, alpha, beta.

#### Characterization and tests

- Ordinary case: [2,4] versus [1,3] returns r=1, alpha=11/12, beta=3/2, then score 1-sqrt((alpha-1)^2+(beta-1)^2).
- Edge case: Unequal positive constants produce alpha one and finite beta but NaN Spearman r and overall score (MetricWarning).
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_8.py::test_rnp_tuple_order_and_flow_duration_component_match_hand_calculation
  - tests/audit/test_characterization_batch_8.py::test_constant_regression_and_rnp_components_preserve_runtime_nans

#### Findings and recommended future action

- `consistent`
  - Evidence: No pre-audit test directly exercised RNP or its four-component tuple. The docstring now gives the returned tuple (RNP, r, alpha, beta) in order. The characterization tests in tests/audit/test_characterization_batch_8.py pin the tuple order and the FDC component.
  - Impact: Component order is documented and tested.
  - Recommended future action: None. Documented in the 0.2.0 docstring. Keep the characterization tests.

<a id="metric-tss"></a>
### `TSS`: Taylor Skill Score

- Registered method: `taylor_skill_score`
- Category: correlation and agreement
- Return shape: scalar
- Implemented range: nominally [0, 1], or NaN
- Ideal value: 1

#### Implemented behavior

- Formula: 4*(1+r)^4 / (((1/std_ratio)+std_ratio)^2*(1+1)^4), where std_ratio=population SD(prediction)/population SD(observation).
- Preprocessing:
  - Drop nonfinite pairs.
  - Use Pearson correlation and population standard deviations.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - correlation_coefficient
  - NumPy std
  - _safe_divide

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed first.
- Zero inputs or denominators: A zero standard deviation makes the ratio or its reciprocal undefined and returns NaN with a MetricWarning, except exact agreement, which returns 1 by rule.
- Negative inputs: Accepted; common translation does not change the score.
- Constant series: Returns NaN when either series is constant; exact constant agreement returns 1 by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Taylor's skill score combines pattern correlation and the ratio of modeled to observed standard deviations; the reference correlation is commonly set to one.
- References:
  - [Summarizing multiple aspects of model performance in a single diagram](https://doi.org/10.1029/2000JD900719), Karl E. Taylor (2001), primary. Supports: Introduces the skill score based on correlation and relative standard deviation alongside the Taylor diagram.
- Known variants:
  - The exponent on the correlation term and the reference correlation can be configured in generalized forms; runtime fixes exponent four and reference correlation one.

#### Characterization and tests

- Ordinary case: For predictions [2,4,6] and observations [1,2,3], r=1 and SD ratio=2, giving 4/(2.5^2)=0.64.
- Edge case: Unequal constant series make correlation or the standard-deviation ratio undefined and return NaN; exact constant agreement returns 1 by rule.
- Existing tests:
  - tests/test_error_metrics.py::test_advanced_metrics
- Characterization tests:
  - tests/audit/test_characterization_batch_9.py::test_taylor_skill_score_uses_correlation_and_population_standard_deviation_ratio

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring gives exponent four and R0 = 1 in the formula. It says the standard deviation convention does not matter, because s is a ratio of two standard deviations over the same points and the divisor cancels.
  - Impact: Values do not depend on the standard deviation convention. The exponent and R0 are documented.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-mean"></a>
### `MEAN`: Mean Values

- Registered method: `meann`
- Category: distribution and statistical comparison
- Return shape: 2-tuple (observation mean, prediction mean)
- Implemented range: each component is any finite real value
- Ideal value: No fixed ideal (equal components)

#### Implemented behavior

- Formula: Return (mean(observation), mean(prediction)).
- Preprocessing:
  - Drop nonfinite pairs.
  - Apply the package edge-case rule: this metric has no fixed ideal, so no perfect-forecast value applies; an undefined result returns NaN with a MetricWarning; infinity is never returned.
- Dependencies:
  - Cached Bottleneck nanmean values

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed first.
- Zero inputs or denominators: All-zero data return (0,0).
- Negative inputs: Accepted.
- Constant series: Returns the two constants.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: The arithmetic mean is the sum of observations divided by their count.
- References:
  - [NIST/SEMATECH e-Handbook of Statistical Methods: Measures of Location](https://www.itl.nist.gov/div898/handbook/eda/section3/eda351.htm), National Institute of Standards and Technology (2012), authoritative. Supports: Defines the sample mean as a measure of location and distinguishes it from the median.
- Known variants:
  - Weighted, geometric, and trimmed means are distinct summaries; runtime uses the arithmetic mean, or the weighted mean sum(w x) / sum(w) when point_weights is set.

#### Characterization and tests

- Ordinary case: Predictions [2,4,9] and observations [1,5,6] return (4,5) in observation-first order.
- Edge case: Constant observations 1 and predictions 2 return (1,2).
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_9.py::test_summary_tuples_and_centered_error_match_hand_calculations

#### Findings and recommended future action

- `consistent`
  - Evidence: No pre-audit test pinned the observation-first two-tuple order. The docstring now gives the formula (mean(obs), mean(pred)). The characterization test test_summary_tuples_and_centered_error_match_hand_calculations pins the order.
  - Impact: The observation-first order is documented and tested.
  - Recommended future action: None. Documented in the 0.2.0 docstring. Keep the characterization test.

<a id="metric-median"></a>
### `MEDIAN`: Median Values

- Registered method: `mediann`
- Category: distribution and statistical comparison
- Return shape: 2-tuple (observation median, prediction median)
- Implemented range: each component is any finite real value
- Ideal value: No fixed ideal (equal components)

#### Implemented behavior

- Formula: Return (median(observation), median(prediction)).
- Preprocessing:
  - Drop nonfinite pairs.
  - Apply the package edge-case rule: this metric has no fixed ideal, so no perfect-forecast value applies; an undefined result returns NaN with a MetricWarning; infinity is never returned.
- Dependencies:
  - Bottleneck nanmedian

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed first.
- Zero inputs or denominators: All-zero data return (0,0).
- Negative inputs: Accepted.
- Constant series: Returns the two constants.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: The median is the middle ordered value, averaging the two middle values for an even sample under the usual sample convention.
- References:
  - [NIST/SEMATECH e-Handbook of Statistical Methods: Measures of Location](https://www.itl.nist.gov/div898/handbook/eda/section3/eda351.htm), National Institute of Standards and Technology (2012), authoritative. Supports: Defines the median as a robust measure of location.
- Known variants:
  - Even-sample and weighted-median conventions can differ; Bottleneck uses the average of the middle order statistics.

#### Characterization and tests

- Ordinary case: Predictions [2,4,9] and observations [1,5,6] return (5,4) in observation-first order.
- Edge case: Constant observations 1 and predictions 2 return (1,2).
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_9.py::test_summary_tuples_and_centered_error_match_hand_calculations

#### Findings and recommended future action

- `consistent`
  - Evidence: No pre-audit test pinned the observation-first two-tuple order. The docstring now gives the formula (median(obs), median(pred)). The characterization test test_summary_tuples_and_centered_error_match_hand_calculations pins the order.
  - Impact: The observation-first order is documented and tested.
  - Recommended future action: None. Documented in the 0.2.0 docstring. Keep the characterization test.

<a id="metric-crmse"></a>
### `CRMSE`: Centered Root Mean Square

- Registered method: `centered_root_mean_square`
- Category: core error
- Return shape: scalar
- Implemented range: [0, infinity)
- Ideal value: 0

#### Implemented behavior

- Formula: sqrt(mean(((prediction-mean(prediction))-(observation-mean(observation)))^2)).
- Preprocessing:
  - Drop nonfinite pairs.
  - Center each series by its own arithmetic mean.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy mean and sqrt

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed first.
- Zero inputs or denominators: All-zero data return zero.
- Negative inputs: Accepted; independent additive offsets are removed by centering.
- Constant series: Any two constant series return zero even when their levels differ.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Centered RMS difference is the root mean square difference after removing each field's mean and measures centered-pattern disagreement.
- References:
  - [Summarizing multiple aspects of model performance in a single diagram](https://doi.org/10.1029/2000JD900719), Karl E. Taylor (2001), primary. Supports: Defines centered RMS difference and its relationship to correlation and standard deviations.
- Known variants:
  - Sample-weighted spatial fields and degrees-of-freedom corrections are possible; runtime uses a population mean square, weighted by point_weights when it is set. Degrees-of-freedom corrections are not applied.

#### Characterization and tests

- Ordinary case: For predictions [2,4,9] and observations [1,5,6], centered differences are [0,-2,2], giving sqrt(8/3).
- Edge case: Adding 10 to every prediction leaves CRMSE unchanged; unequal constants return zero.
- Existing tests:
  - None
- Characterization tests:
  - tests/audit/test_characterization_batch_9.py::test_summary_tuples_and_centered_error_match_hand_calculations

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring says each series has its own mean removed and that a constant offset has no effect. It says any two constant series return 0 even when their levels differ. It says to pair CRMSE with a bias score such as MB and gives RMSE^2 = CRMSE^2 + MB^2.
  - Impact: A zero score can occur for predictions with an arbitrarily large constant offset. The docstring says so and says what to pair it with.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-msle"></a>
### `MSLE`: Mean Squared Logarithmic Error

- Registered method: `mean_squared_logarithmic_error`
- Category: core error
- Return shape: scalar
- Implemented range: [0, infinity), or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: nanmean((log1p(prediction)-log1p(observation))^2); any retained value below 0 returns NaN
- Preprocessing:
  - Drop nonfinite pairs.
  - Apply natural log after adding one.
  - Return NaN with a MetricWarning when any retained value is below 0.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy log1p
  - Bottleneck nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Input nonfinite pairs are removed.
- Zero inputs or denominators: Zeros are valid because log1p(0)=0.
- Negative inputs: Any retained value below 0 returns NaN with a MetricWarning (exactly -1 and values in [-1, 0) included); no contribution is silently skipped.
- Constant series: Equal constants of 0 or more return zero; equal negative constants are exact agreement and return 0 by the perfect-forecast rule with a MetricWarning.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: MSLE averages squared differences of log(1+prediction) and log(1+observation) and therefore requires both values to be nonnegative in standard regression APIs.
- References:
  - [mean_squared_log_error](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_squared_log_error.html), scikit-learn developers (2026), authoritative. Supports: Documents the log(1+x) squared-error definition and rejects negative targets or predictions.
  - [permetrics v1.4.3 MSLE page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/MSLE.html), permetrics maintainers (2023), authoritative. Supports: Same formula; differs in that permetrics drops zero rows by default.
- Known variants:
  - Some log errors use log values without the +1 shift or explicitly validate nonnegative inputs; runtime uses log1p without validation.

#### Characterization and tests

- Ordinary case: Predictions [1,3] versus observations [0,1] give the mean of two squared log(2) differences.
- Edge case: For predictions [-2,0] versus [0,0], the result is NaN with a MetricWarning rather than a silently reduced zero.
- Existing tests:
  - tests/test_error_metrics.py::test_mean_squared_logarithmic_error
- Characterization tests:
  - tests/audit/test_characterization_batch_9.py::test_msle_matches_log1p_hand_calculation_and_preserves_negative_domain_warnings

#### Findings and recommended future action

- `consistent`
  - Evidence: Runtime computes the log1p squared difference and returns NaN with a MetricWarning for any value below 0, matching the cited requirement of nonnegative values.
  - Impact: A partially invalid dataset can no longer produce a finite misleading value.
  - Recommended future action: Maintain the nonnegative-domain behavior in future changes.

<a id="metric-nmaep"></a>
### `NMAEp`: Normalized Mean Absolute p-Error

- Registered method: `nmaep`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: [0, infinity)
- Ideal value: 0

#### Implemented behavior

- Formula: mean(|prediction-observation|^p)^(1/p) / |mean(observation)|.
- Preprocessing:
  - Drop nonfinite pairs.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nanmean
  - NumPy abs and isfinite

#### Parameters

| Name | Default | Accepted types | Validation | Invalid behavior |
| --- | --- | --- | --- | --- |
| `p` | `1.0` | Finite real numeric values greater than zero, excluding bool and numpy.bool_ | Reject bool, nonfinite, zero, and negative values with ValueError. | Raises ValueError with 'p must be finite and > 0'. |

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed; nonfinite p is rejected.
- Zero inputs or denominators: A zero observation mean (up to rounding) returns NaN with a MetricWarning, including nonzero observations that cancel, except exact agreement, which returns 0 by rule.
- Negative inputs: Accepted; errors and the normalizing observation mean are made absolute.
- Constant series: Defined when the observation constant is nonzero; a zero observation constant returns NaN, except exact agreement, which returns 0 by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: NMAEp is published in Wu et al. (2026) eq 4: the p-th root of the mean of the p-th powers of the absolute errors, divided by the absolute mean of the observations.
- References:
  - [Introducing the Model Fidelity Metric (MFM) for robust and diagnostic land surface model evaluation](https://doi.org/10.5194/hess-30-2651-2026), Wu, Wei, Lu, Wei, Li, Zhang, Yuan, Liu and Dai (2026), primary. Supports: Eq 4 defines NMAEp = (sum |S_i - O_i|^p / n)^(1/p) / |mu_O|, which is the formula computed here.
  - [numpy.linalg.norm](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html), NumPy developers (2026), authoritative. Supports: Documents vector p-norm conventions that motivate the p-root of powered absolute errors.
- Known variants:
  - Lp norms usually use a sum rather than a mean, and normalized errors use many denominators; runtime uses the power mean divided by absolute observation mean.

#### Characterization and tests

- Ordinary case: Predictions [2,4] versus observations [1,2] give p=1 score 1, p=2 score sqrt(2.5)/1.5, and p=0.5 the corresponding power mean divided by 1.5.
- Edge case: Observations [-1,1] have zero mean and return NaN despite nonzero magnitudes; a nonzero mean near zero is accepted and produces a score above 10^12; an invalid p raises ValueError.
- Existing tests:
  - tests/test_v5_metrics.py::test_nmaep_matches_p1_p2_hand_calculations
  - tests/test_v5_metrics.py::test_nmaep_validation
  - tests/test_v5_metrics.py::test_nmaep_zero_mean_and_registry
- Characterization tests:
  - tests/audit/test_characterization_batch_9.py::test_nmaep_parameter_and_zero_mean_validation

#### Findings and recommended future action

- No reviewed findings.

<a id="metric-gini"></a>
### `Gini`: Gini Coefficient

- Registered method: `gini_coefficient`
- Category: correlation and agreement
- Return shape: scalar
- Implemented range: data-dependent signed real, or NaN
- Ideal value: No fixed ideal (maximum attainable value for the fixed observations)

#### Implemented behavior

- Formula: Sort pairs by descending prediction; replace the observation of each pair by the mean observation of its block of equal predictions; accumulate observation/total_observation minus 1/N at each rank; return the accumulated sum divided by N.
- Preprocessing:
  - Drop nonfinite pairs.
  - Order by descending predictions with NumPy argsort.
  - When predictions are tied, give every pair of a block of equal predictions the mean share of the block, which is the average score over all orders of the tied pairs. Equal predictions throughout, with observations that do not sum to 0, return 0. Without ties this step does nothing.
  - Apply the package edge-case rule: this metric has no fixed ideal, so no perfect-forecast value applies; an undefined result returns NaN with a MetricWarning; infinity is never returned.
- Dependencies:
  - NumPy argsort and add.reduceat
  - Bottleneck nansum

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed first.
- Zero inputs or denominators: A zero observation total (up to rounding) returns NaN with a MetricWarning; Gini has no perfect-forecast value.
- Negative inputs: Negative predictions only determine ordering; an all-negative nonzero observation total can produce the same score as a sign-flipped positive outcome vector, while mixed signs can leave standard Lorenz interpretations.
- Constant series: Constant predictions tie every pair, so the score is exactly 0. Tied predictions share the mean observation of their block, so the row order changes the score only by rounding; constant nonzero observations return zero.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: The concentration/Gini ranking statistic is twice the area between a cumulative outcome curve ordered by model score and the equality line; normalized Gini divides by the perfect-order statistic.
- References:
  - [On Economic Inequality](https://doi.org/10.1093/0198281935.001.0001), Amartya Sen (1973), primary. Supports: Develops the Lorenz-curve and Gini-area interpretation for nonnegative distributions.
  - [MATLAB Gini metric implementation](https://github.com/benhamner/Metrics/blob/master/MATLAB/metrics/gini.m), Ben Hamner Metrics repository (2012), authoritative. Supports: Implements the exact descending-prediction cumulative-loss ranking algorithm reproduced by the runtime for predictions without ties.
  - [permetrics v1.4.3 GINI page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/GINI.html), permetrics maintainers (2023), authoritative. Supports: Same unnormalized Hamner form.
- Known variants:
  - Competition Gini is often normalized by the perfect ranking; runtime returns an unnormalized discrete area.
  - Tie handling can average ranks, preserve input order or follow the sort of the implementation; runtime averages the score over all orders of the tied pairs.

#### Characterization and tests

- Ordinary case: For outcomes [1,1,0,0,0], descending perfect ordering scores 0.3 and reversed ordering scores -0.3.
- Edge case: A zero outcome total returns NaN. Predictions [1,1,0] score 1/6 for outcomes [1,0,0] and for outcomes [0,1,0]. Constant predictions score 0.
- Existing tests:
  - tests/test_error_metrics.py::test_gini_coefficient
- Characterization tests:
  - tests/audit/test_characterization_batch_9.py::test_gini_depends_on_descending_prediction_order_and_observation_total
  - tests/test_tie_rules.py::test_gini_is_the_mean_score_over_all_orders_of_the_tied_pairs
  - tests/test_tie_rules.py::test_gini_of_constant_predictions_is_exactly_zero
  - tests/test_tie_rules.py::test_gini_does_not_depend_on_the_row_order
  - tests/test_row_shuffle.py::test_shuffling_rows_changes_no_component

#### Findings and recommended future action

- `definition-variant`
  - Evidence: Runtime returns an unnormalized discrete ranking Gini rather than a [0,1] normalized Gini coefficient. The docstring says the score is unnormalized, not in [0, 1], depends on the observations, and gives tied predictions the mean over all orders of the tied pairs.
  - Impact: Perfect ranking depends on outcome prevalence (0.3 in the characterization), and reversed ranking is negative.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-pcd"></a>
### `PCD`: Prediction of Change in Direction

- Registered method: `prediction_of_change_in_direction`
- Category: trend and direction
- Return shape: scalar
- Implemented range: [0, 1], or NaN
- Ideal value: 1

#### Implemented behavior

- Formula: sum(((prediction[t]-prediction[t-1])*(observation[t]-observation[t-1]))>0)/(N-1).
- Preprocessing:
  - Drop nonfinite pairs before taking adjacent differences; removed pairs compress time.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy sum

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed first, potentially making formerly nonadjacent values adjacent; a MetricWarning reports the removal.
- Zero inputs or denominators: A one-point series returns NaN by explicit guard, except exact agreement (1 by rule).
- Negative inputs: Accepted; only successive difference signs matter.
- Constant series: Every flat transition scores false, so a nonidentical series with matching flat transitions scores below one; exactly identical series return 1 by the perfect-forecast rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Directional accuracy counts cases where forecast and actual changes have the same sign; exact treatments of zero change vary.
- References:
  - [A Simple Nonparametric Test of Predictive Performance](https://doi.org/10.1080/07350015.1992.10509922), Pesaran and Timmermann (1992), primary. Supports: Develops evaluation of whether predictions correctly identify the direction of change.
  - [permetrics v1.4.3 PCD page](https://permetrics.readthedocs.io/v1.4.3/pages/regression/PCD.html), permetrics maintainers (2023), authoritative. Supports: Same idea; this library follows the docs (strict > 0), while permetrics code counts flat-flat steps as correct.
- Known variants:
  - Zero changes may count as agreement when both are flat, be excluded, or count as incorrect; runtime counts every zero-product transition as incorrect.

#### Characterization and tests

- Ordinary case: Predictions [1,2,1,3] and observations [1,3,2,4] have three matching strict directions and score one.
- Edge case: One point returns NaN; identical [1,1,2] series return 1 by the perfect-forecast rule (the formula gives 0.5 because the shared flat transition is counted incorrect); filtering an interior invalid pair creates a new adjacent transition, and a shared permutation can change the score.
- Existing tests:
  - tests/test_error_metrics.py::test_prediction_of_change_in_direction
- Characterization tests:
  - tests/audit/test_characterization_batch_9.py::test_pcd_short_flat_and_strict_direction_behavior
  - tests/audit/test_characterization_batch_9.py::test_pcd_pair_filtering_compresses_adjacency_and_retains_order_dependence

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring says a step where either series is flat does not count as correct. It says points with NaN or infinite values are removed first, which can make distant points neighbors, and that a warning reports the removal.
  - Impact: Nonidentical series with matching plateaus score below one and exactly identical series return 1 by rule. Missing-value removal changes which steps are evaluated. The docstring states these rules.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-aindex"></a>
### `AIndex`: A-Index

- Registered method: `a_index`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: [0, 1]
- Ideal value: 1

#### Implemented behavior

- Formula: mean(1 - t <= observation/prediction <= 1 + t), t = tolerance (default 0.20), with (0, 0) a hit and a zero on one side only a miss
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy comparison
  - ErrorMetrics._ratio_share

#### Parameters

| Name | Default | Accepted types | Validation | Invalid behavior |
| --- | --- | --- | --- | --- |
| `tolerance` | `0.2` | Finite real numbers with 0 < tolerance < 1, excluding bool, complex, NaN and infinity | Reject bool, complex, NaN, infinite and out-of-range values with ValueError. | Raises ValueError with 'tolerance must be a finite number with 0 < tolerance < 1' (complex: 'tolerance must be a real number, not a complex number'). |

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed.
- Zero inputs or denominators: A (0, 0) pair is a hit; a zero prediction with a nonzero observation, or the reverse, is a miss.
- Negative inputs: Accepted; a ratio below zero is a miss.
- Constant series: Exact constants return 1; unequal constants return the share inside the ratio band.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: The a-index is the share of points with observation/prediction in [1 - t, 1 + t]; AIndex takes t as a parameter (default 0.20).
- References:
  - [Data-informed multi-scale prediction of compressive strength in concrete with ground recycled cement](https://doi.org/10.1016/j.mtcomm.2026.115277), Getachew and coauthors (2026), primary. Supports: Eq 7 defines the a-index as the share of observation/prediction ratios in [1 - t, 1 + t].
  - [Correlating the Unconfined Compressive Strength of Rock with the Compressional Wave Velocity Effective Porosity and Schmidt Hammer Rebound Number Using Artificial Neural Networks](https://doi.org/10.1007/s00603-022-02992-8), Le and coauthors (2022), primary. Supports: Eq 9 defines the same a-index; proposed by Apostolopoulou et al. 2019, 2020 and Asteris and Mokos 2019.
- Known variants:
  - permetrics v1.4.3 code uses the same ratio band.

#### Characterization and tests

- Ordinary case: Observation 100 with prediction 85 gives ratio 1.176 and is a hit at tolerance 0.20 and a miss at 0.10.
- Edge case: Exact all-zero pairs are hits and return 1 without a warning; zero on one side only is a miss.
- Existing tests:
  - None
- Characterization tests:
  - tests/test_formula_fixes.py::test_a_index_and_a20_examples
  - tests/test_formula_fixes.py::test_a_index_tolerance_validation
  - tests/test_formula_fixes.py::test_ratio_share_zero_pair_rules

#### Findings and recommended future action

- No reviewed findings.

<a id="metric-a20"></a>
### `A20`: A20 Index

- Registered method: `a20_index`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: [0, 1]
- Ideal value: 1

#### Implemented behavior

- Formula: mean(0.8 <= observation/prediction <= 1.2), with (0, 0) a hit and a zero on one side only a miss
- Preprocessing:
  - Convert to equal-shaped float arrays.
  - Flatten and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 1, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy comparison
  - ErrorMetrics._ratio_share

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed.
- Zero inputs or denominators: A (0, 0) pair is a hit; a zero prediction with a nonzero observation, or the reverse, is a miss.
- Negative inputs: Accepted; a ratio below zero is a miss.
- Constant series: Exact constants return 1; unequal constants return the share inside the ratio band.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: The a-index is the share of points with observation/prediction in [1 - t, 1 + t]; A20 uses t = 0.20.
- References:
  - [Data-informed multi-scale prediction of compressive strength in concrete with ground recycled cement](https://doi.org/10.1016/j.mtcomm.2026.115277), Getachew and coauthors (2026), primary. Supports: Eq 7 defines the a-index as the share of observation/prediction ratios in [1 - t, 1 + t].
  - [Correlating the Unconfined Compressive Strength of Rock with the Compressional Wave Velocity Effective Porosity and Schmidt Hammer Rebound Number Using Artificial Neural Networks](https://doi.org/10.1007/s00603-022-02992-8), Le and coauthors (2022), primary. Supports: Eq 9 defines the same a-index; proposed by Apostolopoulou et al. 2019, 2020 and Asteris and Mokos 2019.
- Known variants:
  - permetrics v1.4.3 code uses the same ratio band.

#### Characterization and tests

- Ordinary case: Observation 100 with prediction 85 gives ratio 1.176 and is a hit for A20 and a miss for A10.
- Edge case: Exact all-zero pairs are hits and return 1 without a warning; zero on one side only is a miss.
- Existing tests:
  - None
- Characterization tests:
  - tests/test_formula_fixes.py::test_a_index_and_a20_examples
  - tests/test_formula_fixes.py::test_a_index_tolerance_validation
  - tests/test_formula_fixes.py::test_ratio_share_zero_pair_rules

#### Findings and recommended future action

- No reviewed findings.

<a id="metric-bvdecomposition"></a>
### `BVdecomposition`: Bias-Variance Decomposition

- Registered method: `bias_variance_decomposition`
- Category: diagnostic and decomposition
- Return shape: 3-tuple (MSE, Bias^2, Var(e))
- Implemented range: each component [0, inf)
- Ideal value: (0, 0, 0)

#### Implemented behavior

- Formula: e = prediction - observation; MSE = mean(e^2); Bias^2 = mean(e)^2; Var(e) = mean((e - mean(e))^2), population form; MSE = Bias^2 + Var(e).
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns (0, 0, 0), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy mean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed. A squared error beyond the float range (differences above about 1e154) gives NaN with a MetricWarning. A sum of squared errors that overflows does not: obs [1e154, 2e154, 3e154] with pred [2e154, 3e154, 4e154] gives an MSE of 1e308.
- Zero inputs or denominators: No denominators. Exact agreement, including all zeros, returns (0, 0, 0) by rule.
- Negative inputs: Accepted; only the signed errors and their squares enter.
- Constant series: Constant errors give Var(e) = 0 and Bias^2 = MSE; exact agreement returns (0, 0, 0).
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: The MSE equals the squared mean error plus the variance of the errors.
- References:
  - [Mean Squared Error, Deconstructed](https://doi.org/10.1029/2021MS002681), Hodson, Over and Foks (2021), primary. Supports: Eq 13 gives MSE = Bias^2 + Var(e), with Var the population variance.
  - [Neural Networks and the Bias/Variance Dilemma](https://doi.org/10.1162/neco.1992.4.1.1), Geman, Bienenstock and Doursat (1992), primary. Supports: Classic bias and variance split of the mean squared error of an estimator.
- Known variants:
  - Sample variance (divide by N - 1) would not add up to the MSE; runtime uses the population form.

#### Characterization and tests

- Ordinary case: Observations [1,2,3,4] and predictions [2,4,6,8] give (7.5, 6.25, 1.25).
- Edge case: Observations [1,2,3] and predictions [3,2,1] give (8/3, 0, 8/3); exact agreement returns (0, 0, 0) without a warning.
- Existing tests:
  - None
- Characterization tests:
  - tests/test_hodson_decompositions.py::test_hand_example_reversed_series
  - tests/test_hodson_decompositions.py::test_hand_example_bias_and_wrong_spread
  - tests/test_hodson_decompositions.py::test_parts_sum_to_mse_on_random_data
  - tests/test_hodson_decompositions.py::test_perfect_forecast_returns_zeros_with_n_bins_length

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring gives the formula, the tuple order, the population variance and the DOI of Hodson et al. (2021) eq 13.
  - Impact: Callers can read the three components and their sum rule from the docstring.
  - Recommended future action: None.

<a id="metric-bdsdecomposition"></a>
### `BDSdecomposition`: Bias-Distribution-Sequence Decomposition

- Registered method: `bias_distribution_sequence_decomposition`
- Category: diagnostic and decomposition
- Return shape: 4-tuple (MSE, Bias^2, Distribution, Sequence)
- Implemented range: each component [0, inf)
- Ideal value: (0, 0, 0, 0)

#### Implemented behavior

- Formula: e = prediction - observation; w = sort(prediction) - sort(observation), both ascending; MSE = mean(e^2); Bias^2 = mean(e)^2; Distribution = Var(w); Sequence = Var(e) - Var(w), set to 0 if rounding makes it negative; MSE = Bias^2 + Distribution + Sequence. Var is the population variance.
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns (0, 0, 0, 0), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy sort and mean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed. A squared error beyond the float range (differences above about 1e154) gives NaN with a MetricWarning. A sum of squared errors that overflows does not: obs [1e154, 2e154, 3e154] with pred [2e154, 3e154, 4e154] gives an MSE of 1e308.
- Zero inputs or denominators: No denominators. Exact agreement, including all zeros, returns (0, 0, 0, 0) by rule.
- Negative inputs: Accepted; only the signed errors and their squares enter.
- Constant series: Constant series sort to themselves, so Sequence is 0 and Distribution is 0; exact agreement returns (0, 0, 0, 0).
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: The MSE splits into squared bias, a distribution component (wrong values regardless of timing, from sorted pairing) and a sequence component (wrong order or timing).
- References:
  - [Mean Squared Error, Deconstructed](https://doi.org/10.1029/2021MS002681), Hodson, Over and Foks (2021), primary. Supports: Eq 23-31 define the bias, distribution and sequence components. The paper also calls the decomposition bias-distribution-phase once.
- Known variants:
  - Sequence is never negative because sorted pairing minimizes the sum of squared differences (rearrangement inequality).

#### Characterization and tests

- Ordinary case: Observations [1,2,3,4] and predictions [6,4,3,5] give (7.5, 4, 0, 3.5).
- Edge case: Observations [1,2,3] and predictions [3,2,1] give (8/3, 0, 0, 8/3); reordering both series together leaves every component unchanged.
- Existing tests:
  - None
- Characterization tests:
  - tests/test_hodson_decompositions.py::test_hand_example_reversed_series
  - tests/test_hodson_decompositions.py::test_hand_example_bias_and_wrong_order
  - tests/test_hodson_decompositions.py::test_sequence_is_never_negative
  - tests/test_hodson_decompositions.py::test_bds_unchanged_by_joint_reordering_but_sequence_changes_when_only_pred_shuffles

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring explains that Distribution measures wrong values regardless of timing and Sequence measures wrong order, that Sequence is never negative, and that tiny negative rounding is set to 0.
  - Impact: Callers can separate value errors from timing errors.
  - Recommended future action: None.

<a id="metric-quantiledecomposition"></a>
### `QuantileDecomposition`: Quantile Decomposition

- Registered method: `quantile_decomposition`
- Category: diagnostic and decomposition
- Return shape: tuple (MSE, share_1, ..., share_k) of length n_bins + 1
- Implemented range: each component [0, inf)
- Ideal value: All zeros (length `n_bins + 1`) (five zeros for the default of four bins)

#### Implemented behavior

- Formula: Stable-sort the pairs by observation. The numpy.array_split sizes of n_bins nearly equal groups give the upper edge of each group, its largest observation. Each pair goes to the lowest group whose edge is at or above its observation (np.searchsorted), so equal observations share one group and a group can be empty. share_j = sum of e^2 over group j / N, with N the total number of pairs; MSE = mean(e^2) = sum of the shares.
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Validate n_bins before any computation.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns all zeros of length n_bins + 1 (the best value follows the n_bins of the call), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy argsort (stable) and searchsorted

#### Parameters

| Name | Default | Accepted types | Validation | Invalid behavior |
| --- | --- | --- | --- | --- |
| `n_bins` | `4` | int excluding bool, numpy integer | Must be an integer >= 1 (bool and numpy bool are rejected). | Raises ValueError. |

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed. A squared error beyond the float range (differences above about 1e154) gives NaN with a MetricWarning. A sum of squared errors that overflows does not: obs [1e154, 2e154, 3e154] with pred [2e154, 3e154, 4e154] gives an MSE of 1e308.
- Zero inputs or denominators: Fewer points than bins, or equal observations that fill the groups before a group, give empty groups that contribute 0, plus a MetricWarning that names the cause. Exact agreement returns all zeros by rule.
- Negative inputs: Accepted; only the signed errors and their squares enter.
- Constant series: Equal observations always share one group, so the row order changes the shares only by rounding. Constant observations put the whole MSE in share_1 and leave the other groups empty, with a MetricWarning; exact agreement returns all zeros.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: The MSE is split into the components contributed by the pairs in each quantile bin of the observations.
- References:
  - [Mean Squared Error, Deconstructed](https://doi.org/10.1029/2021MS002681), Hodson, Over and Foks (2021), primary. Supports: Eq 32-35 split the MSE by observation quartiles, each share divided by the total N (Sec 3.1).
- Known variants:
  - The paper uses 4 bins (quartiles); runtime default is 4 and n_bins is a parameter.
  - Per-bin MSE (dividing by the bin size) would not add up to the MSE; runtime divides by the total N.
  - Eq 34 assigns a pair to a bin by its observed value, so equal observations share a bin. A split of equal observations by position would not follow it.

#### Characterization and tests

- Ordinary case: Observations [1,2,3,4] and predictions [6,4,3,5] with n_bins = 2 give (7.5, 7.25, 0.25).
- Edge case: Three points with n_bins = 5 warn that at least 2 bins are empty and return shares (1/3, 1/3, 4/3, 0, 0). Observations [2,2,4,4,6] with predictions [1,2,3,5,4] and n_bins = 4 warn that 1 bin is empty and return (1.4, 0.2, 0.4, 0, 0.8). Exact agreement returns all zeros of length n_bins + 1.
- Existing tests:
  - None
- Characterization tests:
  - tests/test_hodson_decompositions.py::test_hand_example_bias_and_wrong_order
  - tests/test_hodson_decompositions.py::test_quantile_shares_match_numpy_reference
  - tests/test_hodson_decompositions.py::test_quantile_groups_run_from_low_to_high_observations
  - tests/test_hodson_decompositions.py::test_quantile_equal_observations_stay_in_one_group
  - tests/test_tie_rules.py::test_quantile_matches_the_edge_rule_on_tied_observations
  - tests/test_tie_rules.py::test_quantile_does_not_depend_on_the_row_order
  - tests/test_tie_rules.py::test_quantile_empty_group_from_ties_warns_with_its_cause
  - tests/test_row_shuffle.py::test_shuffling_rows_changes_no_component
  - tests/test_hodson_decompositions.py::test_quantile_n_bins_validation
  - tests/test_hodson_decompositions.py::test_quantile_fewer_points_than_bins_warns_and_empty_groups_are_zero
  - tests/test_hodson_decompositions.py::test_perfect_forecast_returns_zeros_with_n_bins_length

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring states the bin rule, the total-N share, the tie rule, the default of 4, the empty-group warning and the variable tuple length.
  - Impact: Callers can read how the groups are formed and why the shares add up to the MSE.
  - Recommended future action: None.

<a id="metric-maedecomposition"></a>
### `MAEdecomposition`: MAE Decomposition

- Registered method: `mae_decomposition`
- Category: diagnostic and decomposition
- Return shape: 4-tuple (MAE, MAE_b, MAE_p, MAE_u)
- Implemented range: each component [0, inf)
- Ideal value: (0, 0, 0, 0)

#### Implemented behavior

- Formula: P_hat = OLS fit of P on O; MBE = mean(P) - mean(O); b = |MBE|; p_i = |P_hat_i - MBE - O_i|; u_i = |P_i - P_hat_i|; MAE_x = (1/N) sum_i w_i / (b + p_i + u_i) * |P_i - O_i| for w = b, p_i, u_i; points with b + p_i + u_i = 0 are left out of the sums; MAE = MAE_b + MAE_p + MAE_u.
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns (0, 0, 0, 0), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy mean, sum, abs

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed. Overflowing values give NaN with a MetricWarning.
- Zero inputs or denominators: Points with b + p_i + u_i = 0 have error 0 and are excluded from the sums while N stays the total; the authors' S1 R and Matlab code returns NaN there. Exact agreement returns (0, 0, 0, 0) by rule.
- Negative inputs: Accepted.
- Constant series: Constant observations give NaN with a MetricWarning (the slope is undefined); constant predictions are defined.
- No data after preprocessing: Construction raises ValueError. Fewer than 2 points gives NaN with a MetricWarning.

#### Scientific basis

- Canonical or reference definition: Each point's absolute error is shared among the bias, the proportionality error and the unsystematic scatter in proportion to their per-point sizes; the shares average to the MAE components.
- References:
  - [Decomposition of the mean absolute error (MAE) into systematic and unsystematic components](https://doi.org/10.1371/journal.pone.0279774), Robeson and Willmott (2023), primary. Supports: Eq 8-17 define the per-point bias, proportional and unsystematic weights and the MAE components.
  - [Decomposition of the mean absolute error (MAE) into systematic and unsystematic components, S1 File (R and Matlab functions)](https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0279774.s001), Robeson and Willmott (2023), primary. Supports: Reference code mae_decomp. It does not exclude points with b + p + u = 0 and returns NaN there.
- Known variants:
  - MSEsystematic is the squared-error counterpart.

#### Characterization and tests

- Ordinary case: Observations [-3,-2,2,3,4,5] and predictions [0,-4,0,1,4,2] give MAE 2 and components 0.670, 0.633, 0.697 (Table 1).
- Edge case: Constant observations give NaN with a warning; exact agreement returns (0, 0, 0, 0) without a warning.
- Existing tests:
  - None
- Characterization tests:
  - tests/test_robeson_willmott.py::test_table_1_mae_decomposition
  - tests/test_robeson_willmott.py::test_table_1_intermediate_rows
  - tests/test_robeson_willmott.py::test_mae_matches_numpy_port_of_s1_code
  - tests/test_robeson_willmott.py::test_parts_sum_to_total_and_are_nonnegative
  - tests/test_robeson_willmott.py::test_zero_denominator_points_are_excluded

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring gives the weights, the total-N rule, the exclusion of zero-denominator points and the difference from the authors' S1 code.
  - Impact: Callers can read how each point's error is shared and when the result is undefined.
  - Recommended future action: None.

<a id="metric-msesystematic"></a>
### `MSEsystematic`: Systematic and Unsystematic MSE

- Registered method: `mse_systematic_unsystematic`
- Category: diagnostic and decomposition
- Return shape: 3-tuple (MSE, MSE_s, MSE_u)
- Implemented range: each component [0, inf)
- Ideal value: (0, 0, 0)

#### Implemented behavior

- Formula: P_hat = OLS fit of P on O; MSE = mean((P - O)^2); MSE_s = mean((P_hat - O)^2); MSE_u = mean((P - P_hat)^2); MSE = MSE_s + MSE_u, population form.
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns (0, 0, 0), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy mean, sum

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed. Overflowing values give NaN with a MetricWarning.
- Zero inputs or denominators: The OLS slope divides by the observation variance; constant observations give NaN with a MetricWarning. Exact agreement returns (0, 0, 0) by rule.
- Negative inputs: Accepted.
- Constant series: Constant observations give NaN with a MetricWarning; constant predictions are defined.
- No data after preprocessing: Construction raises ValueError. Fewer than 2 points gives NaN with a MetricWarning.

#### Scientific basis

- Canonical or reference definition: The MSE equals the mean squared distance of the OLS line from the observations plus the mean squared scatter of the predictions around the line.
- References:
  - [On the validation of models](https://doi.org/10.1080/02723646.1981.10642213), Willmott (1981), primary. Supports: Splits the MSE into systematic and unsystematic components by regressing predictions on observations.
  - [Decomposition of the mean absolute error (MAE) into systematic and unsystematic components](https://doi.org/10.1371/journal.pone.0279774), Robeson and Willmott (2023), primary. Supports: Eq 4-6 restate the systematic and unsystematic MSE.
- Known variants:
  - MSDdecomposition (Gauch et al. 2003) regresses observations on predictions and splits into bias, nonunity slope and lack of correlation.

#### Characterization and tests

- Ordinary case: Observations [-3,-2,2,3,4,5] and predictions [0,-4,0,1,4,2] give MSE 5, MSE_s 2.37, MSE_u 2.63 (Table 1).
- Edge case: Constant observations give NaN with a warning; exact agreement returns (0, 0, 0) without a warning.
- Existing tests:
  - None
- Characterization tests:
  - tests/test_robeson_willmott.py::test_table_1_mse_systematic
  - tests/test_robeson_willmott.py::test_parts_sum_to_total_and_are_nonnegative
  - tests/test_robeson_willmott.py::test_undefined_cases_return_nan_with_warning

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring gives the formula, the tuple order and the difference from MSDdecomposition.
  - Impact: Callers can tell the two decompositions apart.
  - Recommended future action: None.

<a id="metric-ksdecomposition"></a>
### `KSdecomposition`: Kobayashi-Salam MSD Decomposition

- Registered method: `kobayashi_salam_decomposition`
- Category: diagnostic and decomposition
- Return shape: 7-tuple (MSD, SB, SDSD, LCS, SB/MSD, SDSD/MSD, LCS/MSD)
- Implemented range: MSD, SB, SDSD, LCS [0, inf); each share [0, 1]
- Ideal value: (0, 0, 0, 0, 0, 0, 0)

#### Implemented behavior

- Formula: MSD = mean((s - m)^2); SB = (mean(s) - mean(m))^2; SDSD = (SD_s - SD_m)^2; LCS = 2 * (SD_s * SD_m - cov(s, m)) = 2 * SD_s * SD_m * (1 - r); MSD = SB + SDSD + LCS; shares SB/MSD, SDSD/MSD, LCS/MSD are 0 when MSD is 0; population (1/N) SD and cov; s = predictions, m = observations.
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns (0, 0, 0, 0, 0, 0, 0), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy mean, sqrt

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed. Both series are scaled by the largest absolute value first, so huge or tiny values do not overflow or underflow. The shares are unchanged. MSD, SB, SDSD and LCS are multiplied by the squared scale afterwards. Each one that overflows, or underflows to 0 while above 0 before the scale is undone, is NaN with a MetricWarning that says it is too large or too small to store as a float. The other values stay defined.
- Zero inputs or denominators: MSD = 0 gives shares 0, as SMAdecomposition does for PLA and PLP. Exact agreement returns the ideal by rule.
- Negative inputs: Accepted.
- Constant series: Defined. LCS is computed from the covariance, so it is 0 when either SD is 0 and all seven values stay defined; the components still add up to MSD.
- No data after preprocessing: Construction raises ValueError. One point is defined (SB = MSD).

#### Scientific basis

- Canonical or reference definition: The MSD between simulated and measured values is the sum of the squared bias, the squared difference between the standard deviations and the lack of positive correlation weighted by the standard deviations.
- References:
  - [Comparing simulated and measured values using mean squared deviation and its components](https://doi.org/10.2134/agronj2000.922345x), Kobayashi and Salam (2000), primary. Supports: Eq 13, 15, 17-19, 21, 22 and 24 define MSD, SB, SD, r, SDSD, LCS and their sum.
  - [Decomposition of the mean squared error and NSE performance criteria: Implications for improving hydrological modelling](https://doi.org/10.1016/j.jhydrol.2009.08.003), Gupta, Kling, Yilmaz and Martinez (2009), primary. Supports: Eq 5-6 give the same three components as shares of the MSD. The same shares are Theil's U^M, U^S and U^C in econometrics; Theil (1966) was not checked.
- Known variants:
  - SB + SDSD equals the MLA and LCS equals the MLP of SMAdecomposition (Correndo et al. 2021).
  - MSDdecomposition (Gauch et al. 2003) uses a different split (bias, nonunity slope, lack of correlation).

#### Characterization and tests

- Ordinary case: Observations [1,2,3,4] and predictions [2,2,5,3] give MSD 1.5, SB 0.25, SDSD 2.75 - 2*sqrt(1.875) = 0.0114, LCS 2*sqrt(1.875) - 1.5 = 1.2386.
- Edge case: Constant predictions [3,3,3] with observations [1,2,4] give (2, 4/9, 14/9, 0, 2/9, 7/9, 0) without a warning; exact agreement returns all zeros.
- Existing tests:
  - None
- Characterization tests:
  - tests/test_ks_murphy_decompositions.py::test_ks_hand_example
  - tests/test_ks_murphy_decompositions.py::test_ks_parts_sum_and_fractions_sum_to_one
  - tests/test_ks_murphy_decompositions.py::test_ks_matches_sma_mla_and_mlp
  - tests/test_ks_murphy_decompositions.py::test_ks_lcs_matches_paper_form_with_r
  - tests/test_ks_murphy_decompositions.py::test_ks_constant_series_stay_defined
  - tests/test_ks_murphy_decompositions.py::test_ks_single_point_defined
  - tests/test_ks_murphy_decompositions.py::test_nan_pairs_dropped
  - tests/test_ks_murphy_decompositions.py::test_perfect_forecast_returns_ideal

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring gives the formulas, the share definitions with the Gupta and Theil naming, the link to SMAdecomposition and the constant-series behavior.
  - Impact: Callers can read how the components relate to SMAdecomposition and when the result is defined.
  - Recommended future action: None.

<a id="metric-nsedecomposition"></a>
### `NSEdecomposition`: Murphy NSE Decomposition

- Registered method: `nse_decomposition`
- Category: diagnostic and decomposition
- Return shape: 4-tuple (SS, A, B, C)
- Implemented range: SS (-inf, 1]; A [0, 1]; B and C [0, inf)
- Ideal value: (1, 1, 0, 0)

#### Implemented behavior

- Formula: SS = 1 - MSE / s_x^2; A = r^2; B = (r - s_f / s_x)^2; C = ((mean(f) - mean(x)) / s_x)^2; SS = A - B - C; population (1/N) SD, f = predictions, x = observations.
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns (1, 1, 0, 0), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy mean, corrcoef

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed. Both series are scaled by the largest absolute value first, so huge or tiny values do not overflow or underflow. All four values are unitless, so the scale is not undone.
- Zero inputs or denominators: s_x = 0 gives all NaN with a MetricWarning. Exact agreement returns (1, 1, 0, 0) by rule.
- Negative inputs: Accepted.
- Constant series: Constant observations give all NaN with a MetricWarning. Constant predictions with varying observations: r is undefined so A and B are NaN, while SS and C stay defined.
- No data after preprocessing: Construction raises ValueError. Fewer than 2 points gives NaN with a MetricWarning.

#### Scientific basis

- Canonical or reference definition: The MSE skill score against the sample mean of the observations equals the squared correlation minus the squared conditional bias minus the squared unconditional bias.
- References:
  - [Skill scores based on the mean square error and their relationships to the correlation coefficient](https://doi.org/10.1175/1520-0493(1988)116<2417:SSBOTM>2.0.CO;2), Murphy (1988), primary. Supports: Eq 11-12 define the skill score against the sample mean and its split into A, B and C.
  - [Decomposition of the mean squared error and NSE performance criteria: Implications for improving hydrological modelling](https://doi.org/10.1016/j.jhydrol.2009.08.003), Gupta, Kling, Yilmaz and Martinez (2009), primary. Supports: Eq 3-4 write NSE as 2 * alpha * r - alpha^2 - beta_n^2, the same sum.
- Known variants:
  - SS equals NSE (nash_sutcliffe_efficiency) in this library.

#### Characterization and tests

- Ordinary case: Observations [1,2,3,4] and predictions [2,2,5,3] give (-0.2, 0.3, 0.3, 0.2).
- Edge case: Constant observations give all NaN with a warning; constant predictions give (SS, NaN, NaN, C); exact agreement returns (1, 1, 0, 0).
- Existing tests:
  - None
- Characterization tests:
  - tests/test_ks_murphy_decompositions.py::test_nse_hand_example
  - tests/test_ks_murphy_decompositions.py::test_nse_parts_and_equals_nse
  - tests/test_ks_murphy_decompositions.py::test_nse_constant_observations_all_nan_with_warning
  - tests/test_ks_murphy_decompositions.py::test_nse_constant_predictions_partial_nan
  - tests/test_ks_murphy_decompositions.py::test_nse_fewer_than_two_points_nan
  - tests/test_ks_murphy_decompositions.py::test_nan_pairs_dropped
  - tests/test_ks_murphy_decompositions.py::test_perfect_forecast_returns_ideal

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring names Murphy's terms, the equivalent alpha and beta_n form, the equality with NSE and the partial-NaN case.
  - Impact: Callers can read how SS relates to NSE and which components stay defined for constant predictions.
  - Recommended future action: None.

<a id="metric-peaktiming"></a>
### `PeakTiming`: Peak Timing Error

- Registered method: `peak_timing`
- Category: trend and direction
- Return shape: 2-tuple (mean |offset|, number of peaks used)
- Implemented range: mean |offset| [0, window]; count integer >= 1; or (NaN, 0)
- Ideal value: 0 and the peak count (the 0 applies to the first entry; the second entry is the number of peaks used and has no ideal)

#### Implemented behavior

- Formula: Observed peaks = scipy.signal.find_peaks(obs, distance=distance, prominence=std(obs)) (population std; prominence argument overrides). Peaks with i - window < 0 or i + window >= N are dropped. Predicted peak index j = i when pred[i] > pred[i-1] and pred[i] > pred[i+1], else the first argmax of pred[i-window : i+window+1]. offset = j - i Result = (mean |offset|, number of peaks). With a flat-topped observed peak, the first point of a plateau of equal predictions wins the tie: for obs [0.25, 0.25, 0.5, 0.5, 0.5, 0.25, 0.25] (observed peak at index 3), pred [0.125, 0.25, 0.5, 0.5, 0.5, 0.25, 0.25] has the same plateau but gets offset 1 (predicted peak at index 2), where pred equal to obs gets 0.
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs; the series is not resampled, so dropped interior pairs make the time steps uneven and a MetricWarning says so.
  - Validate window, distance (integers >= 1, no bool) and prominence (None or finite number >= 0) before any computation.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns (0, peaks used), or (0, 0) when the formula is undefined, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns (NaN, 0) with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - scipy.signal.find_peaks
  - NumPy std, argmax

#### Parameters

| Name | Default | Accepted types | Validation | Invalid behavior |
| --- | --- | --- | --- | --- |
| `window` | `3` | int excluding bool, numpy integer | Must be an integer >= 1. | Raises ValueError. |
| `distance` | `100` | int excluding bool, numpy integer | Must be an integer >= 1. | Raises ValueError. |
| `prominence` | `None` | None, real number excluding bool | None (standard deviation of the observations) or a finite number >= 0. | Raises ValueError. |

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed first. A MetricWarning reports the removal and adds that inner gaps make the time steps uneven. Unlike NeuralHydrology, no date-based check skips peaks near a gap.
- Zero inputs or denominators: Fewer than 2 * window + 1 points, no observed peak passing the filters, or every peak within window of an end gives (NaN, 0) with a MetricWarning, except exact agreement (zero offset by rule).
- Negative inputs: Accepted; only the positions of peaks matter.
- Constant series: Constant observations have no peaks and give (NaN, 0). Constant predictions give offsets from the first argmax in each window.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Observed peaks are local maxima kept at least 100 time steps apart. The simulated peak is the highest value within +/- 3 days of each observed peak. The metric is the mean offset over all peaks.
- References:
  - [A note on leveraging synergy in multiple meteorological data sets with deep learning for rainfall-runoff modeling](https://doi.org/10.5194/hess-25-2685-2021), Kratzert, Klotz, Hochreiter and Nearing (2021), primary. Supports: Appendix B defines the peak timing error: observed peaks by local-maximum search with a minimum distance of 100 time steps, simulated peak as the highest value within +/- 3 d, and the average offset over all peaks.
  - [NeuralHydrology mean_peak_timing](https://github.com/neuralhydrology/neuralhydrology), NeuralHydrology developers (2021), authoritative. Supports: Reference implementation (BSD-3-Clause), neuralhydrology/evaluation/metrics.py: find_peaks with distance 100 and prominence std(obs), peaks within window of an end skipped, simulated peak taken at the observed index when it is a strict local maximum, else the argmax in the window, mean of absolute offsets. This library follows that rule and returns the same mean absolute offset.
- Known variants:
  - The paper text takes the highest simulated value in the window; NeuralHydrology keeps the observed index when the simulation has a strict local maximum there. They differ only when a higher value lies elsewhere in the window.
  - The paper and NeuralHydrology report the mean absolute offset only; this library returns the same value and no signed mean.
  - NeuralHydrology also skips peaks next to date gaps; this library has no dates and warns instead.
  - The defaults (3 days, 100 steps) come from daily streamflow and need adapting to other time steps.

#### Characterization and tests

- Ordinary case: A sine series of period 120 over 600 steps has 5 observed peaks; predictions shifted late or early by 2 steps both give (2, 5).
- Edge case: Constant observations or a series shorter than 2 * window + 1 points give (NaN, 0) with a MetricWarning; a shift larger than window counts as an offset of window; exact agreement returns (0, number of peaks).
- Existing tests:
  - None
- Characterization tests:
  - tests/test_peak_timing.py::test_late_and_early_shift
  - tests/test_peak_timing.py::test_perfect_forecast_returns_zero_offsets_and_peak_count
  - tests/test_peak_timing.py::test_shift_beyond_window_is_capped_at_window
  - tests/test_peak_timing.py::test_no_peaks_is_nan_with_warning
  - tests/test_peak_timing.py::test_argument_validation
  - tests/test_peak_timing.py::test_nan_gaps_warn
  - tests/test_peak_timing.py::test_matches_independent_reference_on_random_smooth_series
  - tests/test_peak_timing.py::test_local_maximum_rule_differs_from_window_argmax
  - tests/test_peak_timing.py::test_plateau_peak_of_a_perfect_forecast_is_zero
  - tests/test_peak_timing.py::test_late_peak_outside_a_flat_window_counts_as_the_window_size
  - tests/test_peak_timing.py::test_tuple_has_two_elements_and_the_count_is_not_rankable
  - tests/test_peak_timing.py::test_mean_absolute_offset_matches_the_definition

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring states the peak rule, the defaults and their origin, the cap at window, the difference from the paper wording, and the undefined cases.
  - Impact: Callers can read which peaks are scored and adapt window and distance to their time step.
  - Recommended future action: None.

<a id="metric-mspaef"></a>
### `MSPAEF`: Modified Spatial Efficiency

- Registered method: `modified_spatial_efficiency`
- Category: efficiency and environmental evaluation
- Return shape: 5-tuple (MSPAEF, r, NRMSE, G, D)
- Implemented range: score (-infinity, 1]; r [-1, 1]; NRMSE, G, D [0, infinity)
- Ideal value: (1, 1, 0, 0, 0)

#### Implemented behavior

- Formula: 1 - sqrt((r-1)^2 + NRMSE^2 + G^2 + D^2)/sqrt(4); r = Pearson correlation; NRMSE = sqrt(mean((pred-obs)^2))/IQR_obs; G = |mean(pred)-mean(obs)|/IQR_obs; D = sqrt((s^2-1)^2 + (1/s^2-1)^2), s = std(pred)/std(obs) with ddof 0; IQR_obs = P75 - P25 of the observations (numpy.percentile, linear).
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the ideal tuple (1, 1, 0, 0, 0), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN components with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy percentile, corrcoef, histogram

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed.
- Zero inputs or denominators: IQR_obs of 0 or a zero standard deviation of either series gives NaN components with a MetricWarning. Fewer than 2 points also gives NaN.
- Negative inputs: Accepted; the observation and prediction means may be zero.
- Constant series: A constant series gives NaN components with a MetricWarning; exact constant agreement returns (1, 1, 0, 0, 0) by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: The paper combines correlation, IQR-normalized RMSE, IQR-normalized mean bias and a symmetric standard deviation ratio term into one Euclidean distance, divided by sqrt(4) so that the distance scale matches the number of terms.
- References:
  - [Modified Spatial Efficiency (MSPAEF)](https://doi.org/10.5194/gmd-19-345-2026), Karpasitis, Hadjinicolaou and Zittis (2026), primary. Supports: Geoscientific Model Development 19:345-367, Eq. 7-9 define the score and its components; Appendix A3 gives it as a distance with best value 0.
  - [Authors' code, Metric_counterexample.py](https://doi.org/10.5281/zenodo.15094921), Karpasitis, Hadjinicolaou and Zittis (2025), authoritative. Supports: Zenodo archive (CC BY 4.0), line 190: the same combination with the standard deviation ratio taken as obs over model, which gives the same D.
- Known variants:
  - The paper's Appendix A3 and the authors' code report a distance with best value 0; this library reports one minus that distance (Eq. 7) so that 1 is best.
  - The authors take the standard deviation ratio as obs over model; D is the same for s and 1/s.
  - No area weighting; spatial maps are passed flattened.

#### Characterization and tests

- Ordinary case: Observations 1 to 5 and predictions 2 times that give r = 1, NRMSE^2 = 11/4, G = 1.5, D^2 = 9.5625 and score 1 - 0.5*sqrt(14.5625).
- Edge case: An observation IQR of 0 or a constant series returns NaN components with a MetricWarning; predictions equal to observations plus half the IQR give 1 - 0.5*sqrt(0.5).
- Existing tests:
  - None
- Characterization tests:
  - tests/test_spatial_efficiency.py::test_mspaef_hand_computed_example
  - tests/test_spatial_efficiency.py::test_mspaef_half_iqr_shift_example
  - tests/test_spatial_efficiency.py::test_mspaef_matches_the_authors_formula
  - tests/test_spatial_efficiency.py::test_mspaef_d_is_the_same_for_s_and_one_over_s
  - tests/test_spatial_efficiency.py::test_perfect_forecast_gives_best_values
  - tests/test_spatial_efficiency.py::test_zero_iqr_is_undefined_for_mspaef_only
  - tests/test_spatial_efficiency.py::test_constant_series_are_undefined

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring states the 1-minus form, the component order, the IQR percentile rule, the undefined cases and the match to the authors' code.
  - Impact: Callers can read the formula, the component order, the undefined cases and the difference from the published code in the docstring.
  - Recommended future action: None.

<a id="metric-spaef"></a>
### `SPAEF`: Spatial Efficiency

- Registered method: `spatial_efficiency`
- Category: efficiency and environmental evaluation
- Return shape: 4-tuple (SPAEF, correlation, CV ratio, histogram intersection)
- Implemented range: score (-infinity, 1]; a [-1, 1]; b real (can be negative with a negative mean); g [0, 1]
- Ideal value: (1, 1, 1, 1)

#### Implemented behavior

- Formula: 1 - sqrt((a-1)^2 + (b-1)^2 + (g-1)^2); a = Pearson correlation; b = (std(pred)/mean(pred))/(std(obs)/mean(obs)); g = sum(min(K, L))/sum(K) with K, L the histogram counts of the z-scores of obs and pred on n_bins common equal-width bins spanning both z-score sets; n_bins default int(round(sqrt(N))), at least 1; population std.
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the ideal tuple (1, 1, 1, 1), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN components with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy percentile, corrcoef, histogram

#### Parameters

| Name | Default | Accepted types | Validation | Invalid behavior |
| --- | --- | --- | --- | --- |
| `n_bins` | `None` | None, int excluding bool, numpy integer | None (int(round(sqrt(N))), at least 1) or an integer >= 1. | Raises ValueError. |

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed.
- Zero inputs or denominators: A zero observation or prediction mean (up to rounding) or a zero standard deviation gives NaN components with a MetricWarning.
- Negative inputs: Accepted unless a mean is zero; the coefficient of variation changes sign with a negative mean.
- Constant series: A constant series gives NaN components with a MetricWarning; exact constant agreement returns (1, 1, 1, 1) by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: SPAEF combines the Pearson correlation, the ratio of the coefficients of variation (model over observation), and the intersection of the histograms of the z-scores of both maps.
- References:
  - [Combining satellite data and appropriate objective functions for improved spatial pattern performance of a distributed hydrologic model](https://doi.org/10.5194/hess-22-1299-2018), Demirel, Mai, Mendiguren, Koch, Samaniego and Stisen (2018), primary. Supports: Hydrology and Earth System Sciences 22:1299-1315, Sect. 4.1, Eq. 7 define SPAEF.
  - [The SPAtial EFficiency metric (SPAEF): multiple-component evaluation of spatial patterns for optimization of hydrological models](https://doi.org/10.5194/gmd-11-1873-2018), Koch, Demirel and Stisen (2018), primary. Supports: Geoscientific Model Development 11:1873-1886 tests SPAEF and gives the CV ratio as model over observation.
  - [spaef](https://github.com/cuneyd/spaef), Demirel (2018), authoritative. Supports: Authors' reference code (MIT): n bins default round(sqrt(N)); it bins each map over its own range, which this library does not copy.
- Known variants:
  - The authors' Python code bins each z-score map over its own range; this library uses common bins over both (the papers say n common bins).
  - Later work uses the CV ratio as observation over model; this library follows the GMD paper (model over observation).
  - The result depends on n_bins.

#### Characterization and tests

- Ordinary case: Observations [1, 2, 3, 4] and predictions [1, 2, 3, 10] give a = 14/sqrt(250), b = 0.625*sqrt(10), g = 0.75 with 2 bins.
- Edge case: A zero mean or a constant series returns NaN components with a MetricWarning; multiplying the predictions by a positive constant leaves the score unchanged.
- Existing tests:
  - None
- Characterization tests:
  - tests/test_spatial_efficiency.py::test_spaef_hand_computed_example
  - tests/test_spatial_efficiency.py::test_spaef_and_esp_ignore_a_constant_scale_factor_on_predictions
  - tests/test_spatial_efficiency.py::test_spaef_bins_default_and_validation
  - tests/test_spatial_efficiency.py::test_spaef_histogram_part_uses_common_bins
  - tests/test_spatial_efficiency.py::test_perfect_forecast_gives_best_values
  - tests/test_spatial_efficiency.py::test_zero_mean_is_undefined_for_cv_based_scores
  - tests/test_spatial_efficiency.py::test_constant_series_are_undefined

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring states the common-bin rule, the default bins, the CV ratio direction and the undefined cases.
  - Impact: Callers can read the formula, the component order, the undefined cases and the difference from the published code in the docstring.
  - Recommended future action: None.

<a id="metric-esp"></a>
### `Esp`: Spatial Pattern Efficiency

- Registered method: `spatial_pattern_efficiency`
- Category: efficiency and environmental evaluation
- Return shape: 4-tuple (Esp, Spearman correlation, CV ratio, z-score term)
- Implemented range: score (-infinity, 1]; rs [-1, 1]; g real; a (-infinity, 1]
- Ideal value: (1, 1, 1, 1)

#### Implemented behavior

- Formula: 1 - sqrt((rs-1)^2 + (g-1)^2 + (a-1)^2); rs = Spearman rank correlation (average ranks for ties); g = (std(pred)/mean(pred))/(std(obs)/mean(obs)); a = 1 - sqrt(mean((zP-zO)^2)), z = (x-mean)/std with ddof 0.
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the ideal tuple (1, 1, 1, 1), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN components with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - scipy.stats.spearmanr, NumPy

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed.
- Zero inputs or denominators: A zero observation or prediction mean (up to rounding) or a zero standard deviation gives NaN components with a MetricWarning.
- Negative inputs: Accepted unless a mean is zero; the coefficient of variation changes sign with a negative mean.
- Constant series: A constant series gives NaN components with a MetricWarning; exact constant agreement returns (1, 1, 1, 1) by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Esp combines the Spearman rank correlation, the ratio of coefficients of variation and the root mean square difference of the standardized values.
- References:
  - [Improving the predictive skill of a distributed hydrological model by calibration on spatial patterns with multiple satellite data sets](https://doi.org/10.1029/2019WR026085), Dembélé, Hrachowitz, Savenije, Mariéthoz and Schaefli (2020), primary. Supports: Water Resources Research 56(1):e2019WR026085, Eq. 4-7 define Esp. The paper does not state how ties are ranked.
- Known variants:
  - Tie handling is not stated in the paper; this library uses average ranks (scipy.stats.spearmanr).
  - Like SPAEF, the CV ratio is model over observation.

#### Characterization and tests

- Ordinary case: Observations [1, 2, 3, 4] and predictions [1, 2, 3, 10] give rs = 1, g = 0.625*sqrt(10) and a = 1 - sqrt(2 - 2r) with r = 14/sqrt(250).
- Edge case: A zero mean or a constant series returns NaN components with a MetricWarning; ties use average ranks.
- Existing tests:
  - None
- Characterization tests:
  - tests/test_spatial_efficiency.py::test_esp_hand_computed_example
  - tests/test_spatial_efficiency.py::test_esp_uses_average_ranks_for_ties
  - tests/test_spatial_efficiency.py::test_spaef_and_esp_ignore_a_constant_scale_factor_on_predictions
  - tests/test_spatial_efficiency.py::test_perfect_forecast_gives_best_values
  - tests/test_spatial_efficiency.py::test_zero_mean_is_undefined_for_cv_based_scores
  - tests/test_spatial_efficiency.py::test_constant_series_are_undefined

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring states the tie rule, the component order and the undefined cases.
  - Impact: Callers can read the formula, the component order, the undefined cases and the difference from the published code in the docstring.
  - Recommended future action: None.

<a id="metric-waspaef"></a>
### `WASPAEF`: Wasserstein Spatial Efficiency

- Registered method: `wasserstein_spatial_efficiency`
- Category: efficiency and environmental evaluation
- Return shape: 4-tuple (WASPAEF, correlation, SD ratio, Wasserstein term)
- Implemented range: score [0, infinity); r [-1, 1]; c [0, infinity); phi [0, infinity)
- Ideal value: (0, 1, 1, 0)

#### Implemented behavior

- Formula: sqrt((r-1)^2 + (c-1)^2 + phi^2); r = Pearson correlation; c = std(pred)/std(obs); phi = sqrt(mean((sort(zp)+g-sort(zo))^2)) = sqrt(g^2 + mean((sort(zp)-sort(zo))^2)); zo = (obs-mean(obs))/std(obs), zp = (pred-mean(pred))/std(pred), g = (mean(pred)-mean(obs))/std(obs) (each series centred and scaled to SD 1, mean gap in observation SD units); population std. Computed on each series divided by its own max |x| (r and the z-scores do not change, up to rounding; precision falls when a series' spread is about 1e-12 of its largest value or less); c and g use the ratio of the two maxima to restore the common scale.
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Raise ValueError if no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the ideal tuple (0, 1, 1, 0), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN components with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy corrcoef, sort, hypot

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed.
- Zero inputs or denominators: Fewer than 2 points or a zero standard deviation gives NaN components with a MetricWarning.
- Negative inputs: Accepted; only the squared mean gap enters phi.
- Constant series: A constant series gives NaN components with a MetricWarning; exact constant agreement returns (0, 1, 1, 0) by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: WASPAEF combines the Pearson correlation, the ratio of standard deviations (model over reference) and a Wasserstein distance of order 2 between the series centred and scaled to unit variance, plus the mean gap in observation SD units.
- References:
  - [Comparison of indicators to evaluate the performance of climate models](https://doi.org/10.1002/joc.8619), Gomez, Barboza, Hidalgo and Alfaro (2024), primary. Supports: International Journal of Climatology 44(13):4907-4924, Sect. 2.1.3-2.1.4 define the score and the Wasserstein distance of order p.
  - [Modified Spatial Efficiency (MSPAEF)](https://doi.org/10.5194/gmd-19-345-2026), Karpasitis, Hadjinicolaou and Zittis (2026), authoritative. Supports: Geoscientific Model Development 19:345-367 calls the score WSPAEF; its text computes phi on unscaled values and its code uses 1 - 1/std_ratio and a scipy order-1 Wasserstein distance on 100-bin histograms of the raw values.
- Known variants:
  - The paper prints the distance as an unsorted sum without 1/n; this library sorts each series and averages (the empirical-distribution form).
  - The paper's scaling to unit variance is read here as centring and scaling each series to SD 1 with the mean gap added in observation SD units; this reproduces Gomez et al. Fig. 4 (docs/spatial-behaviour.md), and the paper's text does not state the centring.
  - Karpasitis et al. (2026) text computes phi on the original (unscaled) values; their code uses 1 - 1/std_ratio (the ratio inverted) and a scipy order-1 Wasserstein distance on 100-bin histograms of raw values.
  - Lower is better, unlike MSPAEF, SPAEF and Esp.

#### Characterization and tests

- Ordinary case: Predictions equal to observations plus one observation standard deviation give r = 1, c = 1, phi = 1 and score 1.
- Edge case: A constant series returns NaN components with a MetricWarning; exact agreement returns (0, 1, 1, 0).
- Existing tests:
  - None
- Characterization tests:
  - tests/test_spatial_efficiency.py::test_waspaef_perfect_forecast_gives_best_values
  - tests/test_spatial_efficiency.py::test_waspaef_hand_computed_shift_example
  - tests/test_spatial_efficiency.py::test_waspaef_phi_does_not_depend_on_n
  - tests/test_spatial_efficiency.py::test_waspaef_shuffling_changes_r_but_not_phi_or_c
  - tests/test_spatial_efficiency.py::test_waspaef_ignores_scaling_of_both_series
  - tests/test_spatial_efficiency.py::test_waspaef_constant_series_are_undefined
  - tests/test_spatial_efficiency.py::test_waspaef_same_constant_added_to_both_leaves_the_tuple_unchanged
  - tests/test_spatial_efficiency.py::test_waspaef_same_factor_on_both_leaves_the_tuple_unchanged
  - tests/test_spatial_efficiency.py::test_waspaef_pure_mean_shift_of_k_observation_sds_gives_phi_k
  - tests/test_spatial_efficiency.py::test_waspaef_both_forms_of_phi_agree

#### Findings and recommended future action

- `consistent`
  - Evidence: The docstring states the three library readings of the paper, the lower-is-better direction, the component order and the difference from the Karpasitis et al. code.
  - Impact: Callers can read the formula, the component order, the undefined cases and the difference from the published code in the docstring.
  - Recommended future action: None.

<a id="metric-ine"></a>
### `INE`: Information and Noise Error

- Registered method: `information_noise`
- Category: diagnostic and decomposition
- Return shape: 6-tuple (total error, information error, noise error, forecast information, anomaly correlation, activity ratio)
- Implemented range: total, IE, NE [0, infinity); FI any real number; ACC [-1, 1]; ratio [0, infinity)
- Ideal value: (0, 0, 0, 1, 1, 1)

#### Implemented behavior

- Formula: d_f = pred - clim and d_t = obs - clim (clim = 0 when None), minus their means when subtract_mean=True. With weights, every mean is sum(w_i x_i) with w normalised to sum 1; weights=None keeps equal weights. SDAF = sqrt(mean(d_f^2)), SDAV = sqrt(mean(d_t^2)), p = mean(d_f d_t), ACC = p/(SDAF SDAV), FI = p/SDAV^2, IE = |1-FI| SDAV, NE = sqrt(mean((d_f - FI d_t)^2)), total = sqrt(mean((e - mean e)^2)) (STDE) or sqrt(mean(e^2)) (RMSE) for e = pred - obs. total^2 = IE^2 + NE^2.
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity; keep the keep-mask so an array climatology is indexed to the kept points.
  - Raise ValueError when no finite pair remains.
  - Rescale pred, obs and climatology by the largest absolute value of pred and obs, and scale total, IE and NE back.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the ideal tuple (0, 0, 0, 1, 1, 1), with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy
  - _mean shim

#### Parameters

| Name | Default | Accepted types | Validation | Invalid behavior |
| --- | --- | --- | --- | --- |
| `climatology` | `None` | None, real number, array of numbers with the input shape, 1-D array with the flattened input size | Must be finite at every kept point. Complex values are rejected. | Raises ValueError for a wrong length or shape, or a non-finite value at a kept point. |
| `subtract_mean` | `True` | bool | True or False. False needs a climatology. | Raises ValueError for a non-bool, or for False with climatology=None. |
| `weights` | `None` | None (equal weights), real array with the input shape, 1-D real array with the flattened input size | Finite and non-negative at every kept point, with a positive sum there. Cut to the kept pairs, divided by the maximum, then normalised to sum 1. Boolean, complex, string and object arrays and single numbers are rejected. | Raises ValueError for a single number, a boolean, complex, string or object array, a wrong length or shape, a NaN, infinity or negative value at a kept point, or a zero sum. |

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed; a climatology or weights value at a removed pair is ignored.
- Zero inputs or denominators: SDAV = 0 gives NaN for every element with a MetricWarning. SDAF = 0 gives NaN for ACC only.
- Negative inputs: Accepted. FI is negative when ACC is negative.
- Constant series: A constant observation series has SDAV = 0 when means are subtracted, so the result is NaN; exact equality of prediction and observation returns the ideal tuple by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Bonavita and Geer (2026) split the error vector along the observed anomaly (information error) and at right angles to it (noise error), so that total^2 = IE^2 + NE^2. FI = p/a_t^2 is the signed square root of the FI of Feng et al. (2024).
- References:
  - [Forecast verification using information and noise](https://doi.org/10.1002/qj.70109), Bonavita and Geer (2026), primary. Supports: Eq. 1-15 (RMSE form) and Appendix A (mean-subtracted form, ECMWF practice), Appendix B (edge cases of FI and IE).
- Known variants:
  - Feng et al. (2024) define FI as the square of the FI used here and the forecast noise FN = r.r / a_t^2, which differs from NE.
  - Bonavita and Geer apply area weights (Eq. A1-A12); weights=None gives equal weights. A flattened 2-D field gives one pooled score, not the average of per-forecast scores of Eq. A13-A18.

#### Characterization and tests

- Ordinary case: For prediction [2,2,5,1] and observation [1,2,4,3] with means subtracted and no climatology, FI = 0.8, IE = 0.2*sqrt(1.25), NE = sqrt(1.45), total = sqrt(1.5), ACC = 1/(1.5*sqrt(1.25)).
- Edge case: A constant observation series returns NaN with a MetricWarning; identical series return (0, 0, 0, 1, 1, 1) by rule.
- Existing tests:
  - tests/test_information_noise.py::test_hand_worked_example_centred
- Characterization tests:
  - tests/test_information_noise.py::test_matches_error_sources_at_lag_zero
  - tests/test_information_noise.py::test_pythagoras_identity
  - tests/test_information_noise.py::test_weights_match_independent_reference
  - tests/test_information_noise.py::test_integer_weights_equal_repeated_pairs
  - tests/test_information_noise.py::test_weights_validation
  - tests/test_information_noise.py::test_rank_cuts_weights_to_kept_pairs

#### Findings and recommended future action

- `consistent`
  - Evidence: tests/test_information_noise.py checks hand-worked values, the identity total^2 = IE^2 + NE^2, agreement with error_sources at lag 0, shift and scale behaviour, the weights against an independent implementation of Eq. A1-A12, and the argument checks.
  - Impact: The tuple can be read against the paper and against error_sources.
  - Recommended future action: None.

<a id="metric-eventscores"></a>
### `EventScores`: Event Scores

- Registered method: `event_scores`
- Category: diagnostic and decomposition
- Return shape: 9-tuple (FBI, POD, FAR, POFD, CSI, ETS, HSS, PSS, SEDI)
- Implemented range: FBI [0, infinity); POD, FAR, POFD, CSI [0, 1]; ETS [-1/3, 1]; HSS, PSS, SEDI [-1, 1]
- Ideal value: (1, 1, 0, 0, 1, 1, 1, 1, 1)

#### Implemented behavior

- Formula: Event with direction above (default) = value >= threshold (inclusive=True) or > threshold (inclusive=False). Event with direction below = value <= threshold (inclusive=True) or < threshold (inclusive=False). The rule applies to both series. a = hits, b = false alarms, c = misses, d = correct negatives, T = a+b+c+d, H = a/(a+c), F = b/(b+d). FBI = (a+b)/(a+c), POD = H, FAR = b/(a+b), POFD = F, CSI = a/(a+b+c), ETS = (a - a_r)/(a+b+c - a_r) with a_r = (a+b)(a+c)/T, HSS = 2(ad - bc)/[(a+c)(c+d) + (a+b)(b+d)], PSS = H - F, SEDI = [ln F - ln H - ln(1-F) + ln(1-H)] / [ln F + ln H + ln(1-F) + ln(1-H)].
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Drop every pair containing NaN or infinity; raise ValueError when no finite pair remains.
  - Classify each kept observation and prediction as event or non-event against the threshold. No rescaling is applied, because the threshold is in data units.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the ideal tuple, with a MetricWarning only when the series hold no event or only events; otherwise an undefined component is NaN with one MetricWarning and the defined components are returned.
- Dependencies:
  - NumPy
  - math

#### Parameters

| Name | Default | Accepted types | Validation | Invalid behavior |
| --- | --- | --- | --- | --- |
| `threshold` | `None` | finite real number in data units | Required. bool, complex, non-finite values, other types and None are rejected. | Raises ValueError. |
| `inclusive` | `True` | bool | True: event is value >= threshold (direction="above") or value <= threshold (direction="below"). False: event is value > threshold (above) or value < threshold (below). | Raises ValueError for a non-bool. |
| `direction` | `above` | str | Keyword-only. Exactly "above" or "below". "below" is a direct comparison, not a negation of the data. | Raises ValueError for any other value, including None, a wrong case and a non-str. |

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before the events are counted.
- Zero inputs or denominators: a+c = 0 gives NaN for FBI, POD, PSS and SEDI. b+d = 0 gives NaN for POFD, PSS and SEDI. a+b = 0 gives NaN for FAR. a+b+c = 0 gives NaN for CSI and ETS. A zero ETS or HSS denominator (every pair a hit, or every pair a correct negative) gives NaN for that score. SEDI is NaN when H or F is 0 or 1, except that SEDI is 1 when b = c = 0 with a > 0 and d > 0 (the library convention for a table without misses or false alarms; verif and MET return NaN there). The other components are returned.
- Negative inputs: Accepted. The threshold may be negative.
- Constant series: A constant series is all events or all non-events, so several components are NaN.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Scores of the 2x2 contingency table of a deterministic binary forecast, as defined in Hogan and Mason (2012). PSS is Peirce (1884), ETS is Gilbert (1884), HSS is Heidke (1926), SEDI is Ferro and Stephenson (2011).
- References:
  - [Deterministic forecasts of binary events](https://doi.org/10.1002/9781119960003.ch3), Hogan and Mason (2012), primary. Supports: Definitions of FBI, POD, FAR, POFD, CSI, ETS, HSS and PSS.
  - [Extremal dependence indices: improved verification measures for deterministic forecasts of rare binary events](https://doi.org/10.1175/WAF-D-10-05030.1), Ferro and Stephenson (2011), primary. Supports: SEDI.
  - [The numerical measure of the success of predictions](https://doi.org/10.1126/science.ns-4.93.453.b), Peirce (1884), primary. Supports: PSS.
  - Finley's tornado predictions, American Meteorological Journal 1(5):166-172, Gilbert (1884), primary. Supports: ETS and CSI.
  - [Berechnung des Erfolges und der Guete der Windstaerkevorhersagen im Sturmwarnungsdienst](https://doi.org/10.1080/20014422.1926.11881138), Heidke (1926), primary. Supports: HSS.
- Known variants:
  - PSS is also called the Hanssen-Kuipers discriminant and the true skill statistic. It is not the TSS of this library, which is the Taylor Skill Score.
  - HSS equals Cohen's kappa for a 2x2 table.
  - CSI equals FoM / 100 when both series hold only 0 and 1 and the threshold is in (0, 1].

#### Characterization and tests

- Ordinary case: For a = 50, b = 20, c = 10, d = 120: FBI = 7/6, POD = 5/6, FAR = 2/7, POFD = 1/7, CSI = 5/8, ETS = 29/59, HSS = 29/44, PSS = 29/42, SEDI = 0.8348. The values agree with the scores package (version 2.7.0) to 3e-16 on 600 random tables.
- Edge case: With no observed event, FBI, POD, PSS and SEDI are NaN with a MetricWarning and the other components are returned. Identical series with events and non-events return the ideal tuple without a warning. Identical series with no event or only events return it with a MetricWarning.
- Existing tests:
  - tests/test_event_scores.py::test_hand_computed_table
- Characterization tests:
  - tests/test_event_scores.py::test_zero_denominators
  - tests/test_event_scores.py::test_perfect_forecast

#### Findings and recommended future action

- `consistent`
  - Evidence: tests/test_event_scores.py checks a hand-computed table, the inclusive and exclusive threshold, dropped NaN pairs, each zero-denominator case, the argument checks, the perfect forecast, the ranking path and all_metrics.
  - Impact: The nine scores can be read against the definitions in Hogan and Mason (2012).
  - Recommended future action: None.

<a id="metric-classscores"></a>
### `ClassScores`: Classification Scores

- Registered method: `class_scores`
- Category: diagnostic and decomposition
- Return shape: 10-tuple (TNR, NPV, FOR, LR-, ACC, F1, F2, MCC, MK, BA)
- Implemented range: TNR, NPV, FOR, ACC, F1, F2, BA [0, 1]; LR- [0, infinity); MCC, MK [-1, 1]
- Ideal value: (1, 1, 0, 0, 1, 1, 1, 1, 1, 1)

#### Implemented behavior

- Formula: Event with direction above (default) = value >= threshold (inclusive=True) or > threshold (inclusive=False). Event with direction below = value <= threshold (inclusive=True) or < threshold (inclusive=False). The rule applies to both series. a = hits, b = false alarms, c = misses, d = correct negatives, T = a+b+c+d. TNR = d/(b+d), NPV = d/(c+d), FOR = c/(c+d), LR- = [c/(a+c)]/[d/(b+d)], ACC = (a+d)/T, F1 = 2a/(2a+b+c), F2 = 5a/(5a+4c+b) (F_beta = (1+beta^2)a/[(1+beta^2)a+beta^2 c+b] with beta = 2), MCC = (ad-bc)/sqrt[(a+b)(a+c)(b+d)(c+d)], MK = a/(a+b) + d/(c+d) - 1, BA = [a/(a+c) + d/(b+d)]/2.
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Drop every pair containing NaN or infinity; raise ValueError when no finite pair remains.
  - Classify each kept observation and prediction as event or non-event against the threshold. No rescaling is applied, because the threshold is in data units.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the ideal tuple, with a MetricWarning only when the formulas give NaN (series with no event or only events); otherwise an undefined component is NaN with one MetricWarning and the defined components are returned.
- Dependencies:
  - NumPy
  - math

#### Parameters

| Name | Default | Accepted types | Validation | Invalid behavior |
| --- | --- | --- | --- | --- |
| `threshold` | `None` | finite real number in data units | Required. bool, complex, non-finite values, other types and None are rejected. | Raises ValueError. |
| `inclusive` | `True` | bool | True: event is value >= threshold (direction="above") or value <= threshold (direction="below"). False: event is value > threshold (above) or value < threshold (below). | Raises ValueError for a non-bool. |
| `direction` | `above` | str | Keyword-only. Exactly "above" or "below". "below" is a direct comparison, not a negation of the data. | Raises ValueError for any other value, including None, a wrong case and a non-str. |

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before the events are counted.
- Zero inputs or denominators: a+c = 0 gives NaN for LR-, MCC and BA. b+d = 0 gives NaN for TNR, LR-, MCC and BA. a+b = 0 gives NaN for MCC and MK. c+d = 0 gives NaN for NPV, FOR, MCC and MK. d = 0 gives NaN for LR-. a+b+c = 0 gives NaN for F1 and F2. ACC is always defined. The other components are returned. F1 and F2 are written with the counts (2a/(2a+b+c)), which keeps them defined whenever a+b+c > 0.
- Negative inputs: Accepted. The threshold may be negative.
- Constant series: A constant series is all events or all non-events, so several components are NaN.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Scores of the 2x2 contingency table of a binary classifier. MCC is the phi coefficient of Matthews (1975). F1 and F2 are F_beta of van Rijsbergen (1979) for beta = 1 and 2. MK is the markedness of Powers (2011). BA is the balanced accuracy of Brodersen et al. (2010). LR- and the other table scores follow Naser and Alavi (2023), Table 2. The weighted average class accuracy of Bhowan et al. (2012) with weight 1/2 is BA, and Hamming loss for one binary label is 1 - ACC, so neither is a separate component.
- References:
  - [Comparison of the predicted and observed secondary structure of T4 phage lysozyme](https://doi.org/10.1016/0005-2795(75)90109-9), Matthews (1975), primary. Supports: MCC.
  - [Information Retrieval, 2nd ed.](https://www.dcs.gla.ac.uk/Keith/Preface.html), van Rijsbergen (1979), primary. Supports: F-measure and F_beta.
  - [Evaluation: from precision, recall and F-measure to ROC, informedness, markedness and correlation](https://doi.org/10.48550/arXiv.2010.16061), Powers (2011), primary. Supports: Markedness, informedness and MCC squared = informedness x markedness.
  - [The balanced accuracy and its posterior distribution](https://doi.org/10.1109/ICPR.2010.764), Brodersen, Ong, Stephan and Buhmann (2010), primary. Supports: BA.
  - [Developing new fitness functions in genetic programming for classification with unbalanced data](https://doi.org/10.1109/TSMCB.2011.2167144), Bhowan, Johnston and Zhang (2012), primary. Supports: Average class accuracy, Eq. (2): W TP/(TP+FN) + (1-W) TN/(TN+FP).
  - [Multilabel prediction with probability sets: the Hamming loss case](https://doi.org/10.1007/978-3-319-08855-6_50), Destercke (2014), primary. Supports: Hamming loss.
  - [Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences](https://doi.org/10.1007/s44150-021-00015-8), Naser and Alavi (2023), secondary. Supports: List of the scores (Table 2, rows 2, 4, 7, 9, 11, 12, 13, 15, 16, 34, 37, 39). The paper prints FOR as FDR with denominator FN + TPN, MCC with TN + PN, F_beta without brackets around 1 + beta^2, and the first term of ACA as TP/(TP+FP). The code follows the original sources.
- Known variants:
  - TNR equals 1 - POFD of EventScores. NPV + FOR = 1. MK = 1 - FAR - FOR. BA = (POD + TNR)/2 = (PSS + 1)/2. MCC squared = PSS x MK.
  - ACA (Naser and Alavi 2023, row 16) with the weight W = 0.5 is BA. Other weights are not computed.
  - Hamming loss for one binary label is (b + c)/T = 1 - ACC.
  - F1 = 2 CSI/(1 + CSI) with CSI of EventScores.
  - EventScores already holds TPR (POD), FPR (POFD), PPV (1 - FAR), FDR (FAR), informedness (PSS) and Cohen's kappa (HSS).

#### Characterization and tests

- Ordinary case: For a = 50, b = 20, c = 10, d = 120: TNR = 6/7, NPV = 12/13, FOR = 1/13, LR- = 7/36, ACC = 0.85, F1 = 10/13, F2 = 25/31, MCC = 0.66339, MK = 58/91, BA = 71/84. ACC, F1, F2, MCC, BA, NPV, TNR and LR- (and LR+ of DiagRatios) agree with scikit-learn (version 1.7.0) to 1e-12 on 300 random tables. FOR and MK are checked through identities in tests/test_class_scores.py.
- Edge case: With no observed event, LR-, MCC and BA are NaN with a MetricWarning and the other components are returned. Identical series that hold events and non-events return the ideal tuple without a warning.
- Existing tests:
  - tests/test_class_scores.py::test_hand_computed_table
- Characterization tests:
  - tests/test_class_scores.py::test_zero_denominators
  - tests/test_class_scores.py::test_perfect_forecast_returns_the_best_tuple
  - tests/test_class_scores.py::test_equivalence_identities

#### Findings and recommended future action

- `consistent`
  - Evidence: tests/test_class_scores.py checks a hand-computed table, each zero-denominator case, the perfect forecast, the identities with EventScores, scikit-learn on random tables, the inclusive and exclusive threshold, the argument checks, dropped NaN pairs, all_metrics and the ranking path.
  - Impact: The ten scores can be read against the definitions in Matthews (1975), van Rijsbergen (1979), Powers (2011) and Brodersen et al. (2010).
  - Recommended future action: None.

<a id="metric-diagratios"></a>
### `DiagRatios`: Diagnostic Ratios

- Registered method: `diagnostic_ratios`
- Category: diagnostic and decomposition
- Return shape: 2-tuple (LR+, DOR)
- Implemented range: LR+, DOR [0, infinity)
- Ideal value: No fixed ideal

#### Implemented behavior

- Formula: Event with direction above (default) = value >= threshold (inclusive=True) or > threshold (inclusive=False). Event with direction below = value <= threshold (inclusive=True) or < threshold (inclusive=False). The rule applies to both series. a = hits, b = false alarms, c = misses, d = correct negatives. LR+ = [a/(a+c)]/[b/(b+d)] = a(b+d)/[b(a+c)]. DOR = ad/(bc), which equals LR+/LR- where both are defined.
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Drop every pair containing NaN or infinity; raise ValueError when no finite pair remains.
  - Classify each kept observation and prediction as event or non-event against the threshold. No rescaling is applied, because the threshold is in data units.
  - Apply the package edge-case rule: LR+ and DOR are infinite for b = 0, so a perfect forecast gives NaN for both with one MetricWarning. The metric has no best value to return, because the library never returns an infinity.
- Dependencies:
  - NumPy

#### Parameters

| Name | Default | Accepted types | Validation | Invalid behavior |
| --- | --- | --- | --- | --- |
| `threshold` | `None` | finite real number in data units | Required. bool, complex, non-finite values, other types and None are rejected. | Raises ValueError. |
| `inclusive` | `True` | bool | True: event is value >= threshold (direction="above") or value <= threshold (direction="below"). False: event is value > threshold (above) or value < threshold (below). | Raises ValueError for a non-bool. |
| `direction` | `above` | str | Keyword-only. Exactly "above" or "below". "below" is a direct comparison, not a negation of the data. | Raises ValueError for any other value, including None, a wrong case and a non-str. |

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before the events are counted.
- Zero inputs or denominators: a+c = 0 or b = 0 gives NaN for LR+. b = 0 or c = 0 gives NaN for DOR. Both ratios are infinite where b = 0 (and DOR where c = 0), and the library returns NaN with a MetricWarning instead of an infinity. DOR is written with the counts, so it is defined when d = 0, where LR- (in ClassScores) is not.
- Negative inputs: Accepted. The threshold may be negative.
- Constant series: A constant series is all events or all non-events, so both components are NaN.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: The positive likelihood ratio TPR/FPR and the diagnostic odds ratio (TP x TN)/(FP x FN) = LR+/LR- of a binary test (Glas et al. 2003; Naser and Alavi 2023, Table 2, rows 8 and 10). Both have no finite best value, so they are kept apart from ClassScores.
- References:
  - [The diagnostic odds ratio: a single indicator of test performance](https://doi.org/10.1016/S0895-4356(03)00177-X), Glas, Lijmer, Prins, Bonsel and Bossuyt (2003), primary. Supports: DOR = (TP x TN)/(FP x FN) = LR+/LR-.
  - [Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences](https://doi.org/10.1007/s44150-021-00015-8), Naser and Alavi (2023), secondary. Supports: Table 2, rows 8 and 10.
- Known variants:
  - LR+ is POD/POFD of EventScores.
  - DOR equals LR+/LR- with LR- of ClassScores where both are defined. DOR is 1 for no skill and does not change when predictions and observations swap.

#### Characterization and tests

- Ordinary case: For a = 50, b = 20, c = 10, d = 120: LR+ = 35/6 and DOR = 30 = LR+/LR- with LR- = 7/36.
- Edge case: With no false alarm, both components are NaN with a MetricWarning, also for a perfect forecast.
- Existing tests:
  - tests/test_class_scores.py::test_diagnostic_ratios_hand_computed
- Characterization tests:
  - tests/test_class_scores.py::test_diagnostic_ratios_zero_denominators
  - tests/test_class_scores.py::test_diagnostic_ratios_perfect_forecast_is_undefined

#### Findings and recommended future action

- `consistent`
  - Evidence: tests/test_class_scores.py checks a hand-computed table, each zero-denominator case, the case d = 0 where DOR is defined and LR- is not, the perfect forecast, DOR = LR+/LR-, the argument checks, all_metrics and the ranking path with ideals.
  - Impact: The two ratios can be read against Glas et al. (2003).
  - Recommended future action: None.

<a id="metric-pinballloss"></a>
### `PinballLoss`: Pinball Loss

- Registered method: `pinball_loss`
- Category: core error
- Return shape: scalar
- Implemented range: [0, infinity)
- Ideal value: 0

#### Implemented behavior

- Formula: mean(alpha * max(obs - pred, 0) + (1 - alpha) * max(pred - obs, 0))
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy

#### Parameters

| Name | Default | Accepted types | Validation | Invalid behavior |
| --- | --- | --- | --- | --- |
| `alpha` | `None` | finite real number strictly between 0 and 1 | Required. None, bool, complex, non-finite values, values at or outside 0 and 1, and other types are rejected. | Raises ValueError. |

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before evaluation.
- Zero inputs or denominators: No denominator; exact agreement returns 0.
- Negative inputs: Accepted because only the sign of the residual and its size are used.
- Constant series: Defined as alpha or 1 - alpha times the absolute difference between constants.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: The mean check (pinball) loss at quantile level alpha. It is a nonnegative loss minimized at zero, and its expected value is minimized by the alpha-quantile of the observation distribution.
- References:
  - [Regression quantiles](https://doi.org/10.2307/1913643), Koenker and Bassett (1978), primary. Supports: Origin of the check loss. Econometrica 46(1):33-50.
  - [Strictly proper scoring rules, prediction, and estimation](https://doi.org/10.1198/016214506000001437), Gneiting and Raftery (2007), primary. Supports: Sect. 6.1, Eq. (41) and Theorem 6 give the pinball loss for alpha in (0, 1).
  - [Making and evaluating point forecasts](https://doi.org/10.1198/jasa.2011.r10138), Gneiting (2011), primary. Supports: Theorem 9: the pinball loss is consistent for the alpha-quantile.
  - [mean_pinball_loss](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_pinball_loss.html), scikit-learn maintainers (unknown), authoritative. Supports: Cross-check implementation of the mean pinball loss (BSD-3-Clause).
- Known variants:
  - Also called quantile loss, check loss and tick loss.
  - alpha = 0.5 gives MAE / 2.
  - PinballLoss(alpha) + PinballLoss(1 - alpha) = MAE.

#### Characterization and tests

- Ordinary case: For prediction 0, observation 1 and alpha = 0.9 the loss is 0.9. With the two swapped it is 0.1.
- Edge case: Exact agreement returns 0; an alpha outside (0, 1) raises ValueError.
- Existing tests:
  - tests/test_pinball_loss.py::test_direction
- Characterization tests:
  - tests/test_pinball_loss.py::test_matches_scikit_learn
  - tests/test_pinball_loss.py::test_best_constant_is_the_quantile

#### Findings and recommended future action

- `consistent`
  - Evidence: tests/test_pinball_loss.py checks the direction of the weights, the MAE identities, the best constant, scikit-learn on 200 random cases, the argument checks, dropped NaN pairs, all_metrics and the ranking path.
  - Impact: The loss can be read against Koenker and Bassett (1978) and Gneiting and Raftery (2007).
  - Recommended future action: None.

<a id="metric-mse"></a>
### `MSE`: Mean Squared Error

- Registered method: `mean_squared_error`
- Category: core error
- Return shape: scalar
- Implemented range: [0, infinity), or NaN when the result is beyond the float range
- Ideal value: 0

#### Implemented behavior

- Formula: mean((observations - predictions)^2)
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the best value, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy
  - Bottleneck nanmean when installed, otherwise NumPy nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before evaluation. A sum of squares that overflows does not give NaN: obs [1e154, 2e154, 3e154] with pred [2e154, 3e154, 4e154] gives 1e308. A pair's difference that overflows, or a result beyond the float range, returns NaN with a MetricWarning, never infinity.
- Zero inputs or denominators: No denominator; exact agreement returns 0.
- Negative inputs: Accepted because residuals are squared.
- Constant series: Defined as the squared difference between the constants.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: The arithmetic mean of squared paired residuals; a nonnegative loss minimized at zero.
- References:
  - [Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences](https://doi.org/10.1007/s44150-021-00015-8), Naser and Alavi (2023), secondary. Supports: Table 1, row 12. MSE as the mean of the squares of the errors.
  - [Another look at measures of forecast accuracy](https://doi.org/10.1016/j.ijforecast.2006.03.001), Hyndman and Koehler (2006), primary. Supports: Section 2.1 defines MSE = mean(e_t^2) and RMSE as its square root.
- Known variants:
  - The sign convention of the residual does not matter because the residual is squared.

#### Characterization and tests

- Ordinary case: Errors [1, -1, -1, 3] have squares [1, 1, 1, 9], so MSE is 3.
- Edge case: Exact agreement returns 0; residuals too large to square return NaN.
- Existing tests:
  - tests/test_review_metrics.py::test_mse_hand_computed
- Characterization tests:
  - tests/test_review_metrics.py::test_mse_sse_relations
  - tests/test_review_metrics.py::test_perfect_forecasts_reach_the_best_value

#### Findings and recommended future action

- `consistent`
  - Evidence: The implementation evaluates the mean of squared residuals, weighted by point_weights when it is set.
  - Impact: Without point_weights, MSE equals RMSE squared and SSE divided by N.
  - Recommended future action: None.

<a id="metric-sse"></a>
### `SSE`: Sum of Squared Errors

- Registered method: `sum_of_squared_errors`
- Category: core error
- Return shape: scalar
- Implemented range: [0, infinity), or NaN when squaring or summing overflows
- Ideal value: 0

#### Implemented behavior

- Formula: sum((observations - predictions)^2)
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the best value, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy
  - Bottleneck nanmean when installed, otherwise NumPy nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before evaluation. Overflow during squaring or summing returns NaN with a MetricWarning, never infinity.
- Zero inputs or denominators: No denominator; exact agreement returns 0.
- Negative inputs: Accepted because residuals are squared.
- Constant series: Defined as N times the squared difference between the constants.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: The total of squared paired residuals; a nonnegative loss minimized at zero that grows with the number of points.
- References:
  - [Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences](https://doi.org/10.1007/s44150-021-00015-8), Naser and Alavi (2023), secondary. Supports: Table 1, row 14. SSE as the sum of squared errors. The review's definition text (squared differences between each observation and its mean) does not match its own formula; the formula is used.
- Known variants:
  - The sum of squared differences between observations and their mean is the total sum of squares, not the SSE.

#### Characterization and tests

- Ordinary case: Errors [1, -1, -1, 3] have squares [1, 1, 1, 9], so SSE is 12.
- Edge case: Exact agreement returns 0; SSE equals N times MSE.
- Existing tests:
  - tests/test_review_metrics.py::test_sse_hand_computed
- Characterization tests:
  - tests/test_review_metrics.py::test_mse_sse_relations
  - tests/test_review_metrics.py::test_perfect_forecasts_reach_the_best_value

#### Findings and recommended future action

- `documentation-gap`
  - Evidence: The review words the SSE definition as squared differences from the observation mean, which contradicts its formula.
  - Impact: The formula (squared prediction errors) is implemented, and the docstring says why the review text is not followed.
  - Recommended future action: None. The docstring Notes record the discrepancy.

<a id="metric-relse"></a>
### `RelSE`: Relative Squared Error

- Registered method: `relative_squared_error`
- Category: efficiency and environmental evaluation
- Return shape: scalar
- Implemented range: [0, infinity); NaN for constant observations
- Ideal value: 0

#### Implemented behavior

- Formula: sum((observations - predictions)^2) / sum((observations - mean(observations))^2)
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the best value, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy
  - Bottleneck nanmean when installed, otherwise NumPy nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before evaluation. A ratio above about 1e308 returns NaN with a MetricWarning, never infinity.
- Zero inputs or denominators: Constant observations make the denominator 0 and give NaN; exact agreement returns 0 even then.
- Negative inputs: Accepted because residuals are squared.
- Constant series: NaN unless the predictions equal the observations.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: Squared error of the predictions relative to the squared error of the observation mean as predictor. 0 is perfect and 1 equals the observation-mean predictor.
- References:
  - [Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences](https://doi.org/10.1007/s44150-021-00015-8), Naser and Alavi (2023), secondary. Supports: Table 1, row 15. Relative squared error (the review calls it RSE). The review writes the sum in the wrong place; the ratio of two sums is used.
- Known variants:
  - Equals 1 - NSE.
  - The review abbreviates it RSE, which this library uses for the Residual Standard Error.

#### Characterization and tests

- Ordinary case: Errors [1, -1, -1, 3] have squares summing to 12, and the observations sum to 32.75 around their mean 6.25, so RelSE is 12 / 32.75.
- Edge case: Constant observations give NaN with a MetricWarning; exact agreement returns 0.
- Existing tests:
  - tests/test_review_metrics.py::test_relse_rrse_hand_computed
  - tests/test_review_metrics.py::test_relse_is_one_minus_nse
- Characterization tests:
  - tests/test_review_metrics.py::test_relse_rrse_undefined_cases
  - tests/test_review_metrics.py::test_perfect_forecasts_reach_the_best_value

#### Findings and recommended future action

- `consistent`
  - Evidence: The ratio is formed directly after scaling by the largest absolute value, so it keeps its digits where 1 - NSE would round to 0.
  - Impact: RelSE = 1 - NSE holds to rounding.
  - Recommended future action: None.

<a id="metric-rrse"></a>
### `RRSE`: Root Relative Squared Error

- Registered method: `root_relative_squared_error`
- Category: efficiency and environmental evaluation
- Return shape: scalar
- Implemented range: [0, infinity); NaN for constant observations
- Ideal value: 0

#### Implemented behavior

- Formula: sqrt(sum((observations - predictions)^2) / sum((observations - mean(observations))^2))
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the best value, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy
  - Bottleneck nanmean when installed, otherwise NumPy nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before evaluation. A ratio above about 1e308 returns NaN with a MetricWarning, never infinity.
- Zero inputs or denominators: Constant observations make the denominator 0 and give NaN; exact agreement returns 0 even then.
- Negative inputs: Accepted because residuals are squared.
- Constant series: NaN unless the predictions equal the observations.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: Square root of the relative squared error. 0 is perfect and 1 equals the observation-mean predictor.
- References:
  - [Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences](https://doi.org/10.1007/s44150-021-00015-8), Naser and Alavi (2023), secondary. Supports: Table 1, row 16. Root relative squared error, the square root of the ratio in row 15.
- Known variants:
  - Equals sqrt(1 - NSE).

#### Characterization and tests

- Ordinary case: RelSE is 12 / 32.75, so RRSE is its square root, 0.6053.
- Edge case: Constant observations give NaN with a MetricWarning; exact agreement returns 0.
- Existing tests:
  - tests/test_review_metrics.py::test_relse_rrse_hand_computed
- Characterization tests:
  - tests/test_review_metrics.py::test_relse_rrse_undefined_cases
  - tests/test_review_metrics.py::test_perfect_forecasts_reach_the_best_value

#### Findings and recommended future action

- `consistent`
  - Evidence: The value is the square root of the RelSE ratio computed by the same engine.
  - Impact: RRSE^2 equals RelSE exactly.
  - Recommended future action: None.

<a id="metric-gmae"></a>
### `GMAE`: Geometric Mean Absolute Error

- Registered method: `geometric_mean_absolute_error`
- Category: core error
- Return shape: scalar
- Implemented range: [0, infinity)
- Ideal value: 0

#### Implemented behavior

- Formula: exp(mean(log(abs(observations - predictions)))), equal to (prod(abs(observations - predictions)))^(1/N); 0 when any error is exactly 0
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the best value, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy
  - Bottleneck nanmean when installed, otherwise NumPy nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before evaluation.
- Zero inputs or denominators: An error of exactly 0 gives 0 for the whole metric, not NaN and not a warning.
- Negative inputs: Accepted because absolute errors are used.
- Constant series: Defined as the absolute difference between the constants.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: The N-th root of the product of the absolute errors, the geometric mean of the absolute errors.
- References:
  - [Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences](https://doi.org/10.1007/s44150-021-00015-8), Naser and Alavi (2023), secondary. Supports: Table 1, row 10. Geometric mean absolute error as the N-th root of the product of the absolute errors.
- Known variants:
  - GRMSE (row 17) is the same value.
  - Hyndman and Koehler (2006) use geometric means of relative errors (GMRAE), a different measure.

#### Characterization and tests

- Ordinary case: Absolute errors [1, 1, 1, 3] have product 3, so GMAE is 3^(1/4) = 1.3161.
- Edge case: One exactly zero error gives 0 even for an imperfect forecast.
- Existing tests:
  - tests/test_review_metrics.py::test_gmae_grmse_hand_computed
- Characterization tests:
  - tests/test_review_metrics.py::test_gmae_equals_grmse
  - tests/test_review_metrics.py::test_gmae_zero_error_gives_zero
  - tests/test_review_metrics.py::test_perfect_forecasts_reach_the_best_value

#### Findings and recommended future action

- `definition-variant`
  - Evidence: One exact zero error sets the value to 0, the best value, for an imperfect forecast.
  - Impact: Users must not read GMAE = 0 as a perfect forecast. The docstring says so.
  - Recommended future action: None. The docstring Notes state the zero rule.

<a id="metric-grmse"></a>
### `GRMSE`: Geometric Root Mean Squared Error

- Registered method: `geometric_root_mean_squared_error`
- Category: core error
- Return shape: scalar
- Implemented range: [0, infinity)
- Ideal value: 0

#### Implemented behavior

- Formula: exp(mean(log(abs(observations - predictions)))), equal to (prod((observations - predictions)^2))^(1/(2N)); 0 when any error is exactly 0
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the best value, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy
  - Bottleneck nanmean when installed, otherwise NumPy nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before evaluation.
- Zero inputs or denominators: An error of exactly 0 gives 0 for the whole metric, not NaN and not a warning.
- Negative inputs: Accepted because errors are squared.
- Constant series: Defined as the absolute difference between the constants.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: The 2N-th root of the product of the squared errors. It equals the geometric mean of the absolute errors.
- References:
  - [Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences](https://doi.org/10.1007/s44150-021-00015-8), Naser and Alavi (2023), secondary. Supports: Table 1, row 17. Geometric root mean squared error as the 2N-th root of the product of the squared errors.
  - [Another look at measures of forecast accuracy](https://doi.org/10.1016/j.ijforecast.2006.03.001), Hyndman and Koehler (2006), primary. Supports: Section 1 notes Fildes (1992) used the name GRMSE for the geometric mean of relative absolute errors, a different measure.
- Known variants:
  - Equals GMAE exactly.
  - The name GRMSE was used by Fildes (1992) for a relative error measure.

#### Characterization and tests

- Ordinary case: Squared errors [1, 1, 1, 9] have product 9, so GRMSE is 9^(1/8) = 3^(1/4) = 1.3161.
- Edge case: One exactly zero error gives 0 even for an imperfect forecast.
- Existing tests:
  - tests/test_review_metrics.py::test_gmae_grmse_hand_computed
- Characterization tests:
  - tests/test_review_metrics.py::test_gmae_equals_grmse
  - tests/test_review_metrics.py::test_gmae_zero_error_gives_zero
  - tests/test_review_metrics.py::test_perfect_forecasts_reach_the_best_value

#### Findings and recommended future action

- `duplicate-or-overlap`
  - Evidence: The formula reduces to GMAE, and both metrics call one engine so they are exactly equal.
  - Impact: GRMSE adds no information beyond GMAE.
  - Recommended future action: None. Both names stay because the review lists both.

<a id="metric-mspe"></a>
### `MSPE`: Mean Square Percentage Error

- Registered method: `mean_square_percentage_error`
- Category: percentage error
- Return shape: scalar
- Implemented range: [0, infinity), or NaN when the result is beyond the float range
- Ideal value: 0

#### Implemented behavior

- Formula: mean(p^2) with p = 100 * (observations - predictions) / observations, over pairs where the observation is not 0
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the best value, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy
  - Bottleneck nanmean when installed, otherwise NumPy nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before evaluation. Overflow during squaring returns NaN with a MetricWarning.
- Zero inputs or denominators: A pair with an observation of 0 is skipped, and a MetricWarning says how many. If every observation is 0 the result is NaN; exact agreement returns 0.
- Negative inputs: Accepted; the divisor is the signed observation and the square removes the sign.
- Constant series: Defined for a constant nonzero observation series.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: The mean of the squared percentage errors, the square of RMSPE (Hyndman and Koehler 2006, p_t = 100 e_t / Y_t).
- References:
  - [Another look at measures of forecast accuracy](https://doi.org/10.1016/j.ijforecast.2006.03.001), Hyndman and Koehler (2006), primary. Supports: Section 2.2 defines p_t = 100 e_t / Y_t and RMSPE = sqrt(mean(p_t^2)). MSPE is not defined there; it is mean(p_t^2).
  - [Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences](https://doi.org/10.1007/s44150-021-00015-8), Naser and Alavi (2023), secondary. Supports: Table 1, row 18. MSPE, printed as sum((|E|/|A|)^2) / (n/100), which equals 100 * mean((E/A)^2), not the Hyndman and Koehler scale.
- Known variants:
  - The review's printed formula is 100 * mean((E/A)^2), 100 times smaller than mean(p^2).
  - Units are squared percent.

#### Characterization and tests

- Ordinary case: Percentage errors 33.33, -25, -12.5 and 30 have squares averaging 698.09.
- Edge case: Pairs with an observation of 0 are skipped with a MetricWarning; all-zero observations give NaN.
- Existing tests:
  - tests/test_review_metrics.py::test_mspe_rmspe_hand_computed
  - tests/test_review_metrics.py::test_mspe_review_factor
- Characterization tests:
  - tests/test_review_metrics.py::test_mspe_rmspe_skip_zero_observations
  - tests/test_review_metrics.py::test_perfect_forecasts_reach_the_best_value

#### Findings and recommended future action

- `definition-variant`
  - Evidence: The review's printed MSPE differs from the Hyndman and Koehler scale by a factor of 100, and Hyndman and Koehler do not define MSPE.
  - Impact: The library uses mean(p_t^2) and states the difference.
  - Recommended future action: None. The docstring Notes state the difference.

<a id="metric-rmspe"></a>
### `RMSPE`: Root Mean Square Percentage Error

- Registered method: `root_mean_square_percentage_error`
- Category: percentage error
- Return shape: scalar
- Implemented range: [0, infinity), or NaN when the result is beyond the float range
- Ideal value: 0

#### Implemented behavior

- Formula: sqrt(mean(p^2)) with p = 100 * (observations - predictions) / observations, over pairs where the observation is not 0
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the best value, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy
  - Bottleneck nanmean when installed, otherwise NumPy nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before evaluation. Overflow during squaring returns NaN with a MetricWarning.
- Zero inputs or denominators: A pair with an observation of 0 is skipped, and a MetricWarning says how many. If every observation is 0 the result is NaN; exact agreement returns 0.
- Negative inputs: Accepted; the divisor is the signed observation and the square removes the sign.
- Constant series: Defined for a constant nonzero observation series.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: The square root of the mean of the squared percentage errors (Hyndman and Koehler 2006).
- References:
  - [Another look at measures of forecast accuracy](https://doi.org/10.1016/j.ijforecast.2006.03.001), Hyndman and Koehler (2006), primary. Supports: Section 2.2 defines p_t = 100 e_t / Y_t and RMSPE = sqrt(mean(p_t^2)).
  - [Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences](https://doi.org/10.1007/s44150-021-00015-8), Naser and Alavi (2023), secondary. Supports: Table 1, row 19. RMSPE, printed as sqrt(sum((|E|/|A|)^2) / (n/100)), which equals 10 * sqrt(mean((E/A)^2)), not the Hyndman and Koehler scale.
- Known variants:
  - The review's printed formula is 10 * sqrt(mean((E/A)^2)), 10 times smaller than the Hyndman and Koehler value.

#### Characterization and tests

- Ordinary case: MSPE is 698.09, so RMSPE is its square root, 26.42 percent.
- Edge case: Pairs with an observation of 0 are skipped with a MetricWarning; all-zero observations give NaN.
- Existing tests:
  - tests/test_review_metrics.py::test_mspe_rmspe_hand_computed
- Characterization tests:
  - tests/test_review_metrics.py::test_mspe_rmspe_skip_zero_observations
  - tests/test_review_metrics.py::test_perfect_forecasts_reach_the_best_value

#### Findings and recommended future action

- `definition-variant`
  - Evidence: The review's printed RMSPE differs from the Hyndman and Koehler scale by a factor of 10.
  - Impact: The library follows Hyndman and Koehler and states the difference.
  - Recommended future action: None. The docstring Notes state the difference.

<a id="metric-mrae"></a>
### `MRAE`: Mean Relative Absolute Error

- Registered method: `mean_relative_absolute_error`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: [0, infinity); NaN for constant observations
- Ideal value: 0

#### Implemented behavior

- Formula: mean(abs(observations - predictions) / abs(observations - mean(observations))), over pairs where the observation differs from the observation mean by more than rounding error
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the best value, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy
  - Bottleneck nanmean when installed, otherwise NumPy nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before evaluation. If a pair's sum or difference overflows, the result is NaN with a MetricWarning. A sum over all pairs that overflows does not: obs [1e308, 1e308, 1] with pred [1, 2, 3] gives 2.
- Zero inputs or denominators: A pair whose observation equals the observation mean up to rounding is skipped, and a MetricWarning says how many. If every pair is skipped the result is NaN; exact agreement returns 0.
- Negative inputs: Accepted because absolute values are used.
- Constant series: NaN unless the predictions equal the observations, because every observation equals the mean.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: The mean of each absolute error divided by the absolute distance of its observation from the observation mean (the review's row 9 formula).
- References:
  - [Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences](https://doi.org/10.1007/s44150-021-00015-8), Naser and Alavi (2023), secondary. Supports: Table 1, row 9. MRAE = sum(|E_i| / |A_i - A_mean|) / n, attributed in the review to Ferreira (2001).
  - [Gene expression programming: a new adaptive algorithm for solving problems](https://arxiv.org/abs/cs/0102027), Ferreira (2001), secondary. Supports: Complex Systems 13(2):87-129. The review's reference 50 for MRAE; the formula itself was not checked in this paper.
  - [Error measures for generalizing about forecasting methods: empirical comparisons](https://doi.org/10.1016/0169-2070(92)90008-W), Armstrong and Collopy (1992), primary. Supports: Defines a different MRAE that divides by the error of a benchmark forecast. Listed to prevent confusion.
- Known variants:
  - Armstrong and Collopy (1992) MRAE divides by a benchmark forecast's error and is a different metric.
  - The review divides the sum by n for all points; this library divides by the number of points that are not skipped, as MAPE does.

#### Characterization and tests

- Ordinary case: Absolute errors [1, 1, 1, 3] over distances [3.25, 2.25, 1.75, 3.75] from the mean 6.25 average to 0.5309.
- Edge case: Observations equal to the mean are skipped with a MetricWarning; constant observations give NaN.
- Existing tests:
  - tests/test_review_metrics.py::test_mrae_hand_computed
- Characterization tests:
  - tests/test_review_metrics.py::test_mrae_skips_observations_at_the_mean
  - tests/test_review_metrics.py::test_perfect_forecasts_reach_the_best_value

#### Findings and recommended future action

- `definition-variant`
  - Evidence: The review's MRAE is not the Armstrong and Collopy MRAE, and the library uses the review's formula under the review's name.
  - Impact: Users who expect the benchmark-relative MRAE get a different number. The docstring says so.
  - Recommended future action: None. The docstring Notes state the difference.

<a id="metric-rd"></a>
### `RD`: Relative Index of Agreement

- Registered method: `relative_index_of_agreement`
- Category: correlation and agreement
- Return shape: scalar
- Implemented range: (-infinity, 1]; NaN when an observation or the observation mean is 0
- Ideal value: 1

#### Implemented behavior

- Formula: 1 - sum(((observations - predictions) / observations)^2) / sum(((abs(predictions - mean(observations)) + abs(observations - mean(observations))) / mean(observations))^2)
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the best value, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy
  - Bottleneck nanmean when installed, otherwise NumPy nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before evaluation. Overflow in squares, sums or differences returns NaN with a MetricWarning.
- Zero inputs or denominators: Any observation of 0, an observation mean of 0 (up to rounding) or a zero denominator gives NaN; exact agreement returns 1 even then.
- Negative inputs: Accepted; the observation mean may be negative.
- Constant series: Defined for a constant nonzero observation series with nonzero errors.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: Krause et al. (2005) Eq. 8: Willmott's index of agreement with each deviation divided by the observation (numerator) or the observation mean (denominator).
- References:
  - [Comparison of different efficiency criteria for hydrological model assessment](https://doi.org/10.5194/adgeo-5-89-2005), Krause, Boyle and Bäse (2005), primary. Supports: Eq. 8 defines d_rel. The paper states no range for d_rel.
  - [Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences](https://doi.org/10.1007/s44150-021-00015-8), Naser and Alavi (2023), secondary. Supports: Table 1, row 36. RD as the relative index of agreement. The review prints the formula wrongly and cites Willmott (1981).
  - [On the validation of models](https://doi.org/10.1080/02723646.1981.10642213), Willmott (1981), primary. Supports: Defines the index of agreement d that d_rel modifies; cited by the review for RD.
- Known variants:
  - The review cites Willmott (1981) for RD, but the relative form is Krause et al. (2005).
  - Unlike WIA, the value is not limited to 0 to 1.

#### Characterization and tests

- Ordinary case: The numerator terms sum to 0.2792 and the denominator terms to 2.7904, so RD is 1 - 0.2792 / 2.7904 = 0.8999.
- Edge case: An observation of 0 or an observation mean of 0 gives NaN with a MetricWarning; exact agreement returns 1.
- Existing tests:
  - tests/test_review_metrics.py::test_rd_hand_computed
- Characterization tests:
  - tests/test_review_metrics.py::test_rd_can_be_below_zero
  - tests/test_review_metrics.py::test_rd_undefined_cases
  - tests/test_review_metrics.py::test_perfect_forecasts_reach_the_best_value

#### Findings and recommended future action

- `definition-variant`
  - Evidence: Because the numerator divides by each observation and the denominator by the mean, RD is not bounded below.
  - Impact: Obs 10, 0.1, 9.9, 3, 4 with pred 10, 5, 9.9, 3, 4 give a large negative value. The docstring states the range.
  - Recommended future action: None. The docstring Notes state the range.

<a id="metric-fbch"></a>
### `FBCH`: Fractional Bias of the Means

- Registered method: `fractional_bias_of_means`
- Category: bias
- Return shape: scalar
- Implemented range: [-2, 2] for values of 0 or more, otherwise unbounded; NaN when the two means sum to 0
- Ideal value: 0

#### Implemented behavior

- Formula: (mean(observations) - mean(predictions)) / (0.5 * (mean(observations) + mean(predictions)))
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the best value, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy
  - Bottleneck nanmean when installed, otherwise NumPy nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before evaluation.
- Zero inputs or denominators: NaN when the observation mean plus the prediction mean is 0 (up to rounding); exact agreement returns 0 even then.
- Negative inputs: Accepted but flagged with a MetricWarning; the range of -2 to 2 holds only for values of 0 or more.
- Constant series: Defined as the difference of the constants over their average.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: Chang and Hanna (2004) Eq. 1: the difference of the observation and prediction means over half their sum. Positive means underprediction.
- References:
  - [Air quality model performance evaluation](https://doi.org/10.1007/s00703-003-0070-7), Chang and Hanna (2004), primary. Supports: Eq. 1 defines FB = (mean Co - mean Cp) / (0.5 (mean Co + mean Cp)), with Co the observations and Cp the predictions.
  - [Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences](https://doi.org/10.1007/s44150-021-00015-8), Naser and Alavi (2023), secondary. Supports: Table 1, row 35. FB as the shift between observed and predicted values.
- Known variants:
  - The registered metric FB averages the pointwise ratio 2 * (pred - obs) / (pred + obs) (Yu et al. 2006) and has the opposite sign.
  - MFB also uses pred - obs, so its sign is opposite to FBCH.

#### Characterization and tests

- Ordinary case: Means 6.25 (observations) and 5.75 (predictions) give 0.5 / 6 = 0.0833, so the model underpredicts.
- Edge case: Means summing to 0 give NaN with a MetricWarning; exact agreement returns 0.
- Existing tests:
  - tests/test_review_metrics.py::test_fbch_hand_computed
  - tests/test_review_metrics.py::test_fbch_sign_and_swap
- Characterization tests:
  - tests/test_review_metrics.py::test_fbch_undefined_and_negative
  - tests/test_review_metrics.py::test_perfect_forecasts_reach_the_best_value

#### Findings and recommended future action

- `duplicate-or-overlap`
  - Evidence: The abbreviation FB is already registered for the pointwise Yu et al. (2006) formula with the opposite sign, so the Chang and Hanna form is registered as FBCH.
  - Impact: Users get both forms under different names.
  - Recommended future action: None. The abbreviation FBCH is settled in 0.2.0, and FBmean raises a ValueError that names FBCH.

<a id="metric-gtcriteria"></a>
### `GTcriteria`: Golbraikh-Tropsha Criteria

- Registered method: `golbraikh_tropsha_criteria`
- Category: correlation and agreement
- Return shape: scalar
- Implemented range: Tuple (R^2, k, k', R0^2, R0'^2). R^2 in [0, 1]; k and k' unbounded; R0^2 and R0'^2 in (-infinity, 1]. NaN in the affected components when a series is constant or all 0
- Ideal value: (1, 1, 1, 1, 1)

#### Implemented behavior

- Formula: (R^2, k, k', R0^2, R0'^2) with R^2 = Pearson r^2 of observations y and predictions yt, k = sum(y*yt)/sum(yt^2), k' = sum(y*yt)/sum(y^2), R0^2 = 1 - sum((y - k*yt)^2)/sum((y - mean(y))^2), R0'^2 = 1 - sum((yt - k'*y)^2)/sum((yt - mean(yt))^2)
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the best value, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy
  - Bottleneck nanmean when installed, otherwise NumPy nanmean

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before evaluation.
- Zero inputs or denominators: Constant observations give NaN for R^2 and R0^2. Constant predictions give NaN for R^2 and R0'^2. All-zero predictions give NaN for k and R0^2. All-zero observations give NaN for k' and R0'^2. Exact agreement returns the best tuple even then.
- Negative inputs: Accepted; k and k' can be negative.
- Constant series: NaN components as listed; k and k' stay defined for a constant nonzero series.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: Golbraikh and Tropsha (2002) statistics for external predictivity: the squared correlation, the slopes of the two regression lines through the origin, and their determination coefficients. The acceptance thresholds are listed in the docstring and are not applied.
- References:
  - [Beware of q2!](https://doi.org/10.1016/S1093-3263(01)00123-1), Golbraikh and Tropsha (2002), primary. Supports: Eqs. 4, 5a, 5b, 6a, 6b define R, k, k', R0^2 and R0'^2 (p. 271-272). Page 273 gives the acceptance thresholds. Eq. 6a and 6b as printed are not self-consistent.
  - [Rational selection of training and test sets for the development of validated QSAR models](https://doi.org/10.1023/A:1025386326946), Golbraikh, Shen, Xiao, Xiao, Lee and Tropsha (2003), primary. Supports: Eqs. 11 to 15 (p. 245) list the acceptance conditions, including |R0^2 - R0'^2| < 0.3 (Eq. 15).
- Known variants:
  - Eq. 6a and 6b are printed with the roles of observations and predictions mixed up (6a compares the predictions with k times themselves). The self-consistent forms that match Fig. 1 are implemented.
  - Golbraikh et al. (2003) name the two directions the other way round.
  - q^2 > 0.5 needs leave-one-out cross-validation on the training set and is not computed.

#### Characterization and tests

- Ordinary case: Sums 168, 159 and 189 give k = 168/159 and k' = 168/189 = 8/9. With SST(obs) 32.75 and SST(pred) 26.75, R0^2 = 1 - (189 - 168^2/159)/32.75 = 0.6491 and R0'^2 = 1 - (159 - 168^2/189)/26.75 = 0.6386. R^2 = 24.25^2/(32.75*26.75) = 0.6713.
- Edge case: Constant series and all-zero series give NaN in the affected components with one MetricWarning; exact agreement returns (1, 1, 1, 1, 1).
- Existing tests:
  - tests/test_review_metrics.py::test_gtcriteria_hand_computed
- Characterization tests:
  - tests/test_review_metrics.py::test_gtcriteria_swap_and_scale
  - tests/test_review_metrics.py::test_gtcriteria_undefined_components
  - tests/test_review_metrics.py::test_gtcriteria_printed_equation_differs
  - tests/test_review_metrics.py::test_perfect_forecasts_reach_the_best_value

#### Findings and recommended future action

- `definition-variant`
  - Evidence: Eq. 6a and 6b of Golbraikh and Tropsha (2002) are not self-consistent as printed, and the 2003 paper names the two directions the other way round.
  - Impact: The library implements the forms that match Fig. 1 of the 2002 paper. Values differ from a literal reading of the printed equations. The docstring Notes say how.
  - Recommended future action: None. The docstring Notes state the difference.

<a id="metric-rm"></a>
### `Rm`: Modified Squared Correlation

- Registered method: `modified_squared_correlation`
- Category: correlation and agreement
- Return shape: scalar
- Implemented range: (-infinity, 1]; NaN when r^2 or r0^2 is undefined
- Ideal value: 1

#### Implemented behavior

- Formula: r^2 * (1 - sqrt(|r^2 - r0^2|)), with r^2 the squared Pearson correlation and r0^2 the R0^2 of GTcriteria. r^2 - r0^2 is computed as W (b sxy - a stt)^2 / (s_y s_t stt), not as a difference of two rounded values (W is the number of pairs, or 1 with point_weights; a and b are the means of obs and pred; sxy = sum(obs pred); stt = sum(pred^2); s_y and s_t are the sums of squared deviations). With point_weights every sum and mean is the weighted one.
- Preprocessing:
  - Convert both inputs to float arrays and require equal shapes.
  - Flatten inputs and drop every pair containing NaN or infinity.
  - Raise ValueError when no finite pair remains.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns the best value, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy
  - Bottleneck nansum when installed, otherwise NumPy nansum (for the undefined-case test)
  - A compensated sum (TwoSum, Knuth 1969) for the sums of the formula

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before evaluation.
- Zero inputs or denominators: Constant observations, constant predictions or all-zero predictions give NaN; exact agreement returns 1 even then.
- Negative inputs: Accepted.
- Constant series: NaN unless the predictions equal the observations.
- No data after preprocessing: ErrorMetrics construction raises ValueError before evaluation.

#### Scientific basis

- Canonical or reference definition: Roy and Roy (2008): the squared correlation reduced by the square root of its distance from the squared correlation of the line through the origin.
- References:
  - [On some aspects of variable selection for partial least squares regression models](https://doi.org/10.1002/qsar.200710043), Roy and Roy (2008), primary. Supports: p. 312 defines r_m^2 = r^2 (1 - sqrt(|r^2 - r0^2|)) and takes r_m^2 > 0.5 as good external predictability. The paper gives no formula for r0^2, only r^2 with the intercept set to zero.
  - [Beware of q2!](https://doi.org/10.1016/S1093-3263(01)00123-1), Golbraikh and Tropsha (2002), primary. Supports: Eqs. 4, 5a, 5b, 6a, 6b define R, k, k', R0^2 and R0'^2 (p. 271-272). Page 273 gives the acceptance thresholds. Eq. 6a and 6b as printed are not self-consistent.
- Known variants:
  - r0^2 is not defined by a formula in Roy and Roy (2008). The library uses the Golbraikh and Tropsha R0^2 (observations fitted on predictions through the origin); the other direction gives R0'^2 and a different value.
  - Roy and Roy state the range as 0 to r^2, but the value is negative when |r^2 - r0^2| exceeds 1.
  - Weighted reductions exist; this implementation takes optional point weights (point_weights) and uses the weighted sums and means in r^2, r0^2 and their difference.

#### Characterization and tests

- Ordinary case: r^2 = 0.6713 and r0^2 = 0.6491 differ by 0.0222, so r_m^2 = 0.6713 * (1 - sqrt(0.0222)) = 0.5714.
- Edge case: Undefined r^2 or r0^2 gives NaN with a MetricWarning; exact agreement returns 1.
- Existing tests:
  - tests/test_review_metrics.py::test_rm_hand_computed
- Characterization tests:
  - tests/test_review_metrics.py::test_rm_undefined_and_best
  - tests/test_review_metrics.py::test_perfect_forecasts_reach_the_best_value
  - tests/test_rm_accuracy.py::test_rm_is_accurate_when_r2_equals_r0_squared
  - tests/test_rm_accuracy.py::test_the_difference_of_r2_and_r0_squared_equals_the_closed_form_exactly

#### Findings and recommended future action

- `definition-variant`
  - Evidence: Roy and Roy (2008) do not give a formula for r0^2, so the direction of the regression through the origin is an assumption.
  - Impact: Rm can differ from published values that used the other direction.
  - Recommended future action: None. The docstring Notes state the assumption.

<a id="metric-nmaef"></a>
### `NMAEF`: Normalized Mean Absolute Error Factor

- Registered method: `nmaef`
- Category: normalized and relative error
- Return shape: scalar
- Implemented range: [0, infinity), or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: M = mean(predictions), O = mean(observations), MAGE = mean(|predictions - observations|): MAGE/|O| if |M| >= |O| and M*O > 0; MAGE/|M| if |M| < |O| and M*O > 0; NaN if M*O < 0 or either mean is 0 (Gustafson and Yu 2012 eq 5)
- Preprocessing:
  - Convert, flatten, and drop nonfinite pairs.
  - Compute arithmetic means and the mean absolute difference on filtered pairs.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - Bottleneck nanmean
  - ErrorMetrics._factor_means
  - ErrorMetrics._mean_absolute_error_value

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed before the means and the mean absolute difference.
- Zero inputs or denominators: A zero divisor mean (up to rounding) returns NaN with a MetricWarning, except exact all-zero agreement, which returns 0 by rule.
- Negative inputs: Same-sign negative means are accepted through absolute values; means with different signs return NaN with a MetricWarning.
- Constant series: Defined for nonzero same-sign constants; exact agreement returns 0 by rule.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: Gustafson and Yu (2012) eq 5: the mean absolute gross error divided by the smaller of the two means in magnitude, for means of the same sign. It is undefined exactly where NMBF is undefined.
- References:
  - [New unbiased symmetric metrics for evaluation of air quality models](https://doi.org/10.1002/asl.125), Yu and coauthors (2006), primary. Supports: Eq 4 defines the normalized mean absolute error factor for positive means.
  - [Generalized approach for using unbiased symmetric metrics with negative values](https://doi.org/10.1002/asl.393), Gustafson and Yu (2012), primary. Supports: Eq 5 extends NMAEF to same-sign negative means and excludes means with opposite signs.
- Known variants:
  - Yu et al. 2006 divides by the sum of the observations or predictions, which equals the mean divisor for positive data.

#### Characterization and tests

- Ordinary case: Prediction mean 5 and observation mean 1 give 4; mean 1 and 5 give 4; means -5 and -1 give 4.
- Edge case: Means 5 and -1 return NaN with a MetricWarning; a zero divisor mean returns NaN with a MetricWarning.
- Existing tests:
  - None
- Characterization tests:
  - tests/test_formula_fixes.py::test_nmaef_divides_by_the_smaller_mean_for_several_points
  - tests/test_formula_fixes.py::test_nmaef_follows_gustafson_and_yu_eq5
  - tests/test_formula_fixes.py::test_nmaef_is_undefined_exactly_where_nmbf_is_undefined
  - tests/test_formula_fixes.py::test_nmaef_is_undefined_for_means_with_different_signs
  - tests/test_formula_fixes.py::test_nmaef_is_undefined_when_the_divisor_mean_is_zero
  - tests/test_formula_fixes.py::test_nmaef_perfect_forecast_gives_zero
  - tests/test_formula_fixes.py::test_retired_nmbf_nmaef_pair_methods_raise_and_name_the_replacements

#### Findings and recommended future action

- `duplicate-or-overlap`
  - Evidence: NMAEF is the pair of NMBF. Both use the same means, the same sign rule and the same undefined cases.
  - Impact: A user who reads NMBF without NMAEF sees the bias factor but not the error factor.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-mdape"></a>
### `MdAPE`: Median Absolute Percentage Error

- Registered method: `median_absolute_percentage_error`
- Category: percentage error
- Return shape: scalar
- Implemented range: [0, infinity) percentage or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: 100*median(abs((prediction-observation)/observation)) over nonzero observations.
- Preprocessing:
  - Drop nonfinite pairs.
  - Omit exactly zero observations.
  - A pair whose difference overflows uses abs(prediction/observation - 1).
  - Take the median; for an even count it is the mean of the two middle values.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy abs
  - Bottleneck nanmedian

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed and zero-observation ratios omitted. A difference that overflows uses abs(prediction/observation - 1). A result beyond the float range returns NaN with a MetricWarning.
- Zero inputs or denominators: Zero observations are omitted with a MetricWarning when some but not all are zero; all-zero observations return NaN with a MetricWarning, except exact all-zero agreement, which returns 0 by rule.
- Negative inputs: Accepted; the absolute value makes each ratio nonnegative.
- Constant series: Returns the absolute constant relative error percentage when the observation is nonzero.
- No data after preprocessing: Construction raises ValueError.

#### Scientific basis

- Canonical or reference definition: MdAPE is the median of the absolute percentage errors 100|e/obs|; it is undefined for zero actuals.
- References:
  - [Another look at measures of forecast accuracy](https://doi.org/10.1016/j.ijforecast.2006.03.001), Hyndman and Koehler (2006), primary. Supports: Section 2.2 defines MdAPE as the median of |p_t|, with p_t = 100 e_t / Y_t, and notes that it is undefined for zero actuals.
- Known variants:
  - Hyndman and Koehler take e = actual - forecast; the absolute value removes the difference in sign.

#### Characterization and tests

- Ordinary case: Obs [3, 4, 8, 10], pred [2, 5, 9, 7]: ratios 1/3, 1/4, 1/8, 3/10, so MdAPE is 100*(1/4 + 3/10)/2 = 27.5.
- Edge case: For [1, 2, 3, 5] versus [0, 0, 2, 4], the two zero-observation pairs are omitted and MdAPE is 100*(1/2 + 1/4)/2 = 37.5; all-zero observations return NaN.
- Existing tests:
  - None
- Characterization tests:
  - tests/test_median_metrics.py::test_values_match_the_closed_forms_for_an_even_number_of_pairs
  - tests/test_median_metrics.py::test_values_match_the_closed_forms_for_an_odd_number_of_pairs
  - tests/test_median_metrics.py::test_random_data_match_the_standard_library_reference
  - tests/test_median_metrics.py::test_mdape_skips_zero_observations_with_a_warning
  - tests/test_median_metrics.py::test_mdape_counts_a_pair_whose_difference_overflows_with_its_true_ratio
  - tests/test_median_metrics.py::test_no_pair_left_gives_nan_with_the_reason

#### Findings and recommended future action

- `duplicate-or-overlap`
  - Evidence: MAPE is the mean of the same percentages, and both skip zero observations with the same warning.
  - Impact: MdAPE is less affected than MAPE by a few very large percentage errors.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-msa"></a>
### `MSA`: Median Symmetric Accuracy

- Registered method: `median_symmetric_accuracy`
- Category: percentage error
- Return shape: scalar
- Implemented range: [0, infinity) percentage or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: 100*(exp(median(abs(ln(prediction/observation)))) - 1) over pairs where both values are above 0 (Morley et al. 2018, accepted manuscript eq 11).
- Preprocessing:
  - Drop nonfinite pairs.
  - Warn (MetricWarning) and omit every pair with a value of 0 or less.
  - Compute ln(prediction / observation) per pair as log1p((prediction - observation) / observation) for a ratio in [1/2, 2], ln(ratio) for other normal finite ratios, and ln(prediction) - ln(observation) where the ratio overflows or underflows.
  - Take the median; for an even count it is the mean of the two middle values.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy log, log1p and expm1
  - Bottleneck nanmedian
  - ErrorMetrics._log_accuracy_ratios
  - warnings

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed. A ratio that overflows or underflows uses ln(prediction) - ln(observation), so it stays finite. A result beyond the float range returns NaN with a MetricWarning.
- Zero inputs or denominators: Any pair containing a value of 0 or less is omitted with a MetricWarning; if no pair remains the result is NaN with a MetricWarning, except exact agreement, which returns 0 by rule.
- Negative inputs: Pairs with a negative value are omitted with a MetricWarning.
- Constant series: Positive constants are defined; exact agreement returns 0.
- No data after preprocessing: Construction raises ValueError; metric-specific removal of every pair instead returns NaN with a MetricWarning.

#### Scientific basis

- Canonical or reference definition: Median symmetric accuracy (zeta) is 100(exp(median|ln Q|) - 1), Q = prediction/observation; a factor k too high and a factor k too low give the same value.
- References:
  - [Measures of model performance based on the log accuracy ratio](https://doi.org/10.1002/2017SW001669), Morley, Brito and Welling (2018), primary. Supports: Defines the log accuracy ratio ln(prediction / observation) and the measures built on its median for positive data.
  - [Measures of model performance based on the log accuracy ratio (accepted manuscript LA-UR-17-24737)](https://www.osti.gov/servlets/purl/1416283), Morley, Brito and Welling (2018), primary. Supports: Section 4.1, eq 11: defines the median symmetric accuracy zeta. The equation numbers of the published version were not checked.
- Known variants:
  - Some papers abbreviate it MdSA.

#### Characterization and tests

- Ordinary case: Obs [3, 4, 8, 10], pred [2, 5, 9, 7]: the middle two |ln Q| are ln(5/4) and ln(10/7), so MSA is 100*(sqrt(25/14) - 1) = 33.63.
- Edge case: Pred = 2 obs and pred = obs/2 both give 100; no pair with both values above 0 returns NaN.
- Existing tests:
  - None
- Characterization tests:
  - tests/test_median_metrics.py::test_values_match_the_closed_forms_for_an_even_number_of_pairs
  - tests/test_median_metrics.py::test_values_match_the_closed_forms_for_an_odd_number_of_pairs
  - tests/test_median_metrics.py::test_a_factor_of_two_gives_100_and_the_sign_of_sspb_gives_the_direction
  - tests/test_median_metrics.py::test_swapping_the_series_keeps_msa_and_flips_sspb
  - tests/test_median_metrics.py::test_random_data_match_the_standard_library_reference
  - tests/test_median_metrics.py::test_pairs_close_to_equal_keep_their_digits
  - tests/test_median_metrics.py::test_msa_and_sspb_skip_pairs_with_a_value_of_0_or_less_with_a_warning
  - tests/test_median_metrics.py::test_msa_and_sspb_count_a_pair_whose_ratio_overflows_or_underflows

#### Findings and recommended future action

- `duplicate-or-overlap`
  - Evidence: SSPB uses the same log ratios. MSA is the median of their sizes and SSPB the median with its sign.
  - Impact: MSA gives the size of the typical error and SSPB its direction, both as a percent.
  - Recommended future action: None. Documented in the 0.2.0 docstring.

<a id="metric-sspb"></a>
### `SSPB`: Symmetric Signed Percentage Bias

- Registered method: `symmetric_signed_percentage_bias`
- Category: bias
- Return shape: scalar
- Implemented range: (-infinity, infinity) percentage or NaN
- Ideal value: 0

#### Implemented behavior

- Formula: M = median(ln(prediction/observation)) over pairs where both values are above 0; 100*sign(M)*(exp(abs(M)) - 1) (Morley et al. 2018, accepted manuscript eq 14).
- Preprocessing:
  - Drop nonfinite pairs.
  - Warn (MetricWarning) and omit every pair with a value of 0 or less.
  - Compute ln(prediction / observation) per pair as log1p((prediction - observation) / observation) for a ratio in [1/2, 2], ln(ratio) for other normal finite ratios, and ln(prediction) - ln(observation) where the ratio overflows or underflows.
  - Take the median; for an even count it is the mean of the two middle values.
  - Apply the package edge-case rule: a perfect forecast (exact equality after preprocessing) returns 0, with a MetricWarning when the formula does not give it; otherwise a defined formula returns its number; an undefined result returns NaN with a MetricWarning; infinity is never returned and no arithmetic exception escapes.
- Dependencies:
  - NumPy log, log1p, sign and expm1
  - Bottleneck nanmedian
  - ErrorMetrics._log_accuracy_ratios
  - warnings

#### Parameters

No public parameters.

#### Edge cases

- NaN and infinity: Nonfinite pairs are removed. A ratio that overflows or underflows uses ln(prediction) - ln(observation), so it stays finite. A result beyond the float range returns NaN with a MetricWarning.
- Zero inputs or denominators: Any pair containing a value of 0 or less is omitted with a MetricWarning; if no pair remains the result is NaN with a MetricWarning, except exact agreement, which returns 0 by rule.
- Negative inputs: Pairs with a negative value are omitted with a MetricWarning.
- Constant series: Positive constants are defined; exact agreement returns 0.
- No data after preprocessing: Construction raises ValueError; metric-specific removal of every pair instead returns NaN with a MetricWarning.

#### Scientific basis

- Canonical or reference definition: Symmetric signed percentage bias is 100 sgn(M)(exp|M| - 1), M = median(ln Q), Q = prediction/observation; a factor k too high and a factor k too low give values of equal size and opposite sign.
- References:
  - [Measures of model performance based on the log accuracy ratio](https://doi.org/10.1002/2017SW001669), Morley, Brito and Welling (2018), primary. Supports: Defines the log accuracy ratio ln(prediction / observation) and the measures built on its median for positive data.
  - [Measures of model performance based on the log accuracy ratio (accepted manuscript LA-UR-17-24737)](https://www.osti.gov/servlets/purl/1416283), Morley, Brito and Welling (2018), primary. Supports: Section 4.2, eq 14: defines the symmetric signed percentage bias. The equation numbers of the published version were not checked.
- Known variants:
  - None

#### Characterization and tests

- Ordinary case: Obs [3, 4, 8, 10], pred [2, 5, 9, 7]: the middle two ln Q are ln(7/10) and ln(9/8), so SSPB is -100*(sqrt(80/63) - 1) = -12.69.
- Edge case: Pred = 2 obs gives 100 and pred = obs/2 gives -100; no pair with both values above 0 returns NaN.
- Existing tests:
  - None
- Characterization tests:
  - tests/test_median_metrics.py::test_values_match_the_closed_forms_for_an_even_number_of_pairs
  - tests/test_median_metrics.py::test_values_match_the_closed_forms_for_an_odd_number_of_pairs
  - tests/test_median_metrics.py::test_a_factor_of_two_gives_100_and_the_sign_of_sspb_gives_the_direction
  - tests/test_median_metrics.py::test_swapping_the_series_keeps_msa_and_flips_sspb
  - tests/test_median_metrics.py::test_random_data_match_the_standard_library_reference
  - tests/test_median_metrics.py::test_pairs_close_to_equal_keep_their_digits
  - tests/test_median_metrics.py::test_msa_and_sspb_skip_pairs_with_a_value_of_0_or_less_with_a_warning
  - tests/test_median_metrics.py::test_msa_and_sspb_count_a_pair_whose_ratio_overflows_or_underflows

#### Findings and recommended future action

- `duplicate-or-overlap`
  - Evidence: GMB is exp(mean(ln Q)) as a ratio with ideal 1. SSPB takes the median of the same log ratios and reports a signed percent with ideal 0.
  - Impact: SSPB is less affected than GMB by a few pairs with very large ratios.
  - Recommended future action: None. Documented in the 0.2.0 docstring.
