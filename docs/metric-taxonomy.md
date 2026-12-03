# Metric Taxonomy

This page is generated from the `taxonomy` object of each record in `audit/metrics.yaml`. It helps a reader choose between metrics that look alike and shows where the library overlaps itself or leaves gaps. Each answer describes what this library computes by default, not other definitions of the same name.

## What each axis means

- **coupling**: how predictions and observations are matched. `unpaired` compares the two series as distributions or summaries and ignores the pairing (Bennett et al. 2013, section 4.1). `paired_point` forms point-by-point errors (section 4.2). `paired_pattern` compares co-variation over the whole series, such as correlation (section 4.3). `sequential` uses time order. `mixed` combines parts with different coupling. `univariate` reads one series and is not a comparison.
- **aspect**: which part of the mismatch is measured: accuracy, bias, spread, association, distribution shape, timing, a composite score, a decomposition returned in parts, or a plain summary (Murphy 1988; Gupta et al. 2009).
- **error_form**: the form of the discrepancy: signed, absolute, squared, log ratio, hit rate, rank, distribution distance, dependence, or moments such as means, SDs and correlation (Botchkarev 2019, point distances D1 to D5; Bennett et al. 2013, Table 3 for hit rates).
- **scaling**: what the error is divided by or compared against: nothing (data units), the observations, the sum of prediction and observation, an observation-mean baseline (as in NSE), a no-change persistence baseline (as in MASE), or dimensionless by construction (Botchkarev 2019, N1 to N5; Hyndman and Koehler 2006).
- **scaling_order**: for scaled metrics, whether each error is scaled before averaging (`per_point`, for example MAPE = mean(|e| / |obs|), a "relative error" in Hyndman and Koehler 2006) or whether the errors are aggregated first and the result is then scaled (`after_aggregation`, for example MAD = 100 * mean|e| / mean(obs), a "relative measure"). Botchkarev 2019 calls these primary and extended measures. `not_applicable` means the metric is not scaled. Scaled metrics of any coupling take one of the two values; for a ratio of means or a ratio of aggregates the order is `after_aggregation`.
- **aggregation**: how point errors are combined (mean, median, sum, and so on). Only point-by-point metrics have one.
- **swap_invariant**: whether swapping predictions and observations leaves the value unchanged.
- **penalty_symmetric**: whether over-prediction and under-prediction of the same size are penalised equally.

Sources: Hyndman and Koehler (2006), International Journal of Forecasting 22(4):679-688. Botchkarev (2019), Interdisciplinary Journal of Information, Knowledge, and Management 14:45-76, doi 10.28945/4184. Bennett et al. (2013), Environmental Modelling and Software 40:1-20, doi 10.1016/j.envsoft.2012.09.011, sections 4.1 to 4.3. Murphy (1988). Gupta et al. (2009).

How the answers were obtained: the four invariance answers (unpaired and paired_pattern coupling, swap_invariant, penalty_symmetric) are measured by running the code, and `tests/test_taxonomy.py` repeats those runs so the labels stay true if the code changes. All other answers were labelled independently by two reviewers and then reconciled. Each record also stores the data requirements and the output shape under `properties`.

## All metrics by aspect

### Accuracy (39)

| Metric | coupling | error form | scaling | scaling order | aggregation | swap invariant | penalty symmetric |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [`MAE`](metric-audit.md#metric-mae) | `paired_point` | `absolute` | `none` | `not_applicable` | `mean` | yes | yes |
| [`MedAE`](metric-audit.md#metric-medae) | `paired_point` | `absolute` | `none` | `not_applicable` | `median` | yes | yes |
| [`RMSE`](metric-audit.md#metric-rmse) | `paired_point` | `squared` | `none` | `not_applicable` | `mean` | yes | yes |
| [`NMSE`](metric-audit.md#metric-nmse) | `paired_point` | `squared` | `pred_plus_obs` | `after_aggregation` | `mean` | yes | no |
| [`RE`](metric-audit.md#metric-re) | `paired_point` | `absolute` | `observations` | `per_point` | `mean` | no | yes |
| [`EC`](metric-audit.md#metric-ec) | `paired_point` | `squared` | `obs_spread_or_mean_baseline` | `after_aggregation` | `sum` | no | yes |
| [`MASE`](metric-audit.md#metric-mase) | `sequential` | `absolute` | `persistence_baseline` | `after_aggregation` | `not_applicable` | no | yes |
| [`MAAPE`](metric-audit.md#metric-maape) | `paired_point` | `absolute` | `observations` | `per_point` | `mean` | no | yes |
| [`A10`](metric-audit.md#metric-a10) | `paired_point` | `hit_rate` | `dimensionless_by_construction` | `not_applicable` | `mean` | no | no |
| [`ME`](metric-audit.md#metric-me) | `paired_point` | `absolute` | `none` | `not_applicable` | `max` | yes | yes |
| [`MNAE`](metric-audit.md#metric-mnae) | `paired_point` | `absolute` | `observations` | `per_point` | `mean` | no | yes |
| [`FAE`](metric-audit.md#metric-fae) | `paired_point` | `absolute` | `pred_plus_obs` | `per_point` | `mean` | yes | no |
| [`MFE`](metric-audit.md#metric-mfe) | `paired_point` | `absolute` | `pred_plus_obs` | `per_point` | `mean` | yes | no |
| [`MAGE`](metric-audit.md#metric-mage) | `paired_point` | `absolute` | `none` | `not_applicable` | `mean` | yes | yes |
| [`FAC2`](metric-audit.md#metric-fac2) | `paired_point` | `hit_rate` | `dimensionless_by_construction` | `not_applicable` | `mean` | yes | no |
| [`RMSD`](metric-audit.md#metric-rmsd) | `paired_point` | `squared` | `observations` | `after_aggregation` | `mean` | no | yes |
| [`MAD`](metric-audit.md#metric-mad) | `paired_point` | `absolute` | `observations` | `after_aggregation` | `mean` | no | yes |
| [`NSE`](metric-audit.md#metric-nse) | `paired_point` | `squared` | `obs_spread_or_mean_baseline` | `after_aggregation` | `sum` | no | yes |
| [`NNSE`](metric-audit.md#metric-nnse) | `paired_point` | `squared` | `obs_spread_or_mean_baseline` | `after_aggregation` | `sum` | no | yes |
| [`RAE`](metric-audit.md#metric-rae) | `paired_point` | `absolute` | `obs_spread_or_mean_baseline` | `after_aggregation` | `sum` | no | yes |
| [`RSE`](metric-audit.md#metric-rse) | `paired_point` | `squared` | `none` | `not_applicable` | `sum` | yes | yes |
| [`WIA`](metric-audit.md#metric-wia) | `paired_point` | `squared` | `obs_spread_or_mean_baseline` | `after_aggregation` | `sum` | no | no |
| [`WIAr`](metric-audit.md#metric-wiar) | `paired_point` | `absolute` | `obs_spread_or_mean_baseline` | `after_aggregation` | `sum` | no | yes |
| [`LCE`](metric-audit.md#metric-lce) | `paired_point` | `absolute` | `obs_spread_or_mean_baseline` | `after_aggregation` | `sum` | no | yes |
| [`FoM`](metric-audit.md#metric-fom) | `paired_point` | `absolute` | `dimensionless_by_construction` | `not_applicable` | `sum` | yes | no |
| [`SS`](metric-audit.md#metric-ss) | `paired_point` | `squared` | `obs_spread_or_mean_baseline` | `after_aggregation` | `sum` | no | yes |
| [`MAPE`](metric-audit.md#metric-mape) | `paired_point` | `absolute` | `observations` | `per_point` | `mean` | no | yes |
| [`sMAPE`](metric-audit.md#metric-smape) | `paired_point` | `absolute` | `pred_plus_obs` | `per_point` | `mean` | yes | no |
| [`CRPS`](metric-audit.md#metric-crps) | `paired_point` | `absolute` | `none` | `not_applicable` | `mean` | yes | yes |
| [`U2`](metric-audit.md#metric-u2) | `sequential` | `squared` | `persistence_baseline` | `after_aggregation` | `not_applicable` | no | yes |
| [`BM`](metric-audit.md#metric-bm) | `mixed` | `absolute` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | yes | no |
| [`iqRMSE`](metric-audit.md#metric-iqrmse) | `paired_point` | `squared` | `obs_spread_or_mean_baseline` | `after_aggregation` | `mean` | no | yes |
| [`MSLE`](metric-audit.md#metric-msle) | `paired_point` | `log_ratio` | `none` | `not_applicable` | `mean` | yes | no |
| [`NMAEp`](metric-audit.md#metric-nmaep) | `paired_point` | `absolute` | `observations` | `after_aggregation` | `mean` | no | yes |
| [`PCD`](metric-audit.md#metric-pcd) | `sequential` | `hit_rate` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | yes | no |
| [`AIndex`](metric-audit.md#metric-aindex) | `paired_point` | `hit_rate` | `dimensionless_by_construction` | `not_applicable` | `mean` | no | no |
| [`A20`](metric-audit.md#metric-a20) | `paired_point` | `hit_rate` | `dimensionless_by_construction` | `not_applicable` | `mean` | no | no |
| [`EventScores`](metric-audit.md#metric-eventscores) | `paired_point` | `hit_rate` | `dimensionless_by_construction` | `not_applicable` | `sum` | no | no |
| [`RelAE`](metric-audit.md#metric-relae) | `sequential` | `absolute` | `persistence_baseline` | `per_point` | `not_applicable` | no | yes |

### Bias (11)

| Metric | coupling | error form | scaling | scaling order | aggregation | swap invariant | penalty symmetric |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [`MB`](metric-audit.md#metric-mb) | `unpaired` | `signed` | `none` | `not_applicable` | `not_applicable` | no | no |
| [`CRM`](metric-audit.md#metric-crm) | `unpaired` | `signed` | `observations` | `after_aggregation` | `not_applicable` | no | no |
| [`MNB`](metric-audit.md#metric-mnb) | `paired_point` | `signed` | `observations` | `per_point` | `mean` | no | no |
| [`FB`](metric-audit.md#metric-fb) | `paired_point` | `signed` | `pred_plus_obs` | `per_point` | `mean` | no | no |
| [`MFB`](metric-audit.md#metric-mfb) | `paired_point` | `signed` | `pred_plus_obs` | `per_point` | `mean` | no | no |
| [`GMB`](metric-audit.md#metric-gmb) | `unpaired` | `log_ratio` | `observations` | `per_point` | `not_applicable` | no | no |
| [`MBD`](metric-audit.md#metric-mbd) | `unpaired` | `signed` | `observations` | `after_aggregation` | `not_applicable` | no | no |
| [`TS`](metric-audit.md#metric-ts) | `paired_point` | `moments` | `dimensionless_by_construction` | `not_applicable` | `mean` | yes | yes |
| [`MBF`](metric-audit.md#metric-mbf) | `unpaired` | `moments` | `observations` | `after_aggregation` | `not_applicable` | no | no |
| [`NMBF`](metric-audit.md#metric-nmbf) | `unpaired` | `moments` | `observations` | `after_aggregation` | `not_applicable` | no | no |
| [`MPE`](metric-audit.md#metric-mpe) | `paired_point` | `signed` | `observations` | `per_point` | `mean` | no | no |

### Spread (4)

| Metric | coupling | error form | scaling | scaling order | aggregation | swap invariant | penalty symmetric |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [`EV`](metric-audit.md#metric-ev) | `paired_pattern` | `squared` | `obs_spread_or_mean_baseline` | `after_aggregation` | `not_applicable` | no | yes |
| [`SD`](metric-audit.md#metric-sd) | `paired_pattern` | `squared` | `observations` | `after_aggregation` | `not_applicable` | no | yes |
| [`VAF`](metric-audit.md#metric-vaf) | `paired_pattern` | `squared` | `obs_spread_or_mean_baseline` | `after_aggregation` | `not_applicable` | no | yes |
| [`CRMSE`](metric-audit.md#metric-crmse) | `paired_pattern` | `squared` | `none` | `not_applicable` | `not_applicable` | yes | yes |

### Association (7)

| Metric | coupling | error form | scaling | scaling order | aggregation | swap invariant | penalty symmetric |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [`R`](metric-audit.md#metric-r) | `paired_pattern` | `moments` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | yes | no |
| [`SpearmanR`](metric-audit.md#metric-spearmanr) | `paired_pattern` | `rank` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | yes | no |
| [`KendallTau`](metric-audit.md#metric-kendalltau) | `paired_pattern` | `rank` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | yes | no |
| [`R2`](metric-audit.md#metric-r2) | `paired_pattern` | `moments` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | yes | no |
| [`SBF`](metric-audit.md#metric-sbf) | `paired_pattern` | `moments` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | no | no |
| [`dCor`](metric-audit.md#metric-dcor) | `paired_pattern` | `dependence` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | yes | no |
| [`Gini`](metric-audit.md#metric-gini) | `paired_pattern` | `rank` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | no | no |

### Distribution shape (6)

| Metric | coupling | error form | scaling | scaling order | aggregation | swap invariant | penalty symmetric |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [`KSI`](metric-audit.md#metric-ksi) | `unpaired` | `distribution_distance` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | yes | no |
| [`PHI`](metric-audit.md#metric-phi) | `unpaired` | `distribution_distance` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | yes | no |
| [`SUSE`](metric-audit.md#metric-suse) | `unpaired` | `distribution_distance` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | yes | no |
| [`OVER`](metric-audit.md#metric-over) | `unpaired` | `distribution_distance` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | yes | yes |
| [`AD`](metric-audit.md#metric-ad) | `unpaired` | `distribution_distance` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | yes | no |
| [`KLD`](metric-audit.md#metric-kld) | `paired_point` | `distribution_distance` | `dimensionless_by_construction` | `not_applicable` | `sum` | no | no |

### Timing (1)

| Metric | coupling | error form | scaling | scaling order | aggregation | swap invariant | penalty symmetric |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [`PeakTiming`](metric-audit.md#metric-peaktiming) | `sequential` | `signed` | `none` | `not_applicable` | `not_applicable` | no | no |

### Composite (18)

| Metric | coupling | error form | scaling | scaling order | aggregation | swap invariant | penalty symmetric |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [`LCCC`](metric-audit.md#metric-lccc) | `mixed` | `moments` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | yes | no |
| [`CI`](metric-audit.md#metric-ci) | `mixed` | `not_applicable` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | no | no |
| [`U95`](metric-audit.md#metric-u95) | `paired_point` | `squared` | `observations` | `after_aggregation` | `mean` | no | yes |
| [`KGE`](metric-audit.md#metric-kge) | `mixed` | `moments` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | no | no |
| [`KGE2012`](metric-audit.md#metric-kge2012) | `mixed` | `moments` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | no | no |
| [`KGEdp`](metric-audit.md#metric-kgedp) | `mixed` | `moments` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | no | no |
| [`DE`](metric-audit.md#metric-de) | `mixed` | `not_applicable` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | no | no |
| [`LME`](metric-audit.md#metric-lme) | `mixed` | `moments` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | no | no |
| [`LCEf`](metric-audit.md#metric-lcef) | `mixed` | `moments` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | no | no |
| [`CPI`](metric-audit.md#metric-cpi) | `mixed` | `not_applicable` | `none` | `not_applicable` | `not_applicable` | yes | no |
| [`RED`](metric-audit.md#metric-red) | `mixed` | `moments` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | no | no |
| [`lambda`](metric-audit.md#metric-lambda) | `mixed` | `moments` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | yes | no |
| [`RNP`](metric-audit.md#metric-rnp) | `mixed` | `not_applicable` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | no | no |
| [`TSS`](metric-audit.md#metric-tss) | `mixed` | `moments` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | yes | no |
| [`MSPAEF`](metric-audit.md#metric-mspaef) | `mixed` | `moments` | `obs_spread_or_mean_baseline` | `after_aggregation` | `not_applicable` | no | no |
| [`SPAEF`](metric-audit.md#metric-spaef) | `mixed` | `moments` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | no | no |
| [`Esp`](metric-audit.md#metric-esp) | `mixed` | `moments` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | no | no |
| [`WASPAEF`](metric-audit.md#metric-waspaef) | `mixed` | `moments` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | no | no |

### Decomposed (10)

| Metric | coupling | error form | scaling | scaling order | aggregation | swap invariant | penalty symmetric |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [`MSDdecomposition`](metric-audit.md#metric-msddecomposition) | `mixed` | `squared` | `none` | `not_applicable` | `not_applicable` | no | no |
| [`SMAdecomposition`](metric-audit.md#metric-smadecomposition) | `mixed` | `squared` | `none` | `not_applicable` | `not_applicable` | no | no |
| [`BVdecomposition`](metric-audit.md#metric-bvdecomposition) | `mixed` | `squared` | `none` | `not_applicable` | `not_applicable` | yes | yes |
| [`BDSdecomposition`](metric-audit.md#metric-bdsdecomposition) | `mixed` | `squared` | `none` | `not_applicable` | `not_applicable` | yes | no |
| [`QuantileDecomposition`](metric-audit.md#metric-quantiledecomposition) | `paired_point` | `squared` | `none` | `not_applicable` | `mean` | no | yes |
| [`MAEdecomposition`](metric-audit.md#metric-maedecomposition) | `mixed` | `absolute` | `none` | `not_applicable` | `not_applicable` | no | yes |
| [`MSEsystematic`](metric-audit.md#metric-msesystematic) | `mixed` | `squared` | `none` | `not_applicable` | `not_applicable` | no | yes |
| [`KSdecomposition`](metric-audit.md#metric-ksdecomposition) | `mixed` | `squared` | `none` | `not_applicable` | `not_applicable` | yes | no |
| [`NSEdecomposition`](metric-audit.md#metric-nsedecomposition) | `mixed` | `squared` | `obs_spread_or_mean_baseline` | `after_aggregation` | `not_applicable` | no | no |
| [`INE`](metric-audit.md#metric-ine) | `paired_pattern` | `squared` | `none` | `not_applicable` | `not_applicable` | no | no |

### Summary (4)

| Metric | coupling | error form | scaling | scaling order | aggregation | swap invariant | penalty symmetric |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [`IQR`](metric-audit.md#metric-iqr) | `univariate` | `not_applicable` | `none` | `not_applicable` | `not_applicable` | n/a | n/a |
| [`STD`](metric-audit.md#metric-std) | `univariate` | `not_applicable` | `none` | `not_applicable` | `not_applicable` | n/a | n/a |
| [`MEAN`](metric-audit.md#metric-mean) | `univariate` | `not_applicable` | `none` | `not_applicable` | `not_applicable` | n/a | n/a |
| [`MEDIAN`](metric-audit.md#metric-median) | `univariate` | `not_applicable` | `none` | `not_applicable` | `not_applicable` | n/a | n/a |

## Confirmed duplicates

These metrics share one computation engine, stated in their docstrings and checked by the audit. Each group differs only by scale, a flag, or a special-case rule.

- [`MAE`](metric-audit.md#metric-mae), [`MAGE`](metric-audit.md#metric-mage), [`CRPS`](metric-audit.md#metric-crps)
- [`LCCC`](metric-audit.md#metric-lccc), [`lambda`](metric-audit.md#metric-lambda)
- [`EV`](metric-audit.md#metric-ev), [`VAF`](metric-audit.md#metric-vaf)
- [`CRM`](metric-audit.md#metric-crm), [`MBD`](metric-audit.md#metric-mbd)
- [`RE`](metric-audit.md#metric-re), [`MAPE`](metric-audit.md#metric-mape), [`MNAE`](metric-audit.md#metric-mnae)
- [`EC`](metric-audit.md#metric-ec), [`NSE`](metric-audit.md#metric-nse), [`SS`](metric-audit.md#metric-ss)
- [`A10`](metric-audit.md#metric-a10), [`AIndex`](metric-audit.md#metric-aindex), [`A20`](metric-audit.md#metric-a20)
- [`MNB`](metric-audit.md#metric-mnb), [`MPE`](metric-audit.md#metric-mpe)
- [`FAE`](metric-audit.md#metric-fae), [`MFE`](metric-audit.md#metric-mfe)
- [`KGE`](metric-audit.md#metric-kge), [`RED`](metric-audit.md#metric-red)

## Candidate duplicates (unconfirmed)

Non-univariate metrics with the same answer on coupling, error_form, scaling, scaling_order, aggregation, swap_invariant and penalty_symmetric, excluding groups that already share one engine. Agreement on these axes does not mean the values are equal; it only marks metrics worth comparing. This list is generated.

- [`R`](metric-audit.md#metric-r), [`R2`](metric-audit.md#metric-r2) (coupling `paired_pattern`, error form `moments`, scaling `dimensionless_by_construction`)
- [`SpearmanR`](metric-audit.md#metric-spearmanr), [`KendallTau`](metric-audit.md#metric-kendalltau) (coupling `paired_pattern`, error form `rank`, scaling `dimensionless_by_construction`)
- [`LCCC`](metric-audit.md#metric-lccc), [`lambda`](metric-audit.md#metric-lambda), [`TSS`](metric-audit.md#metric-tss) (coupling `mixed`, error form `moments`, scaling `dimensionless_by_construction`)
- [`RE`](metric-audit.md#metric-re), [`MAAPE`](metric-audit.md#metric-maape), [`MNAE`](metric-audit.md#metric-mnae), [`MAPE`](metric-audit.md#metric-mape) (coupling `paired_point`, error form `absolute`, scaling `observations`)
- [`EC`](metric-audit.md#metric-ec), [`NSE`](metric-audit.md#metric-nse), [`NNSE`](metric-audit.md#metric-nnse), [`SS`](metric-audit.md#metric-ss) (coupling `paired_point`, error form `squared`, scaling `obs_spread_or_mean_baseline`)
- [`CI`](metric-audit.md#metric-ci), [`DE`](metric-audit.md#metric-de), [`RNP`](metric-audit.md#metric-rnp) (coupling `mixed`, error form `not_applicable`, scaling `dimensionless_by_construction`)
- [`FB`](metric-audit.md#metric-fb), [`MFB`](metric-audit.md#metric-mfb) (coupling `paired_point`, error form `signed`, scaling `pred_plus_obs`)
- [`FAE`](metric-audit.md#metric-fae), [`MFE`](metric-audit.md#metric-mfe), [`sMAPE`](metric-audit.md#metric-smape) (coupling `paired_point`, error form `absolute`, scaling `pred_plus_obs`)
- [`RMSD`](metric-audit.md#metric-rmsd), [`U95`](metric-audit.md#metric-u95) (coupling `paired_point`, error form `squared`, scaling `observations`)
- [`MAD`](metric-audit.md#metric-mad), [`NMAEp`](metric-audit.md#metric-nmaep) (coupling `paired_point`, error form `absolute`, scaling `observations`)
- [`RAE`](metric-audit.md#metric-rae), [`WIAr`](metric-audit.md#metric-wiar), [`LCE`](metric-audit.md#metric-lce) (coupling `paired_point`, error form `absolute`, scaling `obs_spread_or_mean_baseline`)
- [`KGE`](metric-audit.md#metric-kge), [`KGE2012`](metric-audit.md#metric-kge2012), [`KGEdp`](metric-audit.md#metric-kgedp), [`LME`](metric-audit.md#metric-lme), [`LCEf`](metric-audit.md#metric-lcef), [`RED`](metric-audit.md#metric-red), [`SPAEF`](metric-audit.md#metric-spaef), [`Esp`](metric-audit.md#metric-esp), [`WASPAEF`](metric-audit.md#metric-waspaef) (coupling `mixed`, error form `moments`, scaling `dimensionless_by_construction`)
- [`KSI`](metric-audit.md#metric-ksi), [`PHI`](metric-audit.md#metric-phi), [`SUSE`](metric-audit.md#metric-suse), [`AD`](metric-audit.md#metric-ad) (coupling `unpaired`, error form `distribution_distance`, scaling `dimensionless_by_construction`)
- [`MBF`](metric-audit.md#metric-mbf), [`NMBF`](metric-audit.md#metric-nmbf) (coupling `unpaired`, error form `moments`, scaling `observations`)
- [`MSDdecomposition`](metric-audit.md#metric-msddecomposition), [`SMAdecomposition`](metric-audit.md#metric-smadecomposition) (coupling `mixed`, error form `squared`, scaling `none`)
- [`BDSdecomposition`](metric-audit.md#metric-bdsdecomposition), [`KSdecomposition`](metric-audit.md#metric-ksdecomposition) (coupling `mixed`, error form `squared`, scaling `none`)

### Known algebraic relations

Each relation below was checked against the code on random positive data. They are written by hand.

- LCE = 1 - RAE. Both divide the sum of absolute errors by the sum of absolute deviations of the observations from their mean.
- R2 = R squared.
- NNSE = 1 / (2 - NSE).
- sMAPE = 100 * FAE when prediction and observation values are all positive. For mixed signs the two denominators differ.
- MFB and FB differ only in how a (0, 0) pair is handled: MFB counts it as 0, FB leaves it out of the mean. Without such pairs they are equal. MFE and FAE have the same relation.

## Gaps named in the literature

The library has no metric for these. Each absence was checked in `error_metrics/core.py`.

- Time shift or lag: no cross-correlation function or lag at maximum correlation (Bennett et al. 2013, Table 6.2). `MASE` and `U2` use time order only for a no-change baseline.
- Event-based scores: `EventScores` covers binary events (hits, false alarms, misses and correct negatives against one threshold, Bennett et al. 2013, Table 3, items 3.3 to 3.9). It has no multi-category table and no probability of exceeding a threshold. `FAC2`, `A10`, `A20` and `PCD` are hit rates on a ratio band or on direction, not event scores. `PeakTiming` is the only peak-error metric: it scores the time offset at observed peaks, not peak magnitude.
- Per-point benchmark-relative errors: `RelAE` returns MRAE, MdRAE and GMRAE against a no-change or a user-given benchmark (Hyndman and Koehler 2006, section 2.3). It returns NaN where a benchmark error is 0, does not winsorize extreme ratios and has no squared form. `MASE` and `U2` have scaling_order after_aggregation (they divide an aggregated error by an aggregated no-change error), and `RAE` compares summed errors against an observation-mean baseline, not a point-by-point benchmark forecast.
