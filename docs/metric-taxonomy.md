[Home](../README.md) | [Usage](usage.md) | [Metrics](metrics.md) | [Ranking](ranking.md) | [Error sources](error-sources.md) | [Intervals](intervals.md) | [Weights](weights.md) | [Groups](groups.md) | [All pages](../README.md#documentation)

# Metric taxonomy

This page is generated from the `taxonomy` object of each record in `audit/metrics.yaml`. It labels every registered metric on a fixed set of axes, so a reader can compare metrics that look alike and see where the library repeats itself or has no metric. Each label describes what the library computes by default, not other definitions that share the name.

## Axes

- **coupling**: how predictions are matched to observations.
  - `unpaired` compares the two series as distributions or summaries and ignores the pairing (Bennett et al. 2013, section 4.1).
  - `paired_point` forms point-by-point errors (section 4.2).
  - `paired_pattern` compares how the two series vary together over the whole series, such as correlation (section 4.3).
  - `sequential` uses time order.
  - `mixed` combines components with different coupling.
  - `univariate` reads one series and does not compare.
- **aspect**: the part of the mismatch the metric measures. The values are accuracy, bias, spread, association, distribution shape, timing, composite (one score built from several components), decomposed (a result returned in components), and summary (a plain statistic of one series). Murphy (1988) and Gupta et al. (2009) discuss these aspects.
- **error_form**: the form of the discrepancy. The values are signed, absolute, squared, log ratio, hit rate, rank, distribution distance, dependence, and moments (means, standard deviations and correlation). Botchkarev (2019) lists the point distances as D1 to D5. Bennett et al. (2013), Table 3, lists the hit rates.
- **scaling**: what the error is divided by or compared with. The values are nothing (data units), the observations, the sum of prediction and observation, an observation-mean baseline (as in `NSE`), a persistence baseline (a forecast that repeats the previous observation, as in `MASE`), and dimensionless by construction. Botchkarev (2019) lists the scalings as N1 to N5. Hyndman and Koehler (2006) define the baselines.
- **scaling_order**: for a scaled metric, when the scaling happens.
  - `per_point`: each error is scaled before the average. Example: `MAPE` = mean(|e| / |obs|). Hyndman and Koehler (2006) call this a relative error.
  - `after_aggregation`: the errors are aggregated first, and the result is then scaled. Example: `MAD` = 100 * mean|e| / mean(obs). Hyndman and Koehler (2006) call this a relative measure. Botchkarev (2019) calls the two forms primary and extended measures.
  - `not_applicable`: the metric is not scaled.
  - A scaled metric of any coupling has `per_point` or `after_aggregation`. A ratio of means or of other aggregates has `after_aggregation`.
- **aggregation**: how point errors combine, for example mean, median or sum. Only point-by-point metrics have one.
- **swap_invariant**: whether swapping predictions and observations leaves the value unchanged.
- **penalty_symmetric**: whether an over-prediction and an under-prediction of the same size get the same penalty.

## Sources

- Hyndman and Koehler (2006), International Journal of Forecasting 22(4):679-688.
- Botchkarev (2019), Interdisciplinary Journal of Information, Knowledge, and Management 14:45-76, doi 10.28945/4184.
- Bennett et al. (2013), Environmental Modelling and Software 40:1-20, doi 10.1016/j.envsoft.2012.09.011, sections 4.1 to 4.3.
- Murphy (1988).
- Gupta et al. (2009).

## How the labels are checked

Running the code gives four labels: the `unpaired` and `paired_pattern` values of coupling, `swap_invariant` and `penalty_symmetric`. `tests/test_taxonomy.py` repeats those runs, so a code change that breaks a label fails the test. A person assigned all other labels. Each record also stores the data requirements and the output shape under `properties`.

## Metrics by aspect

### Accuracy (54)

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
| [`ClassScores`](metric-audit.md#metric-classscores) | `paired_point` | `hit_rate` | `dimensionless_by_construction` | `not_applicable` | `sum` | no | no |
| [`DiagRatios`](metric-audit.md#metric-diagratios) | `paired_point` | `hit_rate` | `dimensionless_by_construction` | `not_applicable` | `sum` | no | no |
| [`PinballLoss`](metric-audit.md#metric-pinballloss) | `paired_point` | `absolute` | `none` | `not_applicable` | `mean` | no | no |
| [`MSE`](metric-audit.md#metric-mse) | `paired_point` | `squared` | `none` | `not_applicable` | `mean` | yes | yes |
| [`SSE`](metric-audit.md#metric-sse) | `paired_point` | `squared` | `none` | `not_applicable` | `sum` | yes | yes |
| [`RelSE`](metric-audit.md#metric-relse) | `paired_point` | `squared` | `obs_spread_or_mean_baseline` | `after_aggregation` | `sum` | no | yes |
| [`RRSE`](metric-audit.md#metric-rrse) | `paired_point` | `squared` | `obs_spread_or_mean_baseline` | `after_aggregation` | `sum` | no | yes |
| [`GMAE`](metric-audit.md#metric-gmae) | `paired_point` | `absolute` | `none` | `not_applicable` | `geometric_mean` | yes | yes |
| [`GRMSE`](metric-audit.md#metric-grmse) | `paired_point` | `squared` | `none` | `not_applicable` | `geometric_mean` | yes | yes |
| [`MSPE`](metric-audit.md#metric-mspe) | `paired_point` | `squared` | `observations` | `per_point` | `mean` | no | yes |
| [`RMSPE`](metric-audit.md#metric-rmspe) | `paired_point` | `squared` | `observations` | `per_point` | `mean` | no | yes |
| [`MRAE`](metric-audit.md#metric-mrae) | `paired_point` | `absolute` | `obs_spread_or_mean_baseline` | `per_point` | `mean` | no | yes |
| [`RD`](metric-audit.md#metric-rd) | `paired_point` | `squared` | `observations` | `per_point` | `sum` | no | no |
| [`NMAEF`](metric-audit.md#metric-nmaef) | `paired_point` | `absolute` | `observations` | `after_aggregation` | `mean` | yes | no |
| [`MdAPE`](metric-audit.md#metric-mdape) | `paired_point` | `absolute` | `observations` | `per_point` | `median` | no | yes |
| [`MSA`](metric-audit.md#metric-msa) | `paired_point` | `log_ratio` | `observations` | `per_point` | `median` | yes | no |

### Bias (13)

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
| [`FBCH`](metric-audit.md#metric-fbch) | `unpaired` | `signed` | `pred_plus_obs` | `after_aggregation` | `not_applicable` | no | no |
| [`SSPB`](metric-audit.md#metric-sspb) | `paired_point` | `log_ratio` | `observations` | `per_point` | `median` | no | no |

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
| [`PeakTiming`](metric-audit.md#metric-peaktiming) | `sequential` | `absolute` | `none` | `not_applicable` | `not_applicable` | no | no |

### Composite (20)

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
| [`GTcriteria`](metric-audit.md#metric-gtcriteria) | `mixed` | `moments` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | no | no |
| [`Rm`](metric-audit.md#metric-rm) | `mixed` | `moments` | `dimensionless_by_construction` | `not_applicable` | `not_applicable` | no | no |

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

The metrics in each group share one computation engine, as their docstrings state. Within a group, the metrics differ only by a scale, a flag, or a special-case rule.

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
- [`GMAE`](metric-audit.md#metric-gmae), [`GRMSE`](metric-audit.md#metric-grmse)

## Candidate duplicates

Each group lists metrics that are not `univariate` and have the same label on coupling, error_form, scaling, scaling_order, aggregation, swap_invariant and penalty_symmetric. Groups that share one engine are left out. Equal labels do not mean equal values. The groups are unconfirmed and mark metrics to compare.

- [`RMSE`](metric-audit.md#metric-rmse), [`MSE`](metric-audit.md#metric-mse) (coupling `paired_point`, error form `squared`, scaling `none`)
- [`R`](metric-audit.md#metric-r), [`R2`](metric-audit.md#metric-r2) (coupling `paired_pattern`, error form `moments`, scaling `dimensionless_by_construction`)
- [`SpearmanR`](metric-audit.md#metric-spearmanr), [`KendallTau`](metric-audit.md#metric-kendalltau) (coupling `paired_pattern`, error form `rank`, scaling `dimensionless_by_construction`)
- [`LCCC`](metric-audit.md#metric-lccc), [`lambda`](metric-audit.md#metric-lambda), [`TSS`](metric-audit.md#metric-tss) (coupling `mixed`, error form `moments`, scaling `dimensionless_by_construction`)
- [`RE`](metric-audit.md#metric-re), [`MAAPE`](metric-audit.md#metric-maape), [`MNAE`](metric-audit.md#metric-mnae), [`MAPE`](metric-audit.md#metric-mape) (coupling `paired_point`, error form `absolute`, scaling `observations`)
- [`EC`](metric-audit.md#metric-ec), [`NSE`](metric-audit.md#metric-nse), [`NNSE`](metric-audit.md#metric-nnse), [`SS`](metric-audit.md#metric-ss), [`RelSE`](metric-audit.md#metric-relse), [`RRSE`](metric-audit.md#metric-rrse) (coupling `paired_point`, error form `squared`, scaling `obs_spread_or_mean_baseline`)
- [`CI`](metric-audit.md#metric-ci), [`DE`](metric-audit.md#metric-de), [`RNP`](metric-audit.md#metric-rnp) (coupling `mixed`, error form `not_applicable`, scaling `dimensionless_by_construction`)
- [`FB`](metric-audit.md#metric-fb), [`MFB`](metric-audit.md#metric-mfb) (coupling `paired_point`, error form `signed`, scaling `pred_plus_obs`)
- [`FAE`](metric-audit.md#metric-fae), [`MFE`](metric-audit.md#metric-mfe), [`sMAPE`](metric-audit.md#metric-smape) (coupling `paired_point`, error form `absolute`, scaling `pred_plus_obs`)
- [`RMSD`](metric-audit.md#metric-rmsd), [`U95`](metric-audit.md#metric-u95) (coupling `paired_point`, error form `squared`, scaling `observations`)
- [`MAD`](metric-audit.md#metric-mad), [`NMAEp`](metric-audit.md#metric-nmaep) (coupling `paired_point`, error form `absolute`, scaling `observations`)
- [`RAE`](metric-audit.md#metric-rae), [`WIAr`](metric-audit.md#metric-wiar), [`LCE`](metric-audit.md#metric-lce) (coupling `paired_point`, error form `absolute`, scaling `obs_spread_or_mean_baseline`)
- [`RSE`](metric-audit.md#metric-rse), [`SSE`](metric-audit.md#metric-sse) (coupling `paired_point`, error form `squared`, scaling `none`)
- [`KGE`](metric-audit.md#metric-kge), [`KGE2012`](metric-audit.md#metric-kge2012), [`KGEdp`](metric-audit.md#metric-kgedp), [`LME`](metric-audit.md#metric-lme), [`LCEf`](metric-audit.md#metric-lcef), [`RED`](metric-audit.md#metric-red), [`SPAEF`](metric-audit.md#metric-spaef), [`Esp`](metric-audit.md#metric-esp), [`WASPAEF`](metric-audit.md#metric-waspaef), [`GTcriteria`](metric-audit.md#metric-gtcriteria), [`Rm`](metric-audit.md#metric-rm) (coupling `mixed`, error form `moments`, scaling `dimensionless_by_construction`)
- [`KSI`](metric-audit.md#metric-ksi), [`PHI`](metric-audit.md#metric-phi), [`SUSE`](metric-audit.md#metric-suse), [`AD`](metric-audit.md#metric-ad) (coupling `unpaired`, error form `distribution_distance`, scaling `dimensionless_by_construction`)
- [`MBF`](metric-audit.md#metric-mbf), [`NMBF`](metric-audit.md#metric-nmbf) (coupling `unpaired`, error form `moments`, scaling `observations`)
- [`MSDdecomposition`](metric-audit.md#metric-msddecomposition), [`SMAdecomposition`](metric-audit.md#metric-smadecomposition) (coupling `mixed`, error form `squared`, scaling `none`)
- [`BDSdecomposition`](metric-audit.md#metric-bdsdecomposition), [`KSdecomposition`](metric-audit.md#metric-ksdecomposition) (coupling `mixed`, error form `squared`, scaling `none`)
- [`EventScores`](metric-audit.md#metric-eventscores), [`ClassScores`](metric-audit.md#metric-classscores), [`DiagRatios`](metric-audit.md#metric-diagratios) (coupling `paired_point`, error form `hit_rate`, scaling `dimensionless_by_construction`)
- [`MSPE`](metric-audit.md#metric-mspe), [`RMSPE`](metric-audit.md#metric-rmspe) (coupling `paired_point`, error form `squared`, scaling `observations`)

### Known algebraic relations

A person wrote these relations. Each was checked against the code on random positive data.

- `LCE` = 1 - `RAE`. Both divide the sum of absolute errors by the sum of the absolute deviations of the observations from their mean.
- `R2` is the square of `R`.
- `NNSE` = 1 / (2 - `NSE`).
- `sMAPE` = 100 * `FAE` when all prediction and observation values are positive. With mixed signs, the two denominators differ.
- `MFB` and `FB` differ only in how they handle a (0, 0) pair. `MFB` counts the pair as 0. `FB` leaves it out of the mean. Without such pairs, the two are equal. `MFE` and `FAE` have the same relation.

## Gaps named in the literature

The library has no metric for these topics. `error_metrics/_metrics/` contains none.

- Time shift or lag: no cross-correlation function and no lag at maximum correlation (Bennett et al. 2013, Table 6.2). `MASE` and `U2` use time order only for the persistence baseline.
- Event-based scores: `EventScores`, `ClassScores` and `DiagRatios` cover binary events (hits, false alarms, misses and correct negatives against one threshold, Bennett et al. 2013, Table 3, items 3.3 to 3.9, and the binary scores of Naser and Alavi 2023, Table 2). It has no multi-category table and no probability of exceeding a threshold. `FAC2`, `A10`, `A20` and `PCD` are hit rates on a ratio band or on direction, not event scores. `PeakTiming` is the only peak metric. It scores the time offset at observed peaks, not the peak magnitude.
- Per-point benchmark-relative errors: no MRAE or GMRAE (Hyndman and Koehler 2006, section 2.3). `MASE` and `U2` have `after_aggregation` scaling order, because each divides an aggregated error by an aggregated persistence error. `RAE` compares summed errors with an observation-mean baseline, not with a point-by-point benchmark forecast.
