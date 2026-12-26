[Home](../README.md) | [Usage](usage.md) | [Metrics](metrics.md) | [Ranking](ranking.md) | [Error sources](error-sources.md) | [Intervals](intervals.md) | [Weights](weights.md) | [Groups](groups.md) | [All pages](../README.md#documentation)

# Choosing a default metric set

`CORE_SET` is now chosen by [docs/metric-robustness.md](metric-robustness.md). This page records the earlier study, which used time series only and chose the pair `KGEdp` and `KendallTau`.

That pair recovers offset, amplitude and timing errors. It does not recover noise, outliers or distribution shape, and no feature set tested did. Timing is recovered better by a measure this library lacks: the lag of the peak cross-correlation. The result is partial.

The experiment is in `experiments/metric_selection/`. The numbers below come from `results/summary.json` (main run) and `results/followup_summary.json` (follow-up). Both files are in git. The raw simulation outputs are not. The README in that folder says how to regenerate them.

Terms used below:

- Recovery R^2: the coefficient of determination of a model that predicts the true size of an injected error from a set of metric values, scored on simulations the model was not trained on. 1 is perfect, 0 is no better than the mean, and negative values are worse than the mean.
- Type A and type P: the two kinds of simulated observed series. Type A is a zero-mean anomaly with negative values. Type P is positive and skewed.
- AR(1): a first-order autoregressive process, in which each value depends on the previous value plus noise.
- SD: standard deviation.

## Why KGEdp and KendallTau

Type A is the cleanest test, because the error recipes are exact on the raw scale there (see "Limits" for type P).

- On type A, the two-metric set recovers the true error sizes as well as all 143 metric outputs used together. The mean held-out R^2 is 0.44 for the set and 0.44 for the 143-column ceiling (mean over six error factors and three lengths).
- In the per-case forward selection, `KGEdp` is picked first in all 6 data-type and length cases. A rank correlation is picked in all 6 (`KendallTau` in four, `SpearmanR` in two).
- Both metrics stay defined on zero-mean data. "Limits" lists the metrics that do not.

## Selection procedure and status

The pass criteria are thresholds at the top of `analyse.py`:

- Recovery test: recovery R^2 of at least 0.5 per error factor.
- Cinkus test: an overall pass rate of at least 0.9 and a pass rate of at least 0.8 for every ordered pair of errors.
- Cover rule: from clusters of metrics with similar responses (response profiles), choose at most one metric per cluster so that every error type is covered.

The cover rule selects only `A10` (the share of points whose observation-to-prediction ratio lies within 10% of 1). Nearly every metric responds to every error, so the "responds" label does not discriminate between metrics. `A10` recovers almost nothing: R^2 is at most 0.48, and near zero or negative for the other factors. Its worst-pair Cinkus pass rate is 0. The cover rule therefore does not select the pair.

Two exploratory steps select the pair. Neither is a pass criterion.

1. Forward selection on cross-validated recovery R^2. It adds the metric with the largest gain and stops when the gain is below 0.02. It chooses `KGEdp`, `KendallTau`, `PHI`, `GMB`.
2. The checks in `followup.py`: a ceiling (all 143 outputs), oracle features, and a comparison of six candidate sets.

## Method

Each simulated pair is an observed series and a predicted series made by damaging the observed one in a known way, so a metric can be judged on whether it recovers the damage.

Observed series: a seasonal cycle plus AR(1) noise, with a period of 365 steps (25 steps when n = 50). Type P series are exponentiated, which makes them positive and skewed. Lengths are n = 50, 365 and 3650, with 20 seeds for every type and length.

Six error recipes each change one property: offset, amplitude, timing (circular shift of 1 to 10 steps), variance-preserving noise, outliers (1% to 10% of points, spikes of 5 SD), and distribution shape (same ranks, mean and SD, different skewness). `tests/test_metric_selection_recipes.py` checks that each recipe leaves the other properties unchanged. Type P recipes preserve the mean and SD on the log scale only.

Each registered metric is called with its defaults, and each tuple component is its own column (143 columns). The metrics `MEAN`, `MEDIAN`, `STD`, `IQR` and `Gini` are excluded because they have no fixed ideal value. `PeakTiming`, `MSPAEF`, `SPAEF`, `Esp`, `WASPAEF`, `INE`, `EventScores`, `ClassScores`, `DiagRatios` and `PinballLoss` are excluded because they are not among the 143 outputs: `PeakTiming` has a default window that does not suit a 365-step season, and `EventScores`, `ClassScores`, `DiagRatios` and `PinballLoss` need an argument.

Recovery test: 600 random mixtures per data type and length, with all six errors applied together at random sizes. An extra-trees model (a random-forest variant, 100 trees) is trained on mixtures 0 to 399. It predicts the true size of each error from a set's raw outputs. R^2 is reported on the 200 held-out mixtures. An error counts as recovered at R^2 of 0.5 or more.

Cinkus test: a "bad-good" simulation has one error at a high level, and the matching "bad-bad" simulation adds a second error. A set passes a pair if bad-bad scores worse than bad-good. The score is the distance of the set's metric values to their ideal values.

Follow-up features. The ceiling is the same model fitted on all 143 columns. The oracle features use the prediction and observation series directly, which no metric does: the lag of the peak cross-correlation (`or_lag`, searched within half the series length), the kurtosis of the residuals, the difference in skewness, and the fraction of residuals beyond 3 median absolute deviations.

Borrowed designs: St-Aubin and Agard (2022), Forecasting 4(4):882-903, doi 10.3390/forecast4040048 (known-truth recovery); Cinkus et al. (2023), HESS 27:2397-2411, doi 10.5194/hess-27-2397-2023 (bad-good versus bad-bad); Ferri et al. (2009), Pattern Recognition Letters 30(1):27-38 and Bae et al. (2025), arXiv 2507.02225 (rank-correlation clustering).

Runtime: no metric took more than 0.15 s at n = 3650 (`dCor`, 0.144 s) (`results/profile_seconds.csv`). The full simulation ran in 177 s on 14 cores (`results/run.log`).

## Candidate sets compared

All numbers are held-out recovery R^2 averaged over the three lengths, from `results/followup_summary.json`. The last column is the mean of the six factor values. Type A is the primary evidence; type P is secondary.

Type A (zero-mean):

| set | offset | amplitude | timing | noise | outliers | shape | mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ceiling, all 143 outputs | 0.94 | 0.83 | 0.60 | 0.19 | 0.09 | 0.01 | 0.44 |
| KGEdp + KendallTau (chosen) | 0.92 | 0.85 | 0.59 | 0.21 | 0.12 | -0.06 | 0.44 |
| KGEdp + KendallTau + PHI + GMB | 0.91 | 0.85 | 0.60 | 0.23 | 0.11 | 0.00 | 0.45 |
| MAEdecomposition + KGEdp + BDSdecomposition | 0.92 | 0.88 | 0.54 | 0.12 | 0.05 | -0.05 | 0.41 |
| KGEdp alone | 0.94 | 0.87 | 0.54 | 0.06 | 0.04 | -0.08 | 0.40 |
| MAE + RMSE + MB + R | 0.90 | 0.74 | 0.55 | 0.08 | -0.01 | -0.09 | 0.36 |
| RMSE alone | -0.12 | 0.73 | 0.00 | -0.11 | -0.03 | -0.08 | 0.06 |

Type P (positive, skewed; recipes preserve mean and standard deviation on the log scale only, so read with care):

| set | offset | amplitude | timing | noise | outliers | shape | mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ceiling, all 143 outputs | 0.88 | 0.84 | 0.57 | 0.22 | 0.03 | 0.07 | 0.44 |
| KGEdp + KendallTau (chosen) | 0.52 | 0.60 | 0.55 | 0.19 | -0.01 | -0.03 | 0.30 |
| KGEdp + KendallTau + PHI + GMB | 0.83 | 0.79 | 0.57 | 0.21 | 0.05 | 0.11 | 0.43 |
| MAEdecomposition + KGEdp + BDSdecomposition | 0.64 | 0.68 | 0.19 | 0.00 | 0.04 | 0.06 | 0.27 |
| KGEdp alone | 0.54 | 0.56 | 0.17 | -0.01 | 0.03 | 0.04 | 0.22 |
| MAE + RMSE + MB + R | 0.53 | 0.52 | 0.18 | -0.02 | 0.04 | 0.03 | 0.21 |
| RMSE alone | 0.04 | 0.06 | 0.00 | -0.01 | -0.01 | 0.00 | 0.01 |

On type P the four-metric set (adding `PHI` and `GMB`) recovers more than the pair (mean 0.43 against 0.30), mainly on offset and amplitude. The pair is therefore not final for positive, skewed data. On type A the two sets are equal within 0.01.

Cinkus test (distance to ideal value, mean overall pass rate over the three lengths; worst pair is the minimum over lengths and ordered pairs):

| set | overall A | worst pair A | overall P | worst pair P |
| --- | --- | --- | --- | --- |
| KGEdp + KendallTau (chosen) | 0.95 | 0.20 | 0.90 | 0.40 |
| KGEdp + KendallTau + PHI + GMB | 0.95 | 0.45 | 0.90 | 0.05 |
| MAEdecomposition + KGEdp + BDSdecomposition | 0.95 | 0.20 | 0.86 | 0.50 |
| KGEdp alone | 0.95 | 0.20 | 0.88 | 0.40 |
| MAE + RMSE + MB + R | 0.94 | 0.20 | 0.86 | 0.50 |
| RMSE alone | 0.94 | 0.20 | 0.77 | 0.35 |

No set meets the per-pair criterion of 0.8. The worst pair of the four-metric set `KGEdp` + `KendallTau` + `PHI` + `GMB` is 0.45 on type A and 0.05 on type P. The per-pair breakdown is not stored. The Cinkus test therefore does not separate the candidates well, except that `RMSE` alone is worse on type P.

## Gap: timing

On type A, the four oracle features recover timing with R^2 0.92 (mean over lengths), against 0.60 for all 143 metric outputs and 0.59 for the chosen pair. Adding the oracle features to all 143 outputs gives 0.94. Bennett et al. (2013), Environmental Modelling and Software 40:1-20, Table 6 lists the cross-correlation function. This library has no metric that returns a cross-correlation lag. `PeakTiming` (Kratzert et al. 2021) returns the offset between observed and predicted peaks. It is not among the 143 outputs, so this experiment does not measure how much timing information it adds to the core pair.

The oracle gain does not carry over to type P: the oracle features alone give timing R^2 0.26 there, against 0.57 for all outputs. The experiment does not explain the difference.

## Limits

- Outliers, noise and shape were not recovered (R^2 below 0.5) by any set or feature group tested: the best value in any row of the tables above or of the oracle runs is noise 0.24 (oracle features plus all outputs, type P), outliers 0.14 (oracle features alone, type P) and shape 0.39 (oracle features alone, type A). The 143-column ceiling reaches at most 0.22, 0.09 and 0.07. This may come from the simulation design (for example the mixture ranges, the single tree model, or the recipe definitions) rather than from the metrics. The experiment gives no evidence for a minimal set that recovers these three errors.
- Cluster membership is not evidence of redundancy. One shared "overall badness" factor (the first principal component) explains 71% (P) and 64% (A) of the variance of the mixture distances. After removing it, only 76 of 692 same-cluster pairs (P) and 82 of 568 (A) stay together. The clusters are coarse.
- Type P: the recipes preserve mean and standard deviation on the log scale only, and scale-dependent metrics (RMSE, MAE, NSE) lose because every series has its own scale; no rescaling was applied. Type P results are secondary evidence.
- 20 metrics are undefined (NaN) on 29% to 87% of type A cases and 0% of type P cases, so they are unsuitable as defaults for data that crosses zero: NMSE, CRM, MFB, MFE, MBD, RMSD, MAD, SD, U95, TS, KGE, KGE2012, LME, LCEf, MBF, NMBF, RED, RNP, MSLE, NMAEp. TS also responded to no error.
- One series family (seasonal plus AR(1)) and two data types. Real series with trends, intermittency or heavy tails may differ. Timing shifts of 1 to 10 steps are small against a 365-step season.
- The R^2 values depend on the tree model, the mixture ranges (offset up to 2 SD, amplitude 0.3 to 3, timing up to 10, noise up to 0.9, outliers up to 10%, shape up to 1.5) and the 400 training mixtures.
- The forward selection and the follow-up comparison are exploratory, not pass criteria. The 0.02 stopping threshold of the forward selection is arbitrary.

## Figures

The heatmap shows which metrics respond to which error. A white cell means no response. A grey cell also means no response, but there the metric was undefined (NaN) in 30% to 89% of the runs. The dendrogram shows the clustering of response profiles. Neither depends on the chosen set. Read the clusters with the cluster limit above.

![Response heatmap](figures/metric-selection-heatmap.png)

![Dendrogram](figures/metric-selection-dendrogram.png)

Response families, from the heatmap:

- One 33-metric cluster of squared and absolute error scores and their normalised forms responds to almost every error (`RMSE`, `MAE`, the `NSE` family, `KGEdp`, `WIA`, `LCCC`, `BM`, the decompositions).
- The relative-bias metrics (`MBF`, `NMBF`, `CRM`, `MBD`, `MFB`, `MB`, the `MAPE` family) respond mainly to offset on type P and are undefined or silent on type A.
- `SpearmanR`, `KendallTau` and `PCD` respond to timing, noise and outliers.
- `R`, `R2` and `dCor` respond to amplitude, timing, noise, outliers and shape.

## Where each member comes from

Per-case forward selection, from `results/summary.json`:

| case | set |
| --- | --- |
| P / 50 | KGEdp, KendallTau, WIAr |
| P / 365 | KGEdp, KSI, SpearmanR, GMB |
| P / 3650 | KGEdp, KSI, SpearmanR, GMB, PHI |
| A / 50 | KGEdp, KendallTau |
| A / 365 | KGEdp, KendallTau |
| A / 3650 | KGEdp, KendallTau, ME |

Full-data forward order: KGEdp, KendallTau, PHI, GMB (mean cross-validated R^2 0.29, 0.36, 0.39, 0.41). A distribution metric (GMB, KSI or PHI) joins on type P at n of 365 or more and never on type A.
