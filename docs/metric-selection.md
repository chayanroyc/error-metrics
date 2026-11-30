# Choosing a default metric set

The result is partial. The default set is `CORE_SET = ("KGEdp", "KendallTau")`. It recovers offset, amplitude and timing errors. It does not recover noise, outliers or distribution shape, and no feature set tested did. Timing is recovered better by a measure this library lacks (the lag of the peak cross-correlation).

The experiment is in `experiments/metric_selection/`. Numbers below come from `results/summary.json` (main run) and `results/followup_summary.json` (follow-up). Both files are in git. The raw simulation outputs are not; the README in that folder says how to regenerate them.

## Why KGEdp and KendallTau

The cleanest test is type A, the zero-mean data, because the error recipes are exact on the raw scale there (see "Limits" for type P).

- On type A, the two-metric set recovers the true error sizes as well as all 143 metric outputs used together: mean held-out R^2 0.44 for the set and 0.44 for the 143-column ceiling (mean over six error factors and three lengths).
- In the per-case forward selection, KGEdp is picked first in all 6 data-type and length cases, and a rank correlation (KendallTau or SpearmanR) is picked in all 6 (KendallTau in four, SpearmanR in two).
- Both metrics stay defined on zero-mean data. The metrics that do not are listed under "Limits".

## What was pre-set and what was added after seeing results

Pre-set (design v2, thresholds fixed in `analyse.py` before results were read):

- Response profiles, clustering, and a greedy cover rule: choose at most one metric per cluster so that every error type is covered.
- Recovery test and Cinkus test as pass criteria (recovery R^2 at least 0.5 per factor; Cinkus overall pass rate at least 0.9 and at least 0.8 for every ordered pair of errors).

The pre-set cover rule failed. It collapsed to a single metric, A10, because nearly every metric responds to every error, so the "responds" label does not discriminate. A10 recovers almost nothing (R^2 at most 0.48, near zero or negative for the other factors) and has a worst-pair Cinkus pass rate of 0.

Added after seeing results, so these are exploratory and not confirmatory:

1. Forward selection on cross-validated recovery R^2 (stop when the gain is below 0.02). It chose KGEdp, KendallTau, PHI, GMB.
2. The follow-up checks in `followup.py`, all tagged `[ADDED AFTER SEEING RESULTS]`: a ceiling (all 143 outputs), oracle features, and a comparison of six candidate sets.

## Method

Each simulated pair is an observed series and a predicted series made by damaging the observed one in a known way, so a metric can be judged on whether it recovers the damage.

Observed series: a seasonal cycle plus AR(1) noise (period 365 steps, or 25 when n = 50). Type P is positive and skewed (the series is exponentiated). Type A is a zero-mean anomaly with negative values. Lengths n = 50, 365, 3650; 20 seeds for every type and length.

Six error recipes, each changing one property: offset, amplitude, timing (circular shift of 1 to 10 steps), variance-preserving noise, outliers (1% to 10% of points, spikes of 5 standard deviations), and distribution shape (same ranks, mean and standard deviation, different skewness). `tests/test_metric_selection_recipes.py` checks that each recipe leaves the other properties unchanged. Type P recipes preserve the mean and standard deviation on the log scale only.

Every registered metric was called with its defaults; each tuple component is its own column (143 columns). Excluded because they have no fixed ideal value: MEAN, MEDIAN, STD, IQR, Gini.

Recovery test: 600 random mixtures per data type and length, all six errors applied together at random sizes. A tree model (extra trees, 100 trees) trained on mixtures 0 to 399 predicts the true size of each error from a set's raw outputs. R^2 is reported on the 200 held-out mixtures. An error counts as recovered at R^2 of 0.5 or more.

Cinkus test: a "bad-good" simulation has one error at a high level; the matching "bad-bad" simulation adds a second error. A set passes a pair if bad-bad scores worse than bad-good.

Follow-up features. The ceiling is the same model fitted on all 143 columns. The oracle features use the true prediction and observation series, which no metric sees: the lag of the peak cross-correlation (search within half the series length), the kurtosis of the residuals, the difference in skewness, and the fraction of residuals beyond 3 median absolute deviations.

Borrowed designs: St-Aubin and Agard (2022), Forecasting 4(4):882-903, doi 10.3390/forecast4040048 (known-truth recovery); Cinkus et al. (2023), HESS 27:2397-2411, doi 10.5194/hess-27-2397-2023 (bad-good versus bad-bad); Ferri et al. (2009), Pattern Recognition Letters 30(1):27-38 and Bae et al. (2025), arXiv 2507.02225 (rank-correlation clustering).

Runtime: no metric took more than 0.2 s at n = 3650; the full simulation ran in 177 s on 14 cores.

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

On type P the four-metric set (adding PHI and GMB) is clearly better than the pair (mean 0.43 against 0.30), mainly on offset and amplitude. This is the main reason the core set should not be read as final for positive, skewed data. On type A the two sets are equal within 0.01.

Cinkus test (distance to ideal value, mean overall pass rate over the three lengths; worst pair is the minimum over lengths and ordered pairs):

| set | overall A | worst pair A | overall P | worst pair P |
| --- | --- | --- | --- | --- |
| KGEdp + KendallTau (chosen) | 0.95 | 0.20 | 0.90 | 0.40 |
| KGEdp + KendallTau + PHI + GMB | 0.95 | 0.45 | 0.90 | 0.05 |
| MAEdecomposition + KGEdp + BDSdecomposition | 0.95 | 0.20 | 0.86 | 0.50 |
| KGEdp alone | 0.95 | 0.20 | 0.88 | 0.40 |
| MAE + RMSE + MB + R | 0.94 | 0.20 | 0.86 | 0.50 |
| RMSE alone | 0.94 | 0.20 | 0.77 | 0.35 |

No set meets the pre-set per-pair criterion of 0.8. For the earlier four-metric set, the weak pairs were an offset or amplitude error combined with a second error (adding the second error often did not raise the set's score); that per-pair breakdown was not recomputed for the other sets. The Cinkus test therefore does not separate the candidates well, except that RMSE alone is worse on type P.

## Gap: timing

On type A, four simple oracle features, led by the lag of the peak cross-correlation (`or_lag`), recover timing with R^2 0.92 (mean over lengths), against 0.60 for all 143 metric outputs and 0.59 for the chosen pair. Adding the oracle features to all 143 outputs gives 0.94. Bennett et al. (2013), Environmental Modelling and Software 40:1-20, Table 6 lists the cross-correlation function; this library has no metric that returns a cross-correlation lag. `PeakTiming` (Kratzert et al. 2021), added later, returns the offset between observed and predicted peaks; in a later check on the same simulations (window 12, distance 100, or 20 for n = 50) it raised timing recovery for the core pair from 0.59 to 0.68 on type A and from 0.56 to 0.62 on type P.

The gain does not carry over to type P: the oracle features alone give timing R^2 0.26 there, against 0.57 for all outputs. The reason was not investigated.

## Limits

- Outliers, noise and shape were not recovered (R^2 below 0.5) by any set or feature group tested: the best value in any row of the tables above or of the oracle runs is noise 0.24 (oracle features plus all outputs, type P), outliers 0.14 (oracle features alone, type P) and shape 0.39 (oracle features alone, type A). The 143-column ceiling reaches at most 0.22, 0.09 and 0.07. This may come from the simulation design (for example the mixture ranges, the single tree model, or the recipe definitions) rather than from the metrics. The experiment gives no evidence for a minimal set that detects these three errors.
- Cluster membership is not evidence of redundancy. One shared "overall badness" factor (the first principal component) explains 71% (P) and 64% (A) of the variance of the mixture distances. After removing it, only 76 of 692 same-cluster pairs (P) and 82 of 568 (A) stay together. The clusters are coarse.
- Type P: the recipes preserve mean and standard deviation on the log scale only, and scale-dependent metrics (RMSE, MAE, NSE) lose because every series has its own scale; no rescaling was applied. Type P results are secondary evidence.
- 20 metrics are undefined (NaN) on 29% to 87% of type A cases and 0% of type P cases, so they are unsuitable as defaults for data that crosses zero: NMSE, CRM, MFB, MFE, MBD, RMSD, MAD, SD, U95, TS, KGE, KGE2012, LME, LCEf, MBF, NMBF, RED, RNP, MSLE, NMAEp. TS also responded to no error.
- One series family (seasonal plus AR(1)) and two data types. Real series with trends, intermittency or heavy tails may differ. Timing shifts of 1 to 10 steps are small against a 365-step season.
- The R^2 values depend on the tree model, the mixture ranges (offset up to 2 SD, amplitude 0.3 to 3, timing up to 10, noise up to 0.9, outliers up to 10%, shape up to 1.5) and the 400 training mixtures.
- The forward selection and the follow-up were added after the results were seen. The 0.02 stopping threshold is recorded in analyse.py as set before the results; the repository history cannot confirm that order, and the value is arbitrary.

## Figures

The heatmap shows which metrics respond to which error; the dendrogram shows the clustering of response profiles. Neither depends on the chosen set. Read the clusters with the limit above.

![Response heatmap](figures/metric-selection-heatmap.png)

![Dendrogram](figures/metric-selection-dendrogram.png)

Response families, from the heatmap: one 33-metric cluster of squared and absolute error scores and their normalised forms responds to almost everything (RMSE, MAE, NSE family, KGEdp, WIA, LCCC, BM, decompositions); the relative-bias metrics (MBF, NMBF, CRM, MBD, MFB, MB, MAPE family) respond mainly to offset on type P and are undefined or silent on type A; SpearmanR, KendallTau and PCD respond to timing, noise and outliers; R, R2 and dCor to amplitude, timing, noise, outliers and shape.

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
