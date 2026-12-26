[Home](../README.md) | [Usage](usage.md) | [Metrics](metrics.md) | [Ranking](ranking.md) | [Error sources](error-sources.md) | [Intervals](intervals.md) | [Weights](weights.md) | [Groups](groups.md) | [All pages](../README.md#documentation)

# Weights for each pair (`point_weights`)

`point_weights` gives each prediction-observation pair its own weight. A pair with a weight of 2 counts as much as two identical pairs with a weight of 1. A pair with a weight of 0 does not count.

Use weights when the pairs do not carry equal information. Examples:

- Grid cells with different areas (one example among several). On a latitude-longitude grid, a cell near a pole covers less area than a cell at the equator, and `cos(latitude)` is the usual weight.
- Observations with different measurement uncertainty. The inverse variance (1 divided by the variance of the measurement error) gives the more certain observations more weight.
- Uneven time steps. Weight each value by the length of the interval that it represents.
- Stations that sit close together. A weight of 1 divided by the number of stations in the neighbourhood stops a dense cluster from counting as many times as a lone station.

The argument is `ErrorMetrics(predictions, observations, point_weights=...)` and `rank(candidates, observations, metrics, point_weights=...)`. `get_metrics` and `all_metrics` use the weights of their `ErrorMetrics` object and have no weights argument of their own.

- [Input rules](#input-rules)
- [What the weights do](#what-the-weights-do)
- [Formulas](#formulas)
- [Example](#example)
- [Which metrics take weights](#which-metrics-take-weights)
- [get_metrics, all_metrics and rank](#get_metrics-all_metrics-and-rank)
- [INE has its own weights argument](#ine-has-its-own-weights-argument)
- [Intervals and ranking](#intervals-and-ranking)
- [Overflow](#overflow)
- [How the weighted values are checked](#how-the-weighted-values-are-checked)

## Input rules

`point_weights` is `None` (the default) or an array-like of real numbers.

- Shape. The array has the shape of the observations, or it is 1-D with one value per observation. Any other size raises `ValueError`.
- Labels. If the observations and the weights are both pandas objects, their indexes must be equal. If both are xarray `DataArray` objects, their dims and coordinates must be equal. Otherwise `ValueError` asks you to align them first, and nothing is aligned silently. If only one of the two has labels, the values pair by position. These are the rules that `rank` applies to each candidate.
- Type. Integers and floats are accepted. Boolean, complex, string and object arrays raise `ValueError`. A masked entry of a NumPy masked array counts as NaN.
- Scalar. A single number raises `ValueError`, because a constant weight is the same as `point_weights=None`.
- Values. At every pair where the prediction and the observation are both finite, the weight must be finite and 0 or more. A NaN, an infinity or a negative value there raises `ValueError`.
- Pairs that are already dropped. At a pair where the prediction or the observation is NaN or infinite, the weight is ignored, whatever its value. A NaN or a negative weight there is not an error.
- Not all zero. If every weight at the finite pairs is 0, no pair is left and `ValueError` is raised.
- Zero weight. A pair with weight 0 is removed like a pair with a NaN. `N`, the number of pairs the metrics use, counts only the pairs with a positive weight.
- Underflow. Every weight is divided by the largest weight and then by the sum. A weight whose share is then too small to store as a positive float counts as 0 and its pair is removed. With weights `[1e300, 1e-300, 1e300]` the middle pair is removed and `N` is 2.

The interval notes and the `rank` notes report how many pairs were removed for a zero weight, for example `3 of 10 pairs had zero weight and were removed.`

A zero-weight pair between two kept pairs counts as a gap for the metrics that read the order of the values (`MASE`, `U2`, `PCD`, `PeakTiming`), as a NaN pair does. A gap is a missing time step between two kept pairs. These metrics refuse unequal weights, but they run when the weights that remain are all equal, for example 0 and 1 weights that act as a mask. They then use the remaining pairs in their order and issue a `MetricWarning` that counts the removed pairs and gives the cause, for example `PCD skipped 1 point with zero weight.` When a removed pair lies between kept pairs, the warning adds `Inner gaps make the time steps uneven.`

## What the weights do

- Scale does not matter. The library divides the weights by their sum, so `[2, 1, 1]`, `[20, 10, 10]` and `[0.5, 0.25, 0.25]` give the same values.
- Equal weights give the unweighted result exactly. If the weights of the pairs that remain are all equal, the library takes the same code that runs when no weights are given, so the values are bit for bit those of `point_weights=None` on the same pairs. This holds after zero-weight pairs are removed, so a 0/1 weight vector gives the unweighted values of the pairs marked 1.
- Integer weights are repeat counts. A weight of 3 gives the same values as three copies of the pair, up to rounding.
- A weighted metric uses weights everywhere in its formula. Every mean, variance, covariance, correlation, regression, share and sum becomes its weighted form (see Formulas), and a pair that a metric skips on its own (for example `MAPE` skips a pair with an observation of 0) leaves the mean, so the weights of the other pairs are scaled to sum to 1 again.
- A refused metric (a metric without a weighted form) raises `ValueError` when the weights are not all equal. See [Which metrics take weights](#which-metrics-take-weights).

## Formulas

Let $`w_i`$ be the weights of the kept pairs (the pairs that remain after the removals above), divided by their largest value and then by their sum, so that they add up to 1. All of the following are sums over the kept pairs.

| Quantity | Weighted form |
| --- | --- |
| Mean of x | $`m(x) = \sum_i w_i x_i`$. With equal weights it is the ordinary mean. |
| Variance of x | $`\mathrm{var}(x) = \sum_i w_i \, (x_i - m(x))^2`$. This is the population variance, which divides by the total weight and has no `N - 1` correction. |
| Standard deviation | $`\mathrm{sd}(x) = \sqrt{\mathrm{var}(x)}`$. |
| Covariance of x and y | $`\mathrm{cov}(x, y) = \sum_i w_i \, (x_i - m(x)) (y_i - m(y))`$. |
| Pearson correlation r | $`r = \frac{\mathrm{cov}(x, y)}{\mathrm{sd}(x) \, \mathrm{sd}(y)}`$. Pearson r measures how well two series follow a straight-line relation. |
| Least-squares fit of y on x | The line that minimises $`\sum_i w_i \, (y_i - a - b x_i)^2`$. The slope is $`b = \mathrm{cov}(x, y) / \mathrm{var}(x)`$ and the intercept is $`a = m(y) - b \, m(x)`$. |
| Share | The sum of $`w_i`$ over the pairs that meet a condition, for example the pairs where the ratio of observation to prediction lies inside a band (`FAC2`, `A10`, `A20`, `AIndex`). |
| Geometric mean | $`\exp\left( \sum_i w_i \ln x_i \right)`$. `GMB` uses $`x_i = P_i / O_i`$, and `GMAE` and `GRMSE` use $`x_i = \lvert P_i - O_i \rvert`$, with $`P_i`$ the predictions and $`O_i`$ the observations. |

A ratio of means, such as `MBF` (the prediction mean divided by the observation mean) or `FBCH`, is a ratio of weighted means. A mean of ratios, such as `FB`, `MPE` or `MAPE`, is the weighted mean of the pointwise ratios.

## Example

Three pairs. The last pair has twice the weight of the others.

```python
from error_metrics import ErrorMetrics

observations = [1, 2, 3]
predictions = [2, 2, 5]

weighted = ErrorMetrics(predictions, observations, point_weights=[1, 1, 2])
repeated = ErrorMetrics([2, 2, 5, 5], [1, 2, 3, 3])      # the last pair twice
plain = ErrorMetrics(predictions, observations)

for label, em in (("weighted", weighted), ("repeated", repeated), ("plain", plain)):
    print(label, dict(em.get_metrics(["MAE", "RMSE"], round_factor=4)))
```

```text
weighted {'MAE': 1.25, 'RMSE': 1.5}
repeated {'MAE': 1.25, 'RMSE': 1.5}
plain {'MAE': 1.0, 'RMSE': 1.291}
```

The errors are 1, 0 and 2. The weighted `MAE` is (1 + 0 + 2 x 2) / 4 = 1.25, and the weighted `RMSE` is sqrt((1 + 0 + 2 x 4) / 4) = 1.5.

Area weights on a latitude grid. The four values lie at 0, 30, 60 and 80 degrees north. The weight `cos(latitude)` shrinks toward the pole, so the large error at 80 degrees counts less.

```python
import numpy as np
from error_metrics import ErrorMetrics

latitude = np.array([0.0, 30.0, 60.0, 80.0])
observations = np.array([10.0, 12.0, 8.0, 5.0])
predictions = np.array([11.0, 12.0, 6.0, 9.0])

area = np.cos(np.radians(latitude))
print(dict(ErrorMetrics(predictions, observations).get_metrics(["MB", "MAE", "RMSE"], round_factor=3)))
print(dict(ErrorMetrics(predictions, observations, point_weights=area).get_metrics(["MB", "MAE", "RMSE"], round_factor=3)))
```

```text
{'MB': 0.75, 'MAE': 1.75, 'RMSE': 2.291}
{'MB': 0.273, 'MAE': 1.061, 'RMSE': 1.508}
```

Inverse-variance weights. The same four pairs, where each observation has a known measurement uncertainty `sigma` (a standard deviation) of 0.5, 0.5, 1.0 and 2.0. The weight `1 / sigma^2` gives the most certain observations the most weight, here 4, 4, 1 and 0.25.

```python
import numpy as np
from error_metrics import ErrorMetrics

sigma = np.array([0.5, 0.5, 1.0, 2.0])
observations = np.array([10.0, 12.0, 8.0, 5.0])
predictions = np.array([11.0, 12.0, 6.0, 9.0])

metrics = ErrorMetrics(predictions, observations, point_weights=1 / sigma ** 2)
print(dict(metrics.get_metrics(["MB", "MAE", "RMSE"], round_factor=3)))
```

```text
{'MB': 0.324, 'MAE': 0.757, 'RMSE': 1.139}
```

The weighted `MAE` is (4 x 1 + 4 x 0 + 1 x 2 + 0.25 x 4) / 9.25 = 0.757. The pair with the largest error has the largest `sigma`, so it counts least.

For a full field, pass a 2-D array of weights with the shape of the field, or a 1-D array of the flattened values. Cells with NaN in the prediction or the observation are dropped together with their weights.

## Which metrics take weights

80 of the 119 metrics take weights. 39 refuse them. The registry is the library's list of metrics, and each entry carries facts about the metric. The fact `weighted` is True for a metric that takes weights and False for a metric that refuses them. To list both groups, run this code.

```python
from error_metrics import MetricRegistry
from error_metrics.core import _spec

names = list(MetricRegistry.get_all_metrics())
print([a for a in names if _spec(a).weighted])
print([a for a in names if not _spec(a).weighted])
```

`_spec` is a private helper, so the names of the two groups are also listed here.

**Take weights (80).** `MB`, `MAE`, `RMSE`, `R`, `LCCC`, `EV`, `NMSE`, `CRM`, `RE`, `EC`, `MAAPE`, `A10`, `CI`, `R2`, `MNB`, `MNAE`, `FB`, `FAE`, `MFB`, `MFE`, `MAGE`, `GMB`, `FAC2`, `MBD`, `RMSD`, `MAD`, `SD`, `SBF`, `U95`, `NSE`, `NNSE`, `RAE`, `VAF`, `KGE`, `KGE2012`, `KGEdp`, `LME`, `LCEf`, `WIA`, `WIAr`, `LCE`, `STD`, `MBF`, `NMBF`, `RED`, `FoM`, `MSDdecomposition`, `SS`, `MPE`, `MAPE`, `sMAPE`, `CRPS`, `lambda`, `SMAdecomposition`, `TSS`, `MEAN`, `CRMSE`, `MSLE`, `NMAEp`, `AIndex`, `A20`, `BVdecomposition`, `MAEdecomposition`, `MSEsystematic`, `NSEdecomposition`, `INE`, `PinballLoss`, `MSE`, `RelSE`, `RRSE`, `GMAE`, `GRMSE`, `MSPE`, `RMSPE`, `MRAE`, `RD`, `FBCH`, `GTcriteria`, `Rm`, `NMAEF`.

**Refuse weights (39).** A refused metric raises `ValueError` when the weights are not all equal. The groups below name what the code of each metric uses. For these metrics the library does not define a weighted form.

Median, percentile, sort, rank, ECDF, histogram and largest value (24). A percentile is the value below which a given share of the data lies. A rank is the position of a value in the sorted data. The ECDF (empirical cumulative distribution function) gives the share of values at or below a given value. A histogram counts the values in bins of equal width. `MedAE`, `MEDIAN`, `MdAPE`, `MSA` and `SSPB` take the median. `IQR`, `iqRMSE` and `MSPAEF` take percentiles of the observations. `SpearmanR`, `Esp` and `RNP` use the Spearman rank correlation, `KendallTau` uses the Kendall rank correlation, and `AD` is a rank statistic. `DE`, `RNP`, `Gini`, `BDSdecomposition` and `WASPAEF` sort the values. `QuantileDecomposition` groups the pairs by quantiles of the observations. `KSI` and `OVER` use the ECDF. `PHI`, `SUSE` and `SPAEF` use histograms. `ME` is the largest absolute error, which a weight does not define.

`MedAE`, `ME`, `SpearmanR`, `KendallTau`, `DE`, `KSI`, `PHI`, `SUSE`, `OVER`, `IQR`, `AD`, `iqRMSE`, `RNP`, `MEDIAN`, `Gini`, `BDSdecomposition`, `QuantileDecomposition`, `MSPAEF`, `SPAEF`, `Esp`, `WASPAEF`, `MdAPE`, `MSA`, `SSPB`.

Contains a refused metric (1). `CPI` is `(KSI + OVER + 2 RMSE) / 4`. It refuses weights because `KSI` and `OVER` do.

Time order (4). These metrics are flagged `requires_time_order`. They use differences between consecutive values, or peaks and their neighbours. A weight belongs to one pair, not to a difference between two pairs, and the library does not define a weighted form.

`MASE`, `U2`, `PCD`, `PeakTiming`.

Number of pairs (3). `RSE` divides by `N - p - 1`, where `N` is the number of pairs and `p` is an option of the metric. `TS` uses `sqrt(N - 1)`. `SSE` is a sum, so its size depends on how the weights are scaled. The library does not define a weighted count of pairs.

`RSE`, `TS`, `SSE`.

All combinations or probability vectors (3). `BM` uses terms over every prediction against every observation, not only the paired values. `dCor` uses the distances between every two values within each series. `KLD` turns `|obs|` and `|pred|` into probability vectors by dividing each by its sum. A weighted version needs a choice of whether the weights scale each pair's share, and the library does not make that choice.

`BM`, `dCor`, `KLD`.

Contingency counts (3). These metrics count pairs in a 2 x 2 table of hits, false alarms, misses and correct negatives. The library does not define weighted counts.

`EventScores`, `ClassScores`, `DiagRatios`.

Rounding (1). The library has no weighted form that is reliable for `KSdecomposition`.

- `KSdecomposition`. The lack of positive correlation term (LCS) is computed from data divided by their largest value. For data near 1e299 whose true LCS is 0, rounding leaves a small nonzero LCS in the weighted calculation, and multiplying it back by the square of the scale overflows, so the result is NaN where the true value is 0.

A custom metric that does not declare `weighted` counts as refusing weights.

## get_metrics, all_metrics and rank

- `get_metrics` on an object with unequal weights raises `ValueError` for a name that has no weighted form: `MedAE has no weighted form in this library; leave point_weights out to compute it`.
- `all_metrics` skips the refused metrics and issues one `MetricWarning` that lists them. It still skips `EventScores`, `ClassScores`, `DiagRatios` and `PinballLoss` unless `params` gives their arguments, so the warning lists only the refused metrics among those it would compute. With unequal weights, `all_metrics` returns the 79 weighted metrics when `params` gives `PinballLoss` its `alpha`. `EventScores` is refused, so it is skipped and named in the warning even when `params` gives it a threshold.
- `rank` raises `ValueError` when a metric in `metrics` has no weighted form and the weights are not all equal. `rank` never drops a named metric silently.
- Weights that are all equal count as no weights in all three. Every metric then runs, as it does without weights.

## INE has its own weights argument

`INE` has a `weights` argument of its own (area weights for the information and noise errors). With `point_weights` set on the data and no `weights` argument, `INE` uses `point_weights` and gives the same values, up to rounding, as the `weights` argument with the same numbers. Passing both raises `ValueError`:

```text
INE got weights and the data has point_weights. Pass one of them: point_weights alone weights every metric, weights alone only INE.
```

`rank(weights=...)` is a different thing again. It weights the metrics, not the pairs.

## Intervals and ranking

- Intervals. `get_metrics(..., ci=0.95)` draws pairs with equal probability, whatever their weights. Each drawn pair brings its own weight, and the weights of a draw are scaled to sum to 1 again. The jackknife of the BCa method (bias-corrected and accelerated, which recomputes the values with one pair left out) carries the weights in the same way. See [docs/intervals.md](intervals.md).
- Ranking. All candidates are scored with the same weights, so their metric values are comparable. A pair with weight 0 is removed for every candidate, and a note says how many. A pair where the observation or any candidate is not finite is removed for every candidate, and its weight is ignored. With `n_resamples` or `stability=True`, each resample draws pairs, and each drawn pair keeps its weight. See [docs/ranking.md](ranking.md).

## Overflow

Weights sum to 1, so a weighted mean of values that fit in a float cannot overflow, and a weighted sum is such a mean. Squares and products of large values can still overflow, as they do without weights. The library then runs the metric again on the data divided by a power of two (an exact division) and scales the result back. The weights are not scaled, because they are not data. This is the same rescaled retry as for data without weights, and the same test decides when it applies.

## How the weighted values are checked

Tests check every metric whose registry fact `weighted` is True. They establish these properties.

- Repeated rows. Integer weights give the same value as the pairs repeated that many times.
- Scale. The weights multiplied by a constant give the same value.
- Equal weights. Equal weights give the unweighted value, bit for bit, on fixed test data sets for edge cases, overflow, very small and very large scales, and masked arrays.
- Call routes. Unequal weights change the result of a metric call, `get_metrics`, `all_metrics`, intervals and `rank`, or the call raises `ValueError`.

Two test-only metrics, one correct and one that ignores its weights, run through the same checks. The correct one passes and the other fails.

**Exact references.** For 75 of the 80 weighted metrics, `tests/_weights_reference.py` holds the definition written with Python `Fraction` numbers, which are exact rational numbers, and with `Decimal` numbers of 60 digits where a square root appears. Each reference equals the library value without weights (all weights 1) to 1e-12, and equals the reference on repeated rows exactly. The test data lie on a grid of quarters, and the weights are integers or halves whose largest value and sum are powers of two, so the normalisation of the library is exact in floating point. The weighted library value must lie within a stated number of ulps of the exact value.

An ulp (unit in the last place) is the gap between two neighbouring floating-point numbers. The tests measure it as `2.22e-16 x max(1, |reference|)`. The bounds are:

| Metrics | Bound | Why |
| --- | --- | --- |
| `MB`, `MAE`, `MAGE`, `CRPS`, `MSE` (the `EXACT` set) | 0 ulp | The value is a weighted mean of products and sums of grid values. With these weights every share, product and partial sum is exactly representable, so no rounding happens and any difference is a wrong formula. |
| Metrics with a square root (`RMSE`, `RMSD`, `RRSE`, `RMSPE`, `CRMSE`, `STD`, `SD`, `R`, `CI`) | 4 ulp (`SQRT_ULPS`) | The library rounds a root, and the test squares it, which rounds a second time. The largest distance measured is 1.5 ulp. |
| Components of metrics that return several components, such as `KGE` and `GTcriteria` | 4 ulp (`DEFAULT_ULPS`) | A component that is a root (r, alpha, beta) is compared through its signed square. The largest distance measured is 2 ulp. |
| `MLP` and `PLP` of `SMAdecomposition` (`WIDE_PARTS` in the test) | 16 ulp | Each is a difference of two nearly equal products when the correlation is high, so the rounding of each product is magnified against the small difference. The largest distance measured is 10.2 ulp. |
| Every other metric (`DEFAULT_ULPS`) | 4 ulp | The value divides one exact sum by another, which rounds once, and subtracting from 1 or scaling by a constant adds a rounding each. |

A wrong formula differs by far more than these bounds. `GMB`, `GMAE`, `GRMSE`, `MSLE` and `MAAPE` contain a logarithm or an arctangent, so they have no rational reference. The properties above cover them.

**Hypothesis.** Hypothesis is a Python library that generates many random inputs and checks a rule on each. `tests/test_point_weights_hypothesis.py` runs three properties for every weighted metric on random data with ties, zeros and values of very different size: integer weights equal repeated rows, weights are scale-free, and equal weights (with or without zero-weight pairs) equal the unweighted value of the remaining pairs. The data lie on a power-of-two grid, so the inputs are exact. Each property runs 25 examples per metric with a fixed seed (`derandomize=True`), so a run repeats exactly. For the first two properties the tolerance for each component is a relative 1e-7 plus an absolute floor of 1e-7 x `s ** k`; when that floor overflows or underflows, the component is compared by the relative tolerance alone. For the third property the values must be identical. Here `s` is the largest absolute data value and `k` is the scale degree of the component, the power by which it grows when all data are multiplied by a constant (0 for a ratio, so the floor is then 1e-7). The tolerance is wider than in the tests above because Hypothesis finds ill-conditioned inputs, where a small change in the data changes the result by a large relative amount, such as a ratio of two nearly equal sums. A missing or wrongly scaled weight changes values by a relative 1e-2 or more and still fails.

**Limits.** Three cases change by more than rounding when the weights change by a tiny amount. Each comes from the formula, and the same change happens without weights when the data move by a tiny amount.

- `MRAE` leaves out a pair whose observation lies within rounding of the mean of the observations. An observation just outside that range gives a term of order 1/|obs - mean|, so weights that differ by 1e-13 can change `MRAE` from 0.75 to about 5e12.
- The slope of `SMAdecomposition` is sign(r) x (standard deviation of the predictions) / (standard deviation of the observations). When the true correlation r is exactly 0, rounding leaves r slightly above or below 0, so the slope is 0 or about plus or minus the ratio of the standard deviations.
- `INE` with a climatology that is about 1e9 times larger than the data loses about 7 significant digits in its information and noise components, because the fit subtracts two nearly equal values.
