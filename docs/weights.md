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
- [Rounding and checks](#rounding-and-checks)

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

The code below draws the four errors without and with the weights.

```python
import matplotlib.pyplot as plt

errors = np.abs(predictions - observations)
fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
for ax, title, weights in [(axes[0], "every point counts the same", np.ones(4)), (axes[1], "weighted by area", area)]:
    share = weights / weights.sum()
    mae = ErrorMetrics(predictions, observations, point_weights=weights).get_metrics(["MAE"])["MAE"]
    ax.scatter(latitude, errors, s=1000 * share, color="C0")  # the area of a dot is its share
    for x, y, part in zip(latitude, errors, share):
        ax.annotate(f"{part:.0%}", (x, y), xytext=(0, 14), textcoords="offset points", ha="center")
    ax.axhline(mae, color="C1", linestyle="--", label=f"MAE = {mae:.2f}")
    ax.set(title=title, xlabel="latitude (degrees north)", xticks=latitude, xlim=(-10, 90), ylim=(-0.6, 5))
    ax.legend(loc="upper left", frameon=False)
axes[0].set_ylabel("absolute error")
fig.savefig("weights.png", transparent=True, bbox_inches="tight")
```

![Two panels with the absolute errors 1, 0, 2 and 4 at 0, 30, 60 and 80 degrees north. Left: every point counts 25% and the MAE is 1.75. Right: the points count 39%, 34%, 20% and 7%, and the MAE is 1.06](figures/weights_example.png)

The percentage at a dot is how much the point counts. The size of the dot shows the same share. The errors are the same in both panels. With area weights the point at 80 degrees counts 7% instead of 25%, so the `MAE` drops from 1.75 to 1.06.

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

80 of the 119 metrics take weights. 39 refuse them. The registry is the library's list of metrics, and each entry carries facts about the metric. To list both groups, run this code.

```python
from error_metrics import MetricRegistry

print(MetricRegistry.filter(weighted=True))
print(MetricRegistry.filter(weighted=False))
```

You can combine `weighted` with the labels of the [usage guide](usage.md#find-metrics-by-their-labels), for example `MetricRegistry.filter(aspect="bias", weighted=True)` for the bias metrics that take weights.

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

## Rounding and checks

If a square or a product of large values overflows, the library computes the metric again on scaled data, as it does without weights. In three cases, a tiny change in the weights can change the result a lot: `MRAE`, the slope of `SMAdecomposition`, and `INE`. [Numerical notes](numerical-notes.md#overflow-with-weights) explains both, and how the weighted values are tested.
