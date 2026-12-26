[Home](../README.md) | [Usage](usage.md) | [Metrics](metrics.md) | [Ranking](ranking.md) | [Error sources](error-sources.md) | [Intervals](intervals.md) | [Weights](weights.md) | [Groups](groups.md) | [All pages](../README.md#documentation)

# Intervals for metric values

`get_metrics(..., ci=0.95)` adds a bootstrap interval to each value. The values do not change. The interval shows how much a value would move if the pairs of observation and prediction had been different. It does not cover error in the model or in the measurements.

> [!IMPORTANT]
> **Use `blocks` when neighbouring errors are correlated, as in most time series.** The default draws single pairs and treats them as independent, so the interval comes out too narrow. No warning is given for this.
>
> Example: for hourly data with errors that last about a day, pass `blocks=24`. In the [example](#example) below, the `MAE` is 0.76. Its interval is [0.73, 0.78] with single pairs and [0.68, 0.85] with blocks of 24 hours.

> [!WARNING]
> **The interval of a squared-error score can be far too narrow when a few errors are much larger than the rest.** Clark et al. (2021) report that in hydrologic modelling a few large errors can dominate squared-error scores such as NSE and KGE, and that traditional bootstrap methods may severely underestimate the sampling uncertainty when the errors are very skewed. Clark et al. did not test RMSE, but the same concern applies to it. Read the interval together with the size of the largest errors.

```python
get_metrics(metric_names, round_factor=None, params=None, *, ci=None, n_boot=1000,
            blocks=None, seed=None, method="percentile")
```

| Argument | Meaning |
| --- | --- |
| `ci` | `None` (default) gives point values only, with output identical to a call without the new arguments. A level between 0 and 1, such as `0.95`, adds the intervals. |
| `n_boot` | Number of resamples, an integer of 1 or more. Default 1000. Passing it without `ci` raises `ValueError`. |
| `blocks` | `None` (default) draws single pairs with replacement. Passing it without `ci` raises `ValueError`. An integer `L` draws moving blocks of `L` contiguous pairs (Kunsch 1989). An array with one label per observation draws whole groups, for example one label per day, station or profile. With fewer than 5 blocks or labels, a note says that the interval may be too narrow. A pandas Series of labels must have the index of the observations, as `point_weights` must; otherwise `ValueError`. Same rules as `rank`, see [Data resampling](ranking.md#data-resampling-n_resamples-blocks). |
| `seed` | `None` (default), an integer of 0 or more, or a numpy `Generator`. The same seed gives the same intervals. Passing it without `ci` raises `ValueError`. |
| `method` | `"percentile"` (default): the 2.5% and 97.5% points of the resampled values for `ci=0.95`. `"bca"`: bias-corrected and accelerated, Efron (1987). `"bca"` needs `blocks=None`. Passing it without `ci` raises `ValueError`. |

Each resample draws pairs of observation and prediction from the finite pairs. The metric is computed again on the drawn pairs, with the same arguments, including per-point arguments such as weights or a climatology, which are drawn with their pairs. The `point_weights` of the data are drawn with their pairs too. Pairs are drawn with equal probability, not in proportion to their weights, and the weights of a draw are scaled to sum to 1 again. See [Weights for each pair](weights.md).

- [Reading the result](#reading-the-result)
- [When an interval is not given](#when-an-interval-is-not-given)
- [Time order](#time-order)
- [Cost](#cost)
- [Example](#example)
- [References](#references)

## Reading the result

`result["MAE"]` is the value. `result.intervals["MAE"]` is an `Interval` with `low`, `high` and `n_undefined`. `n_undefined` counts the resamples in which the value was undefined. A value that has an interval cannot be changed: `result["MAE"] = 5` raises `TypeError`, because the interval would no longer belong to it. To change units, convert the data and compute the metrics again, or change a plain copy, `dict(result)`. A tuple metric has one interval per component, for example `result.intervals["KGE[2]"]`. A count, such as the number of peaks used by `PeakTiming`, has no interval. `result.interval_settings` holds the level, method, number of resamples and kind of resampling. `result.interval_notes` holds the cases that need a warning or a note.

Intervals do not need to be symmetric around the value, so read the low and high ends as given.

The printout adds an `interval` column and a footer. `round_factor` rounds the ends of the intervals too.

## When an interval is not given

- Fewer than 10 finite pairs: each interval is `nan` and a note says so.
- A metric that raises for the data of one resample (for example INE when all drawn weights are 0) counts that resample as undefined for that metric. The call does not stop.
- A resample in which the value is undefined (NaN or infinite) is left out of that value's interval. A note gives the count. When more than 10% of the resamples are undefined, a `MetricWarning` is raised. The 10% level is a choice of this library. The warnings for the individual resamples are suppressed, and their count is in `n_undefined`.
- `method="bca"` with `blocks` is an error. The BCa acceleration comes from a jackknife that drops one pair at a time, which does not keep the dependence that blocks keep.
- `method="bca"` gives `nan` and a note when the resamples of a value all lie on one side of the estimate, when a leave-one-out value is undefined, or when the acceleration makes the BCa denominator 0 or negative. Leave-one-out values that are all equal give an acceleration of 0, so the interval is returned.
- `method="bca"` also gives `nan` and a note when the acceleration is not finite or a percentile limit is not a number between 0 and 1. The acceleration does not change when the data are multiplied by a positive number, so it is finite for errors from 1e-300 to 1e307.

## Time order

`MASE`, `PCD`, `PeakTiming` and `U2` depend on the order of the pairs. With `blocks=None` they raise a `MetricWarning` when resampling runs, because single pairs break the order. No warning is given when fewer than 10 pairs remain or when no value gets an interval. Use `blocks` to keep neighbouring pairs together.

## Cost

Each resample recomputes every requested value, so `method="percentile"` costs `n_boot` evaluations. `method="bca"` adds a jackknife: it evaluates every requested value once for each pair, with that pair left out. Each of those evaluations uses all the other pairs, so the jackknife cost grows with the square of the number of pairs.

For `MB`, `MAE`, `MAGE`, `CRPS`, `MSE` and `RMSE`, the jackknife cost grows with the number of pairs. Each of these values is a mean of one number per pair (a weighted mean when `point_weights` is set), so every leave-one-out value comes from sums of those numbers. On 699 random datasets of 3 to 1998 pairs, the acceleration differed from the pair-by-pair result by at most 4e-10 and the BCa bounds by at most 2e-9 of the interval width. The values and the percentile intervals do not change.

The jackknife of one of these values is evaluated pair by pair, as for every other metric, in these cases:

- A term or the sum of the terms is above 1e300, or a term overflows.
- The errors are so nearly equal that the leave-one-out values differ by less than 1e9 roundings of the mean, as for `pred = obs + 0.3`. Rounding then decides the acceleration, so no two ways of computing it agree.
- A leave-one-out mean of squares for `RMSE` comes out negative through rounding.
- A normalised weight is below 1e-300.
- The largest absolute value of all pairs, or of the pairs left after the pair with the largest value is removed, is above 0 and below 2^-200 (about 6e-61). `ErrorMetrics` computes tiny data on a copy multiplied by a power of two, which the sums of this method do not do.
- For `MB` without unequal weights, the largest difference of all pairs, or of the pairs left after one is removed, is more than 2^20 times the mean difference, or the differences add up to little more than their rounding error. `MB` then takes an exact sum (`math.fsum`), which the sums of this method do not give.

A call that also asks for another value, such as `MedAE` or `KGE`, evaluates the pair-by-pair jackknife for that value only.

Measured on one machine (Python 3.10, NumPy 1.26) with `n_boot=100` and one value per call:

| Value | Pairs | Pair by pair | From sums |
| --- | --- | --- | --- |
| `MAE` | 1000 | 0.041 s | 0.004 s |
| `MAE` | 5000 | 0.33 s | 0.008 s |
| `MAE` | 20000 | 3.5 s | 0.021 s |
| `RMSE` | 1000 | 0.040 s | 0.004 s |
| `RMSE` | 5000 | 0.34 s | 0.008 s |
| `RMSE` | 20000 | 3.5 s | 0.021 s |
| `MedAE` (not in the list) | 5000 | 0.36 s | 0.34 s |

`CORE_SET` has `MB` and `MAE`, which use sums, and six other values, which do not. With 1000 pairs and `n_boot=1000`, it took 0.7 s with the percentile method and 1.2 s with BCa. With 5000 pairs and `n_boot=100`, BCa took 12 s with and without the sums, because the six other values still run the pair-by-pair loop. Use the percentile method for large samples unless every requested value is in the list.

## Example

A synthetic hourly series of 60 days. The errors last about a day, so neighbouring hours are correlated.

```python
import numpy as np
from error_metrics import ErrorMetrics

rng = np.random.default_rng(0)
n = 24 * 60                                   # 60 days of hourly values
observations = rng.normal(size=n)
errors = np.convolve(rng.normal(size=n), np.ones(24) / 24 ** 0.5, mode="same")  # errors last about a day
predictions = observations + errors

metrics = ErrorMetrics(predictions, observations)
result = metrics.get_metrics(["MAE", "RMSE"], round_factor=2, ci=0.95, n_boot=1000, seed=1, blocks=24)
print(result)
```

```text
metric  value  interval      perfect  meaning
MAE      0.76  [0.68, 0.85]  0        Mean Absolute Error
RMSE     0.92  [0.84, 1.02]  0        Root Mean Squared Error

Intervals: 95% percentile, 1000 resamples of moving blocks of 24 pairs. Bootstrap intervals show sampling spread only, not model or data error.
```

With single pairs (`blocks=None`) the MAE interval is [0.73, 0.78]. The errors are correlated, so single pairs make the value look more certain than it is. To draw whole days, pass `blocks=np.repeat(np.arange(60), 24)`. Labels can be one per year, station or profile in the same way.

### Plot the intervals

The code below draws both kinds of interval with matplotlib. The library has no plot function for them.

```python
import matplotlib.pyplot as plt

names = ["MAE", "RMSE"]
single = metrics.get_metrics(names, round_factor=2, ci=0.95, n_boot=1000, seed=1)

fig, ax = plt.subplots(figsize=(6, 2.2))
for label, scores, shift, color in [("single pairs", single, -0.13, "C0"), ("blocks of 24 hours", result, 0.13, "C1")]:
    rows = np.arange(len(names)) + shift
    low = [scores.intervals[name].low for name in names]
    high = [scores.intervals[name].high for name in names]
    ax.hlines(rows, low, high, color=color, linewidth=2, label=label)
    ax.plot([scores[name] for name in names], rows, "o", color=color)
ax.set_yticks(range(len(names)))
ax.set_yticklabels(names)
ax.set_ylim(len(names) - 0.5, -0.5)           # first metric at the top
ax.set_xlabel("value with its 95% interval")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False)
fig.savefig("intervals.png", transparent=True, bbox_inches="tight")
```

![MAE and RMSE as dots with their 95% intervals as lines. The intervals from blocks of 24 hours are about three times as wide as those from single pairs](figures/intervals_example.png)

A dot is the value, which is the same for both kinds. A line is the interval. The lines from blocks of 24 hours are about three times as long, because the errors last about a day.

## References

- Clark, M. P., Vogel, R. M., Lamontagne, J. R., Mizukami, N., Knoben, W. J. M., Tang, G., Gharari, S., Freer, J. E., Whitfield, P. H., Shook, K. R., and Papalexiou, S. M. (2021). The abuse of popular performance metrics in hydrologic modeling. Water Resources Research, 57, e2020WR029001. https://doi.org/10.1029/2020WR029001
- Efron, B. (1987). Better bootstrap confidence intervals. Journal of the American Statistical Association, 82(397), 171-185. https://doi.org/10.1080/01621459.1987.10478410
- Efron, B., and Tibshirani, R. J. (1993). An Introduction to the Bootstrap. New York: Chapman and Hall.
- Kunsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. Ann. Statist. 17(3):1217-1241. doi 10.1214/aos/1176347265
