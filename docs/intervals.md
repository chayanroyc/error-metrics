# Intervals for metric values

`get_metrics(..., ci=0.95)` adds a bootstrap interval to each value. The values do not change. The interval shows how much a value would move if the pairs of observation and prediction had been different. It does not cover error in the model or in the measurements.

```python
get_metrics(metric_names, round_factor=None, params=None, *, ci=None, n_boot=1000,
            blocks=None, seed=None, method="percentile")
```

| Argument | Meaning |
| --- | --- |
| `ci` | `None` (default) gives point values only, with output identical to a call without the new arguments. A level between 0 and 1, such as `0.95`, adds the intervals. |
| `n_boot` | Number of resamples, an integer of 1 or more. Default 1000. Passing it without `ci` raises `ValueError`. |
| `blocks` | `None` (default) draws single pairs with replacement. Passing it without `ci` raises `ValueError`. An integer `L` draws moving blocks of `L` contiguous pairs (Kunsch 1989). An array with one label per observation draws whole groups, for example one label per day, station or profile. A pandas Series of labels must have the index of the observations, as `point_weights` must; otherwise `ValueError`. Same rules as `rank`, see [Data resampling](ranking.md#data-resampling-n_resamples-blocks). |
| `seed` | `None` (default), an integer of 0 or more, or a numpy `Generator`. The same seed gives the same intervals. Passing it without `ci` raises `ValueError`. |
| `method` | `"percentile"` (default): the 2.5% and 97.5% points of the resampled values for `ci=0.95`. `"bca"`: bias-corrected and accelerated, Efron (1987). `"bca"` needs `blocks=None`. Passing it without `ci` raises `ValueError`. |

Each resample draws pairs of observation and prediction from the finite pairs. The metric is computed again on the drawn pairs, with the same arguments, including per-point arguments such as weights or a climatology, which are drawn with their pairs. The `point_weights` of the data are drawn with their pairs too. Pairs are drawn with equal probability, not in proportion to their weights, and the weights of a draw are scaled to sum to 1 again. See [Weights for each pair](weights.md).

## Reading the result

`result["MAE"]` is the value. `result.intervals["MAE"]` is an `Interval` with `low`, `high` and `n_undefined`. `n_undefined` counts the resamples in which the value was undefined. A tuple metric has one interval per component, for example `result.intervals["KGE[2]"]`. A count, such as the number of peaks used by `PeakTiming`, has no interval. `result.interval_settings` holds the level, method, number of resamples and kind of resampling. `result.interval_notes` holds the cases that need a warning or a note.

The printout adds an `interval` column and a footer. `round_factor` rounds the ends of the intervals too.

## When an interval is not given

- Fewer than 10 finite pairs: each interval is `nan` and a note says so.
- A metric that raises for the data of one resample (for example INE when all drawn weights are 0) counts that resample as undefined for that metric. The call does not stop.
- A resample in which the value is undefined (NaN or infinite) is left out of that value's interval. A note gives the count. When more than 10% of the resamples are undefined, a `MetricWarning` is raised. The 10% level is a choice of this library. The warnings for the individual resamples are suppressed, and their count is in `n_undefined`.
- `method="bca"` with `blocks` is an error. The BCa acceleration comes from a jackknife that drops one pair at a time, which does not keep the dependence that blocks keep.
- `method="bca"` with a value whose resamples all lie on one side of the estimate, or whose leave-one-out values are all equal, gives `nan` and a note.

## Time order

`MASE`, `PCD`, `PeakTiming` and `U2` depend on the order of the pairs. With `blocks=None` they raise a `MetricWarning` when resampling runs, because single pairs break the order. No warning is given when fewer than 10 pairs remain or when no value gets an interval. Use `blocks` to keep neighbouring pairs together.

## Cost

Each resample recomputes every requested value. `method="bca"` adds one evaluation per pair (a jackknife). Measured on one machine (Python 3.10, NumPy 1.26) for `CORE_SET` with 1000 pairs and `n_boot=1000`: 0.7 s with the percentile method and 1.3 s with BCa. The BCa jackknife runs one evaluation per pair, and each uses all the pairs, so its cost grows faster than the number of pairs: on the same machine, `CORE_SET` with 5000 pairs and `n_boot=100` took about 13 s with BCa. Prefer the percentile method for large samples.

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

## Caution about squared-error scores

Clark et al. (2021) report that in hydrologic modelling a few large errors can dominate squared-error scores such as NSE and KGE, and that traditional bootstrap methods may severely underestimate the sampling uncertainty when the errors are very skewed. Clark et al. did not test RMSE, but the same concern applies to it. Read the interval together with the size of the largest errors. Intervals do not need to be symmetric around the value, so read the low and high ends as given.

## References

- Clark, M. P., Vogel, R. M., Lamontagne, J. R., Mizukami, N., Knoben, W. J. M., Tang, G., Gharari, S., Freer, J. E., Whitfield, P. H., Shook, K. R., and Papalexiou, S. M. (2021). The abuse of popular performance metrics in hydrologic modeling. Water Resources Research, 57, e2020WR029001. https://doi.org/10.1029/2020WR029001
- Efron, B. (1987). Better bootstrap confidence intervals. Journal of the American Statistical Association, 82(397), 171-185. https://doi.org/10.1080/01621459.1987.10478410
- Efron, B., and Tibshirani, R. J. (1993). An Introduction to the Bootstrap. New York: Chapman and Hall.
- Kunsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. Ann. Statist. 17(3):1217-1241. doi 10.1214/aos/1176347265
