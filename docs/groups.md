[Home](../README.md) | [Usage](usage.md) | [Metrics](metrics.md) | [Ranking](ranking.md) | [Error sources](error-sources.md) | [Intervals](intervals.md) | [Weights](weights.md) | [Groups](groups.md) | [All pages](../README.md#documentation)

# Scores for each group (`grouped_metrics`)

`grouped_metrics` computes each metric separately for every group of points, then combines the scores of the groups into one number with a summary. A summary is a rule such as the mean, the median or the worst group.

Use it when the question is about the groups and not about the pool of all points. A metric on the pool counts every point once, so a large group outweighs a small one and one failing group can hide among many good ones. Examples:

- Curves (one example among several). Each row of a 2-D array is one curve, for example 99 values of a quantile function. The RMSE of a row is the error of that curve. The 0.9 quantile of these RMSEs across the rows is a score that at least 90% of the curves do not exceed.
- Stations. One label per value names the station. The worst station, or the share of stations with an MAE below a limit, answers a question that the pooled MAE cannot.
- Days. One label per value names the day. The median day, or the spread between days, shows whether the error is steady.

```python
grouped_metrics(predictions, observations, metrics, groups, summary="mean",
                point_weights=None, params=None, *, ci=None, n_boot=1000, blocks=None,
                seed=None, method="percentile")
rank(candidates, observations, metrics, ..., groups=None, summary="mean")
```

`n_boot`, `blocks`, `seed` and `method` need `ci`, as in `get_metrics`. `rank` takes `summary` only together with `groups`. `grouped_metrics` returns a `GroupedResult`.

- [Input rules](#input-rules)
- [What the call computes](#what-the-call-computes)
- [Summaries](#summaries)
- [The quantile rule](#the-quantile-rule)
- [Group weights](#group-weights)
- [Metrics that return several values](#metrics-that-return-several-values)
- [NaN scores and warnings](#nan-scores-and-warnings)
- [The result](#the-result)
- [Intervals](#intervals)
- [Example: error of quantile curves](#example-error-of-quantile-curves)
- [Example: stations](#example-stations)
- [Ranking with groups](#ranking-with-groups)
- [Speed](#speed)
- [How the results are checked](#how-the-results-are-checked)
- [References](#references)

## Input rules

- `predictions`, `observations`. The inputs of `ErrorMetrics`: lists, arrays, pandas objects or xarray `DataArray` objects. The shapes must be equal. Two pandas objects need equal indexes, and two xarray objects need equal dims and coordinates. Otherwise `ValueError` asks you to align them first. See [Weights for each pair](weights.md#input-rules) for the full rule, which is the same.
- `metrics`. A list of abbreviations, as for `get_metrics`, including components such as `"KGE[2]"`. An unknown name raises `ValueError`.
- `groups`. Either the string `"rows"` or one label per value.
    - `"rows"` needs 2-D input. Every row is one group, and the labels are the row numbers 0, 1, 2 and so on. Input that is not 2-D raises `ValueError`.
    - Labels have the shape of the observations or are 1-D with one value per observation. A label can be a number, a string or a date. Labels do not have to lie next to each other, so one group can be spread over the input.
    - A NaN, NaT or None label raises `ValueError`. A boolean label array raises `ValueError`. An object array that mixes types that cannot be compared, such as numbers and strings, raises `ValueError`. NumPy turns a plain list such as `[1, "a"]` into strings before the library sees it, so pass labels of one type.
    - If the observations and the labels are both pandas objects, their indexes must be equal. Otherwise `ValueError` tells you to run `groups = groups.reindex(obs.index)`. If only one of the two has labels, the values pair by position. Nothing is aligned silently.
    - The call sorts the groups by label (numbers ascending, strings alphabetically). `result.group_labels` and the arrays of `per_group` use that order, whatever the order of the input.
    - Inside a group, the metrics see the pairs in the order of the input. `MASE`, `PCD`, `PeakTiming` and `U2` read that order, so each group is one sequence for them.
- `summary`. One of the forms in [Summaries](#summaries). A bad name or number raises `ValueError` that lists the allowed forms.
- `point_weights`. The same input as for `ErrorMetrics`. See [Group weights](#group-weights).
- `params`. As for `get_metrics`. An argument with one value per observation, such as the climatology of `INE`, is cut into the groups together with the data.
- `ci`, `n_boot`, `blocks`, `seed`, `method`. See [Intervals](#intervals).

The call checks every argument before any metric runs.

Pairs where the prediction or the observation is NaN or infinite, and pairs with weight 0, are removed as `ErrorMetrics` removes them. The labels and the per-point arguments are cut with the same mask. A group with no pair left is dropped and does not count as a group. One `MetricWarning` gives the number of dropped groups.

```python
import warnings
import numpy as np
from error_metrics import grouped_metrics

observations = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
predictions = np.array([2.0, np.nan, 4.0, 5.0, np.nan, np.nan])
labels = ["a", "a", "b", "b", "c", "c"]       # both pairs of group c are removed

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    result = grouped_metrics(predictions, observations, ["MAE"], labels)
for item in caught:
    print(item.category.__name__ + ":", item.message)
print(result.group_labels, result.per_group["MAE"])
```

```text
MetricWarning: 1 of 3 groups have no pair with finite values and are left out.
['a' 'b'] [1. 1.]
```

## What the call computes

1. The call removes the pairs as above and cuts the rest into groups.
2. It scores every group with each metric on the group's own pairs. The score equals `ErrorMetrics(group predictions, group observations).get_metrics(...)`.
3. It gives every group a weight ([Group weights](#group-weights)).
4. It combines the scores of the groups with the summary, using the group weights.

The summary of a metric uses only the groups that have a score for it. A group whose score is NaN is left out of that metric's summary ([NaN scores and warnings](#nan-scores-and-warnings)).

## Summaries

Notation. `v` are the scores of the groups that have a score, `w` are their group weights scaled to sum to 1, and `k` is the number of those groups. The perfect value of a metric is its registry value, taken per component for a metric that returns several values. The printout shows it in the `perfect` column. The distance of a score from the perfect value is `d(v) = |v - perfect value|`. For a ratio metric the distance is `|ln v|`, and a score of 0 or less has an infinite distance. A ratio metric is a metric whose perfect value is 1 and for which a ratio of 2 and a ratio of 0.5 are equally bad, for example `GMB`, `MBF` and the SD ratio and mean ratio inside `KGE`. The list is the one in [Ranking candidates](ranking.md#what-happens-to-each-metric).

| Summary | Value | Printout `perfect` column | Refused when |
| --- | --- | --- | --- |
| `"mean"` | `sum(w v)` | perfect value of the metric | never |
| `"median"` | quantile with q = 0.5 | perfect value of the metric | never |
| `("quantile", q)`, 0 <= q <= 1 | the quantile of level q | perfect value of the metric | never |
| `"min"`, `"max"` | smallest, largest score | perfect value of the metric | never |
| `"worst"`, `"best"` | score of the group with the largest, smallest `d(v)`. A tie goes to the first group in label order. | perfect value of the metric | the metric has no perfect value |
| `("trimmed_mean", share)`, 0 <= share < 0.5 | weighted mean after the lowest and highest `share` of the groups are dropped | perfect value of the metric | never |
| `"std"` | weighted standard deviation, `sqrt(sum(w (v - m)^2))` with `m = sum(w v)` | 0 | never |
| `"iqr"`, or `("quantile_range", lo, hi)` with 0 <= lo < hi <= 1 | quantile of level hi minus quantile of level lo. `"iqr"` is `("quantile_range", 0.25, 0.75)`. | 0 | never |
| `("share_within", tol)` | weighted share of groups with `d(v) <= tol`. For a ratio metric `tol` is a factor of at least 1, and a group counts when `1 / tol <= v <= tol`. | 1 | the metric has no perfect value, `tol` below 0, or `tol` below 1 for a ratio metric |
| `"rms"` | `sqrt(sum(w v^2))` | 0 when the perfect value is 0, else blank | never |
| a function `f(values, weights)` | the number that `f` returns | blank | never |

Definitions.

- A quantile of level q is the first sorted score such that at least a share q of the groups, by weight, have a score at or below it. `"median"` is the quantile of level 0.5. See [The quantile rule](#the-quantile-rule) for the exact rule.
- A trimmed mean drops the lowest and the highest scores before it averages, so a few extreme groups do not move it. With equal group weights it drops `floor(share k)` groups at each end, as `scipy.stats.trim_mean` does. With unequal weights it drops a group when all of its weight lies inside the lowest `share` or the highest `share` of the total weight. A group that straddles the cut stays.
- The weighted standard deviation here is the population form. It divides by the total weight and has no `k - 1` correction. `"rms"` is the root mean square, the square root of the weighted mean of the squared scores.
- `"worst"` returns the score of the group, not its distance. `"min"` and `"max"` return the lowest and highest score, which is the worst group only when a larger score is always worse, as for `RMSE`. For a signed metric such as `MB`, or a ratio such as `GMB`, use `"worst"`.
- For `"share_within"` with a metric whose perfect value is 0, such as `MAE`, `tol` is a distance in the units of the metric. `("share_within", 0)` counts the groups with a score of exactly 0.
- The function `f` gets two arrays. `values` holds the scores without NaN. `weights` holds the group weights scaled to sum to 1, which are all `1 / k` when the group weights are equal. Both are copies. A return value that is not a number raises `ValueError`.
- `"rms"` of `RMSE` with groups of equal size and no weights is the RMSE of the pooled points.

When to use which.

- The typical group. `"mean"` weighs every group and moves with a few bad groups. `"median"` ignores them. `("trimmed_mean", 0.1)` lies between the two.
- A bad group that is not the worst. `("quantile", 0.9)` is a score that at least 90% of the groups do not exceed. It states the error that most groups stay below.
- A guarantee. `"worst"` answers how bad the error is in the worst group. One odd group sets it, so it is a noisy number for many groups.
- A target. `("share_within", tol)` answers what share of the groups meets a limit. A share stays between 0 and 1, whatever the size of the worst scores.
- Spread between groups. `"std"` and `"iqr"` measure how much the scores differ, not how large they are. A model that is equally bad everywhere has a spread of 0. Do not use them to compare models. `rank` refuses them.
- A rule of your own. Pass a function. It is the only summary without a perfect value in the printout, and `rank` needs `ideals` for it.

Example. Five groups of one point each, so the MAE of a group is its error: 1, 2, 3, 4 and 10.

```python
import numpy as np
from error_metrics import grouped_metrics

observations = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
predictions = observations + np.array([1.0, 2.0, 3.0, 4.0, 10.0])
labels = ["A", "B", "C", "D", "E"]          # one point per group, so the MAE of a group is its error

result = grouped_metrics(predictions, observations, ["MAE"], labels)
print(result.per_group["MAE"])

for summary in ["mean", "median", ("quantile", 0.9), "min", "max", "worst", "best",
                ("trimmed_mean", 0.2), "std", "iqr", ("quantile_range", 0.1, 0.9),
                ("share_within", 3), "rms"]:
    print(f"{str(summary):28}", round(result.summarize(summary)["MAE"], 4))
```

```text
[ 1.  2.  3.  4. 10.]
mean                         4.0
median                       3.0
('quantile', 0.9)            10.0
min                          1.0
max                          10.0
worst                        10.0
best                         1.0
('trimmed_mean', 0.2)        3.0
std                          3.1623
iqr                          2.0
('quantile_range', 0.1, 0.9) 9.0
('share_within', 3)          0.6
rms                          5.099
```

The mean is 20 / 5 = 4. The trimmed mean drops `floor(0.2 x 5) = 1` group at each end and averages 2, 3 and 4. The standard deviation is `sqrt((9 + 4 + 1 + 0 + 36) / 5)`. The quantile of level 0.9 is the score at sorted position `ceil(0.9 x 5) = 5`. `"iqr"` is the score at position 4 minus the score at position 2. Three of the five scores are at most 3, so the share is 0.6.

A function summary gets the arrays described above. This one returns the second largest score.

```python
import numpy as np
from error_metrics import grouped_metrics

def second_largest(values, weights):
    return float(np.sort(values)[-2])

observations = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
predictions = observations + np.array([1.0, 2.0, 3.0, 4.0, 10.0])
result = grouped_metrics(predictions, observations, ["MAE"], list("ABCDE"), summary=second_largest)
print(result)
```

```text
metric  value  perfect  meaning
MAE      4.00           Mean Absolute Error

summary: second_largest across 5 groups
```

## The quantile rule

The quantiles are type 1 of Hyndman and Fan (1996), the inverted CDF. The CDF (cumulative distribution function) of the scores gives, for a score x, the weight of the groups with a score at most x. The inverted CDF returns the first score at which that weight reaches q.

- Sort the scores from low to high. With equal group weights, the quantile of level q is the score at position `ceil(q k - 1e-12 k)`, counting from 1, and position 1 for q = 0. The term `1e-12 k` keeps a product `q k` that is a whole number up to rounding from moving to the next position.
- With unequal weights, the quantile is the first sorted score whose cumulative weight is at least q. A cumulative weight that falls short of q by less than 1e-12 counts as reaching it, so a sum such as 0.1 + 0.2 against q = 0.3 does not move the result. The slack never exceeds half the smallest group weight, so a group with a tiny weight is never skipped by it.
- The result is always the score of one actual group. Nothing is interpolated. The median of the scores 1 and 3 is 1, not 2. With equal weights and an even number of groups, the median is the lower of the two middle scores. With unequal weights, it is the first sorted score whose cumulative weight share reaches 0.5.
- With equal weights the result equals `np.quantile(v, q, method="inverted_cdf")` (NumPy 1.22 or later), except where `q k` is a whole number up to rounding. There the library takes the lower score, which is the type-1 answer for the decimal `q` you typed. NumPy sees the floating-point product and takes the next score.

```python
import numpy as np
from error_metrics import grouped_metrics

observations = np.array([1.0, 2.0, 2.0, 4.0])
predictions = np.array([2.0, 3.0, 5.0, 7.0])      # errors 1, 1, 3, 3
labels = ["a", "a", "b", "b"]

result = grouped_metrics(predictions, observations, ["MAE"], labels)
print(result.per_group["MAE"])
print(result["MAE"], result.summarize("median")["MAE"])
```

```text
[1. 3.]
2.0 1.0
```

The mean of the two scores is 2. The median is 1.

The tolerance matters when `q k` is a whole number. With 100 scores 0 to 99 and q = 0.07, the exact product is 7 and the type-1 quantile is the score at position 7, which is 6. In floating point `0.07 * 100` is 7.000000000000001, so NumPy moves to position 8, which is 7.

```python
import numpy as np
from error_metrics import grouped_metrics

scores = np.arange(100.0)                      # one point per group, so the MAE of a group is its error
result = grouped_metrics(scores, np.zeros(100), ["MAE"], np.arange(100), summary=("quantile", 0.07))
print(result["MAE"])
print(np.quantile(scores, 0.07, method="inverted_cdf"))
print(0.07 * 100)
```

```text
6.0
7.0
7.000000000000001
```

## Group weights

Without `point_weights` every group has weight 1. With `point_weights`, the weight of a group is the mean point weight of its kept pairs, divided by the largest of these means. The heaviest group then has weight 1, and only the ratios matter. Inside a group, the metrics use the point weights as usual, as described in [Weights for each pair](weights.md).

- Equal point weights give the unweighted result bit for bit, which means the same floating-point numbers with no rounding difference. All groups then have weight 1, and every group takes the code that runs without weights.
- Group weights that are all equal use the unweighted summary code.
- The weight of a group does not depend on its number of points. A group of 2 points and a group of 200 points with the same point weights count equally. This is why the weight is a mean and not a sum. With a sum, equal point weights would give a larger group more weight and would not equal the unweighted result.
- With cell-area weights, every value of a curve has the same area, so the weight of the curve is its area.
- A metric without a weighted form raises `ValueError` when the kept weights are not all equal. The call decides this once, on all kept weights, and not group by group. Weights that are constant inside each group but differ between the groups are refused too. See [Which metrics take weights](weights.md#which-metrics-take-weights).

The rule gives up one property of `point_weights`. Integer weights equal repeated rows inside a group, but not across groups. Repeating a pair changes the score of its group but not the weight of its group. A weight of 3 changes both. The example makes the second pair of group `g` count three times, once with a weight of 3 and once by writing it three times.

```python
import numpy as np
from error_metrics import grouped_metrics

observations = np.array([1.0, 2.0, 3.0, 4.0])
predictions = np.array([2.0, 2.0, 5.0, 9.0])
labels = ["g", "g", "h", "h"]

weighted = grouped_metrics(predictions, observations, ["MAE"], labels, point_weights=[1, 3, 1, 1])
# the same data with the second pair of group g written three times
repeated = grouped_metrics(np.r_[predictions, predictions[1], predictions[1]],
                           np.r_[observations, observations[1], observations[1]],
                           ["MAE"], ["g", "g", "h", "h", "g", "g"])
print(weighted.per_group["MAE"], weighted.group_weights, round(weighted["MAE"], 4))
print(repeated.per_group["MAE"], repeated.group_weights, round(repeated["MAE"], 4))
```

```text
[0.25 3.5 ] [1.  0.5] 1.3333
[0.25 3.5 ] [1. 1.] 1.875
```

The scores of the groups agree. The group weights differ, because group `g` has a mean point weight of 2 with the weights and of 1 with the repeated rows. The weighted mean is `(1 x 0.25 + 0.5 x 3.5) / 1.5 = 1.3333`.

Regions with different areas. Each region has two cells, and both cells of a region have the same area.

```python
import numpy as np
from error_metrics import grouped_metrics

observations = np.array([10.0, 12.0, 8.0, 5.0, 20.0, 22.0])
predictions = np.array([11.0, 12.0, 6.0, 9.0, 20.0, 25.0])
region = ["north", "north", "mid", "mid", "south", "south"]
area = np.array([0.2, 0.2, 1.0, 1.0, 2.0, 2.0])          # the same area for both cells of a region

plain = grouped_metrics(predictions, observations, ["MAE"], region)
weighted = grouped_metrics(predictions, observations, ["MAE"], region, point_weights=area)
print(plain.group_labels, plain.per_group["MAE"], plain.group_weights, round(plain["MAE"], 4))
print(weighted.group_labels, weighted.per_group["MAE"], weighted.group_weights, round(weighted["MAE"], 4))
```

```text
['mid' 'north' 'south'] [3.  0.5 1.5] [1. 1. 1.] 1.6667
['mid' 'north' 'south'] [3.  0.5 1.5] [0.5 0.1 1. ] 1.9062
```

The weighted mean is `(0.5 x 3 + 0.1 x 0.5 + 1 x 1.5) / 1.6 = 1.9062`.

## Metrics that return several values

A metric that returns a tuple, such as `KGE`, gives a tuple. Each component is summarised on its own, with its own perfect value and its own ratio flag. The summary of a component can come from a different group than the summary of another component. A name with an index, such as `"KGE[2]"`, gives one number. `PeakTiming` ends with a count, `peaks used`, which has no perfect value. With `"worst"`, `"best"` or `("share_within", tol)` the name `"PeakTiming"` is accepted, its scored component is summarised and the count is NaN. The count gets no interval. The name `"PeakTiming[1]"` raises `ValueError` for these summaries. Where a component other than a count has no perfect value, the `ValueError` names the metric you passed and suggests naming the components that have one.

```python
import numpy as np
from error_metrics import grouped_metrics

rng = np.random.default_rng(1)
observations = rng.normal(10, 2, 60)
predictions = observations * 1.1 + rng.normal(0, 1, 60)
labels = np.repeat(np.arange(6), 10)

result = grouped_metrics(predictions, observations, ["KGE"], labels, summary="worst")
print(result)
print(result.per_group["KGE"].round(3))
```

```text
metric   value  perfect  meaning
KGE       0.33  1        Kling-Gupta Efficiency (2009 version)
  r       0.87  1          Pearson correlation
  alpha   1.65  1          ratio of standard deviations
  beta    1.12  1          ratio of means

summary: "worst" across 6 groups
[[0.568 0.924 1.418 1.077]
 [0.333 0.869 1.647 1.096]
 [0.84  0.958 0.882 1.1  ]
 [0.785 0.939 1.188 1.085]
 [0.482 0.868 1.487 1.117]
 [0.833 0.94  1.123 1.095]]
```

Each row of `per_group["KGE"]` is one group, with the columns KGE, r, alpha and beta. The worst `KGE` (0.333) and the worst `alpha` (1.647, a ratio, so the group farthest from 1 on the log scale) are in group 1. The worst `r` (0.868) and the worst `beta` (1.117) are in group 4. The components of the summary therefore do not come from one group.

## NaN scores and warnings

- A group whose score for a metric is NaN is left out of the summary of that metric. One `MetricWarning` gives the count, for example `R: 1 of 3 groups gave NaN and are left out of the summary.` If every group is NaN, the summary is NaN and the warning says so.
- The `MetricWarning` that a metric gives inside a group is merged with the same text from other groups. The call issues one `MetricWarning` per distinct text and adds the number of groups, for example `This happened in 1 of 3 groups.`
- Another warning category passes through once.

```python
import warnings
import numpy as np
from error_metrics import grouped_metrics

observations = np.array([1.0, 2, 3, 4,   5, 5, 5, 5,   1, 3, 2, 4])
predictions = np.array([1.1, 2.2, 2.9, 4.2,   5.1, 5.2, 5.3, 5.1,   1.2, 2.9, 2.1, 4.1])
labels = np.repeat([0, 1, 2], 4)          # the observations of group 1 are constant, so R is undefined there

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    result = grouped_metrics(predictions, observations, ["R"], labels)
for item in caught:
    print(item.category.__name__ + ":", item.message)
print(result.per_group["R"].round(4), round(result["R"], 4))
```

```text
MetricWarning: R is NaN. Possible cause: all observations are equal. This happened in 1 of 3 groups.
MetricWarning: R: 1 of 3 groups gave NaN and are left out of the summary.
[0.9941    nan 0.9961] 0.9951
```

## The result

`GroupedResult` is a `dict` that subclasses `MetricResult`. The keys are the requested names and the values are the summaries. It can be copied with `copy` and saved with Python's `pickle` module, as a `MetricResult` can.

| Attribute | Content |
| --- | --- |
| `result[name]` | The summary. A tuple metric without an index gives a tuple with one summary per component. |
| `result.group_labels` | A NumPy array with the labels of the groups that were scored, sorted. A dropped group is absent. |
| `result.per_group` | `{name: array}` with the score of every group, in the order of `group_labels`. A tuple metric without an index gives an array of shape (groups, components). The arrays are read-only. |
| `result.group_weights` | The weight of every group, in the order of `group_labels`. See [Group weights](#group-weights). |
| `result.summary` | The summary that was used, as you passed it. |
| `result.summarize(spec)` | A new `GroupedResult` with another summary of the same scores. No metric is computed again. |
| `result.intervals`, `result.interval_settings`, `result.interval_notes` | Set when `ci` is given. See [Intervals](#intervals). |
| `result.to_csv(path)`, `result.as_rows()` | The summary table as a CSV file or a list of lists, with the columns of `get_metrics` and a last column `summary`. With `per_group=True`, one row per group. |

The printout is the table of `get_metrics` with one extra line, `summary: <spec> across <k> groups`. The `perfect` column shows the perfect value of the summary, which is the column of the summary table above. It is blank when the summary has none.

`to_csv(path)` writes the summary table. Its columns are those of `get_metrics` (see [Save the scores to a CSV file](usage.md#save-the-scores-to-a-csv-file)) and a last column `summary`, for example `mean` or `("quantile", 0.9)`, so the file says which summary each value is. `to_csv(path, per_group=True)` writes one row per group instead: the columns are `group`, `weight` (from `group_weights`), then one column per requested name. A tuple metric gives one column per component, named like `KGE[1]`. The rows follow `group_labels`. A NumPy datetime label, which a pandas datetime column also gives, is written as ISO text, for example `2020-01-01T00:00:00.000000000`. A label of any other type is written as `str(label)`, so a list of Python `datetime` or pandas `Timestamp` values gives `2020-01-01 00:00:00`.

```python
from error_metrics import grouped_metrics

pred = [2, 5, 9, 7, 3, 6, 8, 4]
obs = [3, 4, 8, 10, 3, 5, 9, 5]
stations = ["A", "A", "A", "A", "B", "B", "B", "B"]
result = grouped_metrics(pred, obs, ["MAE", "RMSE"], stations)
result.to_csv("summary.csv")
result.to_csv("stations.csv", per_group=True)
```

`summary.csv`:

```text
metric,value,perfect,meaning,summary
MAE,1.125,0,Mean Absolute Error,mean
RMSE,1.299038105676658,0,Root Mean Squared Error,mean
```

`stations.csv`:

```text
group,weight,MAE,RMSE
A,1.0,1.5,1.7320508075688772
B,1.0,0.75,0.8660254037844386
```

## Intervals

`ci=0.95` adds a bootstrap interval to each summary. A bootstrap draws the data again many times with replacement, computes the value on every draw and reads the interval from the spread of those values. The values do not change. The interval shows how much the summary would move if the set of groups had been different. It does not cover the noise inside a group. `n_boot`, `seed` and the printout follow [Intervals for metric values](intervals.md).

- A resample draws whole groups. The scores of the groups do not change when groups are drawn again, so the call computes them once and each resample computes only the summary of the drawn scores. A group that is drawn twice counts twice, each time with its group weight.
- The interval is the 2.5% and 97.5% points of the resampled summaries for `ci=0.95` (method `"percentile"`).
- `blocks=None` (default) draws whole groups with replacement. `blocks` can be one label per observation, for example the day that holds several profiles. Every group must then lie inside one block, or `ValueError` names a group that does not. A resample draws blocks and takes all groups of each drawn block, so the number of groups can change from draw to draw. With 10 or more groups, the labels must have at least 2 distinct values among the groups. A pandas Series of labels must have the index of the observations, as `point_weights` must; otherwise `ValueError`.
- An integer `blocks` raises `ValueError`, because a block length of contiguous points does not keep a group together.
- `method="bca"` raises `ValueError`. The BCa interval (bias-corrected and accelerated) uses a jackknife, which recomputes the value with one point left out at a time. That does not keep a group together.
- With fewer than 10 groups the intervals are NaN and a note says so (`Resampling needs at least 10 groups and there are 3. No interval is given.`).
- A draw in which no group has a score is undefined for that value. The interval leaves it out, `n_undefined` counts it, and a `MetricWarning` appears when more than 10% of the draws are undefined.
- The summary of a draw is one of the scores of the draw, so the interval of `"max"`, `"worst"` or a high quantile cannot reach above the highest observed score.
- `result.intervals`, `result.interval_settings` and `result.interval_notes` have the form that `get_metrics` gives. The keys of a metric that returns several values are `"KGE[0]"`, `"KGE[1]"` and so on.

`result.summarize(spec)` gives the intervals of another summary from the same draws. The result stores the state of the random generator from just before the first draw, and `summarize` makes the same draws again one at a time. The memory therefore does not grow with `n_boot`. The intervals equal those of a new call with the same `seed`. A numpy `Generator` that you pass as `seed` advances in the first call and never in `summarize`.

```python
import numpy as np
from statistics import NormalDist
from error_metrics import grouped_metrics

rng = np.random.default_rng(0)
z = np.array([NormalDist().inv_cdf(q) for q in np.arange(1, 100) / 100])
n_curves = 200
mu = rng.normal(0, 5, n_curves)
sd = rng.uniform(1, 3, n_curves)
observations = mu[:, None] + sd[:, None] * z
predictions = (mu + rng.normal(0, 0.5, n_curves))[:, None] + (sd * rng.lognormal(0, 0.15, n_curves))[:, None] * z

result = grouped_metrics(predictions, observations, ["RMSE"], "rows", summary=("quantile", 0.9),
                         ci=0.95, n_boot=1000, seed=1)
print(result)

mean = result.summarize("mean")                       # same draws, no metric recomputed
fresh = grouped_metrics(predictions, observations, ["RMSE"], "rows", summary="mean",
                        ci=0.95, n_boot=1000, seed=1)
print(mean.intervals["RMSE"])
print(mean.intervals == fresh.intervals)

# 20 days with 10 curves each: draw whole days
day = np.repeat(np.arange(20), 10)
by_day = grouped_metrics(predictions, observations, ["RMSE"], "rows", summary="mean",
                         ci=0.95, n_boot=1000, seed=1, blocks=np.repeat(day[:, None], 99, axis=1))
print(by_day.interval_settings["resampling"])
print(by_day.intervals["RMSE"])
```

```text
metric  value  interval      perfect  meaning
RMSE     0.90  [0.81, 0.96]  0        Root Mean Squared Error

summary: ("quantile", 0.9) across 200 groups

Intervals: 95% percentile, 1000 resamples of 200 whole groups. Bootstrap intervals show sampling spread only, not model or data error.
Interval(low=0.4690002758146075, high=0.5516325898388098, n_undefined=0)
True
20 whole blocks of groups
Interval(low=0.4709897529311021, high=0.5430814957591509, n_undefined=0)
```

The upper end of an interval cannot pass the highest observed score:

```python
import numpy as np
from error_metrics import grouped_metrics

rng = np.random.default_rng(0)
observations = rng.normal(size=(30, 5))
predictions = observations + rng.normal(size=(30, 5))
result = grouped_metrics(predictions, observations, ["MAE"], "rows", summary="max", ci=0.95, seed=0)
print(result.per_group["MAE"].max())
print(result.intervals["MAE"])
```

```text
1.632532964284153
Interval(low=1.0952170444817813, high=1.632532964284153, n_undefined=0)
```

## Example: error of quantile curves

Each row is one curve, the 99 quantiles of a distribution at the levels 0.01 to 0.99. The synthetic data have 200 curves. The observed curves are normal distributions with different means and standard deviations. The predicted curves have a shifted mean and a scaled standard deviation.

For two 1-D distributions, the Wasserstein-2 distance (a distance between distributions, the square root of the mean squared gap between their quantile functions) equals the L2 distance between the quantile functions, that is the square root of the integral over the levels of the squared gap (Peyré and Cuturi 2019, Remark 2.30). The RMSE of two curves of equally spaced levels is the discrete form of that integral. So the RMSE of a row approximates the Wasserstein-2 distance between the predicted and the observed distribution of that row. For normal distributions with means 0.5 and 0 and standard deviations 1 and 1.3, the exact distance is `sqrt(0.5^2 + 0.3^2)`. The first line below prints it. The next lines print the RMSE for 99, 999 and 9999 equally spaced levels.

```python
import numpy as np
from statistics import NormalDist
from error_metrics import grouped_metrics

print(round((0.5 ** 2 + 0.3 ** 2) ** 0.5, 4))       # exact Wasserstein-2 distance between the two normals
for n_levels in (99, 999, 9999):
    z = np.array([NormalDist().inv_cdf(k / (n_levels + 1)) for k in range(1, n_levels + 1)])
    observations = (0.5 + 1.0 * z)[None, :]      # quantiles of a normal distribution, mean 0.5, SD 1
    predictions = (0.0 + 1.3 * z)[None, :]       # quantiles of a normal distribution, mean 0, SD 1.3
    print(n_levels, round(grouped_metrics(predictions, observations, ["RMSE"], "rows")["RMSE"], 4))
```

```text
0.5831
99 0.5771
999 0.5822
9999 0.583
```

The gap comes from the finite grid of levels. A finer grid closes it, as the loop in the block above shows. Now the 200 curves, with the 0.9 quantile across the curves.

```python
import numpy as np
from statistics import NormalDist
from error_metrics import grouped_metrics

rng = np.random.default_rng(0)
levels = np.arange(1, 100) / 100                          # 99 quantile levels
z = np.array([NormalDist().inv_cdf(q) for q in levels])   # standard normal quantiles
n_curves = 200
mu = rng.normal(0, 5, n_curves)
sd = rng.uniform(1, 3, n_curves)
observations = mu[:, None] + sd[:, None] * z                      # one row per curve
predictions = (mu + rng.normal(0, 0.5, n_curves))[:, None] + (sd * rng.lognormal(0, 0.15, n_curves))[:, None] * z

result = grouped_metrics(predictions, observations, ["RMSE"], "rows", summary=("quantile", 0.9))
print(result)
print(result.per_group["RMSE"].shape)
print(np.allclose(result.per_group["RMSE"], np.sqrt(((predictions - observations) ** 2).mean(axis=1))))
for summary in ["mean", "median", ("quantile", 0.9), "worst"]:
    print(f"{str(summary):20}", round(result.summarize(summary)["RMSE"], 4))
```

```text
metric  value  perfect  meaning
RMSE     0.90  0        Root Mean Squared Error

summary: ("quantile", 0.9) across 200 groups
(200,)
True
mean                 0.5092
median               0.4711
('quantile', 0.9)    0.9021
worst                1.9497
```

At least half of the curves have an error of 0.47 or less, the mean is 0.51, and at least 90% of the curves have an error of 0.90 or less. The worst curve has an error of 1.95.

## Example: stations

Four stations with 48 hourly values each. The stations differ in the size of their errors. `"worst"` names the station with the largest error. `summarize("mean")` gives the mean over the stations from the same scores.

```python
import numpy as np
from error_metrics import grouped_metrics

rng = np.random.default_rng(0)
hours = 48
noise = {"A": 0.5, "B": 0.8, "C": 1.0, "D": 2.5}           # error size of each station
station = np.repeat(list(noise), hours)
observations = rng.normal(15.0, 3.0, 4 * hours)
predictions = observations + np.concatenate([rng.normal(0.0, s, hours) for s in noise.values()])

result = grouped_metrics(predictions, observations, ["MAE", "RMSE"], station, summary="worst")
print(result)
print(result.group_labels, result.per_group["RMSE"].round(2))
print(round(result.summarize("mean")["RMSE"], 2))
```

```text
metric  value  perfect  meaning
MAE      2.10  0        Mean Absolute Error
RMSE     2.48  0        Root Mean Squared Error

summary: "worst" across 4 groups
['A' 'B' 'C' 'D'] [0.59 0.88 0.89 2.48]
1.21
```

To compare the stations, plot the scores in `per_group`. The library has no plot function for groups, so this code uses matplotlib.

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(5, 3))
ax.bar(result.group_labels, result.per_group["RMSE"])
ax.set_xlabel("station")
ax.set_ylabel("RMSE")
fig.savefig("station_rmse.png", transparent=True, bbox_inches="tight")
```

![Bar plot of the RMSE of stations A, B, C and D](figures/grouped_station_rmse.png)

Station D has the largest `RMSE`, 2.48, which is the value that `summary="worst"` returns. Bars suit a few named groups. For days, use a line. For grid cells, use a map.

## Ranking with groups

`rank(candidates, observations, metrics, groups=..., summary=...)` scores every metric in every group for every candidate, summarises the scores across the groups, and ranks the candidates on the summarised scores. `groups` and `summary` have the meaning given above. `summary` defaults to `"mean"`, and giving `summary` without `groups` raises `ValueError`.

- Pairs where the observation or any candidate is not finite, and pairs with weight 0, are removed for every candidate. A group left with no pair is dropped with one `MetricWarning`.
- `point_weights` act as in `grouped_metrics`. A metric without a weighted form still raises `ValueError` for unequal weights.
- A pandas Series of labels needs the index of the observations, as `point_weights` does. Otherwise `ValueError` asks you to align it.
- A name of a metric that returns several values without an index is ranked on its first component, as in `rank` without groups.
- `stability=True` runs its checks on the summarised scores.
- A group score that is NaN is left out of the summary, with a `MetricWarning` and a note that name the candidates. A candidate that is NaN in every group has a NaN summary, which `nan_policy` handles.

**Summaries that rank refuses.**

| Summary | Reason |
| --- | --- |
| `"min"`, `"max"` | They do not pick the worst group for a signed metric (`MB`), for a ratio (`GMB`), or for a metric whose perfect value lies inside its range. Use `"worst"`. |
| `"std"`, `"iqr"`, `("quantile_range", lo, hi)` | They measure the spread of the scores and not their level. A candidate that is equally bad in every group has a spread of 0 and would rank as perfect. |

`rank` accepts `"mean"`, `"median"`, `("quantile", q)`, `"worst"`, `"best"`, `("trimmed_mean", share)`, `("share_within", tol)`, `"rms"` and a function.

**The perfect value of the summarised score.** `rank` measures the distance of the summarised score from its perfect value.

| Summary | Perfect value |
| --- | --- |
| `"mean"`, `"median"`, `"quantile"`, `"worst"`, `"best"`, `"trimmed_mean"` | The perfect value of the metric. |
| `"share_within"` | 1. A larger share is better, and the score is not a ratio. `ideals` raises `ValueError`, and a metric with no perfect value raises `ValueError`. |
| `"rms"` | The perfect value of the metric when it is 0. For another metric, `ValueError` asks for `ideals` with the perfect value of the root mean square. |
| a function | None. `ideals` must name every metric, or `ValueError` says which are missing. |

A perfect value that you give in `ideals` is the perfect value of the summarised score. It turns off the ratio handling below for that metric, and `rank` then measures `|value - ideal|`.

**Ratio metrics.** For `"mean"` and `"trimmed_mean"` of a ratio metric, `rank` takes the geometric mean. The geometric mean is the exponential of the weighted mean of `ln v`. A ratio of 2 and a ratio of 0.5 are equally far from perfect, so their geometric mean is 1, the perfect value, while their arithmetic mean is 1.25. A group score of 0 or less has no logarithm and is left out, with a `MetricWarning` that counts the groups. A note in `result.notes` names the metrics. `grouped_metrics` keeps the arithmetic mean of the same scores, so `rank` on a ratio metric with `"mean"` or `"trimmed_mean"` ranks a value that differs from the `grouped_metrics` summary. `"median"` and the other summaries are not changed, and a perfect value in `ideals` turns the geometric mean off.

```python
import numpy as np
from error_metrics import grouped_metrics, rank

observations = np.full((2, 4), 10.0)
candidates = {"A": np.array([[20.0] * 4, [5.0] * 4]),      # twice too high, then half
              "B": np.full((2, 4), 12.0)}                  # 1.2 times too high everywhere

for name, predictions in candidates.items():
    scores = grouped_metrics(predictions, observations, ["GMB"], "rows")
    print(name, scores.per_group["GMB"], scores["GMB"])
result = rank(candidates, observations, ["GMB"], groups="rows")
print({name: round(v["GMB"], 4) for name, v in result.raw.items()}, result.order)
print(result.notes[1])
```

```text
A [2.  0.5] 1.25
B [1.2 1.2] 1.2
{'A': 1.0, 'B': 1.2} ('A', 'B')
Ratio metrics GMB: the mean across groups is the geometric mean (the mean of ln of the group scores, brought back by exp), because a ratio of 2 and a ratio of 0.5 are equally far from perfect. A perfect value given in ideals switches this off for that metric.
```

The arithmetic mean would put `'B'` (1.2) ahead of `'A'` (1.25). The geometric mean puts `'A'` first.

**SPOTIS.** With `("share_within", tol)` every metric gets the bounds (0, 1) of a share, unless `spotis_bounds` gives others. With a function, the registry range of a metric (`R`, `KendallTau` and others) still applies, so give `spotis_bounds` for a metric whose function value can leave that range.

**Resampling.** `n_resamples` and `stability=True` draw whole groups, or whole blocks of groups when `blocks` is a label array. The scores of the groups are computed once per candidate and each resample computes only the summary of the drawn scores. All candidates and the observations see the same draws. The rules of [Intervals](#intervals) apply: an integer `blocks` raises `ValueError`, block labels must keep every group inside one block, and the check needs at least 10 groups. Labels that put one group into two blocks raise `ValueError` before any scoring, also when no resampling runs. With fewer than 10 groups, an explicit `n_resamples` raises `ValueError` (`Resampling needs at least 10 groups and there are 8.`), and the automatic check of `stability=True` is skipped with a note. The metrics that need time order run on each group's own sequence, so the single-pair warning of [Ranking candidates](ranking.md#data-resampling-n_resamples-blocks) does not appear. `result.resampling` has `mode` `"groups"`, `n_groups` (groups scored), `n_points` (pairs kept), and two more keys: `summary` (the summary as you passed it, equal to `GroupedResult.summary`) and `n_blocks` (the number of blocks, or `None`).

An example where the summary decides. Candidate `A` is accurate on every curve except three. Candidate `B` is moderately off on every curve. The table shows the RMSE that each summary gives and the resulting order.

```python
import numpy as np
from statistics import NormalDist
from error_metrics import rank

rng = np.random.default_rng(0)
z = np.array([NormalDist().inv_cdf(q) for q in np.arange(1, 100) / 100])
n_curves = 60
mu = rng.normal(0, 5, n_curves)
sd = rng.uniform(1, 3, n_curves)
observations = mu[:, None] + sd[:, None] * z
shift_a = rng.normal(0, 0.2, n_curves)
shift_a[:3] += 3.0                                    # A is accurate, except on 3 curves
shift_b = rng.normal(0, 0.6, n_curves)                # B is moderately off on every curve
candidates = {"A": (mu + shift_a)[:, None] + sd[:, None] * z,
              "B": (mu + shift_b)[:, None] + sd[:, None] * z}

for summary in ["mean", "median", ("quantile", 0.98), "worst"]:
    result = rank(candidates, observations, ["RMSE"], groups="rows", summary=summary)
    values = {name: round(v["RMSE"], 3) for name, v in result.raw.items()}
    print(f"{str(summary):20}", values, "order:", result.order)
```

```text
mean                 {'A': 0.304, 'B': 0.525} order: ('A', 'B')
median               {'A': 0.123, 'B': 0.398} order: ('A', 'B')
('quantile', 0.98)   {'A': 3.169, 'B': 1.386} order: ('B', 'A')
worst                {'A': 3.233, 'B': 1.84} order: ('B', 'A')
```

Three of the 60 curves are 5% of the groups. The mean and the median favour `A`. The quantile of level 0.98 and the worst group reach the three bad curves and favour `B`. Pick the summary that matches the question before you look at the order.

## Speed

The per-group path scores each group with its own `ErrorMetrics` object. Six metrics are a mean, or built from means, so an all-groups path scores all groups at once. `MAE`, `MAGE` and `CRPS` are the mean of the absolute error. `MSE` is the mean of the squared error, and `RMSE` is its square root. `MB` is the mean of the signed error, prediction minus observation. With `point_weights` each mean is the weighted mean. It stacks groups of equal size into one array and reduces each stack with the same routines that `ErrorMetrics` uses on one group. The sums run in the same order, so the scores equal those of the per-group path bit for bit. They do not only agree to rounding.

The all-groups path runs when all of these hold.

- There are at least 500 groups with a pair.
- The data and the weights are float64.
- The name has no index and the call gives the metric no `params`.
- A check of the path passes. Before the call uses the path, it scores fixed probe data (25 groups of 1 to 1000 pairs, with and without weights) both ways. A metric whose scores differ in any bit, or whose per-group score issues a warning, goes to the per-group path. A metric that warns for data outside its intended domain, needs an extra argument, or takes one value per pair as an argument goes there too. After the scoring, the call compares the all-groups path with `ErrorMetrics` on one group of each of up to 8 group sizes and applies the same rule.
- A group whose score is not finite, whose weights are so small that `ErrorMetrics` might drop a pair, or whose largest absolute value is above 0 and below 2^-200 (about 6e-61), is scored by `ErrorMetrics`. `ErrorMetrics` computes tiny data on a copy multiplied by a power of two (see the input section of `docs/usage.md`).

Every other metric uses the per-group path. Measured on one machine (Python 3.10.8, NumPy 1.26.4, Apple silicon, best of 3 runs), for `["MAE", "RMSE", "MB"]` on curves of 99 values:

| Curves | All-groups path | Per-group path |
| --- | --- | --- |
| 2,000 | 0.008 s | 0.091 s |
| 20,000 | 0.033 s | 0.904 s |
| 139,000 | 0.248 s | not run |

`KGE` on 2,000 curves takes 0.176 s on the per-group path, about 88 microseconds per group.

## How the results are checked

Tests in `tests/test_grouped.py` and `tests/test_rank_groups.py` compare every result with a value that the grouped code does not compute.

- **Scores of a group.** With `groups="rows"`, the per-group `RMSE` equals `np.sqrt(((a - b) ** 2).mean(axis=1))`. One group that holds all points gives the `get_metrics` value for every registered metric, with and without weights. Arrays, lists, pandas objects and masked arrays give the same groups. Permuting or relabelling the groups changes no summary. Shuffling the rows inside a group changes only the metrics that read the time order.
- **Weights.** Equal point weights equal no weights bit for bit. A metric without a weighted form is refused for unequal weights on all kept weights, not per group. The weighted mean over the groups uses the mean point weight of each group.
- **Summaries.** Equal-weight quantiles equal `np.quantile(v, q, method="inverted_cdf")`, except where `q k` is a whole number up to rounding, where the library takes the lower score and NumPy takes the next one (the 0.07 example above). With NumPy 2 the weighted quantiles are also compared with `np.quantile(..., weights=...)`. Weighted quantiles are compared with an exact `Fraction` calculation. The trimmed mean equals `scipy.stats.trim_mean` for equal weights. The standard deviation equals `np.std`. Weighted trimmed means, `worst`, `best`, ties, `share_within` (also for ratio metrics), `min`, `max` and `rms` are compared with cases worked out by hand. The tests include one-point groups, groups emptied by NaN, all groups NaN, `INE` climatology cut per group, and time-order metrics with interleaved labels.
- **Intervals.** Every draw takes whole groups with their scores and weights. A group drawn twice counts twice. `summarize` gives the intervals of a new call with the same seed, also for a `Generator` seed and for a bit generator subclass. In 120 runs of a 90% interval on synthetic scores with a known population mean, median and 0.9 quantile, the share of intervals that contain the true value lies between 0.74 and 0.99.
- **All-groups path.** It equals the per-group path in every bit for groups of every size from 1 to 1000, with and without weights, on messy labelled data. A changed formula for `MAE` or `MB` makes the check decline that metric. A metric that gains a warning for data outside its domain is declined.
- **`rank`.** With `groups=None` the results equal a stored snapshot of seeded `rank` results (`tests/rank_groups_none_golden.json`). With groups, `rank` equals `rank_table` on the `grouped_metrics` summaries for ten summaries and three methods. The exception is `"mean"` and `"trimmed_mean"` of a ratio metric, where `rank` takes the geometric mean and `grouped_metrics` the arithmetic mean (see Ratio metrics above). The resampling tests check that every candidate gets the same draws and that the scores of the groups are computed once.

For a summary function, the tests check that it gets the scores without NaN and weights that sum to 1.

## References

- Hyndman, R. J., and Fan, Y. (1996). Sample quantiles in statistical packages. The American Statistician, 50(4), 361-365. doi 10.1080/00031305.1996.10473566. Type 1 is the inverted CDF.
- Peyré, G., and Cuturi, M. (2019). Computational Optimal Transport. Foundations and Trends in Machine Learning, 11(5-6), 355-607. arXiv 1803.00567. Remark 2.30 gives the 1-D Wasserstein distance as the L-p distance between quantile functions.
