[Home](../README.md) | [Usage](usage.md) | [Metrics](metrics.md) | [Ranking](ranking.md) | [Error sources](error-sources.md) | [Intervals](intervals.md) | [Weights](weights.md) | [Groups](groups.md) | [All pages](../README.md#documentation)

# Usage guide

This page holds the choice of a metric by question, the core set, the label search, the recipes for common tasks, the ways to call a metric, the input rules, and the speed notes.

## Choose a metric by question

The [table in the README](../README.md#i-want-to-know) names the metrics for each question. This section says what each metric does and what it needs.

### Is my model too high or too low on average?

- Positive and negative errors cancel in a signed mean, so a value near perfect can hide large errors.
- `MB`: a positive value means the predictions are higher.
- `MBF` is the ratio of the two means and needs positive means.
- `MFB` needs values of zero or more.

### How large are the errors, in the units of the data?

- `RMSE` gives large errors more weight than `MAE` does.
- `MedAE` is the median absolute error, so a few large errors barely change it.
- `ME` is the largest single absolute error.

### How large are the errors compared with a reference?

- Use these to compare different variables or sites. Each divides the error by a reference value, and the reference must be nonzero.
- `MASE` divides by the mean absolute change between consecutive observations, which is the error of a forecast that repeats the previous observation, so it needs values in time order.
- `NMAEp` divides by the mean observation and uses `p=1` by default.
- `iqRMSE` divides by the interquartile range of the observations.
- `FAE` divides by the sum of each prediction and observation.

### How large is the error in percent?

- `MAPE` and `MPE` divide by each observation, so the error becomes very large near zero. They drop each pair with an observation of 0 and add a warning.
- `sMAPE` divides by the mean of the absolute prediction and the absolute observation and is at most 200. It drops each pair where both values are 0.
- `MAAPE` (radians, 0 to pi/2) and `MFE` (a fraction, 0 to 2) stay bounded near zero, so they suit observations that can be 0. `MFE` needs values of zero or more.

### Does the model follow the ups and downs of the observations?

- A correlation does not measure the size of the error. A model with a large constant bias can still have a correlation of 1.
- `SpearmanR` and `KendallTau` use only ranks. `R` and `dCor` also change when the values are changed by a monotone transformation that keeps every rank, so in the [robustness test](metric-robustness.md) only the two rank correlations measured pattern alone.
- `dCor` also detects relations that are not straight lines.
- `LCCC` also drops when the means or the spreads differ.
- `KGE` combines the correlation with the ratio of standard deviations and the ratio of means.
- A constant series makes `R`, `SpearmanR`, `KendallTau`, `dCor`, and `KGE` undefined. `LCCC` returns 0 for it.

### How well does the model reproduce a series overall?

- Hydrology and environmental science use these scores. They compare the errors with the variance, the mean, or the correlation of the series.
- A constant observation series makes `NSE`, `LCE`, `KGE`, `KGE2012`, `KGEdp`, and `DE` undefined.
- A constant prediction series makes `KGE`, `KGE2012`, `KGEdp`, and `DE` undefined.
- `WIA` is defined for both.

### Do predictions and observations have the same distribution of values?

- `PHI`, `SUSE`, and `AD` compare the sets of values and ignore which prediction goes with which observation.
- `KLD` divides each series by the sum of its absolute values and compares them entry by entry, so the order of the values matters and both sums must be nonzero.
- `PHI` and `SUSE` depend on the number of histogram bins.

### Are my maps similar?

- Pass each map as an array. `ErrorMetrics` flattens it and drops pairs with a NaN, so the position of a cell is not used.
- None of these four metrics takes `point_weights`, so no cell weights (by area or by anything else) can be passed.
- For `WASPAEF`, 0 is best. For the other three, 1 is best.
- `SPAEF` and `Esp` use the coefficient of variation, which is the standard deviation divided by the mean, so means near zero or of opposite sign make them unstable.
- `MSPAEF` needs a nonzero interquartile range of the observations.
- `SPAEF` depends on the number of histogram bins.
- A constant map makes all four undefined.

### Does the model get the direction of change or the time of peaks right?

- `PCD` counts only whether each step goes up or down, not by how much.
- `PeakTiming` measures only the time offset at observed peaks. Its defaults, a window of 3 steps and at least 100 steps between peaks, come from daily streamflow.
- Both need values in time order.

### Do I catch the events above or below a threshold?

- `threshold` is required. An event is a value at or above the threshold, or at or below it with `direction="below"`.
- `EventScores` returns the nine scores of forecast verification.
- `ClassScores` returns the ten scores of classification, such as `MCC`, `F1` and `BA`.
- `DiagRatios` returns the two ratios that have no finite best value, `LR+` and `DOR`. Both are `NaN` for a forecast without false alarms, also for a perfect forecast.
- A score is `NaN` when its denominator is zero, for example `POD` when the observations hold no event.

### Is my quantile forecast good?

- `PinballLoss` needs `alpha`, which must be strictly between 0 and 1.
- Lower is better. With `alpha=0.5`, the loss is `MAE / 2`.

### Where does the error come from?

- `error_sources` is a function. It splits the mean squared error of one series into five components. See [Error sources](error-sources.md).
- `INE` splits the error into an information error along the observed anomaly and a noise error at right angles to it. It is undefined when the observed anomaly is 0 or negligible.

### Which of several models is best?

- `rank` is a function. It needs at least 2 candidates. See [Ranking candidates](ranking.md).

## Start with a core set

`CORE_SET` holds eight metrics, one for each question:

| Question | Metric | Perfect value |
| --- | --- | --- |
| Bias | `MB` | 0 |
| Error size | `MAE` | 0 |
| Relative error size | `MRAE` | 0 |
| Spread | `KGE[2]`, the ratio of the standard deviations (predictions over observations) | 1 |
| Gain | `SBF`, the slope of the predictions regressed on the observations | 1 |
| Pattern | `KendallTau` | 1 |
| Distribution | `KSI` | 0 |
| Overall | `BM` | 1 |

A name in square brackets is one component of a tuple metric, counting from 0. `get_metrics` and `rank` both accept it. Seven of the eight return one number. Spread is the exception, because no single-number spread metric passed the test. Its pick, `KGE[2]`, is the ratio of the standard deviations (predictions over observations). The test winner `SMAdecomposition[0]` equals that ratio times the sign of the correlation, and the sign belongs to the pattern question, so `KGE[2]` answers only the spread question. A simulation study picked the set. It used synthetic data of several types, applied known damages, and kept for each question the metric that reacted to its own damage, ignored the others, and stayed defined. Two choices are not decided by the data. `KendallTau` and `SpearmanR` differ by about 4 seeds of 500 on the worst-case share, and `KSI` ties with `BDSdecomposition[2]`, so `KSI` is chosen because it can be called by name. Method, results and limits are in [docs/metric-robustness.md](metric-robustness.md).

```python
from error_metrics import CORE_SET, ErrorMetrics

predictions = [1.2, 1.8, 3.2, 3.9, 5.1]
observations = [1.0, 2.0, 3.0, 4.0, 5.0]
print(ErrorMetrics(predictions, observations).get_metrics(list(CORE_SET), round_factor=3))
```

```text
metric      value  perfect  meaning
MB          0.040  0        Mean Bias
MAE         0.160  0        Mean Absolute Error
MRAE        0.112  0        Mean absolute error relative to the spread of the observations
KGE[2]      0.997  1        ratio of standard deviations
SBF         0.990  1        Slope of Best-Fit Line
KendallTau  1.000  1        Kendall's tau rank correlation coefficient
KSI         5.353  0        Measure of distribution similarity
BM          0.901  1        Berry & Mielke's agreement score
```

`MRAE` skips the one point where the observation equals the observation mean (3.0) and gives a `MetricWarning` that says so.

## Find metrics by their labels

The registry is the list of all metrics in the library. Each metric in it has labels. This section uses two of them, `aspect` and `coupling`.

- `aspect` is the part of the mismatch that the metric measures, such as `bias`, `accuracy`, `association`, or `timing`.
- `coupling` is how the metric matches predictions to observations. `paired_point` compares each prediction with its own observation. `paired_pattern` compares how the two series vary together, as a correlation does. `unpaired` compares the two series as distributions and ignores which value goes with which. `sequential` uses the time order.

`MetricRegistry.filter` takes any label or data requirement as a keyword and returns the matching abbreviations. `MetricRegistry.taxonomy` returns all labels of one metric. An unknown keyword or value raises `ValueError` and lists the allowed ones. [docs/metric-taxonomy.md](metric-taxonomy.md) defines every label and lists metrics that compute the same thing.

```python
from error_metrics import MetricRegistry

print(MetricRegistry.filter(aspect="bias", requires_positive=False))
print(MetricRegistry.filter(coupling="sequential"))
print(MetricRegistry.taxonomy("KendallTau")["coupling"])
```

```text
['CRM', 'FB', 'FBCH', 'MB', 'MBD', 'MFB', 'MNB', 'MPE', 'NMBF', 'TS']
['MASE', 'PCD', 'PeakTiming', 'U2']
paired_pattern
```

## Common tasks

Each recipe is complete. Copy it and replace the data.

### Compare two models

```python
from error_metrics import ErrorMetrics

observations = [2.0, 4.1, 6.0, 7.9, 10.2, 12.0]
model_a = [2.3, 4.0, 5.6, 8.4, 10.0, 12.5]
model_b = [3.0, 5.2, 7.1, 9.0, 11.3, 13.1]
for name, predictions in {"model_a": model_a, "model_b": model_b}.items():
    print(name)
    print(ErrorMetrics(predictions, observations).get_metrics(["MAE", "RMSE", "MB"], round_factor=3))
```

```text
model_a
metric  value  perfect  meaning
MAE     0.333  0        Mean Absolute Error
RMSE    0.365  0        Root Mean Squared Error
MB      0.100  0        Mean Bias
model_b
metric  value  perfect  meaning
MAE     1.083  0        Mean Absolute Error
RMSE    1.084  0        Root Mean Squared Error
MB      1.083  0        Mean Bias
```

For `model_b`, `MB` equals `MAE`. This happens only when every prediction is too high.

### Rank several models

`rank` scores every candidate on the metrics you list and returns one order. The three metrics below are a common choice. [Ranking candidates](ranking.md#example) explains the printout.

```python
from error_metrics import rank

observations = [2.0, 4.1, 6.0, 7.9, 10.2, 12.0, 9.0, 5.0]
candidates = {
    "model_a": [2.3, 4.0, 5.6, 8.4, 10.0, 12.5, 8.1, 5.6],
    "model_b": [3.0, 5.2, 7.1, 9.0, 11.3, 13.1, 8.2, 4.1],
    "model_c": [2.0, 4.0, 6.5, 7.0, 10.9, 12.2, 9.9, 4.2],
}
print(rank(candidates, observations, ["KGEdp", "KendallTau", "RMSE"]))
```

```text
Ranking of 3 candidates on 3 metrics (PROMETHEE II, higher is better)
Metrics: KGEdp, KendallTau, RMSE

  #  candidate  score
  1  model_a    +1.33
  2  model_c    +0.67
  3  model_b    -2.00

Verdict: not checked (pass stability=True to see how firm this ranking is)

Dominance: 'model_b' is dominated by 'model_a' and 'model_c' (no better on any metric, worse on at least one)
```

### Score a map

Pass each map as an array. `ErrorMetrics` flattens it. The first value of each tuple is the score.

```python
import numpy as np
from error_metrics import ErrorMetrics

rng = np.random.default_rng(0)
observed_map = rng.normal(10, 2, size=(8, 8))
predicted_map = observed_map + rng.normal(0, 1, size=(8, 8))
metrics = ErrorMetrics(predicted_map, observed_map)
print(metrics.get_metrics(["SPAEF", "MSPAEF", "WASPAEF"], round_factor=3))
```

```text
metric   value  perfect  meaning
SPAEF    0.775  1        Spatial Efficiency (Demirel et al. 2018)
  a      0.862  1          Pearson correlation
  b      1.046  1          ratio of coefficients of variation
  g      0.828  1          histogram overlap of the z-scores
MSPAEF   0.784  1        Modified Spatial Efficiency (Karpasitis et al. 2026)
  r      0.862  1          Pearson correlation
  NRMSE  0.382  0          RMSE divided by the IQR of the observations
  G      0.022  0          absolute mean difference divided by the IQR of the observations
  D      0.144  0          standard deviation ratio term
WASPAEF  0.221  0        Wasserstein Spatial Efficiency (Gomez et al. 2024)
  r      0.862  1          Pearson correlation
  c      1.052  1          ratio of standard deviations
  phi    0.165  0          Wasserstein term
```

For `SPAEF` and `MSPAEF`, 1 is a perfect score. For `WASPAEF`, 0 is perfect.

### Score events above or below a threshold

`threshold` is required. An event is a value at or above it, or at or below it with `direction="below"`. `EventScores` returns `(FBI, POD, FAR, POFD, CSI, ETS, HSS, PSS, SEDI)`. `ClassScores` scores the same table with the scores of classification and returns `(TNR, NPV, FOR, LR-, ACC, F1, F2, MCC, MK, BA)`. `DiagRatios` returns `(LR+, DOR)`, which are kept apart because they are infinite for a forecast without false alarms and have no finite best value. `contingency_table` returns the counts of hits, false alarms, misses, and correct negatives.

```python
from error_metrics import ErrorMetrics

observations = [0.0, 1.2, 5.5, 7.0, 2.0, 6.1, 0.5, 8.0]
predictions = [0.4, 0.9, 6.0, 4.8, 2.5, 6.6, 5.2, 7.5]
metrics = ErrorMetrics(predictions, observations)
print(metrics.get_metrics(["EventScores"], params={"EventScores": {"threshold": 5.0}}, round_factor=3))
print(metrics.contingency_table(5.0, True))
```

```text
metric       value  perfect  meaning
EventScores                  Binary event scores from a 2x2 contingency table
  FBI        1.000  1          predicted events per observed event
  POD        0.750  1          hit rate
  FAR        0.250  0          share of predicted events that did not occur
  POFD       0.250  0          false alarm rate
  CSI        0.600  1          threat score
  ETS        0.333  1          Gilbert skill score
  HSS        0.500  1          Heidke skill score, equals Cohen's kappa
  PSS        0.500  1          Hanssen-Kuipers discriminant
  SEDI       0.656  1          symmetric extremal dependence index
(3, 1, 1, 3)
```

`ClassScores` and `DiagRatios` take the same arguments.

```python
print(metrics.get_metrics(["ClassScores", "DiagRatios"],
                          params={"ClassScores": {"threshold": 5.0}, "DiagRatios": {"threshold": 5.0}}, round_factor=3))
```

```text
metric       value  perfect  meaning
ClassScores                  Binary classification scores from a 2x2 contingency table
  TNR        0.750  1          specificity, hit rate of non-events
  NPV        0.750  1          negative predictive value
  FOR        0.250  0          false omission rate
  LR-        0.333  0          negative likelihood ratio
  ACC        0.750  1          accuracy, share of correct pairs
  F1         0.750  1          harmonic mean of precision and recall
  F2         0.750  1          F-measure with beta = 2
  MCC        0.500  1          Matthews correlation coefficient
  MK         0.500  1          markedness
  BA         0.750  1          balanced accuracy
DiagRatios                   Positive likelihood and diagnostic odds ratios from a 2x2 table
  LR+        3.000  none       positive likelihood ratio
  DOR        9.000  none       diagnostic odds ratio
```

ACA with the weight 0.5 is `BA`, and Hamming loss for one binary label is `1 - ACC`. The other identities are listed under Names in the docstring of `class_scores`.

To score low values, pass `direction="below"`. An event is then a value at or below the threshold, in both series. With the data above and `threshold=1.0`, the observations 0.0 and 0.5 are events and so are the predictions 0.4 and 0.9, which gives 1 hit, 1 false alarm, 1 miss and 5 correct negatives.

```python
print(metrics.contingency_table(1.0, True, direction="below"))
print(metrics.contingency_table(1.2, True, direction="below"))
print(metrics.contingency_table(1.2, False, direction="below"))
print(metrics.get_metrics(["EventScores"], params={"EventScores": {"threshold": 1.0, "direction": "below"}}, round_factor=3))
```

```text
(1, 1, 1, 5)
(2, 0, 1, 5)
(1, 1, 1, 5)
metric       value  perfect  meaning
EventScores                  Binary event scores from a 2x2 contingency table
  FBI        1.000  1          predicted events per observed event
  POD        0.500  1          hit rate
  FAR        0.500  0          share of predicted events that did not occur
  POFD       0.167  0          false alarm rate
  CSI        0.333  1          threat score
  ETS        0.200  1          Gilbert skill score
  HSS        0.333  1          Heidke skill score, equals Cohen's kappa
  PSS        0.333  1          Hanssen-Kuipers discriminant
  SEDI       0.479  1          symmetric extremal dependence index
```

In the second and third calls the threshold 1.2 equals one observation. That value is an event when `inclusive=True` and a non-event when `inclusive=False`.

### Score a quantile forecast

`alpha` is the quantile level of the forecast, strictly between 0 and 1. Here the forecast is the 90th percentile.

```python
from error_metrics import ErrorMetrics

observations = [10.0, 12.0, 9.0, 15.0, 11.0, 14.0]
q90_forecast = [13.0, 14.0, 12.0, 16.0, 13.5, 15.0]
metrics = ErrorMetrics(q90_forecast, observations)
print(metrics.get_metrics(["PinballLoss"], params={"PinballLoss": {"alpha": 0.9}}, round_factor=3))
```

```text
metric       value  perfect  meaning
PinballLoss  0.208  0        Mean pinball (quantile) loss at quantile level alpha
```

### Compute all metrics at once

`all_metrics` skips `EventScores`, `ClassScores`, `DiagRatios` and `PinballLoss` unless `params` gives their required argument. Some metrics return tuples. A metric that cannot be computed for the data gives `NaN` and a `MetricWarning`. A bad argument raises `ValueError`. See [Input validation and missing values](#input-validation-and-missing-values). The example data is positive, so no warning appears.

```python
import numpy as np
from error_metrics import ErrorMetrics

rng = np.random.default_rng(0)
observations = rng.gamma(4.0, 2.0, size=300)
predictions = observations * rng.lognormal(0, 0.15, size=300)
metrics = ErrorMetrics(predictions, observations)
results = metrics.all_metrics(
    round_factor=3,
    params={"EventScores": {"threshold": 8.0}, "PinballLoss": {"alpha": 0.9}},
)
print(len(results))
print(results["MAE"], results["PinballLoss"])
```

```text
117
0.874 0.426
```

### Save the scores to a CSV file

`to_csv(path)` writes the table of a `get_metrics` or `all_metrics` result to a CSV file in UTF-8. The columns are `metric`, `value`, `perfect` and `meaning`, as in the printout. With `ci`, the columns `low`, `high` and `n_undefined` of the interval follow `value`. A tuple metric gives one row per component, named like `KGE[1]`. The file keeps every digit of each value, and NaN is written as `nan`. `as_rows()` gives the same table as a list of lists, and pandas reads the file with `pandas.read_csv("scores.csv")`.

```python
from error_metrics import ErrorMetrics

result = ErrorMetrics([2, 5, 9, 7], [3, 4, 8, 10]).get_metrics(["MAE", "MB"])
result.to_csv("scores.csv")
print(open("scores.csv").read())
```

```text
metric,value,perfect,meaning
MAE,1.5,0,Mean Absolute Error
MB,-0.5,0,Mean Bias
```

For a `grouped_metrics` result, see [The result](groups.md#the-result) in the groups guide.

## API patterns

Each example in this section continues from this block and uses its `metrics` object.

```python
from error_metrics import ErrorMetrics

metrics = ErrorMetrics([1.2, 1.8, 3.2, 3.9, 5.1], [1.0, 2.0, 3.0, 4.0, 5.0])
```

### Call one metric by its method

Each metric has a method on `ErrorMetrics`. Call the method to get one value, or to pass options to one metric.

```python
print(metrics.mean_absolute_error())
```

```text
0.15999999999999998
```

### Ask for several metrics by abbreviation

`get_metrics` takes a list of abbreviations. To round each float result, set `round_factor` to the number of decimals.

```python
print(metrics.get_metrics(["MAE", "RMSE"], round_factor=3))
```

```text
metric  value  perfect  meaning
MAE     0.160  0        Mean Absolute Error
RMSE    0.167  0        Root Mean Squared Error
```

To pass options, use `params`, a dictionary of `{abbreviation: {keyword: value}}`. Each abbreviation in `params` must also be in the list of abbreviations. Each keyword must be an option of that metric.

```python
print(metrics.get_metrics(["MAE", "NMAEp", "PHI"], params={"NMAEp": {"p": 2.0}, "PHI": {"n_bins": 5}}))
```

```text
metric  value  perfect  meaning
MAE      0.16  0        Mean Absolute Error
NMAEp    0.06  0        Lp-norm accuracy normalized by mean observation
PHI      0.80  1        Histogram-overlap distribution similarity
```

### Pass options to a method and look up a metric in the registry

A method call with options gives the same value as `get_metrics` with the same `params`. `MetricRegistry.get_all_metrics()` returns every metric by abbreviation. Each entry holds the method in `function`.

```python
from error_metrics import MetricRegistry

print(metrics.phi(n_bins=5))
print(metrics.nmaep(p=2.0))

registered = MetricRegistry.get_all_metrics()
print(len(registered))
print(registered["MAE"].function.__name__)
```

```text
0.8
0.055777335102271695
119
mean_absolute_error
```

### Metrics that return several values

Some metrics return a tuple, which is a fixed list of numbers. `RNP` is a version of KGE by Pool et al. (2018) that uses a rank correlation in place of the Pearson correlation and compares sorted values in place of standard deviations. It returns the overall score, then the Spearman rank correlation `r`, then `alpha`, then the mean ratio `beta`. `alpha` compares the two series sorted from lowest to highest, each divided by its sum. In hydrology, such a sorted series is a flow duration curve.

```python
print(metrics.get_metrics(["RNP"]))
```

```text
metric   value  perfect  meaning
RNP       0.97  1        Non-parametric Kling-Gupta efficiency
  r       1.00  1          rank correlation
  alpha   0.97  1          FDC match
  beta    1.01  1          ratio of means
```

`get_metrics` keeps the tuple as one value under the key `RNP`: `result["RNP"]` is the tuple of four numbers. The table shows the score on the `RNP` row and one indented row per other component, labelled with the names in the docstring. A name in square brackets, such as `"RNP[2]"`, gives one row with the label of that component. A metric without an overall score, such as `SMAdecomposition` or `EventScores`, prints a heading row and every component beneath it. In Jupyter, the result and `MetricRegistry.get_metric(...)` show as HTML tables. `repr(MetricRegistry.get_metric("MAE"))` is one line: `MetricInfo(MAE, 'Mean Absolute Error', method=mean_absolute_error, perfect=0)`.


## Input validation and missing values

`ErrorMetrics` converts both inputs to float arrays. The two inputs must have
the same shape. `ErrorMetrics` then flattens them to 1-D arrays and removes
each pair where either value is NaN or infinite. If no pair remains,
`ErrorMetrics` raises an error.
A masked entry of a NumPy masked array counts as missing, like NaN, in
`ErrorMetrics`, `rank` and `error_sources`.

`ErrorMetrics`, `rank` (every candidate) and `error_sources` do not pair data by
position when the data carry labels. The shapes must be equal, so `(n,)` against
`(n, 1)` raises. Two pandas objects must have equal indexes (same labels, same
order), and two xarray DataArrays equal dims and coordinates. Otherwise a
`ValueError` asks you to align them first, for example
`pred = pred.reindex(obs.index)`. Nothing is aligned silently. If only one input
has an index, the values pair by position. `point_weights` follows the same
label rules as the data, and so do `blocks` labels and `groups` labels. `INE`
weights are checked for shape only.

Time labels (a pandas index or columns, or an xarray coordinate) are compared as
times.

- If both inputs have a time zone, the instants must be equal. The zones can
  differ: 12:00 UTC equals 07:00 in New York in winter.
- If neither input has a time zone, the times must be equal. The stored unit
  (`[s]`, `[ns]`) can differ.
- If only one input has a time zone, a `ValueError` names the input without one
  and shows the code that sets it. `reindex` does not help here, because it
  matches no label and gives only NaN.

Strings are never read as dates.

- Each metric has its own requirements. For example, `MBF` needs positive
  means, and `MFB` and `MFE` need values of zero or more.
- A zero denominator gives `NaN` or raises an error, depending on the metric.
  Constant series, zero means, percent metrics, and normalized metrics are the
  usual cases.
- `NaN` means that the metric cannot be computed for that data. It does not
  mean that the predictions are bad.
- A data problem gives `NaN` and a `MetricWarning`, or raises an error. A bad
  argument, such as `alpha=2` for `PinballLoss`, raises `ValueError`.
- Some methods check their options. For example, `PHI`, `SUSE`, and
  `QuantileDecomposition` need an integer `n_bins` of 1 or more, `NMAEp`
  needs a finite `p` greater than 0, and `PinballLoss` needs `alpha` strictly
  between 0 and 1.
- `KGEdp[3]`, `LCCC` and `lambda` subtract one mean from the other.
  With values near the largest float (about 1.8e308) and two
  nearly equal means, that difference keeps only the rounding error of the
  means, about 1e-16 times the largest value. `MB` averages the pairwise
  differences and avoids this. When the largest difference is more than 2^20
  times the mean difference, or the differences cancel to their rounding error,
  `MB` adds the values with `math.fsum`, which rounds once. Predictions
  [1e16, 42, -1e16] against observations [0, 1, 0] give 13.666666666666666,
  and [1e16, 1, 1, -1e16] against [1, 1, 1, 1] give -0.5.
- Tiny values keep their digits. When the largest absolute value of the
  predictions and observations is above 0 and below 2^-200 (about 6e-61),
  the 61 metrics with a registered `scale_degree` (see CONTRIBUTING.md) are
  computed on the data multiplied by a power of two and the value is scaled
  back. Squares and products of values below about 1e-156 would otherwise fall
  into the subnormal range and lose digits. `RMSE` for predictions
  1, 2, 4, 3.5, 5.2 and observations 1, 2, 3, 4, 5 times 1e-170 gives
  5.0793700396801185e-171, where 0.1 gave 0.0. These cases are measured.
  - One tiny series next to an ordinary one is covered for the correlation
    and for the standard deviation of one series. The Pearson `r` (so `R`,
    `R2`, `CI`, `RED`, the KGE family and `LME`), the standard deviations,
    the least-squares slope of `SBF`, `MAEdecomposition`, `MSDdecomposition`
    and the decompositions of `KSdecomposition` and `NSEdecomposition` are
    computed on each series multiplied by its own power of two (`r` does not
    change when one series is multiplied by a positive number), and the
    default prominence of `PeakTiming` (the standard deviation of the
    observations) is computed the same way. Take 50 random points
    (`rng = np.random.default_rng(7)`, `o = rng.normal(5, 1, 50)`,
    `p = o + rng.normal(0.3, 0.6, 50)`) and multiply only the observations,
    or only the predictions, by 2^s. `R` is 0.8598105073271148 for every s
    tested from -514 to -1000. 0.1 gave 0.8598265386594615 at s = -530 and
    1.0 for s = -540 and below. With predictions 3, 3, 4, 6, 5, 9, 7, 8 times
    2^-600 and observations 2, 3, 5, 4, 6, 8, 7, 9, `R` is 0.8887886398864688
    (0.1: 1.0), `CI` is 0.3400582622174316 (0.1: 0.3826086956521739) and `RED`
    is 1.4185795594954487 (0.1: 1.0), the exact values.
  - With only the observations tiny, the next metrics are still NaN with a
    `MetricWarning` where the exact value fits in a float: the score of `KGE`,
    `KGE2012`, `KGEdp`, `LME` and `LCEf`, `RED`, `U95` and `RD` (the score of
    `LCEf` also with only the predictions tiny). The weighted
    `KGE`, `KGE2012`, `KGEdp`, `LME` and `LCEf` (with `point_weights`) are NaN in
    every component then, with a warning that names an OverflowError. `GTcriteria`, `Rm` and `INE` have no
    registered `scale_degree`; they lose digits near 2^-530 and are NaN with a
    warning below that. A result that is `1 - ratio` with the ratio within
    1e-157 of 1 (`EV`, `VAF`, `WIA` and `lambda` with one series tiny) is
    0.0 where the exact value is about 1e-160 (`EV` is 4.7e-160 for the first
    data set of tests/_weights_reference.py with the predictions times 2^-530).
  - Extreme `point_weights` can make a weighted square subnormal even for
    ordinary data, and the rule scales the data, not the weights. With weights
    [1, 1e-300], predictions [1, 1.0000000001] and observations [1, 1],
    `RMSE` is 9.99994e-161, where the exact value is 1.00000008e-160.
  - A value too small to store as a float is 0.0 with no warning. `MSE` of the
    50 points above, both series multiplied by 2^s, is 0.0 at s = -537 and
    below (tested to -1000), because its true value is below 2^-1075.


## Performance

The metrics use NumPy array operations. If Bottleneck is installed, some sums,
means, and medians use it. Otherwise they use NumPy. The `speed` extra installs
Bottleneck.

