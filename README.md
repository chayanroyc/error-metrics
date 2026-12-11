<div align="center">

# Error Metrics Library

Compute error metrics for predictions against observations through one Python API.

![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue)
![115 metrics](https://img.shields.io/badge/metrics-115-blue)
[![MIT License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

</div>

Error Metrics compares a series of predictions with a series of observations of the same length. It has 115 metrics as of now, and perhaps more to come 🙂. Each metric has an abbreviation, such as `MAE` or `KGE`, and a Python method on `ErrorMetrics`. The library also ranks several prediction series against each other and splits the error of one series into its sources.

- [Installation](#installation)
- [Quick start](#quick-start)
- [I want to know...](#i-want-to-know)
- [Common tasks](#common-tasks)
- [API patterns](#api-patterns)
- [Ranking candidates](#ranking-candidates)
- [Where does the error come from?](#where-does-the-error-come-from)
- [Metric families](#metric-families)
- [Complete metric reference](#complete-metric-reference)
- [Input validation and missing values](#input-validation-and-missing-values)
- [Performance](#performance)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license)

## Installation

Error Metrics needs Python 3.9 or newer. The install also adds NumPy and SciPy. To install from GitHub, run this command.

```bash
python -m pip install "git+https://github.com/chayanroyc/error-metrics.git"
```

The optional `speed` extra installs Bottleneck, which makes some sums and means faster.

```bash
python -m pip install "error-metrics[speed] @ git+https://github.com/chayanroyc/error-metrics.git"
```

To replace an installed copy with the latest version, run this command.

```bash
python -m pip install --upgrade --force-reinstall "git+https://github.com/chayanroyc/error-metrics.git"
```

**Upgrading from 0.1?** Some formulas, names and return values changed. See [Breaking changes](CHANGELOG.md#breaking-changes) in the CHANGELOG.

## Quick start

Create an `ErrorMetrics` object from the predictions and the observations. Then ask for metrics by their abbreviations.

```python
from error_metrics import ErrorMetrics

predictions = [1.2, 1.8, 3.2, 3.9, 5.1]
observations = [1.0, 2.0, 3.0, 4.0, 5.0]
metrics = ErrorMetrics(predictions, observations)

print(metrics.get_metrics(["MAE", "RMSE", "MBF"], round_factor=3))
```

```text
metric  value  perfect  meaning
MAE     0.160  0        Mean Absolute Error
RMSE    0.167  0        Root Mean Squared Error
MBF     1.013  1        Ratio of mean prediction to mean observation
```

`get_metrics` returns a `MetricResult`, a `dict` of plain Python floats (tuples of floats for tuple metrics) that prints as a table. The keys are the abbreviations. `perfect` is the value of a perfect forecast, and `none` means the metric has no fixed ideal. `round_factor=3` rounds each value to 3 decimals, and the table shows 3 decimals. Without it, the values are at full precision and the table shows 2 decimals. Use `result["MAE"]` or `dict(result)` to read the values. An unknown abbreviation raises `ValueError`, and the message lists the closest abbreviations.

<a id="choose-metrics"></a>
<a id="which-metric-should-i-use"></a>

## I want to know...

Find the question that matches your goal. Then check the third column against your data.

| I want to know... | Use | Check before you trust it |
| --- | --- | --- |
| Is my model too high or too low on average? | `MB`, `MBF`, `MFB` | Positive and negative errors cancel in a signed mean. For `MB`, a positive value means the predictions are higher. `MBF` is the ratio of the two means and needs positive means. `MFB` needs values of zero or more. |
| How large are the errors, in the units of the data? | `MAE`, `RMSE`, `MedAE`, `ME` | `RMSE` gives large errors more weight. `MedAE` is the median absolute error, so a few large errors do not change it. `ME` is the largest single absolute error. |
| How large are the errors compared with a reference, so that different variables or sites can be compared? | `MASE`, `NMAEp`, `iqRMSE`, `FAE` | Each divides the error by a reference value, and each reference must be nonzero. `MASE` divides by the mean absolute change between consecutive observations, which is the error of a forecast that repeats the previous observation, so it needs values in time order. `NMAEp` divides by the mean observation and uses `p=1` by default. `iqRMSE` divides by the interquartile range of the observations. `FAE` divides by the sum of each prediction and observation. |
| How large is the error in percent? | `MAPE`, `sMAPE`, `MPE` | `MAPE` and `MPE` divide by each observation, so the error becomes very large near zero. They drop each pair with an observation of 0 and add a warning. `sMAPE` divides by the mean of the absolute prediction and the absolute observation and is at most 200. It drops each pair where both values are 0. `MAAPE` (radians, 0 to pi/2) and `MFE` (a fraction, 0 to 2) stay bounded near zero, so they suit observations that can be 0. `MFE` needs values of zero or more. |
| Does the model follow the ups and downs of the observations? | `R`, `SpearmanR`, `KendallTau`, `LCCC`, `dCor`, `KGE` | `SpearmanR` and `KendallTau` use only ranks. `R` and `dCor` also change when the values are changed by a monotone transformation that keeps every rank, so in the [robustness test](docs/metric-robustness.md) only the two rank correlations measured pattern alone. A correlation does not measure the size of the error. A model with a large constant bias can still have a correlation of 1. `LCCC` also drops when the means or the spreads differ. `dCor` also detects relations that are not straight lines. `KGE` combines the correlation with the ratio of standard deviations and the ratio of means. A constant series makes `R`, `SpearmanR`, `KendallTau`, `dCor`, and `KGE` undefined. `LCCC` returns 0 for it. |
| How well does the model reproduce a hydrological or environmental series overall? | `NSE`, `KGE`, `KGE2012`, `KGEdp`, `WIA`, `LCE`, `DE` | These scores compare the errors with the variance, the mean, or the correlation of the series. A constant observation series makes `NSE`, `LCE`, `KGE`, `KGE2012`, and `KGEdp` undefined. A constant prediction series makes `KGE`, `KGE2012`, `KGEdp`, and `DE` undefined. `WIA` is defined for both. |
| Do predictions and observations have the same distribution of values? | `KLD`, `PHI`, `SUSE`, `AD` | `PHI`, `SUSE`, and `AD` compare the sets of values and ignore which prediction goes with which observation. `KLD` divides each series by the sum of its absolute values and compares them entry by entry, so the order of the values matters and both sums must be nonzero. `PHI` and `SUSE` depend on the number of histogram bins. |
| Are my maps similar? | `SPAEF`, `MSPAEF`, `WASPAEF`, `Esp` | Pass each map as an array. `ErrorMetrics` flattens it and drops pairs with a NaN, so the position of a cell is not used. None of these four metrics takes `point_weights`, so no cell weights (by area or by anything else) can be passed. `SPAEF` and `Esp` use the coefficient of variation, which is the standard deviation divided by the mean, so means near zero or of opposite sign make them unstable. `MSPAEF` needs a nonzero interquartile range of the observations. `SPAEF` depends on the number of histogram bins. For `WASPAEF`, 0 is best. For the other three, 1 is best. A constant map makes all four undefined. |
| Does the model get the direction of change or the time of peaks right? | `PCD`, `PeakTiming` | `PCD` counts only whether each step goes up or down, not by how much. `PeakTiming` measures only the time offset at observed peaks. Its defaults, a window of 3 steps and at least 100 steps between peaks, come from daily streamflow. Both need values in time order. |
| Do I catch the events above or below a threshold? | `EventScores`, `ClassScores`, `DiagRatios` | `threshold` is required. An event is a value at or above the threshold, or at or below it with `direction="below"`. `EventScores` returns the scores of forecast verification (nine scores), `ClassScores` returns the scores of classification (ten scores, such as `MCC`, `F1` and `BA`), and `DiagRatios` returns the two ratios that have no finite best value (`LR+`, `DOR`). A score is `NaN` when its denominator is zero, for example `POD` when the observations hold no event. `DOR` and `LR+` are `NaN` for a forecast without false alarms, also for a perfect forecast. |
| Is my quantile forecast good? | `PinballLoss` | `alpha` is required and must be strictly between 0 and 1. Lower is better. With `alpha=0.5`, the loss is `MAE / 2`. |
| Where does the error come from (timing, bias, amplitude)? | `error_sources`, `INE` | `error_sources` is a function. It splits the mean squared error of one series into five components. See [Where does the error come from?](#where-does-the-error-come-from). `INE` splits the error into an information error along the observed anomaly and a noise error at right angles to it. It is undefined when the observed anomaly is 0 or negligible. |
| Which of several models is best? | `rank` | `rank` is a function. It needs at least 2 candidates. See [Ranking candidates](#ranking-candidates). |

### Check your data first

| If your data has | Then |
| --- | --- |
| Zeros | Use `MAE` or `RMSE`. `MAPE` and `MPE` drop observations of 0 with a warning, `MBF` needs positive means, and `MAAPE` and `MFE` stay bounded. |
| Negative values | `MAE`, `RMSE`, and `MedAE` work as usual. `MFB` and `MFE` give `NaN` with a warning. |
| Outliers | Compare `MedAE` with `MAE`. `RMSE` gives large errors more weight on purpose. |
| Variables on different scales | Use `MASE`, `NMAEp`, or `iqRMSE`, and check that the reference value is nonzero. |
| Constant series, zero means, or values of zero or less | Read the requirements of each metric in the [complete metric reference](#complete-metric-reference). Ratio and efficiency metrics can be undefined for such data. |

### Start with a core set

`CORE_SET` holds eight metrics, one for each question:

| Question | Metric | Perfect value |
| --- | --- | --- |
| Bias | `MB` | 0 |
| Error size | `MAE` | 0 |
| Relative error size | `MRAE` | 0 |
| Spread | `SMAdecomposition[0]`, the slope of the standardized major axis line | 1 |
| Gain | `SBF`, the slope of the predictions regressed on the observations | 1 |
| Pattern | `KendallTau` | 1 |
| Distribution | `KSI` | 0 |
| Overall | `BM` | 1 |

A name in square brackets is one component of a tuple metric, counting from 0. `get_metrics` and `rank` both accept it. Seven of the eight return one number. Spread is the exception, because no single-number spread metric passed the test. A simulation study picked the set. It used synthetic data of several types, applied known damages, and kept for each question the metric that reacted to its own damage, ignored the others, and stayed defined. Two choices are not decided by the data. `KendallTau` and `SpearmanR` differ by about 4 seeds of 500 on the worst-case share, and `KSI` ties with `BDSdecomposition[2]`, so `KSI` is chosen because it can be called by name. Method, results and limits are in [docs/metric-robustness.md](docs/metric-robustness.md).

```python
from error_metrics import CORE_SET, ErrorMetrics

predictions = [1.2, 1.8, 3.2, 3.9, 5.1]
observations = [1.0, 2.0, 3.0, 4.0, 5.0]
print(ErrorMetrics(predictions, observations).get_metrics(list(CORE_SET), round_factor=3))
```

```text
metric               value  perfect  meaning
MB                   0.040  0        Mean Bias
MAE                  0.160  0        Mean Absolute Error
MRAE                 0.112  0        Mean absolute error relative to the spread of the observations
SMAdecomposition[0]  0.997  1        slope of the SMA line
SBF                  0.990  1        Slope of Best-Fit Line
KendallTau           1.000  1        Kendall's tau rank correlation coefficient
KSI                  5.353  0        Measure of distribution similarity
BM                   0.901  1        Berry & Mielke's agreement score
```

`MRAE` skips the one point where the observation equals the observation mean (3.0) and gives a `MetricWarning` that says so.

### Find metrics by their labels

The registry is the list of all metrics in the library. Each metric in it has labels. This section uses two of them, `aspect` and `coupling`.

- `aspect` is the part of the mismatch that the metric measures, such as `bias`, `accuracy`, `association`, or `timing`.
- `coupling` is how the metric matches predictions to observations. `paired_point` compares each prediction with its own observation. `paired_pattern` compares how the two series vary together, as a correlation does. `unpaired` compares the two series as distributions and ignores which value goes with which. `sequential` uses the time order.

`MetricRegistry.filter` takes any label or data requirement as a keyword and returns the matching abbreviations. `MetricRegistry.taxonomy` returns all labels of one metric. An unknown keyword or value raises `ValueError` and lists the allowed ones. [docs/metric-taxonomy.md](docs/metric-taxonomy.md) defines every label and lists metrics that compute the same thing.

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

`rank` scores every candidate on the metrics you list and returns one order. The three metrics below are a common choice. [Ranking candidates](#ranking-candidates) explains the printout.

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
113
0.874 0.426
```

### Put intervals around metric values

`get_metrics(..., ci=0.95)` adds a bootstrap interval to each value, and the values do not change. Pass `blocks=24` for hourly data with correlated neighbours, or one label per observation to draw whole groups such as days, stations or profiles. Intervals and their limits are in [docs/intervals.md](docs/intervals.md).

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

### Weight the pairs

`point_weights` gives each pair its own weight. Uses include the area of a grid cell, the inverse variance of a measurement with a known uncertainty, the length of a time step, and the share of a cluster of nearby stations. A pair with weight 0 is dropped like a NaN pair. Only the ratios of the weights matter, and equal weights give the unweighted values. 79 of the 115 metrics take weights. The other 36 raise `ValueError` when the weights are not all equal, and `all_metrics` skips them with one `MetricWarning`. Rules, formulas and the list of metrics are in [docs/weights.md](docs/weights.md).

The example below weights four grid values by `cos(latitude)`, one of these uses.

```python
import numpy as np
from error_metrics import ErrorMetrics

latitude = np.array([0.0, 30.0, 60.0, 80.0])
observations = np.array([10.0, 12.0, 8.0, 5.0])
predictions = np.array([11.0, 12.0, 6.0, 9.0])

metrics = ErrorMetrics(predictions, observations, point_weights=np.cos(np.radians(latitude)))
print(metrics.get_metrics(["MB", "MAE", "RMSE"], round_factor=3))
```

```text
metric  value  perfect  meaning
MB      0.273  0        Mean Bias
MAE     1.061  0        Mean Absolute Error
RMSE    1.508  0        Root Mean Squared Error
```

`rank(candidates, observations, metrics, point_weights=...)` scores every candidate with the same weights.

### Score each group, then summarise

`grouped_metrics(predictions, observations, metrics, groups, summary="mean")` scores every metric separately in each group of points, then combines the scores across the groups. A group can be a station, a day, a profile, or a row of a 2-D array. `groups` is one label per value or the string `"rows"`. The summary is `"mean"`, `"median"`, `("quantile", q)`, `"worst"`, `("share_within", tol)` or another rule from [docs/groups.md](docs/groups.md). That page also covers group weights, intervals (`ci=0.95` draws whole groups), `rank(..., groups=..., summary=...)` and the rules for each summary.

The example scores four stations with 48 hourly values each. The `"worst"` summary gives the station with the largest error, and `summarize("mean")` gives the mean over the stations from the same scores.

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
115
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

## Ranking candidates

`rank` scores several sets of predictions for the same observations and combines the scores into one order. Each set is a candidate. One metric can favor one candidate and another metric a different one, so `rank` uses all the metrics you choose. Pass `list(CORE_SET)` as a start. A metric that returns a tuple takes the position of one value in square brackets, counting from 0. For example, `"KGE[2]"` is the ratio of standard deviations. A bare `"KGEdp"` ranks by its first component, the overall score.

The example is a series of 120 values `y` (a smooth signal plus noise) and four candidates, each with one kind of error. `"biased"` has the right shape and values 20% too high. `"too smooth"` has the peaks flattened halfway to the mean. `"shifted"` has the right values, 4 points late. `"noisy"` is unbiased with random scatter. It ranks on `list(CORE_SET)`, with the data-resampling check on blocks of 10 points. The autocorrelation of `y` is 0.95 at a lag of 1 point, 0.58 at 4 points and 0.24 at 6 points, so neighbouring points are strongly correlated, and a block of 10 keeps them together.

```python
import numpy as np
from error_metrics import CORE_SET, rank

rng = np.random.default_rng(42)
n = 120
t = np.arange(n)
y = 10 + 3 * np.sin(2 * np.pi * t / 40) + 2 * np.sin(2 * np.pi * t / 17 + 1) + rng.normal(0, 0.5, n)

candidates = {
    "biased": 1.2 * y,                                # right shape, values 20% too high
    "too smooth": y.mean() + 0.5 * (y - y.mean()),    # peaks flattened halfway to the mean
    "shifted": y[np.clip(t - 4, 0, n - 1)],           # right values, 4 points late
    "noisy": y + rng.normal(0, 1.0, n),               # unbiased, random scatter
}
result = rank(candidates, y, list(CORE_SET), stability=True, blocks=10, seed=0)
print(result)
print()
print(result.rank_grid())
```

```text
Ranking of 4 candidates on 8 metrics (PROMETHEE II, higher is better)
Metrics: MB, MAE, MRAE, SMAdecomposition[0], SBF, KendallTau, KSI, BM

  #  candidate   score
  1  noisy       +1.50
  2  too smooth  +0.38
  3  shifted     -0.50
  4  biased      -1.38

Verdict: 'noisy' is best, unless some metrics matter much more than others ('too smooth' is first in 12% of the random weightings)

How robust is this?
  ✓ All 7 ranking methods pick 'noisy'
  ✓ Resampled data: 'noisy' first in 100% of 1000 resamples  (blocks of 10 points)
  ✓ Dropping any one metric: 'noisy' still first
  ✓ Dropping any one candidate: order of the others unchanged
  ~ Random metric weights: 'noisy' first in 85%, 'too smooth' 12%, 'shifted' 2%, 'biased' <1%  (1000 draws)
  · No candidate is dominated by another

candidate   MB  MAE  MRAE  SMAdecomposition[0]  SBF  KendallTau  KSI  BM  PROMETHEE II  mean rank  TOPSIS  TOPSIS (Kuo)  distance to perfect  SyI  VIKOR
noisy        2    1     2                    2    1           3    2   1             1          1       1             1                    1    1      1
too smooth   1    2     1                    4    4           1    3   2             2          2       3             3                    2    2      2
shifted      3    3     3                    1    3           4    1   4             3          3       2             2                    3    3      3
biased       4    4     4                    3    2           1    4   3             4          4       4             4                    4    4      4
```

To read the printout:

- The table lists the best candidate first. The default method, PROMETHEE II, scores each candidate by a net flow, and a higher score is better. For n candidates the score is n + 1 - 2 x (mean rank over the metrics), so `'noisy'`, with a mean rank of 1.75 over the 8 metrics, scores 4 + 1 - 2 x 1.75 = 1.50.
- Different metrics prefer different candidates. `'too smooth'` has the smallest `MB` and `MRAE`, and `'biased'` is last on `MB`, `MAE`, `MRAE` and `KSI`.
- `Verdict` is one sentence. Here `'noisy'` is best unless some metrics matter much more than others, because `'too smooth'` is first in 12 percent of the random weightings.
- `How robust is this?` appears with `stability=True`. ✓ means the check agrees with the first candidate, ~ means mixed, and · is information only. Here all 7 methods, the 1000 resamples (blocks of 10 contiguous points), dropping any one metric and dropping any one candidate agree. Only the random weights are mixed: `'noisy'` is first in 85 percent of them. The last · line says no candidate is dominated, that is, no candidate is beaten by another on every metric.
- The last table is `result.rank_grid()`: the rank on each metric and under each method, 1 is best. The methods agree on the winner and on last place. TOPSIS and TOPSIS (Kuo) put `'shifted'` second, and the other five methods put `'too smooth'` second. SPOTIS has no column because `MB`, `MAE`, `MRAE`, `SMAdecomposition[0]`, `SBF` and `KSI` have no fixed range.

`plot_ranks(result)` draws the grid as a figure and needs `pip install "error-metrics[plot]"`. The figure for this example is below. Darker cells have better ranks.

![Rank grid for the example above](docs/figures/rank_grid_example.png)

The resampling check has two arguments. `n_resamples` is the number of resamples (default 1000 with `stability=True`, 0 switches it off). `blocks` says how the pairs are resampled. With `blocks=None` single pairs are drawn with replacement, which suits independent samples. With an integer, as above, contiguous blocks of that many points are drawn (a moving-block bootstrap, Kunsch 1989). Use it when neighbouring points are correlated, as in a time series or a profile: drawing single points would treat 120 correlated points as 120 independent pieces of evidence and make the winner look firmer than it is. With an array of one label per observation, such as one label per profile, station or map tile, whole groups are drawn. The same drawn pairs score the observations and every candidate. Efron (1979) introduced the bootstrap. `docs/ranking.md` shows a comparison of the three modes and explains the output.

The `method` argument selects how the metric distances become one order. Every method works on the distance of each metric value from its perfect value, and lower distance is better.

| `method` | Score | Source |
| --- | --- | --- |
| `"promethee"` (default) | PROMETHEE II. For each pair of candidates, a weighted share of the metrics on which one is better. The score is the net outranking flow: how strongly a candidate beats the others minus how strongly the others beat it. Higher is better. With the default "usual" preference it gives the mean-rank order, and the net flow is n + 1 - 2 x (mean rank) for n candidates. `promethee_thresholds={metric: (q, p)}` makes a metric tolerate differences up to `q` and count differences of `p` or more as full preference. | Brans and Vincke (1985) |
| `"mean_rank"` | Weighted mean of the candidate's rank on each metric. Lower is better. Gap sizes are ignored. PROMETHEE II with the usual criterion gives exactly this order. | Borda count (Borda 1781); average ranks (Demšar 2006) |
| `"topsis"` | Closeness to the best candidate and distance from the worst, on normalized distances. Higher is better. | Hwang and Yoon (1981) |
| `"distance_to_perfect"` | Weighted L-p distance from the perfect point, with `p` set by the `p` argument (default 2). Lower is better. | Compromise programming: the weighted L-p distance to the ideal point, applied to the normalized distances (Yu 1973; Zeleny 1982) |
| `"syi"` | Synthesis index (SyI). Each metric's distances are scaled across the candidates from 0 (best) to 1 (worst), then averaged with the weights. Lower is better. The ranking index of Cheng et al. (2014), RI, is 1 - SyI for the same measures. | Chou et al. (2014), Eq. 18 |
| `"topsis_kuo"` | TOPSIS with a different ranking index. The same separations from the best and the worst candidate as `"topsis"`, combined as `w_plus` x (separation from the worst / sum over the candidates) - (1 - `w_plus`) x (separation from the best / sum over the candidates). Higher is better, from -1 to 1. `w_plus` defaults to 0.5, a convention, not a fitted value. | Kuo (2017), Eq. 4 |
| `"vikor"` | Compromise ranking. S is the weighted sum and R the largest weighted term of each candidate's scaled distances (as in SyI). Q = v x (S - S*) / (S- - S*) + (1 - v) x (R - R*) / (R- - R*), with `v` set by the `v` argument (default 0.5). Lower is better. S orders the candidates as SyI does. | Opricovic and Tzeng (2004), Eqs. 1-3 |
| `"spotis"` | Stable Preference Ordering Towards Ideal Solution. The score of a candidate is the weighted mean of `abs(value - perfect value) / (max - min)` over the metrics, with `max` and `min` the absolute bounds of the metric: every value it can take lies inside them. They are not acceptability limits. Lower is better. A score does not depend on the other candidates, so adding or removing a candidate cannot change the order of the others. Metrics with one fixed documented range (for example `KendallTau` and `BM` in [-1, 1]) take it automatically. Give the others in `spotis_bounds={metric: (min, max)}`. | Dezert et al. (2020), Eqs. 1-4 |

Every result carries the order under the seven methods that need nothing extra, and under SPOTIS when every metric has bounds, in `result.method_ranks` and in `result.rank_grid()`, whichever `method` you chose. A metric without bounds leaves SPOTIS out. A note says so only when you passed some `spotis_bounds` but not all. The methods can disagree, as in the example above, where they split on second place. VIKOR and PROMETHEE II also fill `result.method_details`: VIKOR gives S, R and Q and reports its two acceptance conditions as a note, and PROMETHEE II gives the outgoing, incoming and net flows. `rank_table` ranks metric values that you already have, in the form `{candidate: {metric: value}}`, and accepts the output of `get_metrics` with component names such as `"KGE[2]"`. Pass `weights="critic"` to weight the metrics by CRITIC objective weights computed from the data (Diakoulaki et al. 1995), instead of equal weights. Ranking over several folds, years, or sites is not available yet. [docs/ranking.md](docs/ranking.md) gives the formulas, the choice of method, weights, normalization, the handling of missing values, and more cautions.

## Where does the error come from?

`error_sources` splits the mean squared error (MSE) of one prediction series into five components that add up to the MSE. The components are timing, bias, amplitude, nonlinearity, and random. It also reports whether a few large errors dominate. To test for a time shift, give `max_lag`, the largest shift to test in time steps. For data without a time order, leave `max_lag` out.

The example builds 60 days of hourly values with a daily cycle, similar to surface ozone in ppb, and a fake model with four known errors: it is 2 hours late, its daily range is 24 ppb instead of the observed 30 ppb, its mean is 2 ppb too low, and random noise is added. The printout below shows that `error_sources` finds each one.

```python
import numpy as np
from error_metrics import error_sources

rng = np.random.default_rng(1)
t = np.arange(24 * 60)                                                     # 60 days of hourly steps
obs = 40 + 15 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 2, t.size)    # observations
pred = 6 + 0.8 * np.roll(obs, 2) + rng.normal(0, 2, t.size)              # 2 h late, range 24 not 30 ppb, mean 2 ppb low, noisy
print(error_sources(pred, obs, max_lag=6, time_step="1 h", seed=0))
```

```text
Error sources: MSE 42.7 in squared data units, 1428 points

  timing:       model 2 h late (bootstrap range 2 h); removes 72% of the error
  bias:         -1.94 (model low); 9%
  amplitude:    slope 0.80; 11%
  nonlinearity: 0%
  random:       9%
  outliers:     RMSE/MAE 1.25 (normal noise gives 1.25): errors look like ordinary noise (indicator, not a component of the sum)

Notes (3):
  1. The first and last 6 points are used only as shift partners; the components are computed on
     the other 1428.
  2. Observations are assumed much more accurate than the model, and equally spaced in time.
  3. Lag range: 5th to 95th percentile of the best shift over 500 moving-block bootstrap
     resamples (block length 13).
```

To read the printout, note that each component line ends with its share of the MSE. The shares are rounded to whole percent, so their sum can be 99 or 101 percent.

- `timing` gives the shift that fits best. Here the model is 2 hours late, and shifting it back by 2 hours removes 72 percent of the MSE. The bootstrap range shows how sure the shift is. If the range includes 0, the line says "can't tell if there is a timing shift", and the split uses no shift.
- `bias` is the mean prediction minus the mean observation, after the shift. Here the model is 1.94 ppb too low on average.
- `amplitude` is the slope of a straight line fitted to the predictions against the observations. A slope of 0.80 means that when the observations rise by 10 ppb, the predictions rise by 8 ppb.
- `nonlinearity` is the component that a curve explains better than a straight line. The model is linear here, so the component is 0 percent. `random` is the rest.
- `outliers` compares the RMSE with the MAE of the error that is left. For normally distributed errors this ratio is 1.25. A larger ratio means that a few large errors dominate. This line is not a component of the sum.
- The first and last 6 points serve only as partners for the shifted series, so 1428 of the 1440 points remain.
- `Notes` prints the text of `result.notes`: the points used, the assumptions, and how the bootstrap range was built.

`error_sources` assumes equal time steps and observations that are much more accurate than the model. The options `n_boot` (default 500), `block_length`, and `seed` control the bootstrap, and `n_boot=0` skips it. The timing, bias, and amplitude steps follow published methods. The nonlinearity step and the outlier line have no published method. They are defined here. [docs/error-sources.md](docs/error-sources.md) gives the formulas, the rule for accepting a shift, the sources, and the validation.

## Metric families

The table groups the 115 metrics by what they measure. A decomposition splits one total error, such as the MSE, into components that add up to it.

| Family | Relevant abbreviations |
| --- | --- |
| Core error | `MAE`, `MedAE`, `RMSE`, `ME`, `MAGE`, `RMSD`, `MAD`, `SD`, `RSE`, `CRMSE`, `MSLE`, `CRPS`, `PinballLoss`, `MSE`, `SSE`, `GMAE`, `GRMSE` |
| Normalized or relative error | `NMSE`, `RE`, `MASE`, `MNAE`, `RAE`, `FAE`, `RED`, `iqRMSE`, `NMAEp`, `U2`, `MRAE` |
| Bias | `MB`, `CRM`, `MNB`, `FB`, `MFB`, `MFE`, `GMB`, `MBD`, `MBF`, `NMBF`, `FBCH` |
| Correlation and agreement | `R`, `SpearmanR`, `KendallTau`, `LCCC`, `R2`, `CI`, `WIA`, `WIAr`, `RD`, `GTcriteria`, `Rm`, `BM`, `dCor`, `lambda` |
| Efficiency and environmental scores | `EV`, `EC`, `NSE`, `NNSE`, `VAF`, `KGE`, `KGE2012`, `KGEdp`, `DE`, `LME`, `LCEf`, `LCE`, `RNP`, `TSS`, `SS`, `RelSE`, `RRSE` |
| Distribution and statistics | `KSI`, `PHI`, `SUSE`, `AD`, `KLD`, `IQR`, `STD`, `Gini` |
| Percentage | `MAAPE`, `FAC2`, `MPE`, `MAPE`, `sMAPE`, `MSPE`, `RMSPE` |
| Trend and direction | `PCD`, `PeakTiming`, `SBF` |
| Spatial pattern | `MSPAEF`, `SPAEF`, `Esp`, `WASPAEF` |
| Binary events | `EventScores`, `ClassScores`, `DiagRatios` |
| Diagnostics and decompositions | `A10`, `A20`, `AIndex`, `U95`, `TS`, `OVER`, `CPI`, `FoM`, `MSDdecomposition`, `SMAdecomposition`, `BVdecomposition`, `BDSdecomposition`, `QuantileDecomposition`, `MAEdecomposition`, `MSEsystematic`, `KSdecomposition`, `NSEdecomposition`, `INE`, `MEAN`, `MEDIAN` |

## Complete metric reference

The table lists every metric in the registry, in registry order. "Method" is the method name on `ErrorMetrics`. "Range" is the set of possible values, and "Ideal" is the value for a perfect match. "Context-dependent" means that no single value applies. In the table, OLS is an ordinary least-squares straight-line fit, SD is the standard deviation, and CV is the coefficient of variation. The Lp-norm in the `NMAEp` row is `mean(abs(error) ** p) ** (1 / p)`. With `p=2` it is the RMSE, and with `p=1` it is the MAE.

<details>
<summary>Show the table of all 115 metrics</summary>

<!-- metric-reference:start -->
| Abbreviation | Metric | Method | Purpose | Range | Ideal |
| --- | --- | --- | --- | --- | --- |
| `MB` | Mean Bias | `mean_bias` | Mean Bias | Unbounded | `0` |
| `MAE` | Mean Absolute Error | `mean_absolute_error` | Mean Absolute Error | [0, ∞) | `0` |
| `MedAE` | Median Absolute Error | `median_absolute_error` | Median Absolute Error | [0, ∞) | `0` |
| `RMSE` | Root Mean Squared Error | `root_mean_squared_error` | Root Mean Squared Error | [0, ∞) | `0` |
| `R` | Correlation Coefficient | `correlation_coefficient` | Pearson correlation coefficient | [-1, 1] | `1` |
| `SpearmanR` | Spearman Rank Correlation | `spearman_r` | Spearman rank correlation coefficient | [-1, 1] | `1` |
| `KendallTau` | Kendall Tau Correlation | `kendall_tau` | Kendall's tau rank correlation coefficient | [-1, 1] | `1` |
| `LCCC` | Lin's Concordance Correlation | `lccc` | Measure of agreement | [-1, 1] | `1` |
| `EV` | Explained Variance | `ev` | Proportion of variance explained | (-∞, 1] | `1` |
| `NMSE` | Normalized Mean Square Error | `nmse` | Normalized mean square error | Context-dependent | `0` |
| `CRM` | Coefficient of Residual Mass | `coefficient_of_residual_mass` | Coefficient of Residual Mass | Unbounded | `0` |
| `RE` | Relative Error | `relative_error` | Relative Error | [0, ∞) | `0` |
| `EC` | Efficiency Coefficient | `efficiency_coefficient` | Efficiency Coefficient | (-∞, 1] | `1` |
| `MASE` | Mean Absolute Scaled Error | `mean_absolute_scaled_error` | Mean Absolute Scaled Error | [0, ∞) | `0` |
| `MAAPE` | Mean Arctangent Absolute Percentage Error | `mean_arctangent_absolute_percentage_error` | Bounded angular percentage error (radians) | [0, π/2] | `0` |
| `A10` | A10 Index | `a10_index` | A10 Index | [0, 1] | `1` |
| `CI` | Confidence Index | `confidence_index` | Confidence Index | [-1, 1] | `1` |
| `ME` | Max Error | `max_error` | Max Error | [0, ∞) | `0` |
| `R2` | Coefficient of Determination | `coefficient_of_determination` | R-squared | [0, 1] | `1` |
| `MNB` | Mean Normalized Bias | `mean_normalized_bias` | Mean Normalized Bias | Unbounded | `0` |
| `MNAE` | Mean Normalized Absolute Error | `mean_normalized_absolute_error` | Mean Normalized Absolute Error | [0, ∞) | `0` |
| `FB` | Fractional Bias | `fb` | Measure of relative bias | Unbounded | `0` |
| `FAE` | Fractional Absolute Error | `fae` | Measure of relative absolute error | Context-dependent | `0` |
| `MFB` | Mean Fractional Bias | `mean_fractional_bias` | Pointwise mean fractional bias; requires nonnegative paired inputs | [-2, 2] | `0` |
| `MFE` | Mean Fractional Error | `mean_fractional_error` | Pointwise mean fractional absolute error; requires nonnegative paired inputs | [0, 2] | `0` |
| `MAGE` | Mean Absolute Gross Error | `mean_absolute_gross_error` | Mean Absolute Gross Error | [0, ∞) | `0` |
| `GMB` | Geometric Mean Bias | `geometric_mean_bias` | Geometric Mean Bias | (0, ∞) | `1` |
| `FAC2` | Factor of Observations 2 | `factor_of_observations2` | Share of points with observation/prediction in [0.5, 2] | [0, 1] | `1` |
| `MBD` | Mean Bias Difference | `mean_bias_difference` | Mean Bias Difference | Unbounded | `0` |
| `RMSD` | Root Mean Square Difference | `root_mean_square_difference` | Root Mean Square Difference | Context-dependent | `0` |
| `MAD` | Mean Absolute Difference | `mean_absolute_difference` | Mean Absolute Difference | Context-dependent | `0` |
| `SD` | Standard Deviation of Residual | `standard_deviation_of_residual` | Standard Deviation of Residual | Context-dependent | `0` |
| `SBF` | Slope of Best-Fit Line | `slope_of_best_fit_line` | Slope of Best-Fit Line | Unbounded | `1` |
| `U95` | Uncertainty at 95% | `uncertainty_95` | Uncertainty at 95% | [0, ∞) | `0` |
| `TS` | t-Statistic | `t_statistic` | t-Statistic | [0, ∞) | `0` |
| `NSE` | Nash-Sutcliffe Efficiency | `nash_sutcliffe_efficiency` | Nash-Sutcliffe Efficiency | (-∞, 1] | `1` |
| `NNSE` | Normalized NSE | `normalized_nse` | Normalized Nash-Sutcliffe Efficiency | [0, 1] | `1` |
| `RAE` | Relative Absolute Error | `relative_absolute_error` | Relative Absolute Error | [0, ∞) | `0` |
| `VAF` | Variance Accounted For | `variance_accounted_for` | Variance Accounted For | (-∞, 100] | `100` |
| `RSE` | Residual Standard Error | `residual_standard_error` | Residual Standard Error | [0, ∞) | `0` |
| `KGE` | Kling-Gupta Efficiency | `kling_gupta_efficiency` | Kling-Gupta Efficiency (2009 version) | (-∞, 1] | `(1, 1, 1, 1)` |
| `KGE2012` | Modified Kling-Gupta Efficiency | `modified_kling_gupta_efficiency` | Kling-Gupta Efficiency (2012 version) | (-∞, 1] | `(1, 1, 1, 1)` |
| `KGEdp` | Kling-Gupta Efficiency Double Prime | `kling_gupta_efficiency_double_prime` | Kling-Gupta Efficiency (Tang et al. 2021) | (-∞, 1] | `(1, 1, 1, 0)` |
| `DE` | Diagnostic Efficiency | `diagnostic_efficiency` | Diagnostic Efficiency (Schwemmle et al. 2021) | [0, ∞) | `(0, 1, 0, 0)` |
| `LME` | Liu Model Efficiency | `liu_model_efficiency` | Liu Model Efficiency (Liu 2020) | (-∞, 1] | `(1, 1, 1, 1, 1)` |
| `LCEf` | Least-squares Combined Efficiency | `least_squares_combined_efficiency` | Least-squares Combined Efficiency (Lee & Choi 2022) | (-∞, 1] | `(1, 1, 1, 1, 1, 1)` |
| `WIA` | Willmott's Index of Agreement | `willmotts_index_of_agreement` | Willmott's Index of Agreement | [0, 1] | `1` |
| `WIAr` | Refined Index of Agreement | `refined_index_of_agreement` | Refined Index of Agreement (Willmott et al. 2012) | [-1, 1] | `1` |
| `LCE` | Legates Coefficient of Efficiency | `legates_coefficient_of_efficiency` | Legates Coefficient of Efficiency | (-∞, 1] | `1` |
| `KSI` | Kolmogorov-Smirnov Test Integral | `ksi` | Measure of distribution similarity | [0, ∞) | `0` |
| `PHI` | Percentage of Histogram Intersection | `phi` | Histogram-overlap distribution similarity; requires integer `n_bins >= 1` | [0, 1] | `1` |
| `SUSE` | Scaled and Unscaled Shannon Entropy Difference | `suse` | Entropy-based variability similarity; requires integer `n_bins >= 1` | [0, ∞) | `0` |
| `OVER` | OVER Statistic | `over_metric` | KSI area above the critical value | [0, ∞) | `0` |
| `IQR` | Interquartile Range | `IQR` | Measure of statistical dispersion | [0, ∞) | No fixed ideal |
| `STD` | Standard Deviation | `STD` | Measure of data spread | [0, ∞) | No fixed ideal |
| `MBF` | Mean Bias Factor | `mean_bias_factor` | Ratio of mean prediction to mean observation; requires strictly positive prediction and observation means | (0, ∞) | `1` |
| `NMBF` | Normalized Mean Bias Factor | `nmbf` | Measure of bias factor | (-∞, ∞) | `0` |
| `CPI` | Combined Performance Index | `cpi` | Overall performance measure | [0, ∞) | `0` |
| `RED` | Relative Euclidean Distance | `red` | Measure of relative distance | [0, ∞) | `0` |
| `FoM` | Figure of Merit | `figure_of_merit` | Measure of model performance | Context-dependent | `100` |
| `MSDdecomposition` | MSD Decomposition | `msd_decomposition` | Mean Square Deviation decomposition (Gauch, Hwang and Fick 2003) | Context-dependent | `(0, 0, 0, 0)` |
| `SS` | Skill Score vs Climatology | `skill_score_against_climatology` | Skill score against climatology | (-∞, 1] | `1` |
| `AD` | Anderson-Darling Distance | `anderson_darling_distance` | Two-sample Anderson-Darling rank statistic (Scholz and Stephens 1987) | [0, ∞) | `0` |
| `KLD` | Kullback-Leibler Divergence | `kullback_leibler_divergence` | Kullback-Leibler divergence | [0, ∞) | `0` |
| `MPE` | Mean Percentage Error | `mean_percentage_error` | Mean percentage error | Context-dependent | `0` |
| `MAPE` | Mean Absolute Percentage Error | `mean_absolute_percentage_error` | Mean absolute percentage error | [0, ∞) | `0` |
| `sMAPE` | Symmetric Mean Absolute Percentage Error | `symmetric_mean_absolute_percentage_error` | Symmetric mean absolute percentage error | [0, 200] | `0` |
| `CRPS` | Continuous Ranked Probability Score | `continuous_ranked_probability_score` | Continuous ranked probability score | [0, ∞) | `0` |
| `U2` | Theil's Inequality Coefficient | `theils_u2` | Theil's U2: error relative to a no-change forecast | [0, ∞) | `0` |
| `BM` | Berry-Mielke Index | `berry_mielke_score` | Berry & Mielke's agreement score: 0 is no better than a random pairing | [-1, 1] | `1` |
| `dCor` | Distance Correlation | `distance_correlation` | Distance correlation (Székely et al. 2007) | [0, 1] | `1` |
| `lambda` | Duveiller Agreement Coefficient | `duveiller_agreement_coefficient` | Symmetric agreement coefficient with the kappa correction (Duveiller et al. 2016) | [0, 1] | `1` |
| `iqRMSE` | Inter-Quartile RMSE | `interquartile_rmse` | Inter-Quartile Root Mean Squared Error | [0, ∞) | `0` |
| `SMAdecomposition` | SMA Decomposition | `sma_decomposition` | SMA regression and error decomposition (Correndo et al. 2021) | Context-dependent | `(1, 0, 0, 0, 0, 0, 0)` |
| `RNP` | Non-parametric KGE | `rnp` | Non-parametric Kling-Gupta efficiency | Context-dependent | `(1, 1, 1, 1)` |
| `TSS` | Taylor Skill Score | `taylor_skill_score` | Taylor skill score | Context-dependent | `1` |
| `MEAN` | Mean Values | `meann` | Mean values of observations and predictions | Context-dependent | No fixed ideal |
| `MEDIAN` | Median Values | `mediann` | Median values of observations and predictions | Context-dependent | No fixed ideal |
| `CRMSE` | Centered Root Mean Square | `centered_root_mean_square` | Centered root mean square error | [0, ∞) | `0` |
| `MSLE` | Mean Squared Logarithmic Error | `mean_squared_logarithmic_error` | Mean squared logarithmic error | [0, ∞) | `0` |
| `NMAEp` | Normalized Mean Absolute p-Error | `nmaep` | Lp-norm accuracy normalized by mean observation; requires finite `p > 0` and nonzero observation mean | [0, ∞) | `0` |
| `Gini` | Gini Coefficient | `gini_coefficient` | Gini coefficient for ranking evaluation | Context-dependent | No fixed ideal |
| `PCD` | Prediction of Change in Direction | `prediction_of_change_in_direction` | Prediction of Change in Direction | [0, 1] | `1` |
| `AIndex` | A-Index | `a_index` | Share of points with observation/prediction within 1 +/- tolerance (default 0.20, 0 < tolerance < 1) | [0, 1] | `1` |
| `A20` | A20 Index | `a20_index` | A20 Index | [0, 1] | `1` |
| `BVdecomposition` | Bias-Variance Decomposition | `bias_variance_decomposition` | MSE split into squared bias and error variance (Hodson et al. 2021); returns (MSE, Bias^2, Var(e)) | Each component [0, ∞) | `(0, 0, 0)` |
| `BDSdecomposition` | Bias-Distribution-Sequence Decomposition | `bias_distribution_sequence_decomposition` | MSE split into bias, distribution and sequence components (Hodson et al. 2021); returns (MSE, Bias^2, Distribution, Sequence) | Each component [0, ∞) | `(0, 0, 0, 0)` |
| `QuantileDecomposition` | Quantile Decomposition | `quantile_decomposition` | MSE split by observation quantile bins (Hodson et al. 2021); integer `n_bins >= 1`, default 4; returns (MSE, share_1, ..., share_k) | Each component [0, ∞) | All zeros (length `n_bins + 1`) |
| `MAEdecomposition` | MAE Decomposition | `mae_decomposition` | MAE shared among bias, proportionality and unsystematic components (Robeson and Willmott 2023); returns (MAE, MAE_b, MAE_p, MAE_u) | Each component [0, ∞) | `(0, 0, 0, 0)` |
| `MSEsystematic` | Systematic and Unsystematic MSE | `mse_systematic_unsystematic` | MSE split into systematic and unsystematic components from the OLS fit of predictions on observations (Willmott 1981); returns (MSE, MSE_s, MSE_u) | Each component [0, ∞) | `(0, 0, 0)` |
| `KSdecomposition` | Kobayashi-Salam MSD Decomposition | `kobayashi_salam_decomposition` | MSD split into squared bias, squared difference of standard deviations and lack of correlation, plus each share of the MSD (Kobayashi and Salam 2000); returns (MSD, SB, SDSD, LCS, SB/MSD, SDSD/MSD, LCS/MSD) | Components [0, ∞); shares [0, 1] | `(0, 0, 0, 0, 0, 0, 0)` |
| `NSEdecomposition` | Murphy NSE Decomposition | `nse_decomposition` | Skill score against the observation mean (NSE) as correlation strength minus conditional bias minus unconditional bias (Murphy 1988); returns (SS, A, B, C) | SS (-∞, 1]; A [0, 1]; B, C [0, ∞) | `(1, 1, 0, 0)` |
| `PeakTiming` | Peak Timing Error | `peak_timing` | Mean time offset between observed peaks and the highest prediction near each (Kratzert et al. 2021); integer `window >= 1` (default 3), integer `distance >= 1` (default 100), `prominence` None or >= 0; returns (mean abs offset, peaks used) | mean abs offset [0, window] | `0` and the peak count |
| `MSPAEF` | Modified Spatial Efficiency | `modified_spatial_efficiency` | One minus a distance built from correlation, IQR-scaled RMSE, IQR-scaled mean bias and a symmetric standard deviation ratio term, for maps passed flattened (Karpasitis et al. 2026, Eq. 7-9); returns (MSPAEF, r, NRMSE, G, D) | MSPAEF (-∞, 1]; r [-1, 1]; NRMSE, G, D [0, ∞) | `(1, 1, 0, 0, 0)` |
| `SPAEF` | Spatial Efficiency | `spatial_efficiency` | One minus a distance built from correlation, ratio of coefficients of variation and histogram overlap of z-scores on common bins (Demirel et al. 2018); `n_bins` None (int(round(sqrt(N)))) or integer >= 1; returns (SPAEF, correlation, CV ratio, histogram intersection) | SPAEF (-∞, 1]; correlation [-1, 1]; histogram intersection [0, 1] | `(1, 1, 1, 1)` |
| `Esp` | Spatial Pattern Efficiency | `spatial_pattern_efficiency` | One minus a distance built from Spearman correlation, ratio of coefficients of variation and the RMS difference of z-scores (Dembélé et al. 2020); returns (Esp, rs, CV ratio, z-score term) | Esp (-∞, 1]; rs [-1, 1] | `(1, 1, 1, 1)` |
| `WASPAEF` | Wasserstein Spatial Efficiency | `wasserstein_spatial_efficiency` | Distance built from correlation, SD ratio and a Wasserstein distance of the values centred and scaled to SD 1 plus the mean gap in observation SD units, for maps passed flattened (Gómez et al. 2024); lower is better; returns (WASPAEF, r, SD ratio, Wasserstein term) | WASPAEF [0, ∞); r [-1, 1] | `(0, 1, 1, 0)` |
| `INE` | Information and Noise Error | `information_noise` | Splits the forecast error into an information error along the observed anomaly and a noise error at right angles to it (Bonavita and Geer 2026). `climatology` is None, a number or an array, and is needed when `subtract_mean=False`. `subtract_mean` is True or False. `weights` is None (equal weights) or an array of non-negative point weights, such as cos(latitude), with the shape of the inputs or the same number of values flattened. Returns (total, IE, NE, FI, ACC, SDAF/SDAV), where FI is the forecast information, ACC is the anomaly correlation and SDAF/SDAV is the activity ratio | total, IE, NE [0, ∞); FI any real; ACC [-1, 1]; ratio [0, ∞) | `(0, 0, 0, 1, 1, 1)` |
| `EventScores` | Event Scores | `event_scores` | Scores of the 2x2 table of hits, false alarms, misses and correct negatives, where an event is a value at or above `threshold` in both series, or at or below it with `direction="below"`, and `inclusive=False` leaves out values equal to `threshold` (Hogan and Mason 2012; Peirce 1884; Gilbert 1884; Heidke 1926; Ferro and Stephenson 2011). `threshold` is required, `inclusive` is True or False and `direction` is `"above"` or `"below"`. `contingency_table(threshold, inclusive, direction="above")` returns the counts (a, b, c, d). `all_metrics()` skips it unless `params` has an `EventScores` entry with a threshold. Returns (FBI, POD, FAR, POFD, CSI, ETS, HSS, PSS, SEDI) | FBI [0, ∞); POD, FAR, POFD, CSI [0, 1]; ETS [-1/3, 1]; HSS, PSS, SEDI [-1, 1] | `(1, 1, 0, 0, 1, 1, 1, 1, 1)` |
| `ClassScores` | Classification Scores | `class_scores` | Scores of the same 2x2 table as `EventScores` with the names of classification, where an event is a value at or above `threshold` in both series, or at or below it with `direction="below"`, and `inclusive=False` leaves out values equal to `threshold` (Matthews 1975; van Rijsbergen 1979; Powers 2011; Brodersen et al. 2010; Naser and Alavi 2023, Table 2). `threshold` is required, `inclusive` is True or False and `direction` is `"above"` or `"below"`. ACA with weight 0.5 is `BA` and Hamming loss for one binary label is `1 - ACC`, so neither is a component. `all_metrics()` skips it unless `params` has a `ClassScores` entry with a threshold. Returns (TNR, NPV, FOR, LR-, ACC, F1, F2, MCC, MK, BA) | TNR, NPV, FOR, ACC, F1, F2, BA [0, 1]; LR- [0, ∞); MCC, MK [-1, 1] | `(1, 1, 0, 0, 1, 1, 1, 1, 1, 1)` |
| `DiagRatios` | Diagnostic Ratios | `diagnostic_ratios` | Positive likelihood ratio and diagnostic odds ratio of the same 2x2 table (Glas et al. 2003; Naser and Alavi 2023, Table 2). Both are infinite for a forecast without false alarms, so they are `NaN` with a `MetricWarning` there, also for a perfect forecast, and they have no best value. `threshold` is required, `inclusive` is True or False and `direction` is `"above"` or `"below"`. `all_metrics()` skips it unless `params` has a `DiagRatios` entry with a threshold. Returns (LR+, DOR) | [0, ∞) | No fixed ideal |
| `PinballLoss` | Pinball Loss | `pinball_loss` | Mean pinball (quantile) loss at quantile level `alpha`: under-prediction costs `alpha` per unit and over-prediction costs `1 - alpha` (Koenker and Bassett 1978; Gneiting and Raftery 2007; Gneiting 2011). `alpha` is required and is a finite number strictly between 0 and 1. `alpha = 0.5` gives `MAE / 2`. `all_metrics()` skips it unless `params` has a `PinballLoss` entry with `alpha` | [0, ∞) | `0` |
| `MSE` | Mean Squared Error | `mean_squared_error` | Mean of the squared errors | [0, ∞) | `0` |
| `SSE` | Sum of Squared Errors | `sum_of_squared_errors` | Sum of the squared errors | [0, ∞) | `0` |
| `RelSE` | Relative Squared Error | `relative_squared_error` | Squared error relative to predicting the observation mean (1 - NSE) | [0, ∞) | `0` |
| `RRSE` | Root Relative Squared Error | `root_relative_squared_error` | Square root of RelSE | [0, ∞) | `0` |
| `GMAE` | Geometric Mean Absolute Error | `geometric_mean_absolute_error` | Geometric mean of the absolute errors | [0, ∞) | `0` |
| `GRMSE` | Geometric Root Mean Squared Error | `geometric_root_mean_squared_error` | Same value as GMAE, written with squared errors | [0, ∞) | `0` |
| `MSPE` | Mean Square Percentage Error | `mean_square_percentage_error` | Mean of the squared percentage errors | [0, ∞) | `0` |
| `RMSPE` | Root Mean Square Percentage Error | `root_mean_square_percentage_error` | Square root of MSPE, in percent | [0, ∞) | `0` |
| `MRAE` | Mean Relative Absolute Error | `mean_relative_absolute_error` | Absolute error relative to the distance of each observation from the observation mean | [0, ∞) | `0` |
| `RD` | Relative Index of Agreement | `relative_index_of_agreement` | Willmott's index of agreement on relative deviations (Krause et al. 2005) | (-∞, 1] | `1` |
| `FBCH` | Fractional Bias of the Means | `fractional_bias_of_means` | Mean difference over the mean of the two means, positive for underprediction (Chang and Hanna 2004) | [-2, 2] for values of 0 or more | `0` |
| `GTcriteria` | Golbraikh-Tropsha Criteria | `golbraikh_tropsha_criteria` | Five statistics for external predictivity: R^2, the slopes k and k' through the origin, and R0^2 and R0'^2 (Golbraikh and Tropsha 2002). Compare them with the thresholds in the docstring. | Context-dependent | `(1, 1, 1, 1, 1)` |
| `Rm` | Modified Squared Correlation | `modified_squared_correlation` | Squared correlation reduced by its gap to the through-origin R0^2 (Roy and Roy 2008) | (-∞, 1] | `1` |
<!-- metric-reference:end -->

</details>

<details>
<summary>Formulas for MBF, MFB, MFE, NMAEp, PHI, and SUSE</summary>

### Bias metrics

- `MBF = mean(predictions) / mean(observations)`. Both means must be positive.
- `MFB = mean(2 * (predictions - observations) / (predictions + observations))`
  and `MFE = mean(2 * abs(predictions - observations) / (predictions + observations))`.
  Both need values of zero or more. A pair where both values are zero adds
  zero.

### Normalized error

- `NMAEp = mean(abs(predictions - observations) ** p) ** (1 / p) / abs(mean(observations))`.
  `p` must be finite and greater than 0, and the mean observation must be nonzero.
  With `p=2`, the numerator is the RMSE.

### Distribution similarity

- `PHI = sum(min(prediction histogram probability, observation histogram probability))`.
  `n_bins` must be an integer of 1 or more. Both histograms use the same bins.
  A value of 1 means identical histograms, and 0 means no overlap.
- `SUSE = max(abs(H(predictions; common bins) - H(observations; common bins)),
  abs(H(predictions; prediction bins) - H(observations; observation bins)))`.
  `n_bins` must be an integer of 1 or more. The common bins span both series.
  The separate bins come from each series alone. `H` is the Shannon entropy,
  with the natural logarithm, of the nonzero histogram probabilities.

</details>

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

## Performance

The metrics use NumPy array operations. If Bottleneck is installed, some sums,
means, and medians use it. Otherwise they use NumPy. The `speed` extra installs
Bottleneck.

## Contributing

To add a metric, run the tests, or send a pull request, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

To cite Error Metrics in research, use this entry.

```bibtex
@software{error_metrics_library,
  author = {Roychoudhury, Chayan},
  title = {Error Metrics Library},
  url = {https://github.com/chayanroyc/error-metrics}
}
```

## License

Error Metrics uses the [MIT License](LICENSE).
