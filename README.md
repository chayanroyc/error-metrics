<div align="center">

# Error Metrics Library

Compute error metrics for predictions against observations through one Python API.

![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue)
![119 metrics](https://img.shields.io/badge/metrics-119-blue)
[![MIT License](https://img.shields.io/badge/license-MIT-green)](https://github.com/chayanroyc/error-metrics/blob/main/LICENSE)

</div>

Error Metrics compares a series of predictions with a series of observations of the same length. It has 119 metrics. Each metric has an abbreviation, such as `MAE` or `KGE`, and a Python method on `ErrorMetrics`. The library also ranks several prediction series against each other and splits the error of one series into its sources.

- [Installation](#installation)
- [Quick start](#quick-start)
- [I want to know...](#i-want-to-know)
- [Common tasks](#common-tasks)
- [Documentation](#documentation)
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

**Upgrading from 0.1?** Some formulas, names and return values changed. See [Breaking changes](https://github.com/chayanroyc/error-metrics/blob/main/CHANGELOG.md#breaking-changes) in the CHANGELOG.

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

`get_metrics` returns a `MetricResult`, a `dict` of plain Python floats (tuples of floats for tuple metrics) that prints as a table. The keys are the abbreviations. `perfect` is the value of a perfect forecast, and `none` means the metric has no fixed ideal. `round_factor=3` rounds each value to 3 decimals, and the table shows 3 decimals. Without it, the values are at full precision and the table shows 2 decimals. Use `result["MAE"]` or `dict(result)` to read the values, and `result.to_csv("scores.csv")` to save the table to a CSV file. An unknown abbreviation raises `ValueError`, and the message lists the closest abbreviations.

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
| Does the model follow the ups and downs of the observations? | `R`, `SpearmanR`, `KendallTau`, `LCCC`, `dCor`, `KGE` | `SpearmanR` and `KendallTau` use only ranks. `R` and `dCor` also change when the values are changed by a monotone transformation that keeps every rank, so in the [robustness test](https://github.com/chayanroyc/error-metrics/blob/main/docs/metric-robustness.md) only the two rank correlations measured pattern alone. A correlation does not measure the size of the error. A model with a large constant bias can still have a correlation of 1. `LCCC` also drops when the means or the spreads differ. `dCor` also detects relations that are not straight lines. `KGE` combines the correlation with the ratio of standard deviations and the ratio of means. A constant series makes `R`, `SpearmanR`, `KendallTau`, `dCor`, and `KGE` undefined. `LCCC` returns 0 for it. |
| How well does the model reproduce a hydrological or environmental series overall? | `NSE`, `KGE`, `KGE2012`, `KGEdp`, `WIA`, `LCE`, `DE` | These scores compare the errors with the variance, the mean, or the correlation of the series. A constant observation series makes `NSE`, `LCE`, `KGE`, `KGE2012`, and `KGEdp` undefined. A constant prediction series makes `KGE`, `KGE2012`, `KGEdp`, and `DE` undefined. `WIA` is defined for both. |
| Do predictions and observations have the same distribution of values? | `KLD`, `PHI`, `SUSE`, `AD` | `PHI`, `SUSE`, and `AD` compare the sets of values and ignore which prediction goes with which observation. `KLD` divides each series by the sum of its absolute values and compares them entry by entry, so the order of the values matters and both sums must be nonzero. `PHI` and `SUSE` depend on the number of histogram bins. |
| Are my maps similar? | `SPAEF`, `MSPAEF`, `WASPAEF`, `Esp` | Pass each map as an array. `ErrorMetrics` flattens it and drops pairs with a NaN, so the position of a cell is not used. None of these four metrics takes `point_weights`, so no cell weights (by area or by anything else) can be passed. `SPAEF` and `Esp` use the coefficient of variation, which is the standard deviation divided by the mean, so means near zero or of opposite sign make them unstable. `MSPAEF` needs a nonzero interquartile range of the observations. `SPAEF` depends on the number of histogram bins. For `WASPAEF`, 0 is best. For the other three, 1 is best. A constant map makes all four undefined. |
| Does the model get the direction of change or the time of peaks right? | `PCD`, `PeakTiming` | `PCD` counts only whether each step goes up or down, not by how much. `PeakTiming` measures only the time offset at observed peaks. Its defaults, a window of 3 steps and at least 100 steps between peaks, come from daily streamflow. Both need values in time order. |
| Do I catch the events above or below a threshold? | `EventScores`, `ClassScores`, `DiagRatios` | `threshold` is required. An event is a value at or above the threshold, or at or below it with `direction="below"`. `EventScores` returns the scores of forecast verification (nine scores), `ClassScores` returns the scores of classification (ten scores, such as `MCC`, `F1` and `BA`), and `DiagRatios` returns the two ratios that have no finite best value (`LR+`, `DOR`). A score is `NaN` when its denominator is zero, for example `POD` when the observations hold no event. `DOR` and `LR+` are `NaN` for a forecast without false alarms, also for a perfect forecast. |
| Is my quantile forecast good? | `PinballLoss` | `alpha` is required and must be strictly between 0 and 1. Lower is better. With `alpha=0.5`, the loss is `MAE / 2`. |
| Where does the error come from (timing, bias, amplitude)? | `error_sources`, `INE` | `error_sources` is a function. It splits the mean squared error of one series into five components. See [Error sources](https://github.com/chayanroyc/error-metrics/blob/main/docs/error-sources.md). `INE` splits the error into an information error along the observed anomaly and a noise error at right angles to it. It is undefined when the observed anomaly is 0 or negligible. |
| Which of several models is best? | `rank` | `rank` is a function. It needs at least 2 candidates. See [Ranking candidates](https://github.com/chayanroyc/error-metrics/blob/main/docs/ranking.md). |

### Check your data first

| If your data has | Then |
| --- | --- |
| Zeros | Use `MAE` or `RMSE`. `MAPE` and `MPE` drop observations of 0 with a warning, `MBF` needs positive means, and `MAAPE` and `MFE` stay bounded. |
| Negative values | `MAE`, `RMSE`, and `MedAE` work as usual. `MFB` and `MFE` give `NaN` with a warning. |
| Outliers | Compare `MedAE` with `MAE`. `RMSE` gives large errors more weight on purpose. |
| Variables on different scales | Use `MASE`, `NMAEp`, or `iqRMSE`, and check that the reference value is nonzero. |
| Constant series, zero means, or values of zero or less | Read the requirements of each metric in the [complete metric reference](https://github.com/chayanroyc/error-metrics/blob/main/docs/metrics.md#complete-metric-reference). Ratio and efficiency metrics can be undefined for such data. |

### Start with a core set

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

A name in square brackets is one component of a tuple metric, counting from 0. `get_metrics` and `rank` both accept it. Pass `list(CORE_SET)` as the list of metrics. The [usage guide](https://github.com/chayanroyc/error-metrics/blob/main/docs/usage.md#start-with-a-core-set) has the example with its output and the way the set was chosen.

### Find metrics by their labels

The registry is the list of all metrics in the library. Each metric in it has labels, such as `aspect`, the part of the mismatch that the metric measures, and `coupling`, how the metric matches predictions to observations. `MetricRegistry.filter` takes any label as a keyword and returns the matching abbreviations.

```python
from error_metrics import MetricRegistry

print(MetricRegistry.filter(aspect="bias", requires_positive=False))
```

The [usage guide](https://github.com/chayanroyc/error-metrics/blob/main/docs/usage.md#find-metrics-by-their-labels) explains both labels. [docs/metric-taxonomy.md](https://github.com/chayanroyc/error-metrics/blob/main/docs/metric-taxonomy.md) defines every label.

## Common tasks

Each task below shows the shortest call. The linked page has the full recipe with data and output. The snippets assume `from error_metrics import ErrorMetrics` and `import numpy as np`. In them, `predictions` and `observations` are your own data, and `metrics` is `ErrorMetrics(predictions, observations)`. The 5 points of the quick start are too few for intervals and `error_sources`.

### Compare two models

```python
for predictions in (model_a, model_b):
    print(ErrorMetrics(predictions, observations).get_metrics(["MAE", "RMSE", "MB"], round_factor=3))
```

Build one `ErrorMetrics` object for each model against the same observations. The full recipe is [Compare two models](https://github.com/chayanroyc/error-metrics/blob/main/docs/usage.md#compare-two-models).

### Rank several models

```python
from error_metrics import plot_ranks, rank

result = rank({"model_a": model_a, "model_b": model_b, "model_c": model_c}, observations, ["KGEdp", "KendallTau", "RMSE"])
print(result)
plot_ranks(result)
```

`rank` scores every candidate on the metrics you list and returns one order. [Ranking candidates](https://github.com/chayanroyc/error-metrics/blob/main/docs/ranking.md) covers the methods, the stability checks, and the printout.

`plot_ranks` draws a heatmap of the ranks and needs matplotlib. Each row is a candidate, with the best one at the top. The columns on the left are the metrics, and the columns on the right are the ranking methods. Rank 1 is the best and the darkest. This heatmap is from the [ranking example](https://github.com/chayanroyc/error-metrics/blob/main/docs/ranking.md#example), which has four candidates and eight metrics.

![Heatmap of the rank of four candidates on eight metrics and under seven ranking methods](https://raw.githubusercontent.com/chayanroyc/error-metrics/main/docs/figures/rank_grid_example.png)

### Score a map

```python
metrics = ErrorMetrics(predicted_map, observed_map)
print(metrics.get_metrics(["SPAEF", "MSPAEF", "WASPAEF"], round_factor=3))
```

Pass each map as an array. `ErrorMetrics` flattens it. For `SPAEF` and `MSPAEF`, 1 is perfect. For `WASPAEF`, 0 is perfect. See [Score a map](https://github.com/chayanroyc/error-metrics/blob/main/docs/usage.md#score-a-map).

### Score events above or below a threshold

```python
print(metrics.get_metrics(["EventScores"], params={"EventScores": {"threshold": 5.0}}, round_factor=3))
```

`threshold` is required. An event is a value at or above it, or at or below it with `direction="below"`. `ClassScores` and `DiagRatios` take the same arguments. See [Score events above or below a threshold](https://github.com/chayanroyc/error-metrics/blob/main/docs/usage.md#score-events-above-or-below-a-threshold).

### Score a quantile forecast

```python
print(metrics.get_metrics(["PinballLoss"], params={"PinballLoss": {"alpha": 0.9}}, round_factor=3))
```

`alpha` is the quantile level of the forecast, strictly between 0 and 1. Lower is better. See [Score a quantile forecast](https://github.com/chayanroyc/error-metrics/blob/main/docs/usage.md#score-a-quantile-forecast).

### Compute all metrics at once

```python
results = metrics.all_metrics(params={"EventScores": {"threshold": 8.0}, "PinballLoss": {"alpha": 0.9}})
```

`all_metrics` skips `EventScores`, `ClassScores`, `DiagRatios`, and `PinballLoss` unless `params` gives their required argument. A metric that cannot be computed gives `NaN` and a `MetricWarning`. See [Compute all metrics at once](https://github.com/chayanroyc/error-metrics/blob/main/docs/usage.md#compute-all-metrics-at-once).

### Put intervals around metric values

```python
print(metrics.get_metrics(["MAE", "RMSE"], round_factor=2, ci=0.95, blocks=24))
```

`ci=0.95` adds a bootstrap interval to each value, and the values do not change. Pass `blocks=24` for hourly data with correlated neighbours, or one label per observation to draw whole groups such as days, stations, or profiles. See [Intervals for metric values](https://github.com/chayanroyc/error-metrics/blob/main/docs/intervals.md).

### Weight the pairs

```python
metrics = ErrorMetrics(predictions, observations, point_weights=np.cos(np.radians(latitude)))
```

`point_weights` gives each pair its own weight, such as the area of a grid cell. 80 of the 119 metrics take weights. The other 39 raise `ValueError` unless the weights are all equal. See [Weights for each pair](https://github.com/chayanroyc/error-metrics/blob/main/docs/weights.md).

### Score each group, then summarise

```python
import matplotlib.pyplot as plt
from error_metrics import grouped_metrics

result = grouped_metrics(predictions, observations, ["MAE", "RMSE"], station, summary="worst")
print(result)
plt.bar(result.group_labels, result.per_group["RMSE"])
plt.ylabel("RMSE")
```

`grouped_metrics` scores every metric separately in each group of points, such as a station, a day, or a profile, then combines the scores with `summary`. The summary is `"mean"`, `"median"`, `"worst"`, or another rule. See [Scores for each group](https://github.com/chayanroyc/error-metrics/blob/main/docs/groups.md).

`result.per_group` holds the score of every group, in the order of `result.group_labels`. The last two lines of the snippet plot these scores with matplotlib. This plot is from the [stations example](https://github.com/chayanroyc/error-metrics/blob/main/docs/groups.md#example-stations), where station D has the largest error.

![Bar plot of the RMSE of four stations](https://raw.githubusercontent.com/chayanroyc/error-metrics/main/docs/figures/grouped_station_rmse.png)

### Split the error into sources

```python
from error_metrics import error_sources

print(error_sources(predictions, observations, max_lag=6, time_step="1 h"))
```

`error_sources` splits the mean squared error (MSE) of one prediction series into five components that add up to the MSE. The components are timing, bias, amplitude, nonlinearity, and scatter. `max_lag` is the largest time shift to test, in time steps. With `near={"time": t, "place": p, ...}` it also checks whether the scatter is correlated between points that are close in time, place or other metadata. See [Error sources](https://github.com/chayanroyc/error-metrics/blob/main/docs/error-sources.md).

## Documentation

The pages in `docs/` go deeper than this page.

- [Usage guide](https://github.com/chayanroyc/error-metrics/blob/main/docs/usage.md): the core set, the label search, the full recipes, the ways to call a metric, the input rules for labelled data and missing values, and the speed notes.
- [Metric reference](https://github.com/chayanroyc/error-metrics/blob/main/docs/metrics.md): the metric families, the table of all 119 metrics, and the formulas for six of them.
- [Ranking candidates](https://github.com/chayanroyc/error-metrics/blob/main/docs/ranking.md): the `rank` function, its methods, the weights, the stability checks, and how to read the printout.
- [Error sources](https://github.com/chayanroyc/error-metrics/blob/main/docs/error-sources.md): the `error_sources` function, its formulas, the rule for accepting a time shift, the correlation check, and the validation.
- [Intervals for metric values](https://github.com/chayanroyc/error-metrics/blob/main/docs/intervals.md): bootstrap intervals from `get_metrics`, with blocks and groups.
- [Weights for each pair](https://github.com/chayanroyc/error-metrics/blob/main/docs/weights.md): `point_weights`, the rules, the formulas, and the metrics that take weights.
- [Scores for each group](https://github.com/chayanroyc/error-metrics/blob/main/docs/groups.md): `grouped_metrics`, its summaries, group weights, intervals, and ranking with groups.
- [How CORE_SET was chosen](https://github.com/chayanroyc/error-metrics/blob/main/docs/metric-robustness.md): the robustness test behind the core set.
- [Choosing a default metric set](https://github.com/chayanroyc/error-metrics/blob/main/docs/metric-selection.md): the earlier study of a default metric pair.
- [Metric taxonomy](https://github.com/chayanroyc/error-metrics/blob/main/docs/metric-taxonomy.md): the labels of every metric.
- [Spatial scores on synthetic maps](https://github.com/chayanroyc/error-metrics/blob/main/docs/spatial-behaviour.md): how `SPAEF`, `Esp`, `MSPAEF`, and `WASPAEF` respond to controlled map differences.
- [Metric Behavior Audit](https://github.com/chayanroyc/error-metrics/blob/main/docs/metric-audit.md) and [Metric Audit Findings](https://github.com/chayanroyc/error-metrics/blob/main/docs/metric-audit-findings.md): the generated audit of every metric.

## Contributing

To add a metric, run the tests, or send a pull request, see [CONTRIBUTING.md](https://github.com/chayanroyc/error-metrics/blob/main/CONTRIBUTING.md).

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

Error Metrics uses the [MIT License](https://github.com/chayanroyc/error-metrics/blob/main/LICENSE).
