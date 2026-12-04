<div align="center">

# Error Metrics Library

Compute error metrics for predictions against observations through one Python API.

![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue)
![100 metrics](https://img.shields.io/badge/metrics-100-blue)
[![MIT License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

</div>

Error Metrics compares a series of predictions with a series of observations of the same length. It has 100 metrics. Each metric has an abbreviation, such as `MAE` or `KGE`, and a Python method on `ErrorMetrics`. The library also ranks several prediction series against each other and splits the error of one series into its sources.

- [Installation](#installation)
- [Quick start](#quick-start)
- [Choose metrics](#choose-metrics)
- [Which metric should I use?](#which-metric-should-i-use)
- [API patterns](#api-patterns)
- [Ranking candidates](#ranking-candidates)
- [Where does the error come from?](#where-does-the-error-come-from)
- [Metric families](#metric-families)
- [Complete metric reference](#complete-metric-reference)
- [Input validation and missing values](#input-validation-and-missing-values)
- [Contributing](#contributing)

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

## Changes in 0.2.0 that break old code

- `MAAPE` now follows Kim and Kim (2016), `mean(arctan(abs(error/observation)))`, and returns radians. A zero observation with a nonzero error adds `pi/2` to the sum. A pair where both values are zero adds `0`. Earlier versions returned a different formula with no upper limit.
- Version 0.2.0 removes `NAE`. Use `FAE`, which has the same formula.

The full list is in [CHANGELOG.md](CHANGELOG.md).

## Quick start

Create an `ErrorMetrics` object from the predictions and the observations. Then ask for metrics by their abbreviations.

```python
from error_metrics import ErrorMetrics

predictions = [1.2, 1.8, 3.2, 3.9, 5.1]
observations = [1.0, 2.0, 3.0, 4.0, 5.0]
metrics = ErrorMetrics(predictions, observations)

print(metrics.get_metrics(["MAE", "RMSE", "MBF"]))
```

```text
{'MAE': 0.15999999999999998, 'RMSE': 0.16733200530681508, 'MBF': 1.0133333333333334}
```

`get_metrics` returns a dictionary of plain Python floats at full precision. The keys are the abbreviations. An unknown abbreviation raises `ValueError`, and the message lists the closest abbreviations.

## Choose metrics

**A default pair.** `CORE_SET = ("KGEdp", "KendallTau")` is a starting pair of metrics. The simulation study in [docs/metric-selection.md](docs/metric-selection.md) picked it. In that study, each predicted series was an observed series with known damage: an offset, a wrong amplitude, a time shift, added noise, outliers, or a changed distribution shape. From the two metric values, a statistical model estimated the size of each damage. On series with a mean of zero, the two metrics estimated the damage as well as all 143 metric outputs of the library used together. In both cases, the estimate explained 44 percent of the variance of the true damage size on average. The pair estimates offset, amplitude, and time shift. No set of metrics in the study estimated noise, outliers, or shape. `KGEdp` combines correlation, a ratio of standard deviations, and a bias term. `KendallTau` is a rank correlation, which compares only the order of the values. The study and its limits are in [docs/metric-selection.md](docs/metric-selection.md).

```python
from error_metrics import CORE_SET, ErrorMetrics, MetricRegistry

ErrorMetrics(predictions, observations).get_metrics(list(CORE_SET))

MetricRegistry.filter(aspect="bias", requires_positive=False)  # sorted abbreviations
MetricRegistry.filter(coupling="sequential")                   # ['MASE', 'PCD', 'PeakTiming', 'U2']
MetricRegistry.taxonomy("KendallTau")["coupling"]              # 'paired_pattern'
```

**Find metrics by their labels.** The registry is the list of all metrics in the library. Each metric in it has labels. This section uses two of them, `aspect` and `coupling`.

- `aspect` is the part of the mismatch that the metric measures, such as `bias`, `accuracy`, `association`, or `timing`.
- `coupling` is how the metric matches predictions to observations. `paired_point` compares each prediction with its own observation. `paired_pattern` compares how the two series vary together, as a correlation does. `unpaired` compares the two series as distributions and ignores which value goes with which. `sequential` uses the time order.

`MetricRegistry.filter` takes any label or data requirement as a keyword and returns the matching abbreviations. `MetricRegistry.taxonomy` returns all labels of one metric. An unknown keyword or value raises `ValueError` and lists the allowed ones. [docs/metric-taxonomy.md](docs/metric-taxonomy.md) defines every label and lists metrics that compute the same thing.

## Which metric should I use?

Each metric answers a different question. Find the row that matches your question. Then check the limits in the third column against your data.

| Question | Metrics | Limits |
| --- | --- | --- |
| How large is the error, in the units of the data? | `MAE`, `RMSE`, `MedAE` | `RMSE` gives large errors more weight. `MedAE` is the median absolute error, so a few large errors do not change it, and it does not show their size. |
| How large is the error compared with a reference, so that different variables or sites can be compared? | `MASE`, `NMAEp`, `iqRMSE`, `FAE` | Each divides the error by a reference value. `MASE` divides by the error of a forecast that repeats the previous observation. `NMAEp` divides by the mean observation. `iqRMSE` divides by the interquartile range of the observations. `FAE` divides by the sum of each prediction and observation. Each reference must be nonzero. |
| How large is the error in percent? | `MAPE`, `sMAPE`, `MAAPE`, `MPE` | Percent errors become very large near zero. `MAPE` and `MPE` divide by each observation. `sMAPE` divides by the sum of prediction and observation, which can also be zero. |
| Is the model too high or too low on average? | `MB`, `MBF`, `MFB`, `MFE` | Positive and negative errors cancel in a signed mean. `MBF` needs positive means. `MFB` and `MFE` need values of zero or more. |
| How well does the model reproduce a hydrological or environmental series? | `NSE`, `KGE`, `KGE2012`, `KGEdp`, `WIA`, `LCE`, `DE` | These scores divide by the variance or the mean of the observations, so a constant series makes them undefined. |
| Do the predictions rise and fall with the observations? | `R`, `SpearmanR`, `KendallTau`, `LCCC`, `dCor` | A correlation does not measure the size of the error. A model with a large constant bias can still have a correlation of 1. `LCCC` also drops when the means or the spreads differ. `dCor` also detects relations that are not straight lines. A constant series makes all of them undefined. |
| Do predictions and observations have the same distribution of values? | `KLD`, `PHI`, `SUSE`, `AD` | `PHI`, `SUSE`, and `AD` compare the sets of values and ignore which prediction goes with which observation. `KLD` divides each series by the sum of its absolute values and compares them entry by entry, so the order of the values matters and both sums must be nonzero. `PHI` and `SUSE` depend on the number of histogram bins. |
| Does a predicted map match an observed map? | `SPAEF`, `MSPAEF`, `Esp`, `WASPAEF` | Pass each map as a flat 1-D array. The metrics do not weight grid cells by area. `SPAEF` and `Esp` use the coefficient of variation, which is the standard deviation divided by the mean, so means near zero or of opposite sign make them unstable. `MSPAEF` needs a nonzero interquartile range of the observations. `SPAEF` depends on the number of histogram bins. For `WASPAEF`, 0 is best. For the other three, 1 is best. A constant map makes all four undefined. |
| Does the model get the direction of change or the time of peaks right? | `PCD`, `PeakTiming` | `PCD` counts only whether each step goes up or down, not by how much. `PeakTiming` measures only the time offset at observed peaks. Its defaults, a window of 3 steps and at least 100 steps between peaks, come from daily streamflow. Both need values in time order. |

### Check your data first

| If your data has | Then |
| --- | --- |
| Zeros | Use `MAE` or `RMSE`. Percent metrics divide by zero, and `MBF` needs positive means. |
| Negative values | `MAE`, `RMSE`, and `MedAE` work as usual. `MFB` and `MFE` reject negative values. |
| Outliers | Compare `MedAE` with `MAE`. `RMSE` gives large errors more weight on purpose. |
| Variables on different scales | Use `MASE`, `NMAEp`, or `iqRMSE`, and check that the reference value is nonzero. |
| Constant series, zero means, or values of zero or less | Read the requirements of each metric in the [complete metric reference](#complete-metric-reference). Ratio and efficiency metrics can be undefined for such data. |

## API patterns

The examples in this section use the `metrics` object from the quick start.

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
{'MAE': 0.16, 'RMSE': 0.167}
```

To pass options, use `params`, a dictionary of `{abbreviation: {keyword: value}}`. Each abbreviation in `params` must also be in the list of abbreviations. Each keyword must be an option of that metric.

```python
print(metrics.get_metrics(["MAE", "NMAEp", "PHI"], params={"NMAEp": {"p": 2.0}, "PHI": {"n_bins": 5}}))
```

```text
{'MAE': 0.15999999999999998, 'NMAEp': 0.055777335102271695, 'PHI': 0.8}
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
100
mean_absolute_error
```

### Metrics that return several values

Some metrics return a tuple, which is a fixed list of numbers. `RNP` is a version of KGE by Pool et al. (2018) that uses a rank correlation in place of the Pearson correlation and compares sorted values in place of standard deviations. It returns the overall score, then the Spearman rank correlation `r`, then `alpha`, then the mean ratio `beta`. `alpha` compares the two series sorted from lowest to highest, each divided by its sum. In hydrology, such a sorted series is a flow duration curve.

```python
print(metrics.get_metrics(["RNP"]))
```

```text
{'RNP': (0.9716666666666666, 0.9999999999999999, 0.975, 1.0133333333333334)}
```

`get_metrics` keeps the tuple as one value under the key `RNP`.

## Ranking candidates

Ranking helps you choose between several sets of predictions for the same observations. Each set is a candidate. For example, you fit a regression with three different sets of predictors and want to know which set predicts the test data best. One metric can favor one candidate, and another metric can favor a different candidate. `rank` scores every candidate on the metrics you choose and combines the scores into one order.

### How the scores are prepared

`rank` first turns each metric value into a distance from the perfect value of that metric. For `RMSE` the perfect value is 0, so an `RMSE` of 1.8 is a distance of 1.8. For `KendallTau` the perfect value is 1, so a value of 0.6 is a distance of 0.4. For a ratio whose perfect value is 1, such as `MBF`, the distance is the absolute value of the natural logarithm, so a ratio of 2 and a ratio of 0.5 are equally far from perfect. After this step, a smaller distance is better on every metric.

You choose the metrics. To start, use `CORE_SET`. Some metrics return a tuple. For those, add the position of one value in square brackets, counting from 0. For example, `"KGE[2]"` is the third value of `KGE`, the ratio of standard deviations.

### Which method should I use?

A method combines the distances on all metrics into one score per candidate. Set it with `method=`.

| `method` | What it does | Choose it when |
| --- | --- | --- |
| `"mean_rank"` (default) | Ranks the candidates on each metric (1 is best), then averages the ranks. | You want a result that uses only the order on each metric. One very bad candidate does not change how the others compare. |
| `"topsis"` | Finds the best and the worst value on each metric among the candidates. It then scores each candidate by how close it is to the best values and how far it is from the worst values, over all metrics together. The score is from 0 to 1, and a higher score is better. | The size of the differences matters to you, not only the order. |
| `"distance_to_perfect"` | Adds up how far each candidate is from a perfect score on all metrics. A lower score is better. | You want each candidate judged by its own distance from perfect scores. With `p=np.inf`, each candidate is judged by its single worst metric. The step that puts the metrics on a common scale, described below the table, still uses the other candidates. |

TOPSIS is short for "technique for order of preference by similarity to ideal solution" (Hwang and Yoon 1981).

`"topsis"` and `"distance_to_perfect"` add distances from different metrics, so they first put the metrics on a common scale. This step is called normalization. The default, `normalization="vector"`, divides each distance by the square root of the sum of squares of that metric's distances over all candidates. As a result, an `RMSE` in ppb and a correlation without units count equally. `"mean_rank"` does not need this step, because ranks have no units.

`p` sets how `"distance_to_perfect"` adds the normalized distances `d` with weights `w`. The score is `(sum of w * d^p)^(1/p)`.

- With `p=2`, the default, the score is a weighted straight-line distance to the perfect point.
- With `p=1`, the score is the weighted sum of the distances.
- With `p=np.inf`, the score is the largest weighted distance, so the worst metric decides.

By default all metrics have the same weight. To give a metric more weight, pass `weights={"RMSE": 2, "KGEdp": 1, "KendallTau": 1}`. `rank` scales the weights so that they add up to 1.

### Example

The example fits three regressions on the first 60 points and predicts the last 60 points. The first candidate uses predictor `x1`. The second uses `x1` and `x2`. The third uses all 12 predictors, and 9 of these have no relation to `y`.

```python
import numpy as np
from error_metrics import rank

rng = np.random.default_rng(42)
n, n_train = 120, 60
X = rng.normal(size=(n, 12))
y = 3 + 2 * X[:, 0] + X[:, 1] + 0.3 * X[:, 2] + rng.normal(0, 1.5, n)
train, test = slice(0, n_train), slice(n_train, n)

def predict(columns):  # least-squares fit on the training rows, predictions on the test rows
    A = np.c_[np.ones(n), X[:, columns]]
    coef = np.linalg.lstsq(A[train], y[train], rcond=None)[0]
    return A[test] @ coef

candidates = {"x1 only": predict([0]), "x1 and x2": predict([0, 1]), "all 12": predict(list(range(12)))}
result = rank(y[test], candidates, ["KGEdp", "KendallTau", "RMSE"], stability=True, seed=0)
print(result)
print(result.stability["weights"]["p_rank1"]["x1 and x2"])
```

```text
RankResult(method='mean_rank', score: lower is better)
  rank  candidate  score
     1  x1 and x2  1.33333
     2  all 12     1.66667
     3  x1 only    3
  metrics: KGEdp, KendallTau, RMSE
  clearly better or worse:      'x1 only' is dominated by 'x1 and x2' and 'all 12' (no better on any metric, worse on at least one)
  if metric importance varies:  'x1 and x2' wins 76% of the time, 'all 12' 24%, 'x1 only' never  (1000 random weightings)
  other ranking methods:        mean rank, TOPSIS and distance to perfect all pick 'x1 and x2'
  if one metric is left out:    leaving out KendallTau or RMSE (each on its own) makes 'x1 and x2' and 'all 12' tie
  if one candidate is left out: the order of the others does not change
  verdict:                      no clear winner between 'x1 and x2' and 'all 12'
  1 note(s): see .notes
0.764
```

### Read the printout

The table gives the order and the score of each candidate. With `"mean_rank"`, the score is the average rank. `'x1 and x2'` is second on `KGEdp` and first on `KendallTau` and `RMSE`, so its score is (2 + 1 + 1) / 3 = 1.33. The lines below the table come from checks of how firm the order is. Without `stability=True`, the printout has only the `clearly better or worse` line, the `verdict` line, and the notes count. The `verdict` then names a clear winner only if one candidate dominates all others, and otherwise says "not checked". `stability=True` adds the other checks.

- `clearly better or worse` lists the dominated candidates. A candidate is dominated when another candidate is no worse on every metric and better on at least one. With any positive weights, a dominated candidate cannot be first on its own. Here `'x1 only'` is dominated.
- `if metric importance varies` draws 1000 random sets of weights and counts how often each candidate is first. Every combination of weights has the same chance to be drawn. Here `'x1 and x2'` is first in 76 percent of the draws. The last line of the example reads the same share from `result.stability`, as 0.764.
- `other ranking methods` names the first candidate under each of the three methods. All three use the same distances, so their agreement is weak evidence.
- `if one metric is left out` repeats the ranking without each metric in turn. Here, without `KendallTau` or without `RMSE`, the two best candidates tie.
- `if one candidate is left out` repeats the ranking without each candidate in turn. It reports whether the order of the other candidates changes.
- `verdict` sums up the checks. A candidate is a clear winner if it dominates all others. It wins consistently if it is first under all three methods, first in every leave-one-metric-out run, and first in at least 90 percent of the weight draws. With exactly two metrics, the weight check is a sweep of one weight from 0 to 1 instead of random draws, and the candidate must be first over the whole sweep. The 90 percent limit is a fixed rule, not a statistical test.
- `note(s)` gives the number of remarks in `result.notes`. Here the one note says that mean rank ignores how far apart the candidates are.

The full numbers are in `result.stability` and `result.dominance`.

### Rank grid and figure

`result.rank_grid()` returns a table with one row per candidate, best first. It has one column per metric and one column per method. Each cell holds a rank, and 1 is best. Tied candidates share the lower rank. A metric column ranks the candidates on that metric alone, without weights. A method column ranks the candidates by that method, with the weights, normalization, and `p` of the result. The layout follows Figure 8 of Gómez et al. (2024).

```python
grid = result.rank_grid()
print(grid)                        # grid.candidates, grid.columns, grid.ranks (2-D integer array)
grid.to_csv("ranks.csv")           # or np.savetxt("ranks.csv", grid.ranks, fmt="%d", delimiter=",")

from error_metrics import plot_ranks   # needs matplotlib: pip install "error-metrics[plot]"
ax = plot_ranks(result)                # returns the matplotlib Axes. To save: ax.figure.savefig("ranks.png")
```

```text
candidate  KGEdp  KendallTau  RMSE  mean rank  TOPSIS  distance to perfect
x1 and x2      2           1     1          1       1                    1
all 12         1           2     2          2       2                    2
x1 only        3           3     3          3       3                    3
```

`plot_ranks` draws the same grid as a figure. Darker cells have better ranks.

![Rank grid for the example above](docs/figures/rank_grid_example.png)

In the grid, `'all 12'` is best on `KGEdp` and second on the other two metrics. All three methods put `'x1 and x2'` first.

`rank_table` ranks a dictionary of metric values that you already have, in the form `{candidate: {metric: value}}`. The order depends on the metrics, the weights, and the method, so check the printout before you act on a close result. Ranking over several folds, years, or sites is not available yet. [docs/ranking.md](docs/ranking.md) gives the formulas, the handling of missing values, and more cautions.

## Where does the error come from?

`error_sources` splits the mean squared error (MSE) of one prediction series into five parts that add up to the MSE. The parts are timing, bias, amplitude, non-linearity, and random. It also reports whether a few large errors dominate. To test for a time shift, give `max_lag`, the largest shift to test in time steps. For data without a time order, leave `max_lag` out.

The example builds 60 days of hourly values with a daily cycle, similar to surface ozone in ppb. The model is 2 hours late, varies 20 percent too little, and has random noise.

```python
import numpy as np
from error_metrics import error_sources

rng = np.random.default_rng(1)
t = np.arange(24 * 60)                                                     # 60 days of hourly steps
obs = 40 + 15 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 2, t.size)    # observations
pred = 6 + 0.8 * np.roll(obs, 2) + rng.normal(0, 2, t.size)              # 2 h late, too flat, noisy
print(error_sources(obs, pred, max_lag=6, time_step="1 h", seed=0))
```

```text
ErrorSourcesResult(MSE 42.7 in squared data units, 1428 points)
  timing:        model 2 h late (bootstrap range 2 h); removes 72% of the error
  bias:          -1.94 (model low); 9%
  amplitude:     slope 0.80 (model too flat, varies too little); 11%
  non-linearity: 0%
  random:        9%
  outliers:      RMSE/MAE 1.25 (normal noise gives 1.25): errors look like ordinary noise (indicator, not part of the sum)
  3 note(s): see .notes
```

### Read the printout

Each part line ends with its share of the MSE. The shares are rounded to whole percent, so their sum can be 99 or 101 percent.

- The first line gives the MSE, 42.7 ppb² here, and the number of points used. The series has 1440 points. The first 6 and the last 6 points serve only as partners for the shifted series, so 1428 points remain.
- `timing` gives the shift that fits best. Here the model is 2 hours late, and shifting it back by 2 hours removes 72 percent of the MSE. The bootstrap range shows how sure the shift is. A bootstrap builds new series of the same length from randomly drawn blocks of consecutive points, here 500 new series. `error_sources` finds the best shift again in each new series. The range is the 5th to the 95th percentile of these 500 shifts. Here the 5th and the 95th percentile are both 2 hours, so the range is the single value 2 h. If the range includes 0, the line says "can't tell if there is a timing shift", and the split uses no shift.
- `bias` is the mean prediction minus the mean observation, after the shift. Here the model is 1.94 ppb too low on average, which is 9 percent of the MSE.
- `amplitude` gives the slope of a straight line fitted to the predictions against the observations. A slope of 0.80 means that when the observations rise by 10 ppb, the predictions rise by 8 ppb. This part is 11 percent of the MSE.
- `non-linearity` is the part that a curve explains better than a straight line. The curve can only rise or stay level as the observations rise. Here the model is linear, so the part is 0 percent.
- `random` is the rest, 9 percent here.
- `outliers` compares the RMSE with the MAE of the error that is left. For normally distributed errors this ratio is 1.25. A larger ratio means that a few large errors dominate. This line is not part of the sum.
- `note(s)` gives the number of remarks in `result.notes`. They state which points `error_sources` used, what it assumes, and how it computed the bootstrap range.

`error_sources` uses a shift only if all of these conditions hold. The shift must reduce the MSE by at least 5 percent, with the mean of each series removed. Its bootstrap range must exclude 0. Its size must be smaller than `max_lag`. The shift must also reduce the MSE itself, without the means removed. If the best shift equals `max_lag` or `-max_lag`, the printout says so, and you can test again with a larger `max_lag`. The bootstrap has three options: `n_boot` (default 500) sets the number of new series, `block_length` sets the block size, and `seed` makes the result repeatable. With `n_boot=0`, `error_sources` skips the bootstrap and uses the 5 percent rule alone.

`error_sources` assumes equal time steps and observations that are much more accurate than the model. The timing, bias, and amplitude steps follow published methods. The non-linearity step and the outlier line have no published method. They are defined here. [docs/error-sources.md](docs/error-sources.md) gives the formulas, the sources, and the validation.

## Metric families

The table groups the 100 metrics by what they measure. A decomposition splits one total error, such as the MSE, into parts that add up to it.

| Family | Relevant abbreviations |
| --- | --- |
| Core error | `MAE`, `MedAE`, `RMSE`, `ME`, `MAGE`, `RMSD`, `MAD`, `SD`, `RSE`, `CRMSE`, `MSLE`, `CRPS`, `PinballLoss` |
| Normalized or relative error | `NMSE`, `RE`, `MASE`, `MNAE`, `RAE`, `FAE`, `RED`, `iqRMSE`, `NMAEp`, `U2` |
| Bias | `MB`, `CRM`, `MNB`, `FB`, `MFB`, `MFE`, `GMB`, `MBD`, `MBF`, `NMBF` |
| Correlation and agreement | `R`, `SpearmanR`, `KendallTau`, `LCCC`, `R2`, `CI`, `WIA`, `WIAr`, `BM`, `dCor`, `lambda` |
| Efficiency and environmental scores | `EV`, `EC`, `NSE`, `NNSE`, `VAF`, `KGE`, `KGE2012`, `KGEdp`, `DE`, `LME`, `LCEf`, `LCE`, `RNP`, `TSS`, `SS` |
| Distribution and statistics | `KSI`, `PHI`, `SUSE`, `AD`, `KLD`, `IQR`, `STD`, `Gini` |
| Percentage | `MAAPE`, `FAC2`, `MPE`, `MAPE`, `sMAPE` |
| Trend and direction | `PCD`, `PeakTiming`, `SBF` |
| Spatial pattern | `MSPAEF`, `SPAEF`, `Esp`, `WASPAEF` |
| Binary events | `EventScores` |
| Diagnostics and decompositions | `A10`, `A20`, `AIndex`, `U95`, `TS`, `OVER`, `CPI`, `FoM`, `MSDdecomposition`, `SMAdecomposition`, `BVdecomposition`, `BDSdecomposition`, `QuantileDecomposition`, `MAEdecomposition`, `MSEsystematic`, `KSdecomposition`, `NSEdecomposition`, `INE`, `MEAN`, `MEDIAN` |

## Complete metric reference

The table lists every metric in the registry, in registry order. "Method" is the method name on `ErrorMetrics`. "Range" is the set of possible values, and "Ideal" is the value for a perfect match. "Context-dependent" means that no single value applies. In the table, OLS is an ordinary least-squares straight-line fit, SD is the standard deviation, and CV is the coefficient of variation. The Lp-norm in the `NMAEp` row is `mean(abs(error) ** p) ** (1 / p)`. With `p=2` it is the RMSE, and with `p=1` it is the MAE.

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
| `BVdecomposition` | Bias-Variance Decomposition | `bias_variance_decomposition` | MSE split into squared bias and error variance (Hodson et al. 2021); returns (MSE, Bias^2, Var(e)) | Each part [0, ∞) | `(0, 0, 0)` |
| `BDSdecomposition` | Bias-Distribution-Sequence Decomposition | `bias_distribution_sequence_decomposition` | MSE split into bias, distribution and sequence parts (Hodson et al. 2021); returns (MSE, Bias^2, Distribution, Sequence) | Each part [0, ∞) | `(0, 0, 0, 0)` |
| `QuantileDecomposition` | Quantile Decomposition | `quantile_decomposition` | MSE split by observation quantile bins (Hodson et al. 2021); integer `n_bins >= 1`, default 4; returns (MSE, share_1, ..., share_k) | Each part [0, ∞) | All zeros (length `n_bins + 1`) |
| `MAEdecomposition` | MAE Decomposition | `mae_decomposition` | MAE shared among bias, proportionality and unsystematic parts (Robeson and Willmott 2023); returns (MAE, MAE_b, MAE_p, MAE_u) | Each part [0, ∞) | `(0, 0, 0, 0)` |
| `MSEsystematic` | Systematic and Unsystematic MSE | `mse_systematic_unsystematic` | MSE split into systematic and unsystematic parts from the OLS fit of predictions on observations (Willmott 1981); returns (MSE, MSE_s, MSE_u) | Each part [0, ∞) | `(0, 0, 0)` |
| `KSdecomposition` | Kobayashi-Salam MSD Decomposition | `kobayashi_salam_decomposition` | MSD split into squared bias, squared difference of standard deviations and lack of correlation, plus each share of the MSD (Kobayashi and Salam 2000); returns (MSD, SB, SDSD, LCS, SB/MSD, SDSD/MSD, LCS/MSD) | Parts [0, ∞); shares [0, 1] | `(0, 0, 0, 0, 0, 0, 0)` |
| `NSEdecomposition` | Murphy NSE Decomposition | `nse_decomposition` | Skill score against the observation mean (NSE) as correlation strength minus conditional bias minus unconditional bias (Murphy 1988); returns (SS, A, B, C) | SS (-∞, 1]; A [0, 1]; B, C [0, ∞) | `(1, 1, 0, 0)` |
| `PeakTiming` | Peak Timing Error | `peak_timing` | Mean time offset between observed peaks and the highest prediction near each (Kratzert et al. 2021); integer `window >= 1` (default 3), integer `distance >= 1` (default 100), `prominence` None or >= 0; returns (mean abs offset, mean offset, peaks used) | mean abs offset [0, window]; mean offset [-window, window] | `(0, 0)` and the peak count |
| `MSPAEF` | Modified Spatial Efficiency | `modified_spatial_efficiency` | One minus a distance built from correlation, IQR-scaled RMSE, IQR-scaled mean bias and a symmetric standard deviation ratio term, for maps passed flattened (Karpasitis et al. 2026, Eq. 7-9); returns (MSPAEF, r, NRMSE, G, D) | MSPAEF (-∞, 1]; r [-1, 1]; NRMSE, G, D [0, ∞) | `(1, 1, 0, 0, 0)` |
| `SPAEF` | Spatial Efficiency | `spatial_efficiency` | One minus a distance built from correlation, ratio of coefficients of variation and histogram overlap of z-scores on common bins (Demirel et al. 2018); `n_bins` None (int(round(sqrt(N)))) or integer >= 1; returns (SPAEF, correlation, CV ratio, histogram intersection) | SPAEF (-∞, 1]; correlation [-1, 1]; histogram intersection [0, 1] | `(1, 1, 1, 1)` |
| `Esp` | Spatial Pattern Efficiency | `spatial_pattern_efficiency` | One minus a distance built from Spearman correlation, ratio of coefficients of variation and the RMS difference of z-scores (Dembélé et al. 2020); returns (Esp, rs, CV ratio, z-score term) | Esp (-∞, 1]; rs [-1, 1] | `(1, 1, 1, 1)` |
| `WASPAEF` | Wasserstein Spatial Efficiency | `wasserstein_spatial_efficiency` | Distance built from correlation, SD ratio and a Wasserstein distance of the values centred and scaled to SD 1 plus the mean gap in observation SD units, for maps passed flattened (Gómez et al. 2024); lower is better; returns (WASPAEF, r, SD ratio, Wasserstein term) | WASPAEF [0, ∞); r [-1, 1] | `(0, 1, 1, 0)` |
| `INE` | Information and Noise Error | `information_noise` | Splits the forecast error into an information error along the observed anomaly and a noise error at right angles to it (Bonavita and Geer 2026). `climatology` is None, a number or an array, and is needed when `subtract_mean=False`. `subtract_mean` is True or False. `weights` is None (equal weights) or an array of non-negative point weights, such as cos(latitude), with the shape of the inputs or the same number of values flattened. Returns (total, IE, NE, FI, ACC, SDAF/SDAV), where FI is the forecast information, ACC is the anomaly correlation and SDAF/SDAV is the activity ratio | total, IE, NE [0, ∞); FI any real; ACC [-1, 1]; ratio [0, ∞) | `(0, 0, 0, 1, 1, 1)` |
| `EventScores` | Event Scores | `event_scores` | Scores of the 2x2 table of hits, false alarms, misses and correct negatives, where an event is a value at or above `threshold` (above it when `inclusive=False`) in both series (Hogan and Mason 2012; Peirce 1884; Gilbert 1884; Heidke 1926; Ferro and Stephenson 2011). `threshold` is required and `inclusive` is True or False. `contingency_table(threshold, inclusive)` returns the counts (a, b, c, d). `all_metrics()` skips it unless `params` has an `EventScores` entry with a threshold. Returns (FBI, POD, FAR, POFD, CSI, ETS, HSS, PSS, SEDI) | FBI [0, ∞); POD, FAR, POFD, CSI [0, 1]; ETS [-1/3, 1]; HSS, PSS, SEDI [-1, 1] | `(1, 1, 0, 0, 1, 1, 1, 1, 1)` |
| `PinballLoss` | Pinball Loss | `pinball_loss` | Mean pinball (quantile) loss at quantile level `alpha`: under-prediction costs `alpha` per unit and over-prediction costs `1 - alpha` (Koenker and Bassett 1978; Gneiting and Raftery 2007; Gneiting 2011). `alpha` is required and is a finite number strictly between 0 and 1. `alpha = 0.5` gives `MAE / 2`. `all_metrics()` skips it unless `params` has a `PinballLoss` entry with `alpha` | [0, ∞) | `0` |
<!-- metric-reference:end -->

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

## Input validation and missing values

`ErrorMetrics` converts both inputs to float arrays. The two inputs must have
the same shape. `ErrorMetrics` then flattens them to 1-D arrays and removes
each pair where either value is NaN or infinite. If no pair remains,
`ErrorMetrics` raises an error.

- Each metric has its own requirements. For example, `MBF` needs positive
  means, and `MFB` and `MFE` need values of zero or more.
- A zero denominator gives `NaN` or raises an error, depending on the metric.
  Constant series, zero means, percent metrics, and normalized metrics are the
  usual cases.
- `NaN` means that the metric cannot be computed for that data. It does not
  mean that the predictions are bad.
- Some methods check their options. For example, `PHI`, `SUSE`, and
  `QuantileDecomposition` need an integer `n_bins` of 1 or more, `NMAEp`
  needs a finite `p` greater than 0, and `PinballLoss` needs `alpha` strictly
  between 0 and 1.

## Performance

The metrics use NumPy array operations. If Bottleneck is installed, some sums,
means, and medians use it. Otherwise they use NumPy. The `speed` extra installs
Bottleneck.

## Development

To install the library for development, run the tests, and build it, run these
commands.

```bash
python -m pip install -e ".[dev]"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
python -m build
```

## Add a new metric

The example adds a scalar metric. The decorator `MetricRegistry.register` adds
the method to the registry with a name, an abbreviation, and a description. The
example is not part of the installed library.

```python
@MetricRegistry.register("Mean Signed Cubic Error", "MSCE", "Mean cubed residual")
def mean_signed_cubic_error(self) -> float:
    return float(np.nanmean((self.predictions - self.observations) ** 3))
```

Add one test for the value and one test for the registry entry.

```python
def test_mean_signed_cubic_error():
    metrics = ErrorMetrics([2.0, 4.0], [1.0, 2.0])

    assert metrics.mean_signed_cubic_error() == 4.5


def test_mean_signed_cubic_error_registry_mapping():
    metric = MetricRegistry.get_metric("MSCE")

    assert metric.name == "Mean Signed Cubic Error"
    assert metric.function.__name__ == "mean_signed_cubic_error"
    assert metric.description == "Mean cubed residual"
```

A metric that ships in the library goes into the matching family module
`error_metrics/_metrics/<family>.py`, as a method of its mixin class, with its
facts (`best=` and so on) on the `register` decorator. Then add its abbreviation
to `_ORDER` in `error_metrics/core.py` (the import fails without it), add its
record to the audit YAML, and run `python scripts/audit_metrics.py render --write`.

Before you open a pull request, do these steps.

- [ ] Add the method to a family mixin in `error_metrics/_metrics/`, and its abbreviation to `_ORDER`.
- [ ] Register a unique name, abbreviation, and description.
- [ ] Check the inputs, the denominators, and the options.
- [ ] Add tests for the value, for bad inputs, and for the registry entry.
- [ ] Run the full test suite and the build with the development commands.

## Contributing

Keep each pull request to one change. Add or update tests for any change in
behavior. Run the development commands. In the pull request, describe the
change and how you tested it.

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
