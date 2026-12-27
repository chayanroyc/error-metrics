[Home](../README.md) | [Usage](usage.md) | [Metrics](metrics.md) | [Ranking](ranking.md) | [Error sources](error-sources.md) | [Intervals](intervals.md) | [Weights](weights.md) | [Groups](groups.md) | [All pages](../README.md#documentation)

# Error sources (`error_sources`)

- [What it reports](#what-it-reports)
- [Example](#example)
- [How each component is computed](#how-each-component-is-computed)
- [Timing acceptance rule](#timing-acceptance-rule)
- [Choosing the arguments](#choosing-the-arguments)
- [Correlation of the leftover error (near)](#correlation-of-the-leftover-error-near)
- [Assumptions and limits](#assumptions-and-limits)
- [Validation](#validation)
- [References](#references)

## What it reports

`error_sources(predictions, observations, max_lag=None, time_step=None, n_blocks=5, n_boot=500, seed=None, block_length=None, near=None)` splits the mean squared error (MSE) of one prediction series against one observation series into five components that add up to it. Two pandas Series must have equal indexes (and two xarray DataArrays equal coordinates), or `ValueError` asks you to align them first, for example `pred = pred.reindex(obs.index)`. If only one input has an index, the values pair by position.

| Component (printout label and `components` key) | Meaning | Possible cause |
|---|---|---|
| `timing` | the predictions have the right shape but are early or late | transport or emission timing |
| `bias` | the predictions are on average too high or too low | missing source or sink, wrong baseline |
| `amplitude` | the slope of the predictions on the observations is not 1 (with slope 0.8, the predictions rise 0.8 units when the observations rise 1 unit) | over-smoothing, wrong sensitivity |
| `nonlinearity` | the predictions follow a curve, not a straight line, of the observations | saturation, thresholds |
| `scatter` | the spread of the predictions at the same observed value, after the components above are removed | noise, missing drivers, observation error |

The components are computed one after the other:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 600, "rankSpacing": 25}}}%%
flowchart TD
    mse(["Total error (MSE)"]) --> timing["<b>1. timing</b><br>Is the model early or late? If so, shift it into place."]
    timing --> bias["<b>2. bias</b><br>Is it too high or too low on average?"]
    bias --> amplitude["<b>3. amplitude</b><br>Are its ups and downs too large or too small?"]
    amplitude --> nonlinearity["<b>4. nonlinearity</b><br>Does it follow a curve instead of a straight line?"]
    nonlinearity --> scatter["<b>5. scatter</b><br>What is left, such as random noise"]
    scatter -.-> correlation(["Optional, with near: is the scatter correlated, for example in time or place?"])
    classDef step fill:#1f5f99,stroke:#1f5f99,color:#ffffff
    class timing,bias,amplitude,nonlinearity,scatter step
```

The five components always add up to the MSE. Timing comes first because a late model also looks too smooth. Bias and amplitude do not depend on each other's order. When predictions level off at a ceiling, the ceiling also lowers their mean and flattens the straight line, so part of the error counts as `bias` and `amplitude`. A note in the printout then says to read the three together.

`scatter_size` is the square root of the `scatter` component, in data units (a root mean square). The outlier indicator (`outliers`) is the RMSE divided by the MAE of the final residual. It is not a component of the sum. The function returns a report and is not a registered metric.

```python
from error_metrics import error_sources
result = error_sources(pred, obs, max_lag=6, time_step="1 h")
print(result)            # plain-language summary
result.components             # MSE components in squared data units
result.scatter_size      # square root of the scatter component, in data units
result.correlations, result.pair_correlation   # with near: see below
result.shares            # the components as fractions of the MSE (add up to 1)
result.lag, result.lag_label, result.lag_range, result.best_lag, result.lag_at_edge
result.bias, result.slope
result.lag_curve         # dict of arrays: lags, centred_mse, mse
result.notes             # choices made and data dropped
```

`time_step` only labels the lag. It is a positive number with a unit (`"1 h"`, `"30 min"`, `"0.5 d"`) or a bare number, which is labelled "time units". The lag is shown as steps times that number. If no timing step runs, `time_step` is ignored and a note says so. When `near["time"]` holds datetimes, `time_step` raises `ValueError`, because the datetimes already set the step. The lag is then shown in steps. When `near["time"]` holds numbers, the function cannot check the unit, so make sure that `time_step` matches them.

## Example

The example builds 60 days of hourly values with a daily cycle, similar to surface ozone in ppb, and a fake model with four known errors: it is 2 hours late, its daily range is 24 ppb instead of the observed 30 ppb, its mean is 2 ppb too low, and noise is added. The printout below shows that `error_sources` finds each one.

```python
import numpy as np
from error_metrics import error_sources

rng = np.random.default_rng(1)
t = np.arange(24 * 60)                                                     # 60 days of hourly steps
obs = 40 + 15 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 2, t.size)    # observations
pred = 6 + 0.8 * np.roll(obs, 2) + rng.normal(0, 2, t.size)              # 2 h late, range 24 not 30 ppb, mean 2 ppb low, noisy
result = error_sources(pred, obs, max_lag=6, time_step="1 h", seed=0)
print(result)
```

```text
Error sources: MSE 42.7 in squared data units, 1428 points

  timing:       model 2 h late (bootstrap range 2 h); removes 72% of the error
  bias:         -1.94 (model low); 9%
  amplitude:    slope 0.80; 11%
  nonlinearity: 0%
  scatter:      9%; typical size 1.96 in data units (root mean square)
  outliers:     RMSE/MAE 1.25 (normal noise gives 1.25): error sizes are spread like normal noise (indicator, not a component of the sum)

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
- `nonlinearity` is the component that a curve explains better than a straight line. The model is linear here, so the component is 0 percent. `scatter` is the spread that is left, and `scatter_size` is its root mean square, 1.96 ppb here. The noise added to the predictions has an SD of 2 ppb, and 9 percent of the MSE of 42.7 is 3.84, whose square root is 1.96.
- `outliers` compares the RMSE with the MAE of the error that is left. For normally distributed errors this ratio is 1.25. A larger ratio means that a few large errors dominate. This line is not a component of the sum.
- The first and last 6 points serve only as partners for the shifted series, so 1428 of the 1440 points remain.
- `Notes` prints the text of `result.notes`: the points used, the assumptions, and how the bootstrap range was built.

### Plot the components

`plot_error_sources(result, ax=None, color="slategray")` draws the shares of the MSE as bars and returns the matplotlib Axes. Without `ax` it makes its own figure. The code below draws the first two days of the series on the left and the bars on the right.

```python
import matplotlib.pyplot as plt
from error_metrics import plot_error_sources

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.5))
left.plot(obs[:48], label="observations")
left.plot(pred[:48], label="predictions")
left.set_xlabel("hour")
left.set_ylabel("synthetic ozone (ppb)")
left.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False)
plot_error_sources(result, ax=right)
fig.subplots_adjust(wspace=0.4)
fig.savefig("error_sources.png", transparent=True, bbox_inches="tight")
```

![Left: 48 hours of observations and predictions, with the predictions 2 hours late. Right: bars of the share of the MSE: timing 72%, bias 9%, amplitude 11%, nonlinearity 0%, scatter 9%](figures/error_sources_example.png)

The percentages are those of the printout. A word replaces the percentage in four cases:

- "not tested": no time shift was tested, because `max_lag` was not given or 0, the observations are constant, or the predictions equal the observations.
- "unclear": the best shift is at the edge of the search, or its bootstrap range includes 0. The split uses no shift, so a timing error stays in the other components.
- "not accepted": a best shift was found, but it does not lower the MSE or lowers the mean-removed MSE by less than 5 percent. The split uses no shift, and the notes of the result give the reason.
- "undefined": the component cannot be computed, for example the amplitude when the observations are constant.

The function never calls `plt.show()`. It needs matplotlib (`pip install "error-metrics[plot]"`) and raises `ImportError` without it.

## How each component is computed

O are the observations, P the predictions, N the number of points used, and L = `max_lag`. All components use the same point set W. W is the set of indices i in [L, n - L) where O[i] and every P[i + k], k in [-L, L], are finite. With `max_lag=None`, W is every pair of finite values. Variances divide by N. The code divides all values by the largest absolute value among them before it computes the components and scales the components back, so shares do not depend on the data scale.

1. **Timing.** For each shift k in [-L, L], the mean-removed MSE is the variance over W of P[i + k] - O[i]. A positive k means the model is late, so P[i + k] is compared with O[i]. The best shift k* has the smallest mean-removed MSE. The smaller |k| wins ties. Displacement = $`\mathrm{MSE}_0 - \mathrm{MSE}_{k^*}`$, where MSE is the plain (not mean-removed) MSE on W and the accepted shift replaces k* (see the acceptance rule below).
2. **Bias** = $`(\bar{P'} - \bar O)^2`$, with $`P'_i = P_{i + k^*}`$ and a bar for the mean over W. The signed value $`\bar{P'} - \bar O`$ is reported as `result.bias`.
3. **Amplitude** = $`(b - 1)^2 \, \mathrm{Var}(O)`$, where b is the slope of the least-squares line $`P' = a + b O`$.
4. **Linear residual** = $`\frac{1}{N} \sum_{i \in W} (P'_i - a - b O_i)^2`$. The identity $`\mathrm{MSE}_{k^*}`$ = bias + amplitude + linear residual holds exactly. Bias plus amplitude is the systematic MSE, and the linear residual is the unsystematic MSE, of `MSEsystematic`, computed on the shifted data.
5. **Nonlinearity.** The code fits an isotonic curve of P' on O. An isotonic curve never decreases as O rises. The pool-adjacent-violators algorithm fits it. Tied O values are merged, and the curve is constant beyond the training range. The straight line and the curve are scored by the same cross-validation over contiguous time blocks. Cross-validation fits on the other blocks and predicts the held-out block. Each block has at least 30 points, and the step is skipped below 2 blocks. Nonlinearity = max(0, CV_line - CV_curve), capped at the linear residual.
6. **Scatter** = linear residual - nonlinearity. `scatter_size` = sqrt(scatter), in data units.
7. **Shape note.** When nonlinearity is at least 5 percent of the MSE, the code takes the mean of (curve - line) in the low, middle and high third of the observed values. It turns these three numbers into a phrase such as "model is too high at low observed values and too low at high observed values (compared with a straight line)". A third counts when its absolute mean is at least 20 percent of the largest of the three.
8. **Outlier indicator.** The ratio is RMSE / MAE of the final residual after its mean is removed. The final residual is P' minus the isotonic curve fitted on all points. It is the linear residual when the curve step is skipped. Normal errors give sqrt(pi / 2) = 1.2533. The printout wording is "errors are more even in size than normal noise" below 1.15, "error sizes are spread like normal noise" up to 1.40, "somewhat heavy tails, some large errors" up to 1.60, and "a few large errors dominate" above that.

**A curve also shows up as bias and amplitude.** A ceiling lowers the mean of the predictions and flattens the straight line, so one cause gives three components. The split describes the error correctly, but it does not show that the cause is one. In the validation, the predictions equal the observations except for a ceiling:

| Highest values cut off | bias | amplitude | nonlinearity |
|---|---:|---:|---:|
| 10 percent | 6 percent | 22 percent | 71 percent |
| 25 percent | 16 percent | 40 percent | 44 percent |
| 40 percent | 27 percent | 48 percent | 24 percent |

A note says "read bias, amplitude and nonlinearity together" when the curve explains at least 10 percent of the linear residual and bias plus amplitude are at least 5 percent of the MSE. Both limits are choices of this library. The note does not change any component.

When the predictions equal the observations on W, every component is 0 and the printout says the outlier indicator is not computed.

## Timing acceptance rule

The split uses a non-zero lag only if all of the following hold.

- The best shift cuts the mean-removed MSE, relative to k = 0, by at least 5 percent.
- The 90 percent range of the best shift excludes 0. The range is the 5th to 95th percentile of the best shift over `n_boot` moving-block bootstrap resamples of W (Künsch 1989). A bootstrap draws new series from the data. The moving-block version draws blocks of `block_length` consecutive indices with replacement and keeps the pairs together. The code computes the per-index squared errors of the mean-centred series at each lag once. The default block length is min(max(2 * max_lag + 1, round(N^(1/3))), N // 2). For hourly data, `block_length=24` (whole days) gives wider ranges.
- k* is not at the edge of the search. The edge case is k* = +-L with a gain of at least 5 percent. The result then has `lag_at_edge=True`, `best_lag` holds k*, the printout says "the true lag may be larger, widen max_lag", and lag 0 is used.
- The accepted shift lowers the plain MSE. Otherwise lag 0 is used, so timing is never negative.

When the range includes 0, the printout says "can't tell if there is a timing shift (bootstrap range a to b ... includes 0)" and lag 0 is used. When the range excludes 0 but another rule rejects the shift, it says "best shift k steps was not accepted (see the notes)", and lag 0 is used. `n_boot=0` skips the bootstrap, and the 5 percent rule then decides alone. `seed` (an int or a `numpy.random.Generator`) makes the range reproducible. With `seed=None`, a borderline range can change between calls. `lag_sign_share` is the share of resamples whose best shift has the sign of k*. The memory for the lag search is about N * (2 * max_lag + 1) numbers.

## Choosing the arguments

- `max_lag`: set it to the largest shift that is physically plausible, in time steps. If the printout reports a lag at the search edge, increase it. Leave it out for data without a time order, such as flattened maps.
- `block_length`: the default depends on `max_lag` and N. For hourly data, `block_length=24` (whole days) gives wider ranges, so fewer shifts pass the rule.
- `n_boot`: 500 is the default. Use `n_boot=0` only when you accept a shift on the 5 percent rule alone.
- `n_blocks`: the number of time blocks for the curve step (an integer of at least 2). The code uses fewer blocks when each would have fewer than 30 points.
- `near`: give `"time"` (and `"place"` for records from several sites) when the rows are not one regular series, and `max_lag` is set. Add any item you suspect of carrying correlated error, such as temperature or instrument. Each added item adds time (see Run time).

## Correlation of the leftover error (`near`)

`near` is a mapping from a name to one value per point. With `near`, `error_sources` also asks whether the scatter is correlated between points that are close in time, in place, or in any other item you give. Without `"time"` in `near`, the components, the shares and the timing result do not change. With `near=None`, every number is the same as without the argument. Background: Solazzo et al. (2017) examine the autocorrelation of the error of ozone models, and Zambon and Alippi (2026) link points that are close in space and time.

### What `near` accepts

- Values: numbers, datetimes, labels (strings, objects, booleans, or any pandas Categorical, whatever its categories), or coordinates. Coordinates are an (n, d) array, a tuple of d arrays, or a mapping with exactly the keys `"lat"` and `"lon"` in degrees. Latitude and longitude give great-circle distances, computed through 3-D unit vectors.
- Names are free. Only `"time"` and `"place"` have a meaning beyond the correlation check (see "Time and place in the timing step"). `near["time"]` must be numbers or datetimes.
- `cftime` dates, which xarray uses for calendars such as `noleap` and `360_day`, are not accepted as `near["time"]` and raise `ValueError`. Convert them to numbers first, for example `near={"time": cftime.date2num(t, "hours since 2000-01-01")}`, where `t` is a NumPy array of the dates (`da["time"].values` in xarray). The conversion keeps the calendar of the dates. Under any other name, `cftime` dates count as labels, so nearby dates are not treated as close.
- Each item has one value per point. pandas and xarray values must have the index of the observations, as the predictions do, or `ValueError` asks you to align them.
- A point with a missing value (NaN, NaT, None, or a masked entry of a masked array) in any item leaves the correlation check only. A note gives the count. With `max_lag`, a missing time or place raises `ValueError`.
- An item with one distinct value is skipped, with a note.

### Result and printout

- `result.correlations` is None, or a read-only mapping from each usable item name to a read-only mapping with `r` (the correlation, NaN if there are too few points), `p` (the chance of a value as large, from sign flips), `n` (the number of query points with a neighbour), `detected` (p <= 0.05 and r > 0), `inseparable_from` (names of items that always go with this one) and `text` (one sentence).
- `result.pair_correlation` is None, or a read-only mapping with `r`, `p`, `n`, `items` (A, B) and `text`. It holds only the pair with the largest gain, and only if that pair is detected.
- The printout adds one line `near NAME:` for each item, and `near A within B:` for a detected pair. When anything is detected, a note says that these are correlations of the scatter, that they can overlap, and that they do not add up.

### Example

The example has 30 places with 96 hourly values each. The predictions are `6 + 0.8 * obs` plus noise, and the noise has two parts of equal variance. One part is independent (SD 2). The other part is an autocorrelated series at each place (coefficient 0.9 per hour, SD 2). The rows are shuffled. The call passes the time, the place (latitude and longitude), the air temperature and the instrument of every point, and tests shifts up to 3 hours.

```python
import numpy as np
from error_metrics import error_sources

rng = np.random.default_rng(1)
n_places, n_hours = 30, 96
n = n_places * n_hours
place = np.repeat(np.arange(n_places), n_hours)  # place number of each point
hour = np.tile(np.arange(n_hours), n_places)     # hour of each point

# Metadata: one position per place, one temperature and one instrument per point
place_lat = 33 + rng.uniform(0, 2, n_places)
place_lon = -112 + rng.uniform(0, 2, n_places)
lat, lon = place_lat[place], place_lon[place]
temperature = 25 + 8 * np.sin(2 * np.pi * hour / 24) + rng.normal(0, 2, n)
instrument = np.array(["A", "B", "C"])[rng.integers(0, 3, n)]

# Noise that persists from hour to hour at each place (coefficient 0.9, SD 1)
persistent = rng.normal(size=(n_places, n_hours))
for k in range(1, n_hours):
    persistent[:, k] = 0.9 * persistent[:, k - 1] + np.sqrt(1 - 0.9**2) * persistent[:, k]

observations = 40 + 12 * np.sin(2 * np.pi * (hour - 8) / 24) + rng.normal(0, 2, n)
predictions = 6 + 0.8 * observations + 2 * persistent.ravel() + rng.normal(0, 2, n)

order = rng.permutation(n)  # shuffle the rows
result = error_sources(
    predictions[order],
    observations[order],
    max_lag=3,
    time_step="1 h",
    seed=0,
    near={
        "time": hour[order],
        "place": {"lat": lat[order], "lon": lon[order]},
        "temperature": temperature[order],
        "instrument": instrument[order],
    },
)
print(result)
```

```text
Error sources: MSE 15.6 in squared data units, 2700 points

  timing:                 no shift found (tested up to 3 steps); 0%
  bias:                   -2.16 (model low); 30%
  amplitude:              slope 0.80; 18%
  nonlinearity:           0%
  scatter:                52%; typical size 2.84 in data units (root mean square)
  near time:              no correlation detected
  near place:             leftover error is correlated between points at the same place (r = 0.08)
  near temperature:       no correlation detected
  near instrument:        no correlation detected
  near time within place: leftover error is autocorrelated in time at each place (r = 0.46)
  outliers:               RMSE/MAE 1.24 (normal noise gives 1.25): error sizes are spread like normal noise (indicator, not a component of the sum)

Notes (4):
  1. The components are computed on the 2700 points that have a partner at every tested shift;
     the others are used only as shift partners.
  2. Observations are assumed much more accurate than the model, and equally spaced in time.
  3. Lag range: 5th to 95th percentile of the best shift over 500 moving-block bootstrap
     resamples (block length 7).
  4. These are correlations of the scatter; they can overlap and do not add up.
```

How to read it:

- The 2880 points reduce to 2700 on the common window of the shifts: each of the 30 places loses 3 hours at each end.
- `bias` and `amplitude` recover the built-in values. The model is 6 + 0.8 * obs and the observation mean is 40, so the mean prediction is 38 and the bias is -2 (printed -2.16). The slope is 0.80. `scatter_size` is 2.84. The two noise parts have variance 4 each, and sqrt(4 + 4) = 2.83.
- `near time within place` is the line to read. The leftover error is autocorrelated at each place, with r = 0.46. The built-in value is 0.9 times the autocorrelated share of the scatter variance (0.5), which is 0.45.
- `near place` shows a small single correlation, r = 0.08. The pair line, r = 0.46, is much larger than this single value. When a pair is large and its single items are small, read the pair.
- `near time`, `near temperature` and `near instrument` show no correlation detected. The time item gets no credit for the correlation at each place, and the temperature gets none for the persistence in time, because pairs that are close in the other items are left out.
- `no correlation detected` means p > 0.05 or r <= 0. It does not prove that the correlation is 0. In the validation, items with no true correlation were flagged in 0 to 10 percent of runs (see Validation).
- The last note repeats that the correlations of different items overlap and do not add up.

### How the correlation is computed

Let e be the final residual of the points that are checked, with its mean removed. The final residual is the one the outlier indicator uses: the predictions after the shift, minus the isotonic curve (or the straight line, if the curve step is skipped). Let v be the mean of $`e_i^2`$. A point with a missing value in `near` is removed before e is centred.

Each item A only supplies a distance between two points: the absolute difference for numbers and datetimes, the Euclidean distance for coordinate columns, the great-circle distance for latitude and longitude, and 0 or 1 for labels (same or different). Numbers and coordinates are first divided by their largest absolute value and then by one common scale, which does not change which points are nearest. Integers of any size (int64, uint64) and datetimes are first reduced by their smallest value in integer arithmetic. Two points have the same value only if their values are exactly equal.

1. **Nearest points.** For a query point i, N_A(i) is the set of eligible points nearest to i in A. Points within a relative 1e-5 of the smallest distance are tied (a distance of 0 ties only with 0), and all tied points count, at most K = min(32, n - 1). If more than K points are tied, K are drawn at random. A point is never its own neighbour.
2. **Correlation.**

   $`\displaystyle r(A) = 1 - \frac{1}{2v} \, \underset{i}{\mathrm{mean}} \left[ \underset{j \in N_A(i)}{\mathrm{mean}} (e_i - e_j)^2 \right]`$

   For independent errors, the expected value of $`(e_i - e_j)^2`$ is 2v, so r is 0. For equal neighbours, r is 1. The expression is half the mean squared difference between neighbours (the Delta test of Liitiainen, Corona and Lendasse 2007, Eq. 13), divided by v and subtracted from 1, as in Geary's c (Geary 1954). Written out, the same r is

   $`\displaystyle r = 1 - \frac{1}{2v} \, \underset{i}{\mathrm{mean}} \left[ e_i^2 + \underset{j}{\mathrm{mean}} \, e_j^2 \right] + \frac{1}{v} \, \underset{i}{\mathrm{mean}} \left[ e_i \, \underset{j}{\mathrm{mean}} \, e_j \right]`$

   The last term, S, is what the chance test below flips.
3. **Query points.** At most M = 2000 points, chosen at random, are compared with all points, in chunks, so the memory grows with n and not with n^2. A query point without an eligible neighbour does not count. An item needs at least 50 usable points and at least 25 query points with a neighbour. Otherwise its `r` is NaN and its text is "too few points to tell".
4. **Close in B.** The cut of B is the 10th percentile of the distance between random pairs of points (all pairs if n <= 632, else 200,000 random pairs). Two points are close in B if their distance is at most the cut. For a label, close means the same label.
5. **Pairs left out.** For item A, the pairs that are close in another item B are left out of N_A(i). Temperature then gets no credit for persistence in time, and time gets none for a place effect.
6. **Items that cannot be separated.** If at least half of the nearest points of A (without any exclusion, on 500 query points) are also close in B, B is not left out. B is listed in `inseparable_from` of A, and the text adds "; cannot be separated from B". The same holds when leaving out all items leaves fewer than half of the query points with a neighbour. The code then moves the item whose removal leaves most query points with a neighbour to `inseparable_from`, and repeats.
7. **Chance.** The statistic S is recomputed 199 times with the signs of e flipped, on the same neighbour pairs. (a) One sign per point. (b) For each item B that was left out, one sign per block of B, so that correlation inside a block of B stays. A block is one distinct value of B if B is a label or its values repeat (at most n / 3 distinct values). For a number or time whose values rarely repeat, the points are cut into equal-count blocks in order of value, and 20, 12 and 8 blocks are each tried. For coordinates whose values rarely repeat, the blocks are 5 × 5 cells of the ranks of the first two columns (latitude and longitude for `"lat"`/`"lon"`). A set with fewer than 8 blocks is skipped. p = (1 + number of flips with S at least the observed S) / 200, and the largest p over (a) and (b) is used. The item is detected if p <= 0.05 and r > 0. Flips of whole blocks are valid when the errors are independent between blocks and symmetric about zero (Winkler et al. 2014).
8. **Pair check.** For each ordered pair (A, B) with A different from B, the neighbours of i are the points nearest in A among the points that are close in B. They differ from i in A, except for a label A, where they are the points with the same label. Close in B means the same value if B is a label or its values repeat (at most n / 3 distinct values), and a distance of at most the cut of B otherwise. The gain of the pair is r(A within B) minus the larger of two numbers: the sum of the detected single r of A and B (0 for an item that is not detected), and the largest detected single r of any item. Only the pair with the largest gain is reported, and only if gain >= 0.10, r > 0 and p <= 0.05. Its p compares S with the largest S over all ordered pairs, in each of the 199 point-by-point flips, so that picking the best of several pairs is counted. A pair needs at least max(25, half of the query points) points with a neighbour.

All random draws of the check come after the draws of the lag bootstrap from the same generator, so `seed` gives the same result in both.

The text of a detected item reads "leftover error is autocorrelated in time (r = 0.45)" for time with values that rarely repeat, "correlated between points at the same time" for repeating times, "correlated between points at the same place" or "between neighbouring places" for place, "correlated between points with similar temperature" for a number, and "correlated between points with the same instrument" for a label. A pair is worded from the same phrases, for example "autocorrelated in time at each place".

### Time and place in the timing step

Without `near["time"]`, `max_lag` works as before: the rows must be in time order at equal steps. With `near["time"]` and `max_lag`, the code shifts by real time:

1. The points are sorted by (place, time). `near["place"]` splits the points into series only if the places repeat (at most n / 3 distinct places). Otherwise the time alone orders the series, as for an aircraft track.
2. The step is the most common positive time difference within a place (the median, if no difference repeats). A gap counts as m steps (m = 1, 2, ...) if it is within 1% of one step from m steps. Any other gap is a break. If fewer than half of the within-place gaps are whole steps, `ValueError` says that the times are not equally spaced and that `max_lag` cannot be used.
3. For a gap of m steps, the code inserts min(m - 1, `max_lag`) empty rows. At a break and at the start of each place, it inserts `max_lag` empty rows. A shift by k rows is then a shift by k steps, and never reaches across a break. The common window of the timing step applies unchanged: a point is on the window if it and its partners at every shift in [-L, L] are not empty and not NaN.
4. Two points with the same time at one place raise `ValueError`. Two points with the same time and no `near["place"]` (or places that do not repeat) also raise `ValueError`, which asks for `near["place"]`.
5. `max_lag` must be below the number of distinct times divided by 4, not below n / 4.
6. The lag bootstrap sums the squared errors of all places at each time, then draws moving blocks over the ordered distinct times of the window. The default block length uses the number of distinct window times T: min(max(2 * max_lag + 1, round(T^(1/3))), T // 2). With one place and no gap, the result equals the call without `near`.
7. With `near["time"]` (with or without `max_lag`), the cross-validation blocks of the curve step are contiguous in time over all places, so the row order does not matter.
8. When fewer than half of the valid points are on the common window, a note gives the number used and suggests a smaller `max_lag`.

## Assumptions and limits

- The time spacing is equal, and one constant lag applies over the window.
- The observations are much more accurate than the model. The code regresses the predictions on the observations, so observation noise flattens the slope and moves error from amplitude to the other components.
- The split is sequential (shift, bias, slope, curve). Each component is what remains after the earlier ones.
- The note on a curve can appear by chance in short series. With slope 0.6, autocorrelated noise of 0.5 SD and no curve, it appeared in 63 of 400 series with 62 points and in 35 of 400 with 104 points. It can also miss a mild ceiling in noisy data.
- At least 20 valid points are required, and `ValueError` is raised otherwise. The curve step needs at least 60. `max_lag` is an integer with 0 <= max_lag < n / 4. `max_lag=0` or `None` skips the timing step.
- Constant observations: the slope is undefined, so amplitude, nonlinearity and scatter are NaN, with a `MetricWarning`. Timing is not tested.
- The bootstrap range describes how well the sample pins down the best shift. It does not test whether the model is meant to reproduce the observations.
- The validation covers white noise on the predictions. Model noise that is smooth or periodic and unrelated to the observations is not covered.
- The correlation check (`near`) tests whether e is correlated between close points. It does not say what causes the correlation. An item that goes with another (listed in `inseparable_from`) cannot be separated from it.
- The chance test needs errors that are symmetric about zero and independent between the blocks that are flipped. Errors with a skewed distribution or with correlation between blocks can give a p-value that is too small or too large.
- Observation error ends in the scatter, so the check cannot tell it from model error.
- When the fitted curve passes through every point, the leftover error is zero and the check is skipped, with a note.
- Each item is tested at p <= 0.05. With several items, a false detection on at least one is likelier than 5 percent. In the validation, 5 of 66 items without a true cause were flagged in more than 5 percent of runs, and one in 10 percent.
- The check uses at most 2000 random query points. With `seed=None`, a borderline p-value can change between calls.
- Missing times shrink the common window of the timing step quickly: with 20 percent of the hours missing at random, 15 percent of the points remain at `max_lag=4`.
- The validation of `near` is on synthetic data only.

## Validation

`experiments/error_sources/` generates 60 days of hourly series (diurnal cycle, synoptic waves, AR(1) noise), injects known errors, and runs 20 seeds per case against fixed pass rules. 138 of 140 checks pass.

| Case | Result |
|---|---|
| lag 1, 2, 4 steps | lag recovered in 20 of 20 seeds; timing 100 percent |
| bias 0.25, 0.5, 1.0 SD; slope 0.6, 0.8, 1.2 | 100 percent in bias or amplitude |
| saturation at the 60th, 45th, 30th percentile (matched to the observed mean and SD) | nonlinearity 96, 92, 87 percent; amplitude 4, 8, 13 percent (limit 10 percent: exceeded at the 30th percentile, a failed check) |
| ceiling that cuts off the highest 10, 25, 40 percent (not rescaled) | shares in the table under [How each component is computed](#how-each-component-is-computed); note on the curve in 20 of 20 seeds each |
| the same ceilings plus white noise of 0.25 SD | note in 15, 20, 20 of 20 seeds (at least 19 needed: missed at 10 percent, a failed check) |
| slope 0.6 plus noise; bias 0.5 SD plus noise | no note in 20 of 20 seeds each |
| heavy-tailed errors; plain noise | random at least 99.8 percent; RMSE/MAE 1.63 and 1.25 |
| pairs: lag + bias, slope + saturation, spikes + noise | both components found; no other component above 10 percent |
| true lag 2 plus white noise, 0.25, 0.5, 1.0 SD | lag 2 in 20 of 20 seeds each |
| unrelated white noise; unrelated smooth series with the observations' diurnal cycle | non-zero lag accepted in 0 of 20 seeds each |
| diurnal cycle in a random phase (offset up to 12 h) | offsets under 8 steps: accepted lag within 1 step of the offset in 13 of 14 seeds; offsets of 8 steps or more: search-edge flag in 6 of 6 seeds |
| pure autocorrelated noise; noise growing with level | nonlinearity 0 percent |
| trend + lag; 100 points; lag flipping sign halfway | lag 2 in 20 of 20; lag 2 in 20 of 20; lag 0 in 20 of 20 |

Single-source cases contain no other error. The three sizes of noise and of heavy-tailed errors differ by a scale factor only. Observation error and unequal spacing are not tested. Missing hours are tested only for the timing step with `near`, in a table below.

Runtime: about 0.004 s for n = 1440, `max_lag=6` and `n_boot=500`.

### Validation of the correlation check

The validation uses synthetic data only. Real model errors, with their own structure, are not tested. The script is `experiments/error_sources/near.py`, and its results are in `experiments/error_sources/results/near_summary.json`. Each case builds a leftover error of unit variance plus a planted pattern of unit variance (so a true cause has r near 0.5), and draws the observations independently from N(10, 3^2). The predictions are 12 + 2.4 * 2.5 * tanh(u / 2.5) + e, with u = (obs - 10) / 3, so the call has to find the pattern through bias, amplitude and nonlinearity. Every case runs 100 times with `error_sources(..., near=...)`. The rows are shuffled.

The layouts are: 30 stations with 40 hourly values (positions in a 500 by 500 plane; temperature with a daily cycle; instrument per point, or per station); 200 sites with 8 values each; a series of 1200 points; a map of 1200 points with an altitude; a flight track with a time; a series with a slow drift (AR(1) coefficient 0.95 and 0.99) and an unrelated temperature (autoregressive, trending, daily cycle or seasonal); 1200 points with 12 site types.

| Planted pattern | Result in 100 runs per case |
|---|---|
| none (7 cases) | single item flagged in 0 to 8 percent of runs; a pair reported in 0 to 4 percent |
| one item is the cause: place, time, temperature, instrument, altitude, site type, or place and time that add (23 true causes) | the cause detected in 100 percent of runs, at r = 0.21 to 0.50 |
| a drift at each site (30 stations with 40 hours) and a region that moves in time (stations, 200 sites), and an instrument that responds differently to temperature | the right pair found in 100 percent of runs at r = 0.44 to 0.49 |
| a drift at each site, 200 sites with 8 times each | the right pair found in **27 percent** of runs |
| a slow drift in time (AR(1) 0.95 and 0.99), with an unrelated temperature | time detected in 100 percent of runs; the unrelated temperature flagged in 0 to 3 percent of runs at coefficient 0.95 and in 0 to 1 percent for an autoregressive or daily-cycle temperature at 0.99, but in 7 percent for a trending temperature and **10 percent** for a seasonal temperature at 0.99 |
| temperature as the cause, where time or place follows from it | temperature detected in 100 percent. Time is also detected in 56 percent (series) and 50 percent (flight), and place in 24 percent (map) and 36 percent (flight). These follow from the cause and are not counted as false detections. |

Among the 66 items that are not a cause, 61 were flagged in at most 5 percent of runs, and the worst case was 10 percent. In the 29 cases with no planted pair, a pair was reported in at most 4 percent of runs. When each station had one instrument, the place line said that it could not be separated from instrument in 100 percent of runs.

Timing by real time, 15 sites with 96 hourly values, a true delay of 0 or 2 steps, `max_lag=4`, 30 runs per case, rows shuffled. "Points kept" is the share of points on the common window.

| Case | Right lag without `near` | Right lag with `near` time and place | Points kept |
|---|---|---|---|
| delay 0, complete | 100% | 100% | 92% |
| delay 0, 5% of hours missing | 100% | 100% | 61% |
| delay 0, 20% missing | 100% | 100% | 15% |
| delay 0, one long gap per site | 100% | 100% | 77% |
| delay 0, separate days | 100% | 100% | 67% |
| delay 2, complete | 0% | 100% | 92% |
| delay 2, 5% missing | 0% | 100% | 60% |
| delay 2, 20% missing | 0% | 93% | 15% |
| delay 2, one long gap per site | 0% | 100% | 77% |
| delay 2, separate days | 0% | 100% | 67% |

Weak results:

- With only 8 times per site, the pair "time within place" for a drift at each site was found in 27 percent of runs. Place alone was detected in 100 percent of these runs, at r = 0.36.
- A seasonal temperature, unrelated to the error, was flagged in 10 percent of runs when the error drifts slowly (coefficient 0.99).
- Short records with slow drift are the weakest case. With an AR(1) coefficient of 0.99 (a decorrelation time of about 100 steps) and an unrelated temperature that rises steadily, the temperature was flagged in 16 percent of 200 runs (a separate test, not in `near.py`) at 400 points, 7 percent at 1200 points and 0.5 percent at 5000 points. At a coefficient of 0.97 it was 6, 0.5 and 0 percent. Treat a detected trending item with caution when the record is shorter than about 10 decorrelation times.
- With 20 percent of the hours missing at random, 15 percent of the points stay on the common window at `max_lag=4`. The right lag was still found in 93 percent of the delay-2 runs.
- The validation did not test observation error or errors that are not symmetric about zero.

### Run time

One process. The data have 100 places (an (n, 2) coordinate array) with n / 100 hourly times each, an AR(1) error (coefficient 0.9) at each place plus independent noise, and four items: place, time, temperature (normal) and instrument (3 labels). The `max_lag=4` column passes time and place only.

| n | four items | time and place with `max_lag=4` | no `near` |
|---|---|---|---|
| 10,000 | 3.0 s | 0.8 s | 0.02 s |
| 100,000 | 22.6 s | 7.2 s | 0.19 s |

The correlation check compares at most 2000 query points with all n points. Ten times the points took 7.5 times as long with four items (22.6 s against 3.0 s). Each row is one measurement on one machine.

## References

- Ebert and McBride (2000). Verification of precipitation in weather systems: determination of systematic errors. Journal of Hydrology 239:179-202, Sect. 2.3, Eq. 1-6. https://doi.org/10.1016/S0022-1694(00)00343-7 (the shift that minimises the squared error, then the displacement and volume components. Here the shift is in time, with the lag chosen on the mean-removed MSE.)
- Hoffman, Liu, Louis and Grassotti (1995). Distortion representation of forecast errors. Monthly Weather Review 123:2758-2770. https://doi.org/10.1175/1520-0493(1995)123<2758:DROFE>2.0.CO;2 (displacement, then amplitude, then residual).
- Willmott (1981). On the validation of models. Physical Geography 2(2):184-194. https://doi.org/10.1080/02723646.1981.10642213 (systematic and unsystematic MSE).
- Künsch (1989). The jackknife and the bootstrap for general stationary observations. Annals of Statistics 17(3):1217-1241. https://doi.org/10.1214/aos/1176347265 (moving block bootstrap).
- Liitiainen, Corona and Lendasse (2007). Nearest neighbor distributions and noise variance estimation. ESANN 2007 proceedings, Bruges, 25-27 April 2007, Eq. 13 (the Delta test: the mean of half the squared differences between each point and its nearest neighbour estimates the noise variance). Read.
- Geary (1954). The contiguity ratio and statistical mapping. The Incorporated Statistician 5(3), starting at p. 115. https://doi.org/10.2307/2986645 (the ratio of the mean squared difference between neighbours to the variance). The formula comes from a secondary source. The original was not read.
- Winkler, Ridgway, Webster, Smith and Nichols (2014). Permutation inference for the general linear model. NeuroImage 92:381-397. https://doi.org/10.1016/j.neuroimage.2014.01.060 (sign flips of whole blocks under independent, symmetric errors). Read through Winkler (2016), Widening the applicability of permutation inference, DPhil thesis, University of Oxford, chapter 2.
- Zambon and Alippi (2026). Assessment of spatio-temporal predictors in the presence of missing and heterogeneous data. Neurocomputing 675:132963. https://doi.org/10.1016/j.neucom.2026.132963 (arXiv 2302.01701; edges of space and time between points). Partly read.
- Solazzo, Hogrefe, Colette, Garcia-Vivanco and Galmarini (2017). Advanced error diagnostics of the CMAQ and Chimere modelling systems within the AQMEII3 model evaluation framework. Atmospheric Chemistry and Physics 17:10435-10465. https://doi.org/10.5194/acp-17-10435-2017 (autocorrelation of the error of ozone models). Read in part only.
- The nonlinearity step (a cross-validated isotonic curve against a straight line) and the outlier indicator are this library's own methods. They have no published source.
- The correlation check combines the sources above in this library's own way: the exclusion of pairs that are close in another item, the pair check, and the detection rule. The combination has no published source.
