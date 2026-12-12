# Error sources (`error_sources`)

## What it reports

`error_sources(predictions, observations, max_lag=None, time_step=None, n_blocks=5, n_boot=500, seed=None, block_length=None)` splits the mean squared error (MSE) of one prediction series against one observation series into five components that add up to it. Two pandas Series must have equal indexes (and two xarray DataArrays equal coordinates), or `ValueError` asks you to align them first, for example `pred = pred.reindex(obs.index)`. If only one input has an index, the values pair by position.

| Component (printout label and `components` key) | Meaning | Possible cause |
|---|---|---|
| `timing` | the predictions have the right shape but are early or late | transport or emission timing |
| `bias` | the predictions are on average too high or too low | missing source or sink, wrong baseline |
| `amplitude` | the slope of the predictions on the observations is not 1 (with slope 0.8, the predictions rise 0.8 units when the observations rise 1 unit) | over-smoothing, wrong sensitivity |
| `nonlinearity` | the predictions follow a curve, not a straight line, of the observations | saturation, thresholds |
| `random` | the remainder | noise, missing drivers |

The outlier indicator (`outliers`) is the RMSE divided by the MAE of the final residual. It is not a component of the sum. The function returns a report and is not a registered metric.

```python
from error_metrics import error_sources
result = error_sources(pred, obs, max_lag=6, time_step="1 h")
print(result)            # plain-language summary
result.components             # MSE components in squared data units
result.shares            # the components as fractions of the MSE (add up to 1)
result.lag, result.lag_label, result.lag_range, result.best_lag, result.lag_at_edge
result.bias, result.slope
result.lag_curve         # dict of arrays: lags, centred_mse, mse
result.notes             # choices made and data dropped
```

`time_step` only labels the lag. It is a positive number with a unit (`"1 h"`, `"30 min"`, `"0.5 d"`) or a bare number, which is labelled "time units". The lag is shown as steps times that number. If no timing step runs, `time_step` is ignored and a note says so.

## Example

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

## How each component is computed

O are the observations, P the predictions, N the number of points used, and L = `max_lag`. All components use the same point set W. W is the set of indices i in [L, n - L) where O[i] and every P[i + k], k in [-L, L], are finite. With `max_lag=None`, W is every pair of finite values. Variances divide by N. The code divides all values by the largest absolute value among them before it computes the components and scales the components back, so shares do not depend on the data scale.

1. **Timing.** For each shift k in [-L, L], the mean-removed MSE is the variance over W of P[i + k] - O[i]. A positive k means the model is late, so P[i + k] is compared with O[i]. The best shift k* has the smallest mean-removed MSE. The smaller |k| wins ties. Displacement = MSE_0 - MSE_k*, where MSE is the plain (not mean-removed) MSE on W and the accepted shift replaces k* (see the acceptance rule below).
2. **Bias** = (mean P' - mean O)^2, with P' = P[i + k*]. The signed value mean P' - mean O is reported as `result.bias`.
3. **Amplitude** = (b - 1)^2 * Var(O), where b is the slope of the least-squares line P' = a + b * O.
4. **Linear residual** = mean((P' - a - b * O)^2). The identity MSE_k* = bias + amplitude + linear residual holds exactly. Bias plus amplitude is the systematic MSE, and the linear residual is the unsystematic MSE, of `MSEsystematic`, computed on the shifted data.
5. **Nonlinearity.** The code fits an isotonic curve of P' on O. An isotonic curve never decreases as O rises. The pool-adjacent-violators algorithm fits it. Tied O values are merged, and the curve is constant beyond the training range. The straight line and the curve are scored by the same cross-validation over contiguous time blocks. Cross-validation fits on the other blocks and predicts the held-out block. Each block has at least 30 points, and the step is skipped below 2 blocks. Nonlinearity = max(0, CV_line - CV_curve), capped at the linear residual.
6. **Random** = linear residual - nonlinearity.
7. **Shape note.** When nonlinearity is at least 5 percent of the MSE, the code takes the mean of (curve - line) in the low, middle and high third of the observed values. It turns these three numbers into a phrase such as "model is too high at low observed values and too low at high observed values (compared with a straight line)". A third counts when its absolute mean is at least 20 percent of the largest of the three.
8. **Outlier indicator.** The ratio is RMSE / MAE of the final residual after its mean is removed. The final residual is P' minus the isotonic curve fitted on all points. It is the linear residual when the curve step is skipped. Normal errors give sqrt(pi / 2) = 1.2533. The printout wording is "errors are more even in size than normal noise" below 1.15, "errors look like ordinary noise" up to 1.40, "somewhat heavy tails, some large errors" up to 1.60, and "a few large errors dominate" above that.

The straight-line step comes before the curve step. When predictions level off at a ceiling, some of their error therefore goes to amplitude. In the validation, a series capped at the 30th percentile of the observations split 87 percent nonlinearity and 13 percent amplitude.

When the predictions equal the observations on W, every component is 0 and the printout says the outlier indicator is not computed.

## Timing acceptance rule

The split uses a non-zero lag only if all of the following hold.

- The best shift cuts the mean-removed MSE, relative to k = 0, by at least 5 percent.
- The 90 percent range of the best shift excludes 0. The range is the 5th to 95th percentile of the best shift over `n_boot` moving-block bootstrap resamples of W (Künsch 1989). A bootstrap draws new series from the data. The moving-block version draws blocks of `block_length` consecutive indices with replacement and keeps the pairs together. The code computes the per-index squared errors of the mean-centred series at each lag once. The default block length is min(max(2 * max_lag + 1, round(N^(1/3))), N // 2). For hourly data, `block_length=24` (whole days) gives wider ranges.
- k* is not at the edge of the search. The edge case is k* = +-L with a gain of at least 5 percent. The result then has `lag_at_edge=True`, `best_lag` holds k*, the printout says "the true lag may be larger, widen max_lag", and lag 0 is used.
- The accepted shift lowers the plain MSE. Otherwise lag 0 is used, so timing is never negative.

When the range includes 0, the printout says "can't tell if there is a timing shift (bootstrap range a to b ... includes 0)" and lag 0 is used. `n_boot=0` skips the bootstrap, and the 5 percent rule then decides alone. `seed` (an int or a `numpy.random.Generator`) makes the range reproducible. With `seed=None`, a borderline range can change between calls. `lag_sign_share` is the share of resamples whose best shift has the sign of k*. The memory for the lag search is about N * (2 * max_lag + 1) numbers.

## Choosing the arguments

- `max_lag`: set it to the largest shift that is physically plausible, in time steps. If the printout reports a lag at the search edge, increase it. Leave it out for data without a time order, such as flattened maps.
- `block_length`: the default depends on `max_lag` and N. For hourly data, `block_length=24` (whole days) gives wider ranges, so fewer shifts pass the rule.
- `n_boot`: 500 is the default. Use `n_boot=0` only when you accept a shift on the 5 percent rule alone.
- `n_blocks`: the number of time blocks for the curve step (an integer of at least 2). The code uses fewer blocks when each would have fewer than 30 points.

## Assumptions and limits

- The time spacing is equal, and one constant lag applies over the window.
- The observations are much more accurate than the model. The code regresses the predictions on the observations, so observation noise flattens the slope and moves error from amplitude to the other components.
- The split is sequential (shift, bias, slope, curve). Each component is what remains after the earlier ones.
- At least 20 valid points are required, and `ValueError` is raised otherwise. The curve step needs at least 60. `max_lag` is an integer with 0 <= max_lag < n / 4. `max_lag=0` or `None` skips the timing step.
- Constant observations: the slope is undefined, so amplitude, nonlinearity and random are NaN, with a `MetricWarning`. Timing is not tested.
- The bootstrap range describes how well the sample pins down the best shift. It does not test whether the model is meant to reproduce the observations.
- The validation covers white noise on the predictions. Model noise that is smooth or periodic and unrelated to the observations is not covered.

## Validation

`experiments/error_sources/` generates 60 days of hourly series (diurnal cycle, synoptic waves, AR(1) noise), injects known errors, and runs 20 seeds per case against fixed pass rules. 119 of 120 checks pass.

| Case | Result |
|---|---|
| lag 1, 2, 4 steps | lag recovered in 20 of 20 seeds; timing 100 percent |
| bias 0.25, 0.5, 1.0 SD; slope 0.6, 0.8, 1.2 | 100 percent in bias or amplitude |
| saturation at the 60th, 45th, 30th percentile (matched to the observed mean and SD) | nonlinearity 96, 92, 87 percent; amplitude 4, 8, 13 percent (limit 10 percent: exceeded at the 30th percentile, the one failed check) |
| heavy-tailed errors; plain noise | random at least 99.8 percent; RMSE/MAE 1.63 and 1.25 |
| pairs: lag + bias, slope + saturation, spikes + noise | both components found; no other component above 10 percent |
| true lag 2 plus white noise, 0.25, 0.5, 1.0 SD | lag 2 in 20 of 20 seeds each |
| unrelated white noise; unrelated smooth series with the observations' diurnal cycle | non-zero lag accepted in 0 of 20 seeds each |
| diurnal cycle in a random phase (offset up to 12 h) | offsets under 8 steps: accepted lag within 1 step of the offset in 13 of 14 seeds; offsets of 8 steps or more: search-edge flag in 6 of 6 seeds |
| pure autocorrelated noise; noise growing with level | nonlinearity 0 percent |
| trend + lag; 100 points; lag flipping sign halfway | lag 2 in 20 of 20; lag 2 in 20 of 20; lag 0 in 20 of 20 |

Single-source cases contain no other error. The three sizes of noise and of heavy-tailed errors differ by a scale factor only. Observation error, missing values and unequal spacing are not tested.

Runtime: about 0.004 s for n = 1440, `max_lag=6` and `n_boot=500`.

## References

- Ebert and McBride (2000). Verification of precipitation in weather systems: determination of systematic errors. Journal of Hydrology 239:179-202, Sect. 2.3, Eq. 1-6. https://doi.org/10.1016/S0022-1694(00)00343-7 (the shift that minimises the squared error, then the displacement and volume components. Here the shift is in time, with the lag chosen on the mean-removed MSE.)
- Hoffman, Liu, Louis and Grassotti (1995). Distortion representation of forecast errors. Monthly Weather Review 123:2758-2770. https://doi.org/10.1175/1520-0493(1995)123<2758:DROFE>2.0.CO;2 (displacement, then amplitude, then residual).
- Willmott (1981). On the validation of models. Physical Geography 2(2):184-194. https://doi.org/10.1080/02723646.1981.10642213 (systematic and unsystematic MSE).
- Künsch (1989). The jackknife and the bootstrap for general stationary observations. Annals of Statistics 17(3):1217-1241. https://doi.org/10.1214/aos/1176347265 (moving block bootstrap).
- The nonlinearity step (a cross-validated isotonic curve against a straight line) and the outlier indicator are this library's own methods. They have no published source.
