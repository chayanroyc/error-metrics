# Error sources (`error_sources`)

## What it reports

`error_sources(observations, predictions, max_lag=None, time_step=None, n_blocks=5, n_boot=500, seed=None, block_length=None)` splits the mean squared error (MSE) of one prediction series against one observation series into five parts that add up to it:

| Part | Meaning | Typical process behind it |
|---|---|---|
| timing (displacement) | the predictions have the right shape but are early or late | transport or emission timing |
| bias | the predictions are on average too high or too low | missing source or sink, wrong baseline |
| amplitude | the predictions vary too little or too much (slope of predictions on observations is not 1) | over-smoothing, wrong sensitivity |
| non-linearity | the predictions follow a curve, not a straight line, of the observations | saturation, thresholds |
| random | the remainder | noise, missing drivers |

An outlier indicator (RMSE / MAE of the final residual) is reported alongside and is not part of the sum. The result is a report, not a registered metric.

```python
from error_metrics import error_sources
result = error_sources(obs, pred, max_lag=6, time_step="1 h")
print(result)            # plain-language summary
result.parts             # MSE parts in squared data units
result.shares            # the parts as fractions of the MSE (add up to 1)
result.lag, result.lag_label, result.lag_range, result.best_lag, result.lag_at_edge
result.bias, result.slope
result.lag_curve         # MSE against lag (lags, centred_mse, mse)
result.notes             # choices made and data dropped
```

`time_step` labels the lag: a number with a unit (`"1 h"`, `"30 min"`, `"0.5 d"`) or a bare number (labelled "time units"). The lag is shown as steps times that number.

## How each part is computed

O are the observations, P the predictions, N the number of points used, L = `max_lag`. All parts use the same point set W: the indices i in [L, n - L) where O[i] and every P[i + k], k in [-L, L], are finite (with `max_lag=None`, every pair of finite values). Variances divide by N. Values are divided by their largest absolute value before the computation and the parts are scaled back, so shares do not depend on the data scale.

1. **Timing.** For each shift k in [-L, L] (positive k: the model is late, P[i + k] is compared with O[i]) the mean-removed MSE is the variance over W of P[i + k] - O[i]. The best shift k* has the smallest value (the smaller |k| wins ties). Displacement = MSE_0 - MSE_k*, with the plain (not mean-removed) MSE on W.
2. **Bias** = (mean P' - mean O)^2 with P' = P[i + k*]. The signed value mean P' - mean O is reported.
3. **Amplitude** = (b - 1)^2 * Var(O), with b the slope of the least-squares line P' = a + b * O.
4. **Linear residual** = mean((P' - a - b * O)^2). Exactly, MSE_k* = bias + amplitude + linear residual. Bias plus amplitude equals the systematic MSE and the linear residual the unsystematic MSE of `MSEsystematic`, computed on the shifted data.
5. **Non-linearity.** An isotonic (non-decreasing) curve of P' on O is fitted by pool-adjacent-violators; tied O values are merged and the curve is constant beyond the training range. The straight line and the curve are scored by the same cross-validation over contiguous time blocks (fit on the other blocks, predict the held-out block; at least 30 points per block; the step is skipped below 2 blocks). Non-linearity = max(0, CV_line - CV_curve), capped at the linear residual.
6. **Random** = linear residual - non-linearity.
7. **Shape note.** When non-linearity is at least 5 percent of the MSE, the mean of (curve - line) in the low, middle and high third of the observed values gives a phrase such as "model is too high at low observed values and too low at high observed values (compared with a straight line)". A third counts when it reaches 20 percent of the largest third.
8. **Outlier indicator.** RMSE / MAE of the centred final residual (P' minus the isotonic curve fitted on all points; the linear residual when the curve step is skipped), against sqrt(pi / 2) = 1.2533 for normal errors. Wording: below 1.15 "more even than normal noise", up to 1.40 "ordinary noise", up to 1.60 "somewhat heavy tails", above that "a few large errors dominate".

When predictions level off at a ceiling, part of their error is assigned to amplitude, because the straight-line step comes before the curve step. In the validation, a series capped at the 30th percentile of the observations split 87 percent non-linearity and 13 percent amplitude.

## Timing acceptance rule

A non-zero lag is used for the split only if all of the following hold.

- The best shift cuts the mean-removed MSE (relative to k = 0) by at least 5 percent.
- The 90 percent range of the best shift excludes 0. The range is the 5th to 95th percentile of the best shift over `n_boot` moving-block bootstrap resamples of W (Künsch 1989). Blocks of `block_length` consecutive indices are drawn with replacement, pairs stay paired, and the per-index squared errors of the mean-centred series at each lag are computed once. The default block length is max(2 * max_lag + 1, round(N^(1/3))), capped at N / 2; for hourly data, `block_length=24` (whole days) gives wider ranges.
- k* is not at the edge of the search (k* = +-L with a gain of at least 5 percent). The result then has `lag_at_edge=True`, `best_lag` holds k*, the printout says "the true lag may be larger, widen max_lag", and lag 0 is used.
- The accepted shift lowers the plain MSE (otherwise lag 0, so displacement is never negative).

When the range includes 0 the printout says "can't tell if there is a timing shift (bootstrap range a to b ... includes 0)" and lag 0 is used. `n_boot=0` skips the bootstrap; the 5 percent rule then decides alone. `seed` (int or `numpy.random.Generator`) makes the range reproducible. `lag_sign_share` is the share of resamples whose best shift has the sign of k*. Runtime for n = 1440, max_lag = 6, n_boot = 500: about 0.004 s; memory about N * (2 * max_lag + 1) numbers.

## Assumptions and limits

- Equal time spacing and one constant lag over the window.
- The observations are much more accurate than the model. Predictions are regressed on observations, so observation noise flattens the slope and moves error from amplitude to the other parts.
- The split is sequential (shift, bias, slope, curve), so each part is what remains after the earlier ones.
- At least 20 valid points are required (`ValueError` otherwise); the curve step needs at least 60. `max_lag` is an integer with 0 <= max_lag < n / 4. `max_lag=0` or None skips the timing step.
- Constant observations: the slope is undefined, so amplitude, non-linearity and random are NaN with a `MetricWarning`; timing is not tested.
- The bootstrap range describes how well the sample pins down the best shift. It does not test whether the model is meant to reproduce the observations.
- Validation covers white noise on the predictions; model noise that is smooth or periodic and unrelated to the observations is not covered.

## Validation

`experiments/error_sources/` generates 60 days of hourly series (diurnal cycle, synoptic waves, AR(1) noise), injects known errors, and runs 20 seeds per case against fixed pass rules. 119 of 120 checks pass.

| Case | Result |
|---|---|
| lag 1, 2, 4 steps | lag recovered in 20 of 20 seeds; displacement 100 percent |
| bias 0.25, 0.5, 1.0 SD; slope 0.6, 0.8, 1.2 | 100 percent in bias or amplitude |
| saturation at the 60th, 45th, 30th percentile (matched to the observed mean and SD) | non-linearity 96, 92, 87 percent; amplitude 4, 8, 13 percent (limit 10 percent: exceeded at the 30th percentile) |
| heavy-tailed errors; plain noise | random at least 99.8 percent; RMSE/MAE 1.63 and 1.25 |
| pairs: lag + bias, slope + saturation, spikes + noise | both parts found; no other part above 10 percent |
| true lag 2 plus white noise, 0.25, 0.5, 1.0 SD | lag 2 in 20 of 20 seeds each |
| unrelated white noise; unrelated smooth series with the observations' diurnal cycle | non-zero lag accepted in 0 of 20 seeds each |
| diurnal cycle in a random phase (offset up to 12 h) | offsets under 8 steps: accepted lag within 1 step of the offset in 13 of 14 seeds; offsets of 8 steps or more: search-edge flag in 6 of 6 seeds |
| pure autocorrelated noise; noise growing with level | non-linearity 0 percent |
| trend + lag; 100 points; lag flipping sign halfway | lag 2 in 20 of 20; lag 2 in 20 of 20; lag 0 in 20 of 20 |

Single-source cases contain no other error, and the three sizes of noise and of heavy-tailed errors differ by a scale factor only. Observation error, missing values and unequal spacing are not tested.

## References

- Ebert and McBride (2000). Verification of precipitation in weather systems: determination of systematic errors. Journal of Hydrology 239:179-202, Sect. 2.3, Eq. 1-6. https://doi.org/10.1016/S0022-1694(00)00343-7 (shift that minimises the squared error, then displacement and volume parts; here in time, with the lag chosen on the mean-removed MSE).
- Hoffman, Liu, Louis and Grassotti (1995). Distortion representation of forecast errors. Monthly Weather Review 123:2758-2770. https://doi.org/10.1175/1520-0493(1995)123<2758:DROFE>2.0.CO;2 (displacement, then amplitude, then residual).
- Willmott (1981). On the validation of models. Physical Geography 2(2):184-194. https://doi.org/10.1080/02723646.1981.10642213 (systematic and unsystematic MSE).
- Künsch (1989). The jackknife and the bootstrap for general stationary observations. Annals of Statistics 17(3):1217-1241. https://doi.org/10.1214/aos/1176347265 (moving block bootstrap).
- The non-linearity step (cross-validated isotonic curve against a straight line) and the outlier indicator are this library's own methods; they have no published source.
