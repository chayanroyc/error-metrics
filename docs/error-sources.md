# Where does the mismatch come from? (`error_sources`)

`error_sources(observations, predictions, max_lag=None, time_step=None, n_blocks=5)` splits the mean squared error (MSE) of one prediction series against one observation series into five parts that add up to it:

| Part | Plain meaning | Typical process behind it |
|---|---|---|
| timing (displacement) | the predictions are the right shape but early or late | transport or emission timing |
| bias | the predictions are on average too high or too low | missing source or sink, wrong baseline |
| amplitude | the predictions vary too little or too much (slope of predictions on observations is not 1) | over-smoothing, wrong sensitivity |
| non-linearity | the predictions follow a curve, not a straight line, of the observations | saturation, a threshold the model handles badly |
| random | what is left | noise, missing drivers |

A sixth item, the outlier indicator, is not part of the sum.

```python
from error_metrics import error_sources
result = error_sources(obs, pred, max_lag=6, time_step="1 h")
print(result)            # plain-language summary
result.parts             # MSE parts in squared data units
result.shares            # the same as fractions of the MSE (add up to 1)
result.lag, result.lag_label, result.bias, result.slope
result.lag_curve         # MSE against lag (lags, centred_mse, mse)
result.notes             # choices made and data dropped
```

It is a report, not a registered metric: there is no single number with one ideal value, so it is not in `get_metrics` or `rank`.

## Steps and formulas

Let O be the observations and P the predictions (indices i), N the number of points used and L = `max_lag`. Every part uses the same set of points W, so the parts add up exactly. W is the indices i in [L, n - L) where O[i] and every P[i + k] for k in [-L, L] are finite (with `max_lag=None`, W is every pair of finite values). Variances divide by N. Values are divided by their largest absolute value first and the results are multiplied back, so 1e-150 and 1e150 data give the same shares.

1. **Timing.** For each shift k in [-L, L] (positive k means the model is late, so P[i + k] is compared with O[i]) compute the mean-removed MSE, the variance over W of P[i + k] - O[i]. The best shift k* is the one with the smallest value (the smaller |k| wins ties). It is accepted only if it cuts the mean-removed MSE at its k = 0 value by at least 5 percent and the best shift has the same sign in at least 80 percent (rounded up, 4 of 5) of the `n_blocks` time blocks of W. Otherwise the lag is 0 and a note says why. A k* at the edge of the tested range is flagged ("the true lag may be larger"). The displacement is MSE_0 - MSE_k* with the plain (not mean-removed) MSE on W. If the accepted shift would not lower the plain MSE it is treated as no shift and a note says so, so the displacement is never negative.
2. **Bias.** With P' = P[i + k*]: bias = (mean P' - mean O)^2. The signed value mean P' - mean O is reported too.
3. **Amplitude.** Least-squares line P' = a + b * O. amplitude = (b - 1)^2 * Var(O).
4. **Linear residual** = mean((P' - a - b * O)^2). Exactly: MSE_k* = bias + amplitude + linear residual, because the least-squares residual is uncorrelated with 1 and O.
5. **Non-linearity** (this library's own step). Fit an isotonic (never decreasing) curve of P' on O with pool-adjacent-violators (own numpy code; tied O values are merged first; outside the training range the curve stays at its edge value). Score both the straight line and the curve by the same cross-validation over contiguous time blocks (fit on the other blocks, predict the held-out block; at least 30 points per block, so fewer than `n_blocks` blocks for short series, and the step is skipped with a note below 2 blocks). non-linearity = max(0, CV_line - CV_curve), capped at the linear residual. The cap is the library's own addition (it keeps the random part from going negative).
6. **Random** = linear residual - non-linearity.
7. **Shape note.** When non-linearity is at least 5 percent of the MSE, the mean of (curve - line) in the low, middle and high third of the observed values is turned into a phrase, for example "model is too high at low observed values and too low at high observed values (compared with a straight line)". The sign pattern needs a third to reach 20 percent of the largest third before it counts. Both numbers are this library's own choices.
8. **Outlier indicator** (this library's own). RMSE / MAE of the centred final residual (P' minus the isotonic curve fitted on all points; the linear residual when the curve step is skipped) against sqrt(pi / 2) = 1.2533, the value for normal errors. Words: below 1.15 "more even than normal noise", up to 1.40 "ordinary noise", up to 1.60 "somewhat heavy tails", above that "a few large errors dominate". The cut points are this library's own. It is an indicator and is not in the sum.

`time_step` only labels the lag. Give a number with a unit, `"1 h"`, `"30 min"`, `"0.5 d"` (the lag becomes steps times the number, for example `"2 h"`), or a bare number (labelled "time units").

Bias plus amplitude equals the systematic part of `MSEsystematic` and the linear residual equals its unsystematic part, on the shifted data. `tests/test_diagnose.py` checks this.

## Assumptions and limits

- Equal time spacing; one constant lag over the window (a lag that changes sign is rejected, see validation).
- The observations are much more accurate than the model. Predictions are regressed on observations, so observation noise would flatten the slope and move error from amplitude to the other parts.
- With few points, the lag and curve checks are weak. At least 20 valid points are required (a `ValueError` otherwise); the curve step needs at least 60 points. `max_lag` must be an integer with 0 <= `max_lag` < n / 4.
- Constant observations: the slope is undefined, so amplitude, non-linearity and random are NaN with a `MetricWarning`; timing is not tested.
- The split is sequential (shift first, then bias, then slope), so each part is what is left after the earlier ones. A different order would give different shares.
- On pure noise with unrelated series, the lag rule can still accept a false shift by chance (the 5 percent and 4-of-5 rule is a guard, not a test). The validation uses a model that is the observations plus noise.

## Sources

- Ebert and McBride (2000), Verification of precipitation in weather systems: determination of systematic errors, Journal of Hydrology 239:179-202, Sect. 2.3, Eq. 1-6. https://doi.org/10.1016/S0022-1694(00)00343-7 . The shift that minimises the squared error, then the remaining error as displacement, volume and pattern parts. Here the shift is in time, and the lag is chosen on the mean-removed MSE, which differs from their total squared error (a trend or bias then cannot pick a false shift).
- Hoffman, Liu, Louis and Grassotti (1995), Distortion representation of forecast errors, Monthly Weather Review 123:2758-2770. https://doi.org/10.1175/1520-0493(1995)123<2758:DROFE>2.0.CO;2 . Displacement, then amplitude, then residual. Only the abstract and introduction were read for this work.
- Willmott (1981), On the validation of models, Physical Geography 2(2):184-194. https://doi.org/10.1080/02723646.1981.10642213 . Systematic and unsystematic MSE.
- Non-linearity and outlier steps: this library's own methods, with no published source. Regression lack-of-fit and conditional bias (Murphy and Winkler 1987) are related ideas that were not checked.

## Validation

`experiments/error_sources/` (see its README) injects known errors into 60 days of hourly synthetic series (diurnal cycle, synoptic waves, AR(1) noise) with 20 seeds per case and applies pass rules that were fixed in the code before the first run. Result: **106 of 107 checks pass; one fails.**

| Group | Cases | Result |
|---|---|---|
| lag 1, 2, 4 steps | right sign and size in 20 of 20 seeds, displacement share 100 percent | pass |
| bias (0.25, 0.5, 1.0 SD), slope (0.6, 0.8, 1.2) | 100 percent into bias or amplitude | pass |
| saturation (clipped at the 60th, 45th, 30th percentile, matched to the observed mean and SD) | non-linearity 96, 92, 87 percent | the 30th percentile case **fails** the rule "each wrong part at most 10 percent": amplitude takes 13 percent |
| heavy-tailed errors, plain noise | random at least 99.8 percent; RMSE/MAE 1.63 and 1.25 | pass |
| pairs: lag plus bias, slope plus saturation, spikes plus noise | both parts found, no leakage | pass |
| traps: pure noise, noise growing with level, trend plus lag, lag flipping sign halfway, 100 points | non-linearity 0 percent in both noise traps; lag 2 found in 20 of 20 seeds with a trend and with 100 points; lag 0 in 20 of 20 for the flipping lag | pass |

About the one failure: a saturating curve whose mean and spread match the observations still has a straight-line slope below 1 (the correlation is below 1), so a regression-based split gives part of that error to amplitude (13 percent in the strongest case). The rule was not changed. Limits of the test: the observations are the truth and the single-source cases hold no other error, so they are close to exact; the three sizes of noise and of heavy-tailed errors differ only by a scale factor and share their random numbers, so their shares are identical by construction; no test with observation error, missing values or non-equal spacing.

### Post-hoc check: unrelated predictions (not one of the pre-fixed rules)

The "pure noise" trap above is observations plus autocorrelated noise. That definition was chosen after a unit-test series of two unrelated random series (500 points) showed an accepted false lag (-8 steps, best-shift gain 11.9 percent), so it cannot expose that weakness. `experiments/error_sources/posthoc_unrelated.py` (results in `results/posthoc_unrelated.json`) counts accepted non-zero lags when the predictions are unrelated to the observations (n = 1440, max_lag = 8, 20 seeds):

- predictions are white noise: 2 of 20 seeds accepted a non-zero lag (8 steps both times);
- predictions are an independent series from the same generator (smooth, same 24 h period): 20 of 20 seeds accepted a non-zero lag.

So the 5 percent and 4-of-5 rule does not protect against false lags when the two series are unrelated and smooth. The method assumes the model is meant to reproduce the observations; for unrelated series a reported lag is meaningless.

### Choices not fixed by the design

Non-linearity is capped at the linear residual; the lag-consistency blocks use `n_blocks` (80 percent of them, rounded up, at least 10 points per block); at least 20 valid points are required and `max_lag=0` means no timing step; the shape and outlier cut points above; the edge flag only on an accepted lag; saturation in the experiment is matched to the observed mean and SD; "lag changing halfway" is a sign flip (+2 then -2); the extra trap thresholds (lag 0 in 18 of 20, lag 2 in 16 of 20, RMSE/MAE ranges); the "plain MSE must drop" rule for an accepted shift is not reached by any test case.
