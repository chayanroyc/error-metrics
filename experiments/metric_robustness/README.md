# Metric-robustness experiment

Screens metric outputs on 40 synthetic cells. Each question can produce a winner or an evidence tie. Counts below are individual outputs before equivalence grouping. Some outputs answer two questions.

| Question | Outputs | Target damages | Must-ignore damages |
| --- | ---: | --- | --- |
| Bias (direction or magnitude) | 28 | offset, local, unbalanced | noise, amplitude, shape, mixed |
| Spread (change in variability) | 18 | amplitude | noise, offset, shape |
| Distribution (marginal values) | 11 | shape, amplitude | noise |
| Pattern (paired ordering) | 32 | noise, shift | offset, amplitude, shape |
| Error size (data or squared data units) | 26 | scaling, offset, local, mixed, unbalanced | none |
| Relative error size (proportional and heterogeneous errors) | 26 | proportional, local, mixed | units |
| Gain (multiplicative calibration) | 11 | proportional | offset, units |
| Overall (agreement and efficiency) | 42 | offset, amplitude, shape, noise, shift, local, mixed, unbalanced | none |

Proportional damage multiplies the prediction by 0.92, 0.78 or 0.4 on the low side and 1.12, 1.3 or 1.6 on the high side, starting from perfect predictions. Both the gains and their reciprocals avoid the A10, A20 and FAC2 cutoffs. The units control multiplies **both** arrays by 0.1 or 10, starting from the imperfect proportional pair with gain 1.3. R3 measures movement from that same pair. This catches metrics whose apparent invariance holds only at perfect agreement. The existing scaling damage multiplies residuals while holding observations fixed.

Only series cells test time-dependent outputs (MASE, U2, PCD and the first PeakTiming component). Shift applies to series, profiles and maps. A metric can fail a question. For instance, a through-origin slope measures gain, but can also respond to an additive offset. The five GTcriteria outputs enter separately: squared correlation and the two through-origin fit scores enter pattern, and the two slopes enter gain.

## Coverage

The analysis writes one entry per registered default output to `summary.json` under `coverage`, including its ideal, all assigned questions, any series restriction, and a reason for each exclusion. It prints the excluded output count. A missing assignment raises an error before ranking. There are 202 outputs from 113 metrics. Of these, 189 enter at least one question and 13 are excluded.

| Excluded outputs | Reason |
| ---: | --- |
| 5 | The two SMA and three KS attribution shares need a sweep of error composition. Increasing the severity of a pure source leaves its share constant. |
| 7 | MEAN and MEDIAN (two outputs each), STD, IQR and Gini describe the sample and have no fixed agreement ideal. |
| 1 | The PeakTiming peak count depends on the observed series and has no fixed agreement ideal. |

Seven bias components measure magnitude: MSDdecomposition[1], BVdecomposition[1], BDSdecomposition[1], KSdecomposition[1], NSEdecomposition[3], MSPAEF[3] and MAEdecomposition[1]. R2 checks distance from ideal on both sides of each signed target. Only signed outputs also undergo the sign check. Both modes use the same R3 controls. Equivalence grouping is separate for each mode.

EventScores uses the observed median of each pair, including the cropped observations for shifts. Values at or above the threshold count as events. Frequency bias (FBI) enters signed bias. POD, FAR, POFD, CSI, ETS, HSS, PSS and SEDI enter overall as measures of event agreement. PinballLoss uses alpha = 0.5 and enters error size because it equals half the MAE.

The four quantile subtotals enter error size because residual scaling multiplies each bin's squared-error sum by the same squared factor. SMA's lack of accuracy and systematic MSE also enter error size because offsets produce fitted error. Gain tests the nonunity-slope, proportional MAE, conditional NSE bias and INE information-error terms. Pattern tests unsystematic MAE, unsystematic MSE and INE noise error because re-pairing can introduce residuals around the fitted line.

The former grouping left 114 runnable outputs unassigned. These 41 metrics had **no** assigned output at all:

- NMSE, RE, MASE, MAAPE, A10, MNAE, FAE, MFE, FAC2, RMSD, MAD, RAE, MAPE, sMAPE, U2, iqRMSE, MSLE, NMAEp, AIndex, A20, MSPE, RMSPE, MRAE.
- MSE, SSE, WIA, WIAr, FoM, BM, RD, PCD, PeakTiming, GTcriteria.
- MSDdecomposition, BVdecomposition, BDSdecomposition, QuantileDecomposition, MAEdecomposition, MSEsystematic, KSdecomposition, NSEdecomposition.

## Running the experiment

The tracked summaries and failure tables describe earlier recipes. Producing results for these questions requires fresh raw output with the revised proportional levels, units control and parameterized metric columns.

Rerun (needs numpy, scipy, pandas):

    cd experiments/metric_robustness
    python run.py                  # seeds 1000-1499; writes results/raw.csv.gz, timing.csv, wall_seconds.txt
    python analyse.py              # writes results/summary.json, failed_cells_by_output.csv
    python run.py --calibration    # seeds 100-109, files prefixed calibration_
    python analyse.py --calibration

Options for run.py: `--seeds 500 --seed-start 1000 --workers N --calibration`. All draws are seeded, so reruns give identical numbers. Seeds 0-39 belong to the earlier version and are not reused.

This is an elimination screen. An output that is the property a question defines (MB for mean bias, an SD ratio for spread, a rank correlation for order) passes by algebra; `passes_by_construction` in `summary.json` lists them. The screen shows which other candidates are undefined, have the wrong sign, or move under damages they should ignore.

Design:
- 40 cells: 4 arrangements (unordered, series, profile, map), 2 sizes each, 5 marginals (normal, skewed, heavy, zeros, bounded). A latent Gaussian field is mapped to the marginal (Cario and Nelson 1997); map and profile fields use a Matern nu = 1.5 correlation (Gomez et al. 2024, https://doi.org/10.1002/joc.8619). A seeded affine map follows: scale 10^U(-2,2); centre s*U(-3,3) for normal and heavy, 0 for the others.
- Every damage changes one property of the raw values exactly (x observed, m mean, sd population SD): offset (mean, b*sd), amplitude (SD only), shape (skew with mean, SD and ranks kept; the skew parameter is capped per pair at 3/max|z|), noise (observed values reassigned by the rank of a noisy latent field, fresh noise for every level), shift (one common overlap for all lags and the reference), local (10 % of points get L*sd), unbalanced (60 % of points +M*sd, 40 % -M*sd, net 0.2*M*sd), mixed (half +M*sd, half -M*sd, mean kept), error scaling (errors of the noise 0.6 pair). Predictions may leave the natural support of the marginal; `summary.json` gives the share.
- Rules R1 (finite in 99 % of pairs at every damage level), R2 (two-point reaction in 90 % of seeds; signed bias also checks the sign at every signed level), R3 (median over seeds of the ratio of the shift under each level of a must-ignore damage to the shift under the largest target level is at most 0.1; NaN or no target movement fails). The thresholds 0.99, 0.90 and 0.1 are choices, not literature values.
- Outputs equal within 1e-9 relative on every pair form one candidate. Spread candidates include every tuple component that is an SD ratio, checked numerically.
- Winner per question: fewest failed cells, then highest worst-case R2 share, otherwise a tie for the user to decide.

Files: `generate.py` (cells, latent fields, marginals, damages), `run.py` (every metric output with an ideal value for every pair), `analyse.py` (rules and winners). Recipe tests: `tests/test_metric_robustness_recipes.py`.

Raw outputs are not in git (`results/*.csv.gz`). Tracked: `summary.json`, `failed_cells_by_output.csv`, `timing.csv`, `wall_seconds.txt` and the calibration versions of the same files.
