# Metric-robustness experiment

Screens metric outputs on 50 synthetic cells. Each question can produce a winner or an evidence tie. Counts below are individual outputs before equivalence grouping. Some outputs answer two questions.

| Question | Outputs | Target damages | Must-ignore damages |
| --- | ---: | --- | --- |
| Bias (direction or magnitude) | 27 | offset, local, unbalanced | noise, amplitude, shape, mixed |
| Spread (change in variability) | 18 | amplitude | noise, offset, shape |
| Distribution (marginal values) | 11 | shape, amplitude | noise |
| Pattern (paired ordering) | 32 | noise, shift | offset, amplitude, shape |
| Error size (data or squared data units) | 26 | scaling, offset, local, mixed, unbalanced | none |
| Relative error size (proportional and heterogeneous errors) | 26 | proportional, local, mixed | units |
| Gain (multiplicative calibration) | 11 | proportional | offset, units |
| Overall (agreement and efficiency) | 34 | offset, amplitude, shape, noise, shift, local, mixed, unbalanced | none |
| Event frequency (events predicted per observed event) | 1 | offset, local, unbalanced | noise |
| Event agreement (hits and misses of events) | 10 | offset, amplitude, shape, noise, shift, local, mixed, unbalanced | none |

Proportional damage multiplies the prediction by 0.92, 0.78 or 0.4 on the low side and 1.12, 1.3 or 1.6 on the high side, starting from perfect predictions. Both the gains and their reciprocals avoid the cutoffs of FAC2 and of AIndex at tolerances 0.1 and 0.2. The units control multiplies **both** arrays by 0.1 or 10, starting from the imperfect proportional pair with gain 1.3. R3 measures movement from that same pair. This catches metrics whose apparent invariance holds only at perfect agreement. The scaling damage multiplies residuals while holding observations fixed.

Only series cells test time-dependent outputs (MASE, U2, PCD and the first PeakTiming component). Shift applies to series, profiles and maps. A metric can fail a question. For instance, a through-origin slope measures gain, but can also respond to an additive offset. The five GTcriteria outputs enter separately: squared correlation and the two through-origin fit scores enter pattern, and the two slopes enter gain.

## Coverage

The analysis writes one entry per registered default output to `summary.json` under `coverage`, including its ideal, all assigned questions, any series restriction, and a reason for each exclusion. It prints the excluded output count. A missing assignment raises an error before ranking. The code assigns 214 outputs from 115 metrics. Of these, 191 enter at least one question, 8 are reported only (see Event cutoffs) and 15 are excluded (the two `DiagRatios` outputs join the 13 below).

| Excluded outputs | Reason |
| ---: | --- |
| 5 | The two SMA and three KS attribution shares need a sweep of error composition. Increasing the severity of a pure source leaves its share constant. |
| 7 | MEAN and MEDIAN (two outputs each), STD, IQR and Gini describe the sample and have no fixed agreement ideal. |
| 1 | The PeakTiming peak count depends on the observed series and has no fixed agreement ideal. |

Seven bias components measure magnitude: MSDdecomposition[1], BVdecomposition[1], BDSdecomposition[1], KSdecomposition[1], NSEdecomposition[3], MSPAEF[3] and MAEdecomposition[1]. R2 checks distance from ideal on both sides of each signed target. Only signed outputs also undergo the sign check. Both modes use the same R3 controls. Equivalence grouping is separate for each mode.

EventScores and ClassScores need an event cutoff, so they have their own section below. DiagRatios (LR+ and DOR) is excluded with the reason "no fixed ideal", because both ratios are infinite for a forecast without false alarms and the library gives it no finite best value. PinballLoss uses alpha = 0.5 and enters error size because it equals half the MAE.

The four quantile subtotals enter error size because residual scaling multiplies each bin's squared-error sum by the same squared factor. SMA's lack of accuracy and systematic MSE also enter error size because offsets produce fitted error. Gain tests the nonunity-slope, proportional MAE, conditional NSE bias and INE information-error terms. Pattern tests unsystematic MAE, unsystematic MSE and INE noise error because re-pairing can introduce residuals around the fitted line.

## Running the experiment

The tracked `results/summary.json` holds the 500-seed evaluation (seeds 1000 to 1499) on the 50 cells. `docs/metric-robustness.md` reports its winners and the `CORE_SET` picks. The spread pick of `CORE_SET` is `KGE[2]`, not the test winner `SMAdecomposition[0]`, which carries the sign of the correlation.

Rerun (needs numpy, scipy, pandas):

    cd experiments/metric_robustness
    python run.py                  # seeds 1000-1499; writes results/raw.csv.gz, timing.csv, wall_seconds.txt
    python analyse.py              # writes results/summary.json, failed_cells_by_output.csv
    python run.py --calibration    # seeds 100-109, files prefixed calibration_
    python analyse.py --calibration
    python analyse.py --calibration --cells-subset old45   # the 45 cells without the unordered 1,000-point cells; writes old45_summary.json and old45_failed_cells_by_output.csv

Options for run.py: `--seeds 500 --seed-start 1000 --workers N --calibration`. All draws are seeded, so reruns give identical numbers. Seeds 0-39 are reserved and not used.

This is an elimination screen. An output that is the property a question defines (MB for mean bias, an SD ratio for spread, a rank correlation for order) passes by algebra; `passes_by_construction` in `summary.json` lists them. The screen shows which other candidates are undefined, have the wrong sign, or move under damages they should ignore.

Design:
- The 50 cells cross 4 arrangements and 5 marginals (normal, skewed, heavy, zeros, bounded). Sizes: unordered 10, 30, 300 and 1,000 points; series 50 and 365; profile 20 and 60; map 10 by 10 and 32 by 32. A latent Gaussian field is mapped to the marginal (Cario and Nelson 1997); map and profile fields use a Matern nu = 1.5 correlation (Gomez et al. 2024, https://doi.org/10.1002/joc.8619). A seeded affine map follows: scale 10^U(-2,2); centre s*U(-3,3) for normal and heavy, 0 for the others.
- Each target damage varies one raw-space recipe parameter (x observed, m mean, sd population SD): offset (mean, b*sd), amplitude (SD only), shape (skew with mean, SD and ranks kept; the skew parameter is capped per pair at 3/max|z|), noise (observed values reassigned by the rank of a noisy latent field, fresh noise for every level), shift (one common overlap for all lags and the reference), local (10 % of points get L*sd), unbalanced (60 % of points +M*sd, 40 % -M*sd, net 0.2*M*sd), mixed (half +M*sd, half -M*sd, mean kept), error scaling (errors of the noise 0.6 pair). Predictions may leave the natural support of the marginal; `summary.json` gives the share.
- Rules R1 (finite in 99 % of pairs at every damage level), R2 (two-point reaction in 90 % of seeds; signed bias also checks the sign at every signed level), R3 (median over seeds of the ratio of the shift under each level of a must-ignore damage to the shift under the largest target level is at most 0.1; NaN or no target movement fails). For the R3 denominator, shift uses its overlap-matched reference and every other target uses the undamaged pair. The units control compares against the proportional pair before rescaling. The thresholds 0.99, 0.90 and 0.1 are choices, not literature values.
- Spread candidates include every tuple component that is an SD ratio, checked numerically. Formula families and the evidence used to rank candidates are described below.

## Event cutoffs

EventScores and ClassScores score a 2x2 table of events, so each needs a cutoff. The experiment takes the cutoff from the observations of each pair, with the cutoff value fixed per pair. The cutoff of a shift pair comes from its overlap observations, and the cutoff of a units pair comes from the rescaled observations. An event is a value at or above the cutoff (direction "above") or at or below it (direction "below"). The rule applies to observations and predictions.

| Cutoff | Rule | Intended event share | Cells |
| --- | --- | ---: | --- |
| p1below | at or below the 1st percentile | 0.01 | 1,000 points or more |
| p10below | at or below the 10th percentile | 0.10 | all |
| p25below | at or below the 25th percentile | 0.25 | all |
| p50above | at or above the median | 0.50 | all |
| p75above | at or above the 75th percentile | 0.25 | all |
| p90above | at or above the 90th percentile | 0.10 | all |
| p99above | at or above the 99th percentile | 0.01 | 1,000 points or more |

The median cutoff uses the columns `EventScores[i]` and `ClassScores[i]`. The other cutoffs add columns such as `EventScores@p10below[2]`, written after those columns. Each row also holds `share@<cutoff>`, the realized share of observations that are events. The cells with 1,000 points or more are the unordered 1,000-point cells and the 32 by 32 maps (1,024 points). In smaller cells the p1 and p99 columns are NaN. The analysis does not run those cutoffs there, so they are absent, not undefined.

The scores answer two questions:

- Event frequency has one output, the frequency bias (FBI) of EventScores. It targets offset, local and unbalanced damage and ignores noise. FBI is signed for offset and local damage, and the R2 sign check covers those two. Unbalanced damage moves 60 % of the points up and 40 % down, which widens both tails, so FBI can rise on both sides and its sign is not the sign of the level. Unbalanced gets the R2 reaction check without the sign check. For a "below" cutoff a positive offset gives fewer predicted events, so the expected sign of FBI - 1 flips.
- Event agreement has ten outputs: CSI, ETS, HSS and PSS from EventScores, and ACC, F1, F2, MCC, MK and BA from ClassScores. It uses the targets and ignores of the overall question.

POD, FAR, POFD, TNR, NPV, FOR, LR- and SEDI are scored under the event agreement rules and reported in `summary.json` under `reported_only`. They never compete. One-sided scores cannot react on both sides of a perfect value, and SEDI is undefined whenever a table cell is 0. LR+ and DOR (DiagRatios) stay excluded.

Each (cell, cutoff) is one unit, and every unit counts once in `failed_cells`. A chain is one damage on one side. A chain is skipped, and listed in `summary.json` under `event_cutoffs.skipped` with its reason, in two cases:

- Table gate (target chains only): the smallest level changes the contingency table (ACC below 1) in fewer than 90 % of seeds.
- Share gate (target and ignore chains): the median over seeds of the realized event share at the neutral pair of the chain is more than twice or less than half of the intended share. Example: in the zero-inflated marginal 40 % of the values are 0, so the 10th percentile is 0 and "at or below 0" holds for 40 % of the points. That is four times the intended 0.10, so p10below is skipped there. At p25below the share is 1.6 times the intended 0.25, so the chain stays.

A unit with no target chain left is skipped as a whole. Ties between families use the worst value over all units of an output. The families PSS = 2 BA - 1, F1 = 2 CSI / (1 + CSI) and ETS = HSS / (2 - HSS) group redundant event agreement outputs. TNR = 1 - POFD and FOR = 1 - NPV group reported-only outputs. `--cells-subset old45` restricts the analysis to the 45 cells that leave out the unordered 1,000-point cells.

Files: `generate.py` (cells, latent fields, marginals, damages), `run.py` (every metric output with an ideal value for every pair), `analyse.py` (rules and winners), `sensitivity.py` (stability checks). Recipe tests: `tests/test_metric_robustness_recipes.py`.

Raw outputs, logs and run times are not in git (`results/*.csv.gz`, `*.log`, `*timing.csv`, `*wall_seconds.txt`). `run.py` writes them again. Tracked: `summary.json`, `failed_cells_by_output.csv` and the calibration versions of the same files. The `old45_` files are regenerated on demand and are not tracked.


## Stability checks

`sensitivity.py` repeats the winner decision of `analyse.py` under changed thresholds and under resampled seeds. It reads `results/raw.csv.gz` and reuses the scoring and the five-step winner rule of `analyse.py`, so the two event questions count (cell, cutoff) units in the same way. It needs no `summary.json`.

    cd experiments/metric_robustness
    python sensitivity.py --check thresholds   # writes results/sensitivity_thresholds.json
    python sensitivity.py --check seeds        # writes results/sensitivity_seeds.json
    python sensitivity.py                      # both checks in one pass over the raw file

Options are `--raw PATH` and `--out DIR` (defaults `results/raw.csv.gz` and `results/`), `--B N` (default `auto`), `--target-B` (default 200), `--budget-minutes` (default 30), `--rng-seed` (default 20261212) and `--workers` (default 14 or the core count, whichever is smaller). The threshold check scores every cell seven times, once for the base run and once for each of the six variants.

`sensitivity_thresholds.json` holds the decision with one threshold changed at a time.

- `base` holds `winner`, `tie` and `decided_by` for each question, equal to the values in `summary.json`.
- `variants` lists six runs: R1 defined share (`DEFINED_MIN`) 0.98 and 0.995 against 0.99, R2 react share (`REACT_MIN`) 0.85 and 0.95 against 0.90, and R3 ignore ratio (`IGNORE_MAX`) 0.05 and 0.2 against 0.1. Each entry names the rule, the constant, the tested value and the base value. Under `questions` it gives `winner`, `tie` and `decided_by` for each question, and `differs_from_base`, which is true when the winner or the tie set differs from `base`. `n_questions_differing` counts those questions.
- `fixed` records the constants that stay unchanged. The R2 variants change `REACT_MIN` only, and the event-unit table gate `TABLE_CHANGE_MIN` keeps 0.90.

`sensitivity_seeds.json` holds the decision under seed resampling. A replicate draws seeds with replacement from the seeds of the run, as many draws as seeds. One draw set serves every cell and question of the replicate. A seed drawn twice counts twice in every share, median and count, and chain screening and the stress evidence are recomputed on each resample. All draws come from `numpy.random.default_rng(rng_seed)` before scoring starts, so the draws for a given `B` do not depend on the worker count. `B` is fixed only with `--B N`. With `--B auto`, `B` depends on the worker count and the pilot timing. The tracked results use `--B 200` and come from `python sensitivity.py --check both --B 200 --workers 14`.

- `B`, `B_reason`, `target_B`, `rng_seed`, `n_seeds`, `seeds` (first and last seed) and `wall_seconds` describe the run. `B` is `--target-B` unless a pilot shows that this many replicates would exceed the time budget. The pilot times two replicates on each of the first five cells, projects the wall time of the full run from the mean cell time, the number of workers, an assumed parallel efficiency of 0.8 and a margin of 1.5, and then takes the largest `B` that fits. `timing` records the pilot. `B_reason` states the outcome. `--B N` skips the pilot.
- `base` holds the decision on all seeds, once each.
- `questions` holds one entry per question with `base_winner`, `base_tie`, `win_share`, `tie_share`, `tie_sets`, `no_decision_share` and `same_as_base_share`. `win_share` maps each family to the share of replicates it wins. A family is named as in `summary.json`, with its eligible members sorted and joined by " / ". `tie_share` is the share of replicates that end in a tie, and `tie_sets` splits it by the tied families joined by " | ". `no_decision_share` counts replicates without an eligible output. The three shares add up to 1. `same_as_base_share` is the share of replicates with the same winner or tie set as `base`.

Tests: `tests/test_metric_robustness_sensitivity.py`.

## Coverage audit and controls

| Include | Reason and scope |
| --- | --- |
| Observation and prediction spikes | An instrument fault and a model failure can affect different denominators. Change one side at a time. |
| Mixed signs | A single signed block of large errors confounds contamination with bias. Alternate signs over randomly permuted points, with independent sizes. |
| Heavy contamination | Extend the same ladder to at least 20% so sparse and widespread faults are distinguishable. |
| Small samples | Five extra unordered cells at n = 10 exercise every applicable target. Contiguous slices of 2 and 5 pairs in all cells probe definedness. |
| Ties and plateaus | The zero-inflated marginal gives repeated zeros. Flatten half the observations in storage order and preserve the good prediction's residuals to test a long plateau. Also test fully constant observations with imperfect predictions. |
| Missing pairs | The library drops a pair when either side is nonfinite. Place NaNs on alternating sides at disjoint random locations covering 10% (at least two points). Event cutoffs use the retained observations. |
| Near-zero means | Translate both arrays together, preserving residuals and spread. Test observation means of -1e-8, 0 and +1e-8 clean SD to rounding, against a mean of one SD. |

Exclude all-missing samples because they contain no pairs. Exclude interpolation, informative missingness, unequal spatial weights and irregular time intervals because each needs a sampling or weighting model. A flattened map tests pooled paired values. Its lag tests one grid axis. The plateau in a map follows scan order. Five marginals and these stress tests cannot establish a guarantee for every distribution or dependence structure.

### Contamination and ranking

The good prediction adds independent normal noise of SD 0.05 times the clean observed SD. For level index i = 0, 1, 2 and shares 1%, 5%, 20%, take max(i+2, ceiling(n times share)) points from one seeded permutation. Their additive spikes have fixed magnitudes drawn uniformly between 5 and 10 clean observed SD, with alternating signs. Only the count changes within a ladder. The same spikes are added separately to observations and predictions. Counts at n = 10, 20, 300 and 1024 are respectively (2,3,4), (2,3,4), (3,15,60) and (11,52,205). The 2- and 5-pair slices are separate domain probes.

All ten questions report contamination influence. For error size, relative error size and overall agreement a response to genuine large errors is desirable. Their R2 targets require that response. The separate tie-break asks how much incidental bad data distort the assessment once competing metrics meet the same reaction standard.

Only outputs applicable to all four arrangements can win. The decision uses the following order.

1. Minimize cells failing any R1, R2 or R3 check. The thresholds are 0.99, 0.90 and 0.1.
2. Maximize the worst R2 reaction share over cells and checks.
3. Maximize the lowest native finite share across primary target and control levels and the scored stress probes. The constant and two-pair probes measure domain limits and are reported separately. A constant observation has no correlation or fitted slope.
4. Minimize the worst median rank shift from the good pair under observation or prediction spikes, across both sides and all three contamination levels.
5. Minimize the worst median rank shift from the one-SD centre to a near-zero centre across all three translations.

Stress tie-breaks use normal and heavy marginals. The skewed, zeros and bounded marginals have restricted support. On these cells the good prediction itself can cross a boundary, signed spikes can move either array outside support, and translating the mean can create negative observations. All stress probes on those cells are diagnostic. Each output reports native coverage by probe in `probe_finite_share` and the two diagnostic rank shifts by restricted cell in `restricted_probe_rank_shifts`. Primary target and control checks still use every applicable cell.

For each question and seed, the reference grid contains one score for every distinct target-chain level and baseline on that cell. Each probe score receives the fraction of grid values below it plus half the fraction equal to it. Steps 4 and 5 use the absolute difference of the paired ranks, the median across seeds, then the maximum across scored levels and cells. A shift of 0.2 spans one fifth of the target grid. Every output uses the same physical scenarios and a 0 to 1 scale. A strictly monotone change of score units or curvature preserves absolute rank shifts. Values beyond the same end of the grid share a rank. Undefined comparisons receive the worst score (JSON null). Rank shifts are rounded to six decimals for decisions. The ranking does not use a weak-to-strong response ratio, because a linear metric gets zero spread by construction.

Each family competes with the best complete evidence record from one eligible member. The summary lists all eligible members of the winning family, including members with narrower domains, and reports every member's native results individually. Distinct families with equal scores go to the user. Each question lists series-only exclusions and the reason. The core requires every listed winner to pass every primary cell and reach 99% definedness on the levels used in step 3.

### Which outputs carry the same information?

These relations follow from the library formulas on their common finite domain. No dataset can distinguish exact transforms as information given the stated normalization. Different implementations can still have different domains. R1 to R3 assess the actual output. Steps 4 and 5 use the family reference column. A synthetic numerical check exercises each declared transform on its shared finite domain before analysis. Each member retains its own native finite share in step 3.

| Question | Common quantity and conditions |
| --- | --- |
| Signed bias | MB and KGEdp[3] times observed SD. |
| Bias magnitude | Squared MB is MSD[1], BV[1], BDS[1] and KS[1] (decomposition names abbreviated here). NSEdecomposition[3] divides it by observed variance. MSPAEF[3] is absolute MB divided by observed IQR. These lose the bias sign. MAEdecomposition[1] is a weighted allocation and stays separate. |
| Spread | The SD ratio is KGE[2], KGEdp[2], LME[2], LCEf[2], WASPAEF[2] and INE[5]. A signed SMA slope can reverse sign. Squared SD difference and symmetric dispersion distance lose direction. |
| Gain | SBF, LME[4], LCEf[4] and INE[3] are the forward fitted slope. The reverse slope is a different fit. |
| Error size | MAE = MAGE = deterministic CRPS = MAEdecomposition[0] = twice PinballLoss at alpha 0.5. MSE = RMSE squared = SSE/n = RSE squared times (n-2)/n when n > 2. The seven MSE decomposition totals are MSD[0], SMA[2], BV[0], BDS[0], Quantile[0], MSEsystematic[0] and KS[0]. |
| Relative error | iqRMSE = MSPAEF[2]. At default p = 1, NMAEp = abs(MAD)/100, with the sign of MAD supplied by the observed mean. RRSE squared = RelSE. For *fixed observations*, RMSD, iqRMSE and RRSE all scale RMSE, and MAD, RAE and series-only MASE scale MAE. Their different reference scales matter across datasets, including at zero means or zero IQR. U2 omits the first residual and MRAE weights each residual separately. |
| Overall | Let Q = RelSE. EC = NSE = SS = NSEdecomposition[0] = 1-Q, RRSE = sqrt(Q), and NNSE = 1/(1+Q). Across questions LCE = 1-RAE. LCCC and lambda can separate when covariance is negative. |
| Distribution and pattern | The four distribution finalists have distinct formulas. The pattern winner BDSdecomposition[3] measures sequence error. SpearmanR, RNP[1] and Esp[1] measure the same rank correlation. KendallTau counts concordant pairs and is distinct. |

The 500-seed generation with 14 workers wrote 2,000,000 rows in 1,439 s (about 24 minutes). The 10-seed calibration run takes 44 s with 14 workers. The analysis of the 500-seed file takes about 72 s.


### Analysis memory

The reader projects the metric and bookkeeping columns and consumes the gzip stream in 2,048-row chunks. The generator writes consecutive rows for each cell. Analysis retains float64 precision for the strict R2 comparisons and releases each cell before processing the next. At 500 seeds, 82 rows per seed and 318 metric columns, the largest cell holds about 100 MiB of metric values. The measured peak resident memory of `analyse.py` on the 500-seed file is 2.1 GiB (`/usr/bin/time -l` on macOS). That figure includes pandas grouping and concatenation copies, seed matrices, accumulated diagnostics and Python libraries.
