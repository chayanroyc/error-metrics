[Home](../README.md) | [Usage](usage.md) | [Metrics](metrics.md) | [Ranking](ranking.md) | [Error sources](error-sources.md) | [Intervals](intervals.md) | [Weights](weights.md) | [Groups](groups.md) | [All pages](../README.md#documentation)

# How CORE_SET was chosen

`CORE_SET = ("MB", "MAE", "MRAE", "KGE[2]", "SBF", "KendallTau", "KSI", "BM")` holds one metric for each of eight questions about a prediction and its observation. A robustness test on synthetic paired data picked a winner for seven of the questions and found a tie on the eighth. In four questions (error size, spread, gain and pattern) the core set uses a different metric from the test winner, and on the tied question it picks one of the two tied metrics. This page gives the test, the winner and the core-set pick for each question, and the limits. The code is in `experiments/metric_robustness/`, and the numbers come from `results/summary.json` in that folder. Raw outputs are not in git, and the README in that folder says how to regenerate them.

## Selection rule for the core set

The core set takes the test winner when the winner can be called by a plain metric name. It takes the best standalone metric when the winner is a component of a tuple metric, such as `SMAdecomposition[3]`, because a standalone name returns one number and needs no index. Spread is the one exception. No standalone spread metric passed the test, so the core set takes a component. It takes `KGE[2]`, the ratio of the standard deviations (predictions over observations), and not the test winner `SMAdecomposition[0]`. `SMAdecomposition[0]` equals that ratio times the sign of the correlation. A prediction that varies at about 0.85 times the observed spread and is anti-correlated with the observations gives `SMAdecomposition[0]` = -0.847 and `KGE[2]` = 0.847. The sign belongs to the pattern question, so `KGE[2]` answers only the spread question. The seed redraw check below does not separate the two. `get_metrics` and `rank` accept a component name with square brackets, counting from 0.

## The test

The test covers 50 cells. Each cell is one combination of arrangement, size and marginal distribution.

- Arrangement and size: unordered samples (10, 30, 300, 1,000 values), time series (50, 365 steps), vertical profiles (20, 60 levels), and 2-D maps (10 by 10, 32 by 32).
- Marginal distribution: normal, skewed, heavy-tailed, zero-inflated, and bounded between 0 and 1.
- Seeds: 500 per cell, seeds 1000 to 1499. Seeds 100 to 109 form a separate calibration run.

A latent Gaussian field is mapped to the marginal (Cario and Nelson 1997). Map and profile fields use a Matern correlation with nu = 1.5 (Gomez et al. 2024, https://doi.org/10.1002/joc.8619).

Each cell damages the observations in one known way. The damages are offset, amplitude, shape (skew), noise (re-pairing by a noisy rank), shift (along the order), local (10 % of the points), unbalanced (60 % up, 40 % down), mixed (half up, half down), and error scaling. A proportional damage multiplies the predictions by 0.4 to 1.6. A units control multiplies both arrays by 0.1 or 10.

Three rules apply to every metric output. The thresholds 0.99, 0.9 and 0.1 are choices, not literature values.

- R1, defined: the output is finite in at least 99 % of the pairs at every damage level.
- R2, reacts: the output moves away from its perfect value at two damage levels in at least 90 % of the seeds. A signed bias output must also have the right sign.
- R3, ignores: under a damage that the question must ignore, the shift of the output is at most 0.1 times its shift under the largest target damage. This is the median of the ratio over the seeds.

Each of the ten questions has its own target and ignored damages. Only outputs that apply to all four arrangements can win. Outputs that need time order, such as `MASE`, are scored on series only and cannot win.

Outlier probes add spikes of 5 to 10 observed standard deviations with alternating signs to 1 %, 5 % or 20 % of the points. They are added once to the observations and once to the predictions. The test also runs samples of 2 and 5 points, a constant observation series, a plateau, 10 % missing pairs, and observation means of -1e-8, 0 and +1e-8. Each probe score is converted to a rank among the scores of the target damage levels, and the outlier rank shift is the worst median change of that rank (0 to 1, lower is better).

## Event questions

`EventScores` and `ClassScores` score a 2x2 table of events and need a cutoff. The test uses seven cutoffs taken from the observations of each pair: at or below the 1st, 10th and 25th percentiles, and at or above the 50th, 75th, 90th and 99th. The 1st and 99th apply only to cells with at least 1,000 points. Each (cell, cutoff) pair is one unit, and a unit fails when any rule fails.

Two questions use these units.

- Event frequency has one output, `EventScores[0]` (FBI, predicted events per observed event). It must react to offset, local and unbalanced damage and must ignore noise. The sign of FBI - 1 is checked for offset and local damage only. Unbalanced damage moves 60 % of the points up and 40 % down, which widens both tails, so FBI can rise on both sides and the check has no expected sign there. For a cutoff below, a positive offset gives fewer events, so FBI falls under 1 and the expected sign flips. With one output, the test lists it as the answer and runs no contest.
- Event agreement has ten outputs: CSI, ETS, HSS, PSS, ACC, F1, F2, MCC, MK and BA. It uses the targets of the overall question.

POD, FAR, POFD, TNR, NPV, FOR, LR- and SEDI are scored and reported, never ranked. One-sided scores cannot react on both sides of a perfect value, and SEDI is undefined when a table cell is 0. LR+ and DOR have no fixed ideal and are excluded.

A damage chain (one damage, one side) is skipped in a unit in two cases. A target chain is skipped when its smallest level changes the table in fewer than 90 % of the seeds. Any chain is skipped when the median realized event share at its neutral pair is more than twice or less than half of the intended share. In the zero-inflated marginal 40 % of the values are 0, so the 10th percentile is 0 and "at or below 0" holds for 40 % of the points. That is four times the intended 10 %, so the 10th-percentile cutoff is skipped there. `summary.json` lists every skipped chain with its reason.

In the 500-seed run, 253 units count for each event question. The cutoffs p10below, p25below, p75above, p90above, p50above, p1below and p99above are evaluated in 40, 50, 50, 50, 45, 8 and 10 cells. The table rule skips 416 chains for event frequency and 952 for event agreement. The share rule skips 84 and 152 chains, all in zero-inflated cells. For event agreement that is 126 chains at p10below, 25 at p1below and 1 at p25below. 17 units have no target chain left and are skipped whole. Neither question changes `CORE_SET`.

## How winners are decided

Metrics that carry the same information are grouped into one family, for example `MB` and `KGEdp[3]`. The best member of each family competes. Only evidence decides. A fixed order of five steps applies, and a step is used only when the earlier ones tie.

1. Fewest cells that fail R1, R2 or R3.
2. Highest worst-case R2 share.
3. Highest minimum finite share over the damage levels and the probes.
4. Lowest outlier rank shift.
5. Lowest near-zero-mean rank shift.

When two families tie on all five steps, the test reports a tie and does not pick. No metric order, README order or table order breaks a tie.

An output that is the property of its question passes by algebra. `MB` passes the bias question, and a standard-deviation ratio passes the spread question. The test shows which other candidates are undefined, have the wrong sign, or move under damages they should ignore. It does not show that the passing metric is the best way to measure the property.

## Results by question

| Question | Test winner | Core-set pick | Failed cells of the pick (of 50) |
| --- | --- | --- | ---: |
| Bias | `KGEdp[3]` and `MB` (one family) | `MB` | 0 |
| Error size | `SMAdecomposition[3]` | `MAE` | 0 |
| Relative error size | `MRAE` | `MRAE` | 0 |
| Spread | `SMAdecomposition[0]` | `KGE[2]` | 0 |
| Gain | `LCEf[5]` | `SBF` | 0 |
| Pattern | `BDSdecomposition[3]` | `KendallTau` | 5 |
| Distribution | tie of `KSI` and `BDSdecomposition[2]` | `KSI` | 0 |
| Overall | `BM` | `BM` | 1 |

- **Bias.** `KGEdp[3]` is `MB` divided by the observed standard deviation, so both are one family, and `MB` is the plain name. 9 of 27 outputs have 0 failed cells. `CRM`, `FB`, `MFB`, `GMB`, `MNB` and `MPE` fail all 50 cells.
- **Error size.** `SMAdecomposition[3]` wins at step 4 with an outlier rank shift of 0.94. `MAE`, `MAGE` and `CRPS` give identical results, with 0 failed cells and a shift of 0.97. The core set takes `MAE`, because `MAE` is a standalone metric and its shift is 0.03 higher. 19 of 26 outputs have 0 failed cells.
- **Relative error size.** `MRAE` has 0 failed cells and an outlier rank shift of 0.84. `MASE` and `U2` need time order and cannot win. `NMAEF` fails 39 cells. 12 of 27 outputs have 0 failed cells.
- **Spread.** `SMAdecomposition[0]`, the slope of the standardized major axis line, wins at step 4 with 0 failed cells, a worst-case R2 share of 1.0 and an outlier rank shift of 0.50. `KGE[2]`, the core-set pick, has 0 failed cells, a worst-case R2 share of 1.0 and an outlier rank shift of 0.56. `KGE[2]` belongs to the standard-deviation ratio family `INE[5] / KGE[2] / KGEdp[2] / LCEf[2] / LME[2] / WASPAEF[2]`, whose members share that shift. `SD`, `EV`, `VAF` and `CRMSE` fail all 50 cells, so no standalone metric in the candidate list passed. The core set therefore uses a component, and it takes the one that carries no sign of the correlation.
- **Gain.** `LCEf[5]` wins with an outlier rank shift of 0.43. `SBF` has 0 failed cells and a shift of 0.57. The core set takes `SBF` as the standalone metric. It is 0.14 less robust to outliers than the winner. `LME[4]`, `LCEf[4]` and `INE[3]` share the shift of `SBF`.
- **Pattern.** No output passed all cells. `BDSdecomposition[3]` fails 2 cells (`unordered-10-zeros` and `profile-20-zeros`). `KendallTau` and `SpearmanR` fail 5 cells each. `KendallTau` has a worst-case R2 share of 0.814 against 0.806 for `SpearmanR`, a difference of about 4 seeds in 500. The edge is weak. The core set takes `KendallTau` because it is a standalone name, so the pattern pick fails 5 cells while the spread pick fails none.
- **Distribution.** `KSI` and `BDSdecomposition[2]` tie on all five steps (0 failed cells, worst R2 share 1.0, outlier rank shift 0.94). The core set takes `KSI` because it can be called by name. The measurements do not prefer `KSI`.
- **Overall.** `BM` wins. No output has 0 failed cells. `BM` and `LCEf[0]` both fail 1 cell (`unordered-10-zeros`), reach a worst R2 share of 0.814, and have an outlier rank shift of 0.86. Step 3 separates them. The minimum finite share is 1.0 for `BM` and 0.0 for `LCEf[0]`, which gives no value for constant observations, for an observation mean of 0, and for some 2-point and 5-point samples (finite shares 0.632 and 0.616). The `decided_by` field in `summary.json` reads "lowest worst contamination response". It names the step that separates `BM` (0.86) from the nearest other family, `Rm` (0.94). It does not name the step that separates `BM` from `LCEf[0]`.
- **Event frequency.** `EventScores[0]` (FBI) is the only output, so it is the answer. It fails 184 of 253 units, all by R2. In 114 of them the first failure is a largest-versus-smallest comparison under offset or local damage. In 70 it is a smallest-versus-neutral comparison under unbalanced damage. FBI is 1 whenever predicted and observed event counts match, so it can stay at 1 while the table changes.
- **Event agreement.** `ClassScores[4]` (ACC) wins at step 1 with 154 failed units of 253. ETS and HSS fail 157, CSI and F1 fail 158, PSS and BA fail 158, and F2 fails 164. MCC and MK fail 243. The lead of ACC over the next family is 3 units. No output reaches a worst R2 share above 0.
- **Reported only.** POD fails 246 of 253 units, FAR 235, POFD 236, SEDI 253, TNR 236, NPV 246, FOR 246 and LR- 246.

## How stable are the winners

Two checks repeat the winner decision of the test. `experiments/metric_robustness/sensitivity.py` runs them on the same raw output, and the results are in `results/sensitivity_thresholds.json` and `results/sensitivity_seeds.json`. The README in that folder gives the command.

**Threshold check.** The test changes one threshold at a time and keeps the other two. The thresholds are choices, not literature values. Six variants run: R1 (defined share) 0.98 and 0.995 against 0.99, R2 (react share) 0.85 and 0.95 against 0.90, and R3 (ignore ratio) 0.05 and 0.2 against 0.1. Two variants change a winner.

- R2 at 0.85 changes event agreement from `ClassScores[4]` (ACC) to the family `ClassScores[5] / EventScores[4]` (F1 and CSI).
- R2 at 0.95 changes pattern from `BDSdecomposition[3]` to `KendallTau`.
- The R1 and R3 variants change no winner and no tie.

**Seed redraw check.** A redraw picks 500 seeds with replacement from the 500 seeds of the run. A seed drawn twice counts twice in every share, median and count, and the whole decision is repeated on the redrawn seeds. The check ran 200 redraws (`B` = 200). Each share below is the share of the 200 redraws.

![Bars of the share of the 200 redraws for each question. The same winner in all redraws: bias, pattern, error size, relative error size, overall and event frequency. Spread: same winner 7.5%, tie 74%, other winner 18.5%. Distribution: tie 100%. Gain: same winner 58%, tie 42%. Event agreement: same winner 92%, other winner 8%](figures/winner_stability.png)

A blue bar means that the winner of the test wins again. A grey bar means that it ties with other metrics. An orange bar means that other metrics win. For distribution, the test itself ends in a tie. The table names the winners.

| Question | Base winner | Wins | Ties | Another family wins |
| --- | --- | ---: | ---: | ---: |
| Bias | `KGEdp[3] / MB` | 100 % | 0 % | 0 % |
| Spread | `SMAdecomposition[0]` | 7.5 % | 74 % | 18.5 % |
| Distribution | tie of `BDSdecomposition[2]` and `KSI` | not applicable | 100 % | 0 % |
| Pattern | `BDSdecomposition[3]` | 100 % | 0 % | 0 % |
| Error size | `SMAdecomposition[3]` | 100 % | 0 % | 0 % |
| Relative error size | `MRAE` | 100 % | 0 % | 0 % |
| Gain | `LCEf[5]` | 58 % | 42 % | 0 % |
| Overall | `BM` | 100 % | 0 % | 0 % |
| Event frequency | `EventScores[0]` | 100 % | 0 % | 0 % |
| Event agreement | `ClassScores[4]` | 92 % | 0 % | 8 % |

What this means for each question:

- **Bias, pattern, error size, relative error size, overall, event frequency.** The base winner wins in all 200 redraws.
- **Distribution.** `KSI` and `BDSdecomposition[2]` tie in all 200 redraws. The evidence does not separate them.
- **Spread.** `SMAdecomposition[0]` wins outright in 7.5 % of the redraws. It ties with the family `INE[5] / KGE[2] / KGEdp[2] / LCEf[2] / LME[2] / WASPAEF[2]`, the standard-deviation ratio family, in 74 %. That family wins outright in the other 18.5 %. The evidence does not separate the slope of the standardized major axis line from the standard-deviation ratio. The core-set pick `KGE[2]` belongs to that family, which wins or ties in 92.5 % of the redraws. `SMAdecomposition[0]` wins or ties in 81.5 %.
- **Gain.** `LCEf[5]` wins in 58 % of the redraws. In the other 42 % it ties with the family `INE[3] / LCEf[4] / LME[4] / SBF`, which contains the core-set pick `SBF`. That family never wins outright.
- **Event agreement.** `ClassScores[4]` wins in 92 % of the redraws. The family `EventScores[5] / EventScores[6]` (ETS and HSS) wins in the other 8 %. Event agreement does not enter `CORE_SET`.

## Limits

- The data are synthetic. Each arrangement has one generator, and real series, profiles and maps can have other structure.
- The largest sample in the test has 1,024 points. `BM` and `dCor` compute their pairwise sums by sorting, so they need O(N) memory. `dCor` is not in the core set.
- In the skewed, zero-inflated and bounded marginals, damaged values can leave the natural range of the data. In these cells the stress probes are diagnostic and do not enter the decision.
- The thresholds 0.99, 0.9 and 0.1 and the 500-seed rule are choices of the test. A different threshold can change which outputs pass.
- A pass means the metric reacted to its target damage and ignored the others in these cells. It does not say how large a value is in practice.
- The code assigned 215 outputs from the 116 metrics that the library had at the time of the run. They include `A10` and `A20`, which are now `AIndex` with a tolerance of 0.1 and 0.2. 192 enter a question, 8 are reported only and 15 are excluded because they have no fixed ideal value or need a sweep of error composition. `coverage` in `summary.json` lists them.
