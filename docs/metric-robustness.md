# How CORE_SET was chosen

> Status: the results on this page come from the first version of the test (40 seeds). An independent audit found that some passes in that version follow from the formulas, that rank-based metrics score the same on every value type, and that some damages change more than one property. A corrected test is in `experiments/metric_robustness/` and has not been run yet. `CORE_SET` will be reviewed against its results.

`CORE_SET = ("MB", "MAE", "SpearmanR", "AD", "LCE")` holds one scalar metric for each of five of six questions about a prediction and its observation. The sixth question, spread, was won by component `[2]` of the tuple metric `KGEdp` and is an add-on. Each winner passed every one of 40 kinds of synthetic paired data. This page gives the method, the result for each question, and the limits. The experiment is in `experiments/metric_robustness/`. The numbers come from `results/summary.json` in that folder. Raw outputs are not in git, and the README in that folder says how to regenerate them.

## Method

The experiment builds 40 cells, each one combination of three choices:

- Arrangement: unordered samples, time series, vertical profiles, or 2-D maps. Each has two sizes: 30 and 300 values, 50 and 365 steps, 20 and 60 levels, or maps of 10 by 10 and 32 by 32.
- Marginal distribution: normal, skewed, heavy-tailed, zero-inflated (40 % zeros), or bounded between 0 and 1.
- Seed: 40 seeds (0 to 39) per cell.

A latent Gaussian field is mapped to the marginal distribution (Cario and Nelson 1997). Map and profile fields use a Matern correlation with nu = 1.5 (Gomez et al. 2024, https://doi.org/10.1002/joc.8619). The series use a seasonal cycle plus an AR(1) process.

Each observed sample is damaged in one known way, and every damage level in one (cell, seed) shares its random draws:

| Damage | Levels | What it does |
| --- | --- | --- |
| offset | -2, -1, -0.5, -0.25, 0.25, 0.5, 1, 2 | adds a constant to the latent field |
| amplitude | 0.2, 0.4, 0.6, 0.8, 1.25, 1.5, 2, 3 | multiplies the latent anomaly |
| shape | -1.5, -1, -0.5, -0.25, 0.25, 0.5, 1, 1.5 | changes the skew of the values and keeps their ranks |
| noise | 0.2, 0.4, 0.6, 0.8, 0.9 | reassigns the observed values by the rank of a noisy latent field |
| shift | 1, 2, 3, 5 steps | moves the values along the order, scored on the overlap |
| scaling | 1.5, 2, 3 | multiplies the errors of the noise 0.6 pair |

Three rules apply to each metric output, question, and cell. The thresholds are constants at the top of `experiments/metric_robustness/analyse.py`, fixed before any result was read.

- R1, defined: the output is finite in at least 99 % of the pairs.
- R2, reacts to its own damage: for each target damage and each side, the smallest level must be farther from the ideal value than the undamaged reference, and the largest level farther than the smallest, in at least 90 % of seeds. For bias, the sign must also be right at every level. The rule compares only these levels, so it shows that a metric reacts. It does not show that the metric grows steadily with the damage.
- R3, ignores damages it should ignore: under a must-ignore damage, the median shift of the output is at most 0.1 times its median shift under the target damage.

A cell fails an output if any rule fails. The winner is ranked first by fewest failed cells. Every winner here has 0 failed cells.

## The six questions

| Question | Target damages (R2) | Ignored damages (R3) | Candidates |
| --- | --- | --- | --- |
| bias | offset | noise | metrics of aspect bias |
| spread | amplitude | noise | metrics of aspect spread, plus the standard-deviation-ratio components `KGE[2]`, `KGE2012[2]`, `KGEdp[2]` |
| distribution | shape, amplitude | noise | metrics of aspect distribution shape |
| pattern | noise, shift | offset, amplitude, shape | metrics of aspect association |
| error size | scaling, offset | none | accuracy metrics in the units of the data |
| overall | offset, amplitude, shape, noise, shift | none | efficiency and composite scores; for a tuple, only component `[0]`, and only when its docstring names `[0]` as the metric itself |

Shift applies only to ordered arrangements. Metrics that need time order are scored only on series.

## Results

For bias, spread, and distribution, the damage to ignore is noise. Noise only reorders the observed values, so R3 holds by construction for those three questions. R1 and R2 decided them.

| Question | Candidates | Pass all 40 cells | Winner | Decided by |
| --- | --- | --- | --- | --- |
| bias | 11 | `MB` | `MB` | fewest failed cells |
| spread | 7 | `KGE[2]`, `KGEdp[2]` | `KGEdp[2]` | fewest `requires_*` flags |
| distribution | 6 | `AD` | `AD` | fewest failed cells |
| pattern | 6 | `SpearmanR`, `KendallTau` | `SpearmanR` | README order |
| error size | 7 | `MAE`, `RMSE`, `ME`, `MAGE`, `RSE`, `CRPS` | `MAE` | README order |
| overall | 25 | `LCCC`, `EC`, `CI`, `NSE`, `NNSE`, `KGEdp[0]`, `LCE`, `CPI`, `SS`, `lambda`, `MSPAEF[0]`, `WASPAEF[0]` | `LCE` | README order |

Failed cells for the metrics that did not pass, out of 40:

- bias: `CRM` 16, `FB` 16, `MFB` 16, `MBD` 16, `MBF` 16, `NMBF` 16, `GMB` 12, `MNB` 40, `TS` 40, `MPE` 40.
- spread: `EV`, `SD`, `VAF`, and `CRMSE` fail all 40 cells, `KGE2012[2]` fails 9. `EV`, `VAF`, and `CRMSE` fail R3, because added noise changes them.
- distribution: `SUSE` 1, `KSI` 11, `PHI` 22, `OVER` 39, `KLD` 40.
- pattern: `R`, `R2`, `SBF`, and `dCor` fail all 40 cells. All four fail R3. Every damage that this question must ignore (offset, amplitude, shape) keeps the ranks by construction, so only rank correlations can pass. The result follows from defining pattern as order. It is not a finding about `R` or `dCor`, which measure other things.
- error size: `MedAE` fails 1 cell, a zero-inflated one, where it does not react to the damage.
- overall: `EV`, `VAF`, and `TSS` fail 8 cells, `DE[0]` 2, `KGE[0]` 13, `KGE2012[0]` 14, `U95` 14, `LME[0]` 17, `LCEf[0]` 13, `RED` 13, `RNP[0]` 15, `Esp[0]` 22, `SPAEF[0]` 24. Most failures are in the normal and heavy-tailed cells.

`KGEdp` is a tuple metric, and it is not in `CORE_SET`. The spread question was won by its component `[2]`, the ratio of standard deviations. `get_metrics(["KGEdp"])` returns all four components. Component `[1]` is the Pearson correlation, which failed the pattern question in all 40 cells. A bare `"KGEdp"` in `rank` is scored by component `[0]`, an overall score, so it gives no spread score. Pass `"KGEdp[2]"` to `rank` to rank by the ratio of standard deviations.

## Ties and how they were broken

The winner order was declared before the full run: (1) fewest failed cells, (2) fewest `requires_*` flags, (3) lowest outlier sensitivity, (4) scalar before tuple component, (5) the output listed first in the root `README.md` row "I want to know..." for that question.

- spread: `KGE[2]` and `KGEdp[2]` both pass all cells. `KGEdp[2]` has fewer `requires_*` flags (step 2).
- pattern: `SpearmanR` and `KendallTau` are tied through step 4. The README row lists `SpearmanR` first (step 5).
- error size: `MAE`, `MAGE`, and `CRPS` are tied through step 4. The other three passing metrics are removed in steps 2 to 4. The README row lists `MAE` first (step 5).
- overall: `LCE` and `CPI` are tied through step 4. The README row lists `LCE` and does not list `CPI` (step 5).

Bias and distribution were decided at step 1. `MAE`, `SpearmanR`, and `LCE` were chosen by README order from the tied sets {`MAE`, `MAGE`, `CRPS`}, {`SpearmanR`, `KendallTau`}, and {`LCE`, `CPI`}. The other members pass equally well.

## Limits

- The data are synthetic. No real observation or model output was used.
- Each arrangement has one generator. Real series, profiles, and maps can have other structure.
- The R2 two-point rule, the rule that the overall question uses only component `[0]`, and the README-order tie step were set after a calibration run on seeds 100 to 109 and before the full run on seeds 0 to 39.
- In the zero-inflated cells, offset, amplitude, and shape keep the observed zero pattern. Noise, shift, and error scaling move the zeros along with the values.
- Outliers were not tested as a separate damage. The heavy-tailed marginal is the only test of large values.
- A pass means the metric reacted to its target damage and ignored the others in these cells. It does not say how large a given value is in practice.
- The earlier study, [docs/metric-selection.md](metric-selection.md), covers time series only.
