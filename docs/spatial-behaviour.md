# Spatial scores on synthetic maps (`spatial_behaviour`)

## What the experiment checks

The experiment measures how four map scores respond to three controlled differences between a model map and a reference map: the correlation between them (rho), the ratio of their standard deviations (lambda), and the gap between their means (delta). The scores are SPAEF, Esp, MSPAEF and WASPAEF. Each is called through `ErrorMetrics(predictions, observations)` with the model map as the predictions. Scores are expressed as distances, where lower is better and 0 is perfect: 1 minus the score for SPAEF, Esp and MSPAEF, and the value as returned for WASPAEF.

The experiment compares the library output with two published designs. Nothing in the experiment is imported by the package. The code is in `experiments/spatial_behaviour/`; `run.py` regenerates every number on this page in about 50 seconds (`results/summary.json`).

Terms used below:

- Matérn correlation: a family of correlation functions for random fields. The parameter nu sets how smooth a sampled field is. Distance r is in grid steps.
- Random field: a set of values on a grid drawn so that nearby cells are correlated.
- Wasserstein distance: a distance between two sets of values, computed here by sorting each set and comparing values of equal rank.

## The two recipes

### Gomez et al. (2024)

Source: Gomez, Barboza, Hidalgo and Alfaro (2024), Int. J. Climatol. 44(13):4907-4924, [doi 10.1002/joc.8619](https://doi.org/10.1002/joc.8619), Sect. 2.2 (synthetic design).

| Item | Value |
|---|---|
| Grid | 5 x 5 cells, 100 states, so 2500 values per map |
| Matérn form | standard, nu = 1.5: (1 + sqrt(3) r) exp(-sqrt(3) r) |
| rho | -0.9, -0.3, 0.3, 0.9 |
| lambda (SD ratio, model over reference) | 0.1, 0.7, 1.0, 1.3, 1.9 |
| delta (mean gap, raw units) | 0, 1, 5 |
| Series | normal, and disturbed |
| Repeats | 100 seeds per cell |

Construction: the reference and an independent partner field are standard Matérn fields with unit variance. The model map is built from the part of the partner that is at right angles to the reference, so rho, lambda (population SD, ddof 0) and delta are met exactly in every repeat. The reference has mean 10 and SD 1. The model has mean 10 + delta and SD lambda. The paper sets x = u / s_u + c and y = lambda w / s_w + c + delta with c = 10, "because of the issues related to some indicators when the mean is close to 0" (Sect. 2.2).

The disturbed series applies the transform exp(1 + 0.5 x') to the reference field x' before scaling. This is a reading of the paper's text ("log-normal transformation applied to x'"), not a formula printed in the paper.

### Karpasitis et al. (2026)

Source: Karpasitis, Hadjinicolaou and Zittis (2026), Geosci. Model Dev. 19:345-367, [doi 10.5194/gmd-19-345-2026](https://doi.org/10.5194/gmd-19-345-2026), Sect. 2.2-2.4 and 3.1, together with the authors' script `Metric_evaluation.py` ([Zenodo 10.5281/zenodo.15094921](https://doi.org/10.5281/zenodo.15094921), CC BY 4.0).

| Item | Value |
|---|---|
| Grid | 10 x 10 cells, one field realization per repeat, 100 values |
| Matérn form | as coded by the authors: s = sqrt(2 nu r), C = 2^(1-nu) / Gamma(nu) s^nu K_nu(s), with C = 1 at r = 0 (nu = 1.5) |
| rho | -0.9, -0.3, 0.3, 0.9 |
| lambda | 0.3, 0.5, 0.7, 1.0, 1.3, 1.5, 1.8 |
| delta | 0, 1, 3 |
| Series | normal, and skewed |
| Repeats | 200 realizations per cell, median reported |

The authors' form takes the square root of the product 2 nu r. The standard form uses sqrt(2 nu) times r. The two give different correlation decay, so the Karpasitis arm uses the code's form and the Gomez arm uses the standard form.

Construction (normal): the reference x is a multivariate normal field with mean 10, scaled so that the average variance is 1. Karpasitis et al. (2026), Sect. 3.1, use observations with mean 10 and SD 1. The model is y = lambda (rho (x - mean x) + sqrt(1 - rho^2) A std(x)) + mean x + delta, with A white noise. Here rho and lambda hold in expectation, not exactly in each repeat.

Skewed: the branch follows the authors' code, which differs from their Eq. 15. In the code the reference is x_d = exp(x - mean x), the model is exp(lambda (rho (L - mean L) + sqrt(1 - rho^2) v std L)) + delta with L = log x_d and v white noise, and the model is floored at 0. The bias is added after the exponential and no mean is added back.

## Pass rules

The rules and their constants are fixed at the top of `run.py`. Each is a yes or no outcome.

Gomez arm, band rules. A reading passes when it lies inside [5th percentile - 0.05, 95th percentile + 0.05] of the 100 seeds. The margin of 0.05 matches the reading precision.

- G1: library SPAEF (normal series) against Gomez Fig. 2, 60 readings.
- G2: library WASPAEF (normal series) against Gomez Fig. 4, 60 readings.
- G2-diag: a re-computation of WASPAEF described under "Key finding" against Fig. 4. This is a diagnostic and not a pass rule.

Karpasitis arm, behaviour rules. Each uses the median over the 200 realizations. "Argmin" is the lambda with the lowest score.

| Rule | Statement | Status of the rule |
|---|---|---|
| K-M1 | MSPAEF argmin at lambda 1, or a near-plateau (spread over lambda 0.7, 1.0, 1.3 below 2% of the value at 1), for normal and skewed, every rho and delta. The plateau clause was never needed: every case has its minimum exactly at lambda 1 | reproduction |
| K-M2 | MSPAEF bias-sensitive: at lambda 1, delta 3 scores worse than delta 1, which scores worse than delta 0, every rho, normal and skewed | reproduction |
| K-M3 | MSPAEF decreases with rho at lambda 1 (normal, every delta) | reproduction |
| K-S1 | SPAEF normal, delta 0: argmin at lambda 1 for every rho | qualitative |
| K-S2 | SPAEF normal, delta 3, rho 0.9: argmin above 1 | qualitative |
| K-S3 | SPAEF skewed, delta 1 and 3, rho 0.9: argmin above 1 | qualitative |
| K-S4 | SPAEF decreases with rho (normal, delta 0, lambda 1) | qualitative |
| K-S5 | SPAEF less bias-sensitive than MSPAEF: mean swing between delta 0 and 3 below 0.5 of MSPAEF's | qualitative |
| K-E1 to K-E5 | the same five statements for Esp (K-E3 also requires skewed delta 3 argmin above 1 for every rho) | qualitative |
| K-W1 | WASPAEF normal: argmin at lambda 1 for every rho and delta | qualitative |
| K-W2 | WASPAEF skewed, delta 3: argmin below 1 for every rho | qualitative |
| K-W3 | WASPAEF bias-sensitive (normal) | qualitative |
| K-W4 | WASPAEF decreases with rho (normal, delta 0, lambda 1) | qualitative |

MSPAEF has the same formula as the authors' code, so its rules are reproductions. The SPAEF, Esp and WASPAEF rules are qualitative because the library definitions differ from the authors' code. SPAEF here uses common histogram bins for both maps. WASPAEF here is the Gomez form, which Karpasitis et al. call WSPAEF and compute differently (see the `WASPAEF` docstring in `error_metrics/core.py`).

## Results

Source: `experiments/spatial_behaviour/results/summary.json`. Python 3.10.8, numpy 1.26.4, scipy 1.15.2. No library warnings.

| Rule | Result | Detail |
|---|---|---|
| G1 | pass | 60 of 60 cells, largest miss 0 |
| G2 | fail | 12 of 60 cells, largest miss 134.9 |
| G2-diag | pass | 60 of 60 cells, largest miss 0 |
| K-M1, K-M2, K-M3 | pass | |
| K-S1 to K-S5 | pass | |
| K-E1 to K-E5 | pass | |
| K-W1 | fail | at delta 3 the WASPAEF argmin is lambda 1.3 for every rho |
| K-W2 | fail | at skewed delta 3 the argmin is lambda 1.3, not below 1, for every rho |
| K-W3, K-W4 | pass | |

Karpasitis rules: 15 of 17 pass. The two failures are WASPAEF rules.

The 12 cells that pass in G2 are all at lambda 1.0, one for each combination of rho and delta.

## Key finding: library WASPAEF does not reproduce Gomez Fig. 4

At rho 0.9, delta 0 and lambda 0.1, the library WASPAEF has median 90.0 across seeds, and the Fig. 4 reading is about 0.9.

Cause. The library computes phi from each series divided by its own SD without subtracting its mean. A series with mean 10 and SD lambda becomes a series with mean 10 / lambda after scaling. With the reference at SD 1 and the model at SD 0.1, the two scaled means are 10 and 100, and phi is about 90. Fig. 4 shows no such growth.

The library WASPAEF therefore depends on the mean offset. Adding the same constant to both maps changes its value, because phi divides by the SD without centring. Gomez Fig. 4 behaves as if the offset does not matter. The design uses the offset c = 10 (Sect. 2.2, quoted above).

Tested reading. The formula for phi in the paper does not state how the series are centred. One reading reproduces all 60 Fig. 4 readings (G2-diag): z-score each series (subtract the mean, divide by the SD), add back that series' own mean, then sort and average the squared differences. The code is `waspaef_figure_reading` in `run.py`, and it is not part of the library. This reading is an inference from the figure, not a formula stated in the paper, and the readings have a precision of about +-0.05. The experiment does not show that it is the paper's method.

Open point. The figures cannot show whether the mean gap belongs in raw units or in units of the observation SD. The reference SD is 1 in the design, so both give the same numbers. A design with a reference SD other than 1 would separate them.

K-W1 and K-W2 compare the library WASPAEF with statements that Karpasitis et al. (2026), Sect. 3.1, make about their own WSPAEF, which is computed differently. K-W1 (normal series): at delta 3 the measured minimum is at lambda 1.3. The arithmetic (10 + 3) / lambda close to 10 near lambda 1.3 fits this, approximately, because the sample SD of the reference is not exactly 1. K-W2 (skewed series, reference exp(x - mean x)): that arithmetic does not apply, and the cause of the minimum at lambda 1.3 is not identified.

Status: `wasserstein_spatial_efficiency` is unchanged. Changing it is a separate decision. The library docstring states the current reading (each series divided by its own SD, not centred).

## Figures

The figures show the median over seeds as a line and the 5th to 95th percentile as a band, for the two series of each arm (normal and disturbed, or normal and skewed). Rows are delta values, columns are rho values, and the horizontal axis is lambda.

WASPAEF against Gomez Fig. 4 (normal series, log scale). Lines are the library WASPAEF and the Fig. 4 re-computation (median and 5th to 95th percentile band), triangles are the Fig. 4 readings.

![WASPAEF against Gomez Fig. 4](figures/spatial_behaviour_waspaef_vs_fig4.png)

Gomez arm, SPAEF. Triangles are the Fig. 2 readings.

![SPAEF, Gomez set-up](figures/spatial_behaviour_gomez_spaef.png)

Gomez arm, other scores.

![MSPAEF, Gomez set-up](figures/spatial_behaviour_gomez_mspaef.png)
![Esp, Gomez set-up](figures/spatial_behaviour_gomez_esp.png)
![WASPAEF, Gomez set-up](figures/spatial_behaviour_gomez_waspaef.png)

Karpasitis arm.

![SPAEF, Karpasitis set-up](figures/spatial_behaviour_karpasitis_spaef.png)
![MSPAEF, Karpasitis set-up](figures/spatial_behaviour_karpasitis_mspaef.png)
![Esp, Karpasitis set-up](figures/spatial_behaviour_karpasitis_esp.png)
![WASPAEF, Karpasitis set-up](figures/spatial_behaviour_karpasitis_waspaef.png)

## Limits

- All four scores receive flattened maps. Grid position does not enter them. Applying the same permutation to the cells of both maps leaves all four scores unchanged (`tests/test_spatial_behaviour_recipes.py`).
- The Matérn smoothness changes only the sampling noise of the sample correlation, SD ratio and histogram shape. The experiment therefore tests the three dials (rho, lambda, delta) and the distribution shape, not spatial structure.
- Figure readings are made by eye, with a precision of about 0.05. The readings are in `paper_readings.json`.
- The disturbed transform exp(1 + 0.5 x') is a reading of the Gomez text, and the figures do not confirm it. In Gomez Fig. 2 the disturbed and undisturbed markers overlap. Here the disturbed SPAEF median sits 0.002 to 0.025 above the normal one.
- G1 and G2 are not blind tests. A scratch run on a few Gomez cells showed SPAEF matching Fig. 2 and WASPAEF missing Fig. 4 before the two rules and their 0.05 margin were set. The Karpasitis rules were set before any Karpasitis run.
- The Karpasitis skewed branch follows the authors' code, which differs from their Eq. 15.
- The SPAEF, Esp and WASPAEF rules on the Karpasitis arm are qualitative because the library definitions differ from the authors' code.
- Gomez rho, lambda and delta hold exactly per repeat. Karpasitis rho and lambda hold in expectation.

## Reproduce

    cd experiments/spatial_behaviour
    python run.py
    python -m pytest ../../tests/test_spatial_behaviour_recipes.py

Seeds are a function of cell and repeat, so runs repeat exactly. `results/summary.json` is identical across reruns in the same environment; it records the numpy and scipy versions. `results/raw.csv` is not tracked.
