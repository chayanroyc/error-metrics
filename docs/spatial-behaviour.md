[Home](../README.md) | [Usage](usage.md) | [Metrics](metrics.md) | [Ranking](ranking.md) | [Error sources](error-sources.md) | [Intervals](intervals.md) | [Weights](weights.md) | [Groups](groups.md) | [All pages](../README.md#documentation)

# Spatial scores on synthetic maps (`spatial_behaviour`)

## What the experiment checks

The experiment measures how four map scores respond to three controlled differences between a model map and a reference map: the correlation between them (rho), the ratio of their standard deviations (lambda), and the gap between their means (delta). The scores are SPAEF, Esp, MSPAEF and WASPAEF. Each is called through `ErrorMetrics(predictions, observations)` with the model map as the predictions. Scores are expressed as distances, where lower is better and 0 is perfect: 1 minus the score for SPAEF, Esp and MSPAEF, and the value as returned for WASPAEF.

The experiment compares the library output with two published designs. The package does not import anything from the experiment. The code is in `experiments/spatial_behaviour/`. `run.py` regenerates every number on this page in about 50 seconds and writes `results/summary.json`.

Terms used below:

- Matérn correlation: a family of correlation functions for random fields. The parameter nu sets how smooth a sampled field is. Distance r is in grid steps.
- Random field: a set of values on a grid drawn so that nearby cells are correlated.
- Wasserstein distance: a distance between two sets of values, computed here by sorting each set and comparing values of equal rank.
- SD: standard deviation. Population SD means division by the number of values (ddof 0).
- Percentile band: the range between the 5th and 95th percentile of a score over repeated random maps.

## What the maps look like

![Five maps of 10 by 10 cells. The observation, then four predictions with their scores. Close match: SPAEF 0.86, WASPAEF 0.14. Same pattern, too high: SPAEF 0.72, WASPAEF 3.32. Same pattern, too flat: SPAEF 0.28, WASPAEF 0.72. Different pattern: SPAEF -0.34, WASPAEF 1.35](figures/spatial_behaviour_maps.png)

The first map, with the thick outline, is the observation (the reference map). The other four are predictions (model maps) with one kind of difference each. The maps are synthetic and come from the Karpasitis recipe below, with one random seed. The scores under each map are the values that the library returns: a perfect `SPAEF` is 1 and a perfect `WASPAEF` is 0.

- Close match: rho 0.9, lambda 1, delta 0.
- Same pattern, too high: delta 3, so every value is about 3 higher. `WASPAEF` reacts strongly and `SPAEF` only a little.
- Same pattern, too flat: lambda 0.3, so the high and low values are much weaker.
- Different pattern: rho -0.3, so the high and low values are in other places.

`experiments/spatial_behaviour/draw_maps.py` draws this picture.

## The two recipes

### Gomez et al. (2024)

Source: Gomez, Barboza, Hidalgo and Alfaro (2024), Int. J. Climatol. 44(13):4907-4924, [doi 10.1002/joc.8619](https://doi.org/10.1002/joc.8619), Sect. 2.2 (synthetic design).

| Item | Value |
|---|---|
| Grid | 5 × 5 cells, 100 states, so 2500 values per map |
| Matérn form | standard, $`\nu = 1.5`$: $`(1 + \sqrt{3} \, r) \exp(-\sqrt{3} \, r)`$ |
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
| Grid | 10 × 10 cells, one field realization per repeat, 100 values |
| Matérn form | as coded by the authors: $`s = \sqrt{2 \nu r}`$, $`C = \frac{2^{1-\nu}}{\Gamma(\nu)} \, s^{\nu} K_{\nu}(s)`$, with C = 1 at r = 0 ($`\nu = 1.5`$) |
| rho | -0.9, -0.3, 0.3, 0.9 |
| lambda | 0.3, 0.5, 0.7, 1.0, 1.3, 1.5, 1.8 |
| delta | 0, 1, 3 |
| Series | normal, and skewed |
| Repeats | 200 realizations per cell, median reported |

The authors' form takes the square root of the product $`2 \nu r`$. The standard form uses $`\sqrt{2 \nu}`$ times r. The two give different correlation decay, so the Karpasitis arm uses the code's form and the Gomez arm uses the standard form.

Construction (normal): the reference x is a multivariate normal field with mean 10, scaled so that the average variance is 1. Karpasitis et al. (2026), Sect. 3.1, use observations with mean 10 and SD 1. The model is

```math
y = \lambda \left( \rho \, (x - \bar x) + \sqrt{1 - \rho^2} \, A \, \mathrm{std}(x) \right) + \bar x + \delta
```

with A white noise and $`\bar x`$ the mean of x. Here rho and lambda hold in expectation, not exactly in each repeat.

Skewed: the branch follows the authors' code, which differs from their Eq. 15. In the code the reference is $`x_d = \exp(x - \bar x)`$ and the model is

```math
y = \exp\left( \lambda \left( \rho \, (L - \bar L) + \sqrt{1 - \rho^2} \, v \, \mathrm{std}(L) \right) \right) + \delta
```

with $`L = \ln x_d`$ and v white noise. The model is floored at 0. The bias is added after the exponential and no mean is added back.

## Pass rules

The rules and their constants are defined at the top of `run.py`. Each rule gives a yes or no outcome.

Gomez arm, band rules. A reading passes when it lies inside [5th percentile - 0.05, 95th percentile + 0.05] of the 100 seeds. The margin of 0.05 matches the reading precision.

- G1: library SPAEF (normal series) against Gomez Fig. 2, 60 readings.
- G2: library WASPAEF (normal series) against Gomez Fig. 4, 60 readings.
- G2-diag: a re-computation of WASPAEF, described under "WASPAEF centring", against Fig. 4. It is a diagnostic and not a pass rule. In the Gomez design it gives the same values as the library.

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

MSPAEF has the same formula as the authors' code, so its rules are reproductions. The SPAEF and Esp rules are qualitative because the library definitions differ from the authors' code. SPAEF here uses common histogram bins for both maps.

The Karpasitis arm has no WASPAEF rules. The library WASPAEF follows Gomez et al. (2024). The statements of Karpasitis et al. (2026) concern their own WSPAEF, which they compute differently, so they say nothing about the library. The experiment still computes WASPAEF on the Karpasitis maps and plots it.

## Results

Source: `experiments/spatial_behaviour/results/summary.json`. Python 3.10.8, numpy 1.26.4, scipy 1.15.2. No library warnings.

| Rule | Result | Detail |
|---|---|---|
| G1 | pass | 60 of 60 cells, largest miss 0 |
| G2 | pass | 60 of 60 cells, largest miss 0 |
| G2-diag | pass | 60 of 60 cells, largest miss 0 |
| K-M1, K-M2, K-M3 | pass | |
| K-S1 to K-S5 | pass | |
| K-E1 to K-E5 | pass | |

Karpasitis rules: 13 of 13 pass.

## WASPAEF centring

The paper's formula for phi (the Wasserstein term of WASPAEF) does not state how the series are centred. The library centres each series, scales it to SD 1 and keeps the mean gap. The mean gap is in units of the observation SD, so the score has no units. With this definition the library reproduces all 60 Fig. 4 readings (G2).

A definition that scales each series by its SD without subtracting its mean does not reproduce the figure. At rho 0.9, delta 0 and lambda 0.1 it gives a median of 90.0 across seeds, where the Fig. 4 reading is about 0.9: a series with mean 10 and SD 0.1 has mean 100 after scaling, and phi grows with the mean offset. It matches 12 of 60 readings, all at lambda 1.0.

The reference SD is 1 in the Gomez design, so the figures cannot tell raw units from observation SD units. The observation SD is the library's choice. Adding the same constant to both maps, or multiplying both by the same positive constant, leaves WASPAEF unchanged. The readings have a precision of about 0.05 and come from the figure, so the experiment does not show that this is the paper's method.

G2-diag (`waspaef_figure_reading` in `run.py`, not library code) adds each series' own mean back in raw units. In the Gomez design it equals the library value, so G2 and G2-diag both pass.

## Figures

The figures show the median over seeds as a line and the 5th to 95th percentile as a band, for the two series of each arm (normal and disturbed, or normal and skewed). Rows are delta values, columns are rho values, and the horizontal axis is lambda.

WASPAEF against Gomez Fig. 4 (normal series, log scale). The wide blue line is the library WASPAEF and the dashed orange line is the G2-diag re-computation, which coincide (median and 5th to 95th percentile band), triangles are the Fig. 4 readings.

![WASPAEF against Gomez Fig. 4](figures/spatial_behaviour_waspaef_vs_fig4.png)

Gomez arm, SPAEF. Triangles are the Fig. 2 readings.

![SPAEF, Gomez set-up](figures/spatial_behaviour_gomez_spaef.png)

<details>
<summary>Gomez arm: MSPAEF, Esp and WASPAEF (3 pictures)</summary>

![MSPAEF, Gomez set-up](figures/spatial_behaviour_gomez_mspaef.png)
![Esp, Gomez set-up](figures/spatial_behaviour_gomez_esp.png)
![WASPAEF, Gomez set-up](figures/spatial_behaviour_gomez_waspaef.png)

</details>

<details>
<summary>Karpasitis arm: SPAEF, MSPAEF, Esp and WASPAEF (4 pictures)</summary>

![SPAEF, Karpasitis set-up](figures/spatial_behaviour_karpasitis_spaef.png)
![MSPAEF, Karpasitis set-up](figures/spatial_behaviour_karpasitis_mspaef.png)
![Esp, Karpasitis set-up](figures/spatial_behaviour_karpasitis_esp.png)
![WASPAEF, Karpasitis set-up](figures/spatial_behaviour_karpasitis_waspaef.png)

</details>

## Limits

- All four scores receive flattened maps. Grid position does not enter them. Applying the same permutation to the cells of both maps leaves all four scores unchanged (`tests/test_spatial_behaviour_recipes.py`).
- The Matérn smoothness changes only the sampling noise of the sample correlation, SD ratio and histogram shape. The experiment therefore tests the three parameters (rho, lambda, delta) and the distribution shape, not spatial structure.
- Figure readings are made by eye, with a precision of about 0.05. The readings are in `paper_readings.json`.
- The disturbed transform exp(1 + 0.5 x') is a reading of the Gomez text, and the figures do not confirm it. In Gomez Fig. 2 the disturbed and undisturbed markers overlap. Here the disturbed SPAEF median sits 0.002 to 0.025 above the normal one.
- G2 is not an independent test. The library WASPAEF centring (see "WASPAEF centring") is chosen to match Fig. 4, so G2 confirms that definition and does not test it independently. The paper does not state the centring. The 0.05 margin of the G1 and G2 band rules matches the reading precision.
- The Karpasitis skewed branch follows the authors' code, which differs from their Eq. 15.
- The SPAEF, Esp and WASPAEF rules on the Karpasitis arm are qualitative because the library definitions differ from the authors' code.
- Gomez rho, lambda and delta hold exactly per repeat. Karpasitis rho and lambda hold in expectation.

## Reproduce

    cd experiments/spatial_behaviour
    python run.py
    python -m pytest ../../tests/test_spatial_behaviour_recipes.py

Seeds are a function of cell and repeat, so runs repeat exactly. `results/summary.json` is identical across reruns in the same environment and records the numpy and scipy versions. `results/raw.csv` is not tracked.
