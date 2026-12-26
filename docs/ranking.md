[Home](../README.md) | [Usage](usage.md) | [Metrics](metrics.md) | [Ranking](ranking.md) | [Error sources](error-sources.md) | [Intervals](intervals.md) | [Weights](weights.md) | [Groups](groups.md) | [All pages](../README.md#documentation)

# Ranking candidates

`rank` scores each candidate with library metrics and orders the candidates. A candidate is one set of predictions, for example one model. `rank_table` orders a table `{candidate: {metric: value}}` that you already have, the shape `get_metrics` returns. Both return a `RankResult`.

```python
rank(candidates, observations, metrics, method="promethee", normalization="vector", weights=None,
     params=None, nan_policy="drop_candidate", stability=False, n_draws=1000, seed=None,
     p=2.0, ideals=None, n_resamples=None, blocks=None, v=0.5, w_plus=0.5, promethee_thresholds=None,
     spotis_bounds=None, point_weights=None, groups=None, summary="mean")
rank_table(scores, metrics=None, method="promethee", normalization="vector", weights=None,
           ideals=None, nan_policy="drop_candidate", stability=False, n_draws=1000, seed=None, p=2.0,
           v=0.5, w_plus=0.5, promethee_thresholds=None, spotis_bounds=None)
```

Every candidate must have the shape of the observations, and `rank` does not pair data by position when they carry labels: two pandas objects need equal indexes, and two xarray DataArrays equal dims and coordinates, or `rank` raises `ValueError` and asks you to align them first, for example `pred = pred.reindex(obs.index)`. If only one input has an index, the values pair by position. `point_weights` gives each pair a weight, the same for every candidate. A metric without a weighted form raises `ValueError`, unless the weights are all equal. See [Weights for each pair](weights.md). `point_weights` is unrelated to `weights`, which weights the metrics. `metrics` is required for `rank`. For `rank_table`, `None` uses every metric of the first candidate. `params` is `{abbreviation: {keyword: value}}`, passed to `get_metrics`, for example `{"QuantileDecomposition": {"n_bins": 6}}`. `groups` and `summary` rank the candidates on a summary of per-group scores. See [Scores per group](#scores-per-group-groups-summary). `summary` needs `groups` and raises `ValueError` without it. `rank_table` accepts the output of `get_metrics` with component names such as `"KGE[2]"`.

- [Example](#example)
- [What happens to each metric](#what-happens-to-each-metric)
- [Choosing a method](#choosing-a-method)
- [Weights, NaN and edge cases](#weights-nan-and-edge-cases)
- [Stability report (stability=True)](#stability-report-stabilitytrue)
- [Data resampling (n_resamples, blocks)](#data-resampling-n_resamples-blocks)
- [Scores per group (groups, summary)](#scores-per-group-groups-summary)
- [Reading the printout](#reading-the-printout)
- [Rank grid and figure](#rank-grid-and-figure)
- [Not supported](#not-supported)
- [References](#references)

## Example

One metric can favor one candidate and another metric a different one, so `rank` uses all the metrics you choose. Pass `list(CORE_SET)` as a start.

The example is a series of 120 values `y` (a smooth signal plus noise) and four candidates, each with one kind of error. `"biased"` has the right shape and values 20% too high. `"too smooth"` has the peaks flattened halfway to the mean. `"shifted"` has the right values, 4 points late. `"noisy"` is unbiased with random scatter. It ranks on `list(CORE_SET)`, with the data-resampling check on blocks of 10 points. The autocorrelation of `y` is 0.95 at a lag of 1 point, 0.58 at 4 points and 0.24 at 6 points, so neighbouring points are strongly correlated, and a block of 10 keeps them together.

```python
import numpy as np
from error_metrics import CORE_SET, rank

rng = np.random.default_rng(42)
n = 120
t = np.arange(n)
y = 10 + 3 * np.sin(2 * np.pi * t / 40) + 2 * np.sin(2 * np.pi * t / 17 + 1) + rng.normal(0, 0.5, n)

candidates = {
    "biased": 1.2 * y,                                # right shape, values 20% too high
    "too smooth": y.mean() + 0.5 * (y - y.mean()),    # peaks flattened halfway to the mean
    "shifted": y[np.clip(t - 4, 0, n - 1)],           # right values, 4 points late
    "noisy": y + rng.normal(0, 1.0, n),               # unbiased, random scatter
}
result = rank(candidates, y, list(CORE_SET), stability=True, blocks=10, seed=0)
print(result)
print()
print(result.rank_grid())
```

```text
Ranking of 4 candidates on 8 metrics (PROMETHEE II, higher is better)
Metrics: MB, MAE, MRAE, KGE[2], SBF, KendallTau, KSI, BM

  #  candidate   score
  1  noisy       +1.50
  2  too smooth  +0.38
  3  shifted     -0.50
  4  biased      -1.38

Verdict: 'noisy' is best, unless some metrics matter much more than others ('too smooth' is first in 12% of the random weightings)

How robust is this?
  ✓ All 7 ranking methods pick 'noisy'
  ✓ Resampled data: 'noisy' first in 100% of 1000 resamples  (blocks of 10 points)
  ✓ Dropping any one metric: 'noisy' still first
  ✓ Dropping any one candidate: order of the others unchanged
  ~ Random metric weights: 'noisy' first in 85%, 'too smooth' 12%, 'shifted' 2%, 'biased' <1%  (1000 draws)
  · No candidate is dominated by another

Notes (1): Ratio metrics KGE[2] are scored by |ln(value)|, so a ratio of 2 and a ratio of 0.5
  are equally far from perfect.

candidate   MB  MAE  MRAE  KGE[2]  SBF  KendallTau  KSI  BM  PROMETHEE II  mean rank  TOPSIS  TOPSIS (Kuo)  distance to perfect  SyI  VIKOR
noisy        2    1     2       2    1           3    2   1             1          1       1             1                    1    1      1
too smooth   1    2     1       4    4           1    3   2             2          2       3             3                    2    2      2
shifted      3    3     3       1    3           4    1   4             3          3       2             2                    3    3      3
biased       4    4     4       3    2           1    4   3             4          4       4             4                    4    4      4
```

The code below draws each candidate with the observations, in the order of the ranking.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(9, 5), sharex=True, sharey=True, layout="constrained")
for ax, name in zip(axes.flat, result.order):
    ax.plot(t, y, color="black", linewidth=2.6, label="observations")
    ax.plot(t, candidates[name], color="C0", linewidth=1.4, label="candidate")
    ax.set_title(f"{result.ranks[name]}. {name}")
fig.supxlabel("time step")
fig.supylabel("value")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False)
fig.savefig("candidates.png", transparent=True, bbox_inches="tight")
```

![Four panels with the observations as a thick black line and one candidate as a thin blue line. Rank 1, noisy: close to the observations with random scatter. Rank 2, too smooth: the peaks are too small. Rank 3, shifted: the right shape, 4 points late. Rank 4, biased: the right shape, 20% too high](figures/rank_candidates_example.png)

To read the printout:

- The table lists the best candidate first. The default method, PROMETHEE II, scores each candidate by a net flow, and a higher score is better. For n candidates the score is n + 1 - 2 × (mean rank over the metrics), so `'noisy'`, with a mean rank of 1.75 over the 8 metrics, scores 4 + 1 - 2 × 1.75 = 1.50.
- The `Notes` line appears because `KGE[2]` is a ratio. A ratio metric is scored by the distance of its logarithm from 0, so a ratio of 2 and a ratio of 0.5 are equally far from the perfect value 1.
- Different metrics prefer different candidates. `'too smooth'` has the smallest `MB` and `MRAE`, and `'biased'` is last on `MB`, `MAE`, `MRAE` and `KSI`.
- `Verdict` is one sentence. Here `'noisy'` is best unless some metrics matter much more than others, because `'too smooth'` is first in 12 percent of the random weightings.
- `How robust is this?` appears with `stability=True`. ✓ means the check agrees with the first candidate, ~ means mixed, and · is information only. Here all 7 methods, the 1000 resamples (blocks of 10 contiguous points), dropping any one metric and dropping any one candidate agree. Only the random weights are mixed: `'noisy'` is first in 85 percent of them. The last · line says no candidate is dominated, that is, no candidate is beaten by another on every metric.
- The last table is `result.rank_grid()`: the rank on each metric and under each method, 1 is best. The methods agree on the winner and on last place. TOPSIS and TOPSIS (Kuo) put `'shifted'` second, and the other five methods put `'too smooth'` second. SPOTIS has no column because `MB`, `MAE`, `MRAE`, `KGE[2]`, `SBF` and `KSI` have no fixed range.

### Models with mixed errors

Each candidate above has one kind of error, which makes the ranking easy to check by eye. A real model often has several errors at once. This example uses the same observations `y` and gives each candidate two errors. The code continues from the example above.

```python
from error_metrics import error_sources

rng = np.random.default_rng(0)
late = y[np.clip(t - 2, 0, n - 1)]                                        # 2 points late
mixed = {
    "noisy + biased": 1.1 * y + rng.normal(0, 0.7, n),                    # 10% too high, random scatter
    "too smooth + noisy": y.mean() + 0.6 * (y - y.mean()) + rng.normal(0, 1.8, n),
    "shifted + biased": 1.1 * late,
    "shifted + too smooth": y.mean() + 0.7 * (late - y.mean()),
}
mixed_result = rank(mixed, y, list(CORE_SET), stability=True, blocks=10, seed=0)
print(mixed_result)
print()
print(mixed_result.rank_grid())
print()
print(error_sources(mixed["shifted + too smooth"], y, max_lag=6, seed=0))
```

```text
Ranking of 4 candidates on 8 metrics (PROMETHEE II, higher is better)
Metrics: MB, MAE, MRAE, KGE[2], SBF, KendallTau, KSI, BM

  #  candidate             score
  1  noisy + biased        +0.75
  2  shifted + too smooth  +0.38
  3  too smooth + noisy    -0.50
  4  shifted + biased      -0.62

Verdict: 'noisy + biased' is best, but not firmly: 'shifted + too smooth' is first when SBF or KendallTau is left out and in 29% of the random weightings and in 14% of the resamples; 'too smooth + noisy' is first under TOPSIS and TOPSIS (Kuo) and in 10% of the random weightings; 'shifted + biased' is first in 9% of the resamples

How robust is this?
  ~ PROMETHEE II, mean rank, distance to perfect, SyI and VIKOR pick 'noisy + biased'; TOPSIS and TOPSIS (Kuo) pick 'too smooth + noisy'
  ~ Resampled data: 'noisy + biased' first in 78% of 1000 resamples, 'shifted + too smooth' 14%, 'shifted + biased' 9%, 'too smooth + noisy' 2%  (blocks of 10 points; ties count for each tied candidate)
  ~ Dropping any one metric: leaving out SBF makes 'shifted + too smooth' win; leaving out KendallTau makes 'noisy + biased' and 'shifted + too smooth' tie
  ✓ Dropping any one candidate: order of the others unchanged
  ~ Random metric weights: 'noisy + biased' first in 57%, 'shifted + too smooth' 29%, 'too smooth + noisy' 10%, 'shifted + biased' 3%  (1000 draws)
  · No candidate is dominated by another

Notes (1): Ratio metrics KGE[2] are scored by |ln(value)|, so a ratio of 2 and a ratio of 0.5
  are equally far from perfect.

candidate             MB  MAE  MRAE  KGE[2]  SBF  KendallTau  KSI  BM  PROMETHEE II  mean rank  TOPSIS  TOPSIS (Kuo)  distance to perfect  SyI  VIKOR
noisy + biased         4    1     2       3    2           1    3   1             1          1       2             2                    1    1      1
shifted + too smooth   1    2     1       4    4           2    2   2             2          2       4             4                    4    2      2
too smooth + noisy     2    4     3       1    3           4    1   4             3          3       1             1                    2    3      3
shifted + biased       3    3     4       2    1           2    4   3             4          4       3             3                    3    4      4

Error sources: MSE 1.8 in squared data units, 108 points

  timing:       model 2 steps late (bootstrap range 2 steps); removes 67% of the error
  bias:         +0.0197 (model high); <1%
  amplitude:    slope 0.70; 33%
  nonlinearity: 0%
  scatter:      <1%; typical size 1.3e-15 in data units (root mean square)
  outliers:     not defined (the final residual is zero, so there is no error left to judge) (indicator, not a component of the sum)

Notes (4):
  1. The first and last 6 points are used only as shift partners; the components are computed on
     the other 108.
  2. Observations are assumed much more accurate than the model, and equally spaced in time.
  3. Lag range: 5th to 95th percentile of the best shift over 500 moving-block bootstrap
     resamples (block length 13).
  4. 3 time blocks were used for the curve step (at least 30 points per block).
```

![Four panels with the observations as a thick black line and one candidate as a thin blue line. Rank 1: noisy and biased. Rank 2: shifted and too smooth. Rank 3: too smooth and noisy, with large random scatter. Rank 4: shifted and biased](figures/rank_mixed_example.png)

The picture comes from the plot code above, with `mixed` in place of `candidates` and `mixed_result` in place of `result`.

`plot_ranks(mixed_result)` draws the ranks as a heatmap (see [Rank grid and figure](#rank-grid-and-figure)).

![Heatmap of the rank of the four mixed candidates on eight metrics and under seven ranking methods. No candidate is first on every metric. Five methods put noisy and biased first, and TOPSIS and TOPSIS (Kuo) put too smooth and noisy first](figures/rank_mixed_grid_example.png)

- No candidate is best on every metric. `'noisy + biased'` is first overall and last on `MB`.
- The ranking methods disagree. Five of the seven put `'noisy + biased'` first. TOPSIS and TOPSIS (Kuo) put `'too smooth + noisy'` first.
- The ranking is less certain than with one error each. `'noisy + biased'` is first in 78% of the resamples and in 57% of the random weightings, so the verdict says "not firmly". The order also depends on how large each error is.
- Two errors can hide each other in one metric. In `'too smooth + noisy'`, smoothing makes the spread of the predictions smaller and the noise makes it larger again. Its ratio of standard deviations, `KGE[2]`, is 1.01, which is almost perfect, but it has the largest `MAE` of the four. It is first on `KGE[2]` and `KSI`, which ignore how the values are paired, and last on `MAE`, `KendallTau` and `BM`, which use the pairs. Rank on several metrics to see both.
- `rank` says which candidate is best, not what is wrong with it. `error_sources` splits the error of one candidate. For `'shifted + too smooth'`, 67% of the MSE comes from the shift of 2 steps and 33% from the amplitude that is too small (slope 0.70). See [Error sources](error-sources.md).

## What happens to each metric

Every value becomes a distance from the perfect value. Lower is better from then on.

- Perfect value 0 (MAE, RMSE, bias measures): the distance is `|value|`.
- Other perfect values (`R`, `NSE`, `KGE`, and `VAF` at 100): the distance is `|value - perfect|`.
- True ratios with perfect value 1: the distance is `|ln value|`, so a ratio of 2 and a ratio of 0.5 are equally far from perfect. These are `GMB`, `MBF`, components 2 and 3 of `KGE`, `KGE2012`, `LME` and `LCEf`, component 2 of `KGEdp`, `SPAEF`, `Esp` and `WASPAEF`, component 3 of `RNP`, and the activity ratio inside `INE` (`INE[5]`). A ratio of 0 or less cannot be scored and counts as NaN. The lists are `_RATIO_SCALARS` and `_RATIO_COMPONENTS` in `error_metrics/ranking.py`. `SBF` is not on them. It is a regression slope that can be zero or negative, so it is scored by `|value - 1|`.
- Tuple metrics: name a component with `"KGE[2]"` (0 is the first element). Without an index, only metrics whose first element is the overall score or the total are accepted. These are `KGE`, `KGE2012`, `KGEdp`, `RNP`, `LME`, `LCEf`, `DE`, `SPAEF`, `Esp`, `MSPAEF`, `WASPAEF`, `NSEdecomposition`, `INE`, `PeakTiming`, and the decompositions whose first element is the total. `SMAdecomposition`, `GTcriteria`, `EventScores` and `ClassScores` need an index. The last element of `PeakTiming` is a count and is rejected. For `QuantileDecomposition`, the number of components follows `n_bins`, which you pass through `params`.
- `STD`, `MEAN`, `MEDIAN`, `IQR`, `Gini` and `DiagRatios` have no perfect value. Supply one with `ideals={"STD": 3.0}`. `ideals` also lets you rank custom metrics in `rank_table`. A metric named in `ideals` is always scored by `|value - ideal|`. `MEAN`, `MEDIAN` and `DiagRatios` return tuples, so name them with an index (`"MEAN[0]"`) and key `ideals` the same way.

## Choosing a method

| Method | What it does | Strength | Weakness |
| --- | --- | --- | --- |
| `"promethee"` (default) | PROMETHEE II (Brans and Vincke 1985). For each pair of candidates, `pi(a, b)` is the weighted preference of a over b on the distances. The score is the net flow, the sum over the other candidates of `pi(a, x) - pi(x, a)`. Higher is better. With the usual criterion the net flow is `n + 1 - 2 × (weighted mean rank)` for n candidates. | Needs no normalization, and thresholds say how big a difference must be to matter. | Without thresholds it equals mean rank. |
| `"mean_rank"` | Ranks the candidates on each metric (ties share the average rank), then takes the weighted mean rank. Lower is better. | One very bad candidate cannot squeeze the others together. Needs no normalization. | Ignores how big the gaps are. |
| `"topsis"` | Discrete TOPSIS (Technique for Order Preference by Similarity to Ideal Solution; Hwang and Yoon 1981). Normalizes and weights the distances. Finds the best and the worst weighted value of each metric among the candidates. The score is the distance to the worst divided by the sum of the distances to the best and to the worst (0 to 1, higher is better). | Keeps the size of the gaps. | The candidate pool is the reference, so adding or removing a candidate can change the order of the others. |
| `"distance_to_perfect"` | Combines the normalized distances `d` with the weights `w` into $`\left( \sum_j w_j d_j^{\,p} \right)^{1/p}`$, summed over the metrics j. Lower is better. | Each step of the formula is visible. | The normalization uses the candidate pool, as in TOPSIS. |
| `"syi"` | Synthesis index (SyI; Chou et al. 2014, Eq. 18). For each metric, scales the candidates' distances from perfect between the best candidate (0) and the worst candidate (1). The score is the weighted mean of these scaled distances. Lower is better. | Keeps the size of the gaps, and each metric counts from 0 to 1. | The scale comes from the candidate pool, as in TOPSIS. One very bad candidate squeezes the others together. |
| `"topsis_kuo"` | TOPSIS with the ranking index of Kuo (2017). Steps 1 to 4 are those of `"topsis"` (same `normalization`, same separations D+ from the best and D- from the worst weighted value of each metric). The score of candidate i is $`w_+ \frac{D^-_i}{\sum_k D^-_k} - (1 - w_+) \frac{D^+_i}{\sum_k D^+_k}`$, with $`w_+`$ = `w_plus` and the sums over the candidates. Higher is better, from -1 to 1. | Separations from both references are scaled to a comparable size and weighted. | `w_plus` is a convention, not a fitted value. The candidate pool is the reference, as in TOPSIS. |
| `"vikor"` | VIKOR (Opricovic and Tzeng 2004). On the min-max scaled distances, S is the weighted sum and R the largest weighted term. $`Q = v \frac{S - S^*}{S^- - S^*} + (1 - v) \frac{R - R^*}{R^- - R^*}`$, with * the smallest and - the largest value over the candidates. Lower is better. | Looks at both the average gap (S) and the worst single metric (R). | The candidate pool sets the scale. |
| `"spotis"` | SPOTIS (Dezert et al. 2020). The score of candidate i is $`\sum_j w_j \frac{\lvert x_{ij} - x^*_j \rvert}{\max_j - \min_j}`$, with $`x_{ij}`$ its value of metric j, $`x^*_j`$ the perfect value, and $`\min_j`$ and $`\max_j`$ the absolute bounds of the metric. Lower is better. | A score ignores the other candidates, so the method is free of rank reversal. | Needs bounds for every metric. |

The exponent `p` (at least 1, default 2.0) sets how distance to perfect treats the metrics. With `p=2` the score is a weighted straight-line distance. With `p=1` it is a weighted sum. With `p=np.inf` it is the largest weighted distance, `max(w * d)`, so the worst metric decides.

**Sources of the first four methods.** `"mean_rank"` is a Borda count (Borda 1781, volume printed 1784) in which the points a candidate gets on each metric are its rank on that metric, and it is the average rank over metrics that Demšar (2006) uses for classifiers over data sets. PROMETHEE II with the usual criterion and no thresholds gives exactly the mean-rank order, as the library tests show (see "Conventions of the four added methods"). `"topsis"` is Hwang and Yoon (1981). `"distance_to_perfect"` is the weighted L-p distance to the ideal point of compromise programming (Yu 1973; Zeleny 1982), applied to the normalized distances from the perfect value, and `p` is the exponent of that distance. `"syi"` is Chou et al. (2014), Eq. 18.

The default is `"promethee"`. With the usual criterion and no `promethee_thresholds`, it gives exactly the order of `"mean_rank"`: for n candidates, the net flow of a candidate is `n + 1 - 2 × (weighted mean rank)`, so a higher net flow means a lower mean rank, and tied mean ranks give tied net flows. Example with 3 candidates on 2 metrics. On `MAE` the ranks are A 1, B 2, C 3, and on `RMSE` they are A 3, B 1, C 2. The mean ranks are A 2, B 1.5 and C 2.5, so the net flows are A 4 - 2 × 2 = 0, B 4 - 2 × 1.5 = 1 and C 4 - 2 × 2.5 = -1. Both methods give the order B, A, C. `promethee_thresholds` changes only the PROMETHEE ranks. With another `method` it still applies to the PROMETHEE entry of `method_ranks`. Pass `method="mean_rank"` for the mean rank itself as the score (lower is better).

To choose another method, use `"mean_rank"` when you want the mean rank as the score. The rank-based methods suit the case where the size of a gap does not matter or one candidate is far worse than the others. Use `"topsis"` or `"distance_to_perfect"` when a candidate that is close on a metric should score almost the same as the leader. Use `p=np.inf` when one bad metric should disqualify a candidate.

`normalization` applies to TOPSIS and distance to perfect. `"syi"` always scales each metric between its best and worst candidate and ignores `normalization` and `p`. With the same weights, `"syi"` gives the same order as `"distance_to_perfect"` with `p=1` and `normalization="minmax"`.

- `"vector"` (default, textbook TOPSIS) divides each metric by the norm of its column.
- `"max"` divides by the column maximum.
- `"minmax"` maps the column to 0 to 1. The smallest difference between candidates is stretched to full size, so noise counts as much as real separation.

There is no option for no normalization.

Gómez et al. (2024, Sect. 2.3.1) rank models by the Euclidean (L2) norm of their criteria values as a control method. `"distance_to_perfect"` with `p=2` is a weighted L2 norm of normalized distances from the perfect value, so it differs from that control by the weights and the normalization step.
 `"mean_rank"` and `"promethee"` do not use `normalization`, and `result.normalization` is `None` for them.

### Conventions of the four added methods

#### TOPSIS (Kuo): `"topsis_kuo"`, `w_plus`

The score of candidate i is Eq. 4 of Kuo (2017), with $`w_+`$ = `w_plus`:

```math
w_+ \frac{D^-_i}{\sum_k D^-_k} - (1 - w_+) \frac{D^+_i}{\sum_k D^+_k}
```

- **The formula in the paper.** Eq. 3 of the paper has $`1 - D^+_i / \sum_k D^+_k`$ in the second term, and Eq. 4 is the same index without the constant `(1 - w_plus)`, so the order is the same.
- **The weight `w_plus`.** `w_plus` must be from 0 to 1. Kuo (2017) derives the index for 0 < w+ < 1 (Section 4) and evaluates the endpoints (w-, w+) = (1, 0) and (0, 1) in Section 5 (pp. 158-159), so the endpoints are allowed. The default 0.5 weights the two separations equally.
- **Difference from the paper.** The library builds the separations from the normalized distances from the perfect value, as for `"topsis"`, while Section 2 of the paper normalizes the raw benefit and cost columns of a decision matrix, so scores from the same candidates can differ. The ranking index itself is Eq. 4 and is tested on the separations the paper prints in its Example 1 (p. 157). It is a convention, not a value fitted to data.
- **The scores.** The scores lie in [-1, 1] and their mean over the candidates is `(w_plus - (1 - w_plus)) / m`. With two candidates and `w_plus = 0.5` the two scores are mirror images and the order equals the order of plain TOPSIS (Propositions 5 and 6 of the paper). With more candidates the two orders can differ.
- **Division by zero.** A term whose sum over the candidates is 0 counts as 0 for every candidate, so no NaN appears. Through `rank` this cannot happen, because a metric on which all candidates have the same distance is dropped first.

#### VIKOR: `"vikor"`, `v`

- **The criterion.** Eqs. 1 to 3 of Opricovic and Tzeng (2004), with each metric's distance from the perfect value as the criterion (lower is better). `f*` is the smallest and `f-` the largest distance among the candidates, so the scale comes from the candidate pool.
- **S, R and Q.** S is the weighted sum of `(d - f*) / (f- - f*)` and equals the SyI score for the same weights, so S orders the candidates as SyI does. R is the largest weighted term. Q mixes the min-max scaled S and R with weight `v` (default 0.5, the value of the paper) on S.
- **Equal values.** If every candidate has the same S (or the same R), that term counts as 0 for every candidate, so there is no division by zero. "The same" means a spread below 1e-14 of the largest value, which is rounding noise, so a real but small difference such as a weight of 0.50000000000025 against 0.49999999999975 still separates the candidates. Equal Q for all candidates gives equal ranks.
- **The result.** `result.method_details` holds `S`, `R` and `Q`.
- **The acceptance conditions.** The two acceptance conditions of the paper (acceptable advantage, a gap in Q of at least `1/(J - 1)` between the first and the second candidate, and acceptable stability, the first candidate by Q is also first by S or by R) are reported in a note with the compromise set the paper proposes when one fails. They never change the order.

#### PROMETHEE II: `"promethee"`, `promethee_thresholds`

- **The preference.** The preference of candidate a over candidate b on a metric is a function of x, how much smaller the distance of a is than that of b (Brans and Vincke 1985, Eq. 3.1). The default is the usual criterion (Eq. 3.5): 1 if x is above 0, else 0.
- **The score.** The preference index `pi(a, b)` is the weighted sum over the metrics (Eq. 4.1 with weights). The outgoing flow of a is the sum of `pi(a, x)` over the other candidates (Eq. 5.1), the incoming flow the sum of `pi(x, a)` (Eq. 5.2), and the score is the net flow, outgoing minus incoming (Eq. 5.6). These sums are not divided by the number of candidates minus 1. Some later texts, among them the Yang et al. chapter cited below, divide by it. That changes the scale, not the order.
- **Same order as the mean rank.** With the usual criterion on every metric, the net flow is `n + 1 - 2 * (weighted mean of the average ranks)` for n candidates, so the order is exactly the mean-rank order.
- **Thresholds.** `promethee_thresholds={metric: (q, p)}`, with 0 <= q <= p in the units of that metric's distance, switches a metric to the linear preference with an indifference area (Eq. 3.9 with s = q and s + r = p): no preference for a difference up to q, full preference from p, a straight line between. With q = p it is a step at q. The criteria of Type II (q = p) and Type III (q = 0) are special cases. The Level (IV) and Gaussian (VI) criteria are not offered.
- **A metric with equal distances.** A metric on which every candidate has the same distance is not dropped from the score: it has P = 0 in both directions, so it adds 0 to every flow and keeps its weight in Eq. 4.1, and the flows are those of the other metrics times their share of the weight.
- **Ties.** Distances that differ only by rounding noise count as equal, as in mean rank, and so do net flows that differ by less than 1e-12 of the larger of 1 and the largest flow, so candidates with exactly equal net flows (Eq. 5.7) share a rank. Mean rank uses the same tolerance for its scores.
- **The result.** `result.method_details` holds `phi_plus`, `phi_minus`, `net_flow` and the thresholds used.

#### SPOTIS: `"spotis"`, `spotis_bounds`

The score of candidate i is (Dezert et al. 2020, Eqs. 2 to 4)

```math
\sum_j w_j \frac{\lvert x_{ij} - x^*_j \rvert}{\max_j - \min_j}
```

Here $`x_{ij}`$ is the value of metric j for candidate i, and the perfect value $`x^*_j`$ of the metric is the ideal point. $`\min_j`$ and $`\max_j`$ are the absolute bounds of the metric: every value it can take lies inside them (Section II of the paper). They are not acceptability limits.

- **Adding or removing a candidate.** Because a score uses only the candidate's own values, the weights and the bounds, adding or removing a candidate cannot change the order of the others (rank reversal free). This holds for given weights. With `weights="critic"` the weights depend on every candidate, so it does not hold.
- **What else can change a score.** Two things outside the formula can still change a score. A candidate or metric dropped by `nan_policy` depends on the pool. A metric on which all candidates have the same distance is not dropped from the score: its term stays in the sum (Eq. 4 sums over every criterion), so the scores are those of the formula. The note that such a metric "was dropped" refers to the other methods.
- **Equal candidates.** Bounds are checked for every metric. If all candidates are equal on every metric (to within rounding noise of the distances), the method does not raise: the ranks come from the scores by the 1e-12 bin rule, so equal scores share rank 1, and the stability checks are skipped.
- Metrics with one fixed documented range take it automatically: `R`, `SpearmanR`, `KendallTau`, `LCCC`, `WIAr`, `BM` and `CI` in [-1, 1]; `FAC2`, `WIA`, `PHI`, `lambda`, `dCor`, `PCD`, `AIndex`, `R2` and `NNSE` in [0, 1]; `MFB` in [-2, 2]; `MFE` in [0, 2]; `MAAPE` in [0, π/2]; `sMAPE` in [0, 200]. `spotis_bounds={metric: (min, max)}` overrides them and supplies the others. Metrics whose range depends on the data (for example `FB`, `FoM` or `TSS`) are not on the list.
- With `method="spotis"`, a metric without bounds raises `ValueError` that names the metrics. The candidates' worst value is never used as a fallback, because that would bring back the dependence on the pool.
- The perfect value must lie inside the bounds, a ratio metric needs a lower bound above 0, and a value outside its bounds raises `ValueError`, for example "MB = 8 for candidate 'x' exceeds the bound (-5, 5); widen the bound". A value off a bound by pure rounding noise is accepted: the tolerance is 4 machine epsilons (about 8.9e-16) times the larger absolute bound, so 1.0 + 4.4e-16 is accepted for the bound (-1, 1) and 1.0 + 1e-9 raises. No value is clamped or moved.
- A ratio metric is taken on the log scale, as in the other methods: the value, the perfect value 1 and both bounds go through `ln` before the formula. The paper has no ratio metrics.
- With another `method`, SPOTIS joins `method_ranks`, the rank grid, the stability line and `plot_ranks` only when every metric has bounds. When you passed `spotis_bounds` for some metrics but not all, a note says which metrics lack them. An ordinary call without `spotis_bounds` has no note. Bounds are checked for every metric that has them, also when another metric has none and when another method is chosen.
- A value that exceeds a bound by more than the tolerance above raises. Bounds so far apart that their width overflows the float range (for example (-1e308, 1e308)) raise `ValueError`.
- Two SPOTIS scores tie when they fall in the same bin of absolute width 1e-12 (the score is rounded to the nearest multiple of 1e-12). Whether two candidates tie therefore depends on their own scores only, never on the other candidates, so adding a third candidate cannot change the relative order or tie status of the first two. Scores in different bins that are closer than 1e-12 are ranked as different. This is also the rule when no metric separates the candidates.
- In a resample of the resampling check, a value outside the bounds counts as undefined and follows `nan_policy`.

#### Tie tolerances

Ties are decided by these rules, which differ by method.

| Method | Rule |
|---|---|
| `"mean_rank"`, `"promethee"` | Distances in a column within a relative 1e-12 of each other count as equal before the comparison. Scores (mean rank, net flow) within 1e-12 of the larger of 1 and the largest absolute score share a rank. |
| `"vikor"` | Q scores within 1e-12 of the larger of 1 and the largest absolute score share a rank. |
| `"spotis"` | Scores in the same bin of absolute width 1e-12 share a rank (see the SPOTIS conventions). |
| `"topsis"`, `"topsis_kuo"`, `"distance_to_perfect"`, `"syi"` | Scores that differ by a relative 1e-15 or less share a rank. |

Two candidates whose scores differ by less than the rule's tolerance are reported as tied, and a difference above it is reported as a difference, however small.

**The methods can disagree.** The choice of metrics, normalization and method changes the rankings in published climate-model evaluations (Gleckler et al. 2008, doi 10.1029/2007JD008972; Anil et al. 2021, doi 10.1002/joc.7164). Read a ranking as one summary, and check the stability report before you act on a close result.

**Outlier candidates.** Under TOPSIS, distance to perfect and SyI, a candidate that is far worse than the rest sets the scale of the column. With any of the three normalizations, this compresses the gaps between the other candidates on that metric. Mean rank is not affected. If one candidate is hopeless, drop it and rank the rest, or use mean rank.

## Weights, NaN and edge cases

- `weights=None` gives equal weights. A dict gives every metric a weight of 0 or more, and the weights are scaled to sum to 1. A negative weight, all zeros, a missing metric or an unknown key raises `ValueError`.
- `weights="critic"` gives CRITIC objective weights (Diakoulaki, Mavrotas and Papayannakis 1995), computed from the candidates' distances. Every method uses them as a weight vector. A metric gets more weight when its distances vary more and when the other metrics are less correlated with it. Each metric is scaled to 0 to 1 over the candidates (Eq. 2 of the paper; the direction of the scale changes no correlation or standard deviation). Then C_j is the standard deviation of metric j times the sum over the metrics k of (1 - r_jk), where r_jk is the Pearson correlation of metrics j and k over the candidates, and the weight is w_j = C_j / (sum of all C). The standard deviation uses the divisor n. The paper does not state a divisor, and it cancels in the weights. Copies lower each other's weight: in the example below, `metric_c` gets 0.2994 when it is entered once and 0.1882 in each of two copies. The two copies together get 0.3764, so a metric entered twice still counts more in total than once. Do not enter the same information twice.
  - A constant metric gets weight 0 and is left out of the correlation sums of the others. `result.notes` says it was dropped.
  - If every C is 0, because the metrics that vary are all perfectly correlated with each other or only one metric varies, the metrics that vary get equal weights. `result.notes` says so.
  - With fewer than 3 candidates after `nan_policy`, `rank` and `rank_table` raise `ValueError`. With 2 candidates every correlation is +1 or -1, so the weights carry no information.
  - A constant metric has weight 0, so it does not lower the SyI or PROMETHEE II scores, as it does under equal weights.
  - The weights depend on every candidate in the table, so adding or removing a candidate can change them and the order of the others. This applies to every method, and it removes the rank-reversal guarantee of `"spotis"`.
  - `result.weights` holds the weights used and `result.weights_source` is `"critic"`. The printout has a `CRITIC weights:` line.
  - The example after this list shows the weights for four candidates and three metrics.
- `nan_policy="drop_candidate"` (default) removes a candidate with a NaN or infinite value on any metric and warns (`MetricWarning`) with the candidate and the metric. `"drop_metric"` removes the metric instead and warns. `"raise"` raises `ValueError`. Infinity counts as NaN.
- A metric on which all remaining candidates have the same distance is dropped, and `result.notes` says so. Under `"syi"` such a metric scores 0 for every candidate and keeps its weight in the average, so it lowers every SyI score but does not change the order. Fewer than 2 candidates, or no metric left, raises `ValueError`.
- `rank` removes the pairs where the observation or any candidate is not finite, for every candidate, so all candidates are scored on the same pairs. A masked entry of a NumPy masked array counts as not finite.
- The dominance check always runs, over the metrics with positive weight. If one candidate is at least as good as every other candidate on every such metric and better on one, `result.dominance["dominator"]` names it. With positive weights it is first by mean rank, TOPSIS and distance to perfect with finite `p`. With `p=np.inf` it is never ranked below the candidates it dominates, but it can tie with them. The dominator note appears in `result.notes` only when 2 or more metrics have positive weight.
- `result.notes` gets an entry when two chosen metrics share a calculation engine (from `MetricRegistry.taxonomy`), because they count twice.

**CRITIC example.** Four candidates, three metrics, perfect value 0 for each metric, so each value is its distance from perfect:

```python
from error_metrics import rank_table

scores = {
    "A": {"metric_a": 0.5, "metric_b": 0.4, "metric_c": 0.1},
    "B": {"metric_a": 0.9, "metric_b": 0.3, "metric_c": 0.6},
    "C": {"metric_a": 0.7, "metric_b": 0.8, "metric_c": 0.2},
    "D": {"metric_a": 0.6, "metric_b": 0.5, "metric_c": 0.4},
}
ideals = {"metric_a": 0.0, "metric_b": 0.0, "metric_c": 0.0}
res = rank_table(scores, ideals=ideals, weights="critic")
print({m: round(w, 4) for m, w in res.weights.items()})
print(round(sum(res.weights.values()), 4))
print(res)
```

Output:

```text
{'metric_a': 0.2354, 'metric_b': 0.4652, 'metric_c': 0.2994}
1.0
Ranking of 4 candidates on 3 metrics (PROMETHEE II, higher is better)
Metrics: metric_a, metric_b, metric_c
CRITIC weights: metric_a 0.24, metric_b 0.47, metric_c 0.30

  #  candidate  score
  1  A          +2.07
  2  B          -0.21
  3  D          -0.53
  4  C          -1.33

Verdict: not checked (pass stability=True to see how firm this ranking is)

Dominance: 'C' is dominated by 'A' (no better on any metric, worse on at least one); 'D' is dominated by 'A' (no better on any metric, worse on at least one)
```

The printout rounds each weight to 2 decimals, so its three values add to 1.01. The exact weights add to 1.

## Stability report (`stability=True`)

The report is opt-in because it costs more time and, with random weights, depends on `seed`.

- **Weights** (`stability["weights"]`). With 3 or more metrics, `n_draws` weight sets are drawn uniformly from all weight sets that sum to 1 (a flat Dirichlet distribution). The draw ignores the weights you passed. The report gives each candidate's probability of rank 1, median rank, and 5th to 95th percentile rank range. With exactly 2 metrics, the weight on the first metric is swept from 0 to 1 instead, and the report gives the weight intervals where each candidate is first. For example, "'B' wins when KGEdp gets 20-100% of the weight". With 1 metric there is nothing to vary.
- **Method agreement** (`stability["method_agreement"]`). The Spearman rank correlation (the correlation of the candidate orders) between the methods, plus the first candidate under each. The methods are PROMETHEE II, mean rank, TOPSIS, TOPSIS (Kuo), distance to perfect, SyI and VIKOR, and SPOTIS when every metric has bounds. They use the same distances, so their agreement is weaker evidence than agreement of unrelated methods. PROMETHEE II without thresholds gives the mean-rank order, so those two always agree then.
- **Data resampling** (`result.resampling`, `rank` only). Whether the winner would change with slightly different data. See the next section.
- **Leave one metric out** (3 or more metrics). The order obtained when each metric is removed in turn. A winner that changes when one metric goes depends on that metric. With `weights="critic"` the CRITIC weights are computed again on the table without that metric.
- **Leave one candidate out** (3 or more candidates). Whether the order of the remaining candidates changes after one candidate is removed. A change is a rank reversal (Wang and Triantaphyllou 2008, doi 10.1016/j.omega.2005.12.003, study it for ELECTRE methods). Mean rank can show it too, because ranks depend on the pool. With `weights="critic"` the CRITIC weights are computed again on the remaining candidates. With 3 candidates each case leaves 2, too few for CRITIC weights, so with `weights="critic"` the check is not run and a note says so.

## Data resampling (`n_resamples`, `blocks`)

The weight, method, metric and candidate checks leave the data fixed. The resampling check (a bootstrap, Efron 1979) asks whether the winner would change if the pairs of observation and predictions were slightly different. Each resample draws pairs from the finite pairs, recomputes every metric of every candidate on the drawn pairs, and ranks the candidates again with the chosen method, weights and `nan_policy`. The same drawn pairs are used for the observations and for all candidates. `rank_table` has no data and so no such check.

| Argument | Meaning |
| --- | --- |
| `n_resamples` | Number of resamples. `None` (default) is 1000 with `stability=True` and 0 without. 0 switches the check off. An integer of 1 or more runs it with or without `stability`. The check needs at least 10 finite pairs: by default it is skipped with a note, and an explicit `n_resamples` raises `ValueError`. |
| `blocks=None` | Draw single pairs with replacement. For independent samples. |
| `blocks=L` (integer) | Draw contiguous blocks of `L` points and join them (moving-block bootstrap, Kunsch 1989), cut to the original size. For ordered data such as a time series or a profile. `L` must leave at least 2 blocks, and the check notes when there are fewer than 5. The blocks are contiguous in the pairs that remain after non-finite pairs are removed. |
| `blocks=labels` | An array with one label per observation (any numbers or strings, not NaN or None). Draw whole labelled groups with replacement, such as one label per profile, station or map tile. The points of a group stay in their order. At least 2 distinct labels among the finite pairs are needed, and the check notes when there are fewer than 5. The resampled data can have a different size in each draw. A pandas Series of labels must have the index of the observations, as `point_weights` must; otherwise `ValueError`. |

When to use blocks: when neighbouring points are correlated, as in a time series or a profile. Drawing single points then treats every point as an independent piece of evidence, which overstates how firm the winner is. A block should be long enough to hold the span over which neighbouring points are correlated. When the data fall into natural groups, such as profiles or stations, label them.

The seed gives the same resamples every time. The resamples use their own random stream, so adding the check does not change the weight results for the same `seed`.

**Result.** `result.resampling` is a read-only mapping: `n_resamples`, `n_ranked`, `n_not_ranked`, `n_with_undefined`, `n_every_metric_undefined`, `mode` (`"points"`, `"blocks"` or `"groups"`), `block_length`, `n_groups`, `n_points`, `summary`, `n_blocks`, `candidates`, `p_rank1`, `median_rank`, `rank_5_95`, `n_dropped` and `ranks`. `summary` and `n_blocks` have a value only with `groups`: the summary across groups as you passed it (equal to `GroupedResult.summary`), and the number of blocks of groups that `blocks` labels gave (otherwise `None`). `ranks` is an array of resamples by candidates with the rank of each candidate in each resample (0 where the candidate was not ranked), so the full order of every resample is kept. `p_rank1` is the share of ranked resamples in which a candidate is first. A tie counts for each tied candidate, as in the weight check, so the shares can add to more than 1 and the printout says so.

**Ties.** A resample in which no metric separates the candidates (for example all candidates are equal on the drawn pairs) is a tie: every candidate in it ranks first and counts as first, as under the existing tie convention. Such resamples are ranked, not discarded.

**Resamples where every metric is undefined.** A resample in which no metric is defined for any candidate after `nan_policy` has nothing to rank. It is left out of the shares and counted: `result.resampling["n_every_metric_undefined"]` holds the count (it is also part of `n_not_ranked`), and the printout line adds `, N resamples could not be ranked and are left out` when the count is above 0. A resample with defined metrics that do not separate the candidates is still a tie and counts, as above.

**What is resampled.** Only the candidates and metrics that were used for the full data are resampled. A candidate or metric dropped on the full data (for example for a NaN or a constant metric) is not brought back in a resample, and the weights are those of the full-data ranking. With `weights="critic"` the CRITIC weights are recomputed on each resample, and a resample with fewer than 3 candidates left is not ranked. Within a resample, `nan_policy` applies only to undefined values. In `blocks=L` mode the last block is truncated so that the resample has exactly the original number of points, as in the standard moving-block bootstrap. Labels with a missing value (NaN, NaT, None or pandas NA, in any array type) raise `ValueError`, so identical labels are never split.

**Undefined values.** A metric can be undefined in a resample (for example `R` when all predictions of a resample are equal). The resample then follows `nan_policy`: `"drop_candidate"` leaves that candidate out of that resample, `"drop_metric"` leaves the metric out, and `"raise"` raises `ValueError` that names the resample, the candidate and the metric. `n_with_undefined` counts these resamples. A resample with fewer than 2 candidates left is not ranked (`n_not_ranked`) and is left out of the shares. With `weights="critic"` the limit is 3 candidates, because CRITIC needs 3, and a resample with fewer is counted the same way. `MetricWarning`s inside the resamples are suppressed. A note reports the counts.

**Metrics that need time order.** `MASE`, `PCD`, `PeakTiming` and `U2` carry the taxonomy flag `requires_time_order`. With `blocks=None`, resampling single pairs destroys the order they use, so `rank` warns (`MetricWarning`) and adds a note when one of them is ranked. With blocks or labels the order inside a block or group is kept, but the joins between blocks are not real neighbours, and a note says so. Whether the data are ordered is never guessed.

**Cost.** Each resample recomputes every metric for every candidate. For 3 candidates on `list(CORE_SET)` and 1000 resamples, one run took about 1.1 s at 120 points and about 13 s at 10000 points, against 0.002 s and 0.014 s with `n_resamples=0` (Python 3.10, NumPy 1.26, `seed=0`). Lower `n_resamples` for large data.

Example. A series of 200 points whose neighbouring values are correlated, and two candidates with slowly varying errors. The same data are resampled as single points and as blocks of 20:

```python
import numpy as np
from error_metrics import rank

def ar1(rng, n, phi, sd):  # a series whose neighbouring values are correlated
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = phi * e[i - 1] + rng.normal(0, sd)
    return e

rng = np.random.default_rng(3)
n = 200
y = 10 + ar1(rng, n, 0.95, 0.6)
candidates = {"A": y + ar1(rng, n, 0.9, 0.25), "B": y + ar1(rng, n, 0.9, 0.3)}
for label, blocks in [("single points", None), ("blocks of 20", 20)]:
    res = rank(candidates, y, ["MAE", "RMSE", "MB", "R"], n_resamples=1000, blocks=blocks, seed=0)
    print(f"{label:14}", res.resampling["p_rank1"])
```

```text
single points  {'A': 1.0, 'B': 0.001}
blocks of 20   {'A': 0.935, 'B': 0.101}
```

Candidate `'A'` has the smaller errors on this series. Resampling single points puts `'A'` first in every resample and `'B'` in 0.1 percent of them. Resampling blocks of 20 puts `'A'` first in 93.5 percent and `'B'` in 10.1 percent, because the errors of neighbouring points move together, so 200 points hold less independent evidence than 200 independent points. Both shares sum to more than 1 because tied candidates count for each tied candidate. This is one seeded series, not a general result. The size of the gap depends on how strongly neighbouring values are correlated.

## Scores per group (`groups`, `summary`)

`rank(..., groups=..., summary=...)` scores every metric separately in each group of points for every candidate, summarises the scores across the groups, and ranks the candidates on the summarised scores. `groups` is `"rows"` (each row of 2-D input is a group) or one label per observation. `summary` is one of `"mean"` (default), `"median"`, `("quantile", q)`, `"worst"`, `"best"`, `("trimmed_mean", share)`, `("share_within", tol)`, `"rms"` or a function `f(values, weights)`. The rules for each summary, the group weights and the examples are in [Scores for each group](groups.md#ranking-with-groups).

- Alignment. A pandas Series of labels needs the index of the observations, as `point_weights` does. Otherwise `rank` raises `ValueError` and asks you to align it first. An array of labels pairs by position.
- Refused summaries. `"min"` and `"max"` raise `ValueError`, because they do not pick the worst group for a signed metric (`MB`) or a ratio (`GMB`). Use `"worst"`. `"std"`, `"iqr"` and `("quantile_range", lo, hi)` raise `ValueError`, because a candidate that is equally bad in every group has a spread of 0 and would rank as perfect.
- Perfect value. It is the metric's own for `"mean"`, `"median"`, `"quantile"`, `"worst"`, `"best"` and `"trimmed_mean"`, and 1 for `"share_within"`. `"rms"` keeps the metric's value only when it is 0, and otherwise `ideals` must give it. A function needs `ideals` for every metric. A value in `ideals` turns the ratio handling off for that metric.
- Ratio metrics. `"mean"` and `"trimmed_mean"` of a ratio metric (`GMB`, `MBF`) are taken as the geometric mean across groups, and a note says so. `grouped_metrics` takes the arithmetic mean of the same scores, so the ranked value differs from its summary.
- SPOTIS. With `("share_within", tol)` every metric gets the bounds (0, 1) unless `spotis_bounds` gives others.
- Resampling. A resample draws whole groups, or whole blocks of groups when `blocks` is labels, and every candidate gets the same draws. The scores of the groups are computed once. The check needs at least 10 groups. An integer `blocks` raises `ValueError`.

## Reading the printout

`print(result)` shows a heading (candidates, metrics, method, direction of the score), a `Metrics:` line (with `weights="critic"`, a `CRITIC weights:` line follows it), the table (`#` is the rank, ties share the lower rank), the `Verdict:` line, the `How robust is this?` checks, and the notes. Candidate names are quoted. Scores use the same number of decimals in every row (2, or more only when 2 would merge distinct scores). In Jupyter the same content is shown as HTML. The [example](#example) shows every part.

- **Marks.** ✓ means the check agrees with the first candidate (or with all tied first candidates). ~ means the check is mixed. · means information only. The dominance line is always ·.
- **Dominated** means another candidate is no worse on any metric and better on at least one. If any metric has weight 0, only metrics with positive weight count, and the text says "weighted metric".
- **Checks.** `Random metric weights` and `Resampled data` list only the candidates that were first at least once, as whole percentages ("<1%", ">99%"). Ties count for each tied candidate, so shares can add to more than 100%. With 2 metrics the weights line gives the share of the weight on the first metric for which each candidate wins. `All N ranking methods pick ...` (N is 7, or 8 with SPOTIS) turns into a list when the methods differ. `Dropping any one metric` needs 3 or more metrics, `Dropping any one candidate` needs 3 or more candidates.
- **Without `stability=True`** the section is left out, and a `Dominance:` line stays. The resampling check adds its own line when it ran. Lists of more than 5 names are cut to "and N more". The full numbers are in `result.stability`, `result.resampling` and `result.dominance`.
- **Notes** prints the text of `result.notes`.

**Verdict rules.**

- A dominator that is alone in first place is "the clear winner", with or without `stability=True`. If the method ties it with others, the line says so and recommends a finite `p` or another method. If the resamples put it first in under 90%, the line adds `, but it is first in only N% of M resamples of the data` and names every other candidate first in at least 5% of them.
- With no dominator and no `stability=True`, the line says the ranking was not checked. The resampling check alone never gives a verdict.
- With `stability=True`, a single leader gets "'A' is best, and every check below agrees" when it is first under every method, in every leave-one-metric-out run, in at least 90% of the random weightings (or over the whole weight range with 2 metrics), and in at least 90% of the resamples when they ran. The 90% limit is a fixed rule, not a statistical test. If leaving out one candidate swaps the order of two others, a printed ~ line, the leader is still first and the line reads "'A' is best; leaving out 'C' swaps the order of at least two others", not "every check below agrees".
- Otherwise the line reads "'A' is best, but not firmly:" followed by each challenger and where it is first: under some methods, when one metric is left out, in at least 5% of the weightings or resamples. When the only doubt comes from the weights, it reads "'A' is best, unless some metrics matter much more than others ('B' is first in 12% of the random weightings)". The 5% limit is a reporting convention, not a test. If nobody passes it, the line gives the leader's own share, for example "(it is first in only 85% of the random weightings)".
- When several candidates tie for first, the line says "no clear winner between" and lists them with every challenger.

## Rank grid and figure

`result.rank_grid()` returns a read-only `RankGrid`. Rows are candidates, best first (the order of the result). Columns are the metrics, then "PROMETHEE II" (the default method), "mean rank", "TOPSIS", "TOPSIS (Kuo)", "distance to perfect", "SyI" and "VIKOR", and "SPOTIS" when every metric has bounds. `grid.ranks` is a 2-D integer array. The layout follows Figure 8 of Gómez et al. (2024, Int. J. Climatol. 44:4907, doi 10.1002/joc.8619), which shows per-metric ranks next to the overall rank from each combining method.

- 1 is best in every column. Tied candidates share the lower rank (1, 1, 3), with the same relative tolerance as the main ranking.
- A metric column ranks the candidates by their distance from the perfect value on that metric alone. The metric weights do not enter it, so a metric with weight 0 still has a column. A metric dropped for being constant has no column, and `result.notes` says so.
- A method column is the full overall rank of that method, computed with the weights, normalization and `p` of the result. The column of the method you chose equals `result.ranks`. The ranks of the methods are in `result.method_ranks` on every result, with or without `stability=True`. SPOTIS is in `method_ranks` and the grid only when every metric has bounds.
- Save the grid with `grid.to_csv("ranks.csv")`, or with `np.savetxt("ranks.csv", grid.ranks, fmt="%d", delimiter=",")` for the numbers alone. `grid.as_rows()` gives a header row and one list per candidate.

`plot_ranks(result, ax=None, cmap="Blues_r", annotate=True)` draws the grid as a heatmap and returns the matplotlib Axes. `result` can be a `RankResult` or a `RankGrid`. Rank 1 is darkest, each cell shows its rank number when `annotate=True`, a gap separates the metric columns from the method columns, each of the two blocks has a heading ("metrics" and "ranking methods"), and the colourbar is labelled "rank (1 = best)". The function never calls `plt.show()`. matplotlib is optional (`pip install "error-metrics[plot]"`). Without it the call raises `ImportError`, and `import error_metrics` never loads matplotlib.

![Rank grid for the example](figures/rank_grid_example.png)

The figure shows the [example](#example): four candidates with one kind of error each (data from `default_rng(42)`), ranked on `list(CORE_SET)` with `blocks=10`. SPOTIS is absent because most of those metrics have no fixed range.

## Not supported

Ranking over repeats (cross-validation folds, years, sites) works only through `groups`, which summarises the scores of the repeats before ranking. See [Scores per group](#scores-per-group-groups-summary). `rank` gives no test of whether the repeats agree on the order.

## References

- Borda, J.-C. de (1781). Mémoire sur les élections au scrutin. Histoire de l'Académie Royale des Sciences, Paris. The volume is dated 1781 and was printed in 1784 (Brian 2008). No DOI. Library record: Gallica, ark:/12148/bpt6k35800
- Brian, E. (2008). Condorcet and Borda in 1784. Misfits and documents. Electronic Journal for History of Probability and Statistics 4(1). https://www.jehps.net/juin2008/Brian.pdf
- Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. J. Mach. Learn. Res. 7:1-30. No DOI. https://jmlr.org/papers/v7/demsar06a.html
- Yu, P. L. (1973). A class of solutions for group decision problems. Manage. Sci. 19(8):936-946. doi 10.1287/mnsc.19.8.936
- Zeleny, M. (1982). Multiple Criteria Decision Making. McGraw-Hill, New York (as cited by Opricovic and Tzeng 2004)
- Efron, B. (1979). Bootstrap methods: another look at the jackknife. Ann. Statist. 7(1):1-26. doi 10.1214/aos/1176344552
- Kunsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. Ann. Statist. 17(3):1217-1241. doi 10.1214/aos/1176347265
- Kuo, T. (2017). A modified TOPSIS with a different ranking index. Eur. J. Oper. Res. 260:152-160, Eqs. 3-4 and Propositions 5-6 (read in the original paper). doi 10.1016/j.ejor.2016.11.052
- Opricovic, S. and Tzeng, G.-H. (2004). Compromise solution by MCDM methods: a comparative analysis of VIKOR and TOPSIS. Eur. J. Oper. Res. 156:445-455, Eqs. 1-3 and the acceptance conditions on p. 448 (read in the original paper). doi 10.1016/S0377-2217(03)00020-1
- Brans, J. P. and Vincke, P. (1985). A preference ranking organisation method (the PROMETHEE method for multiple criteria decision-making). Manage. Sci. 31(6):647-656, Eqs. 3.1, 3.5, 3.9, 4.1, 5.1, 5.2 and 5.6 (read in the original paper). doi 10.1287/mnsc.31.6.647
- Yang, Z., Wang, W., Chen, Y. and Deveci, M. (2026). PROMETHEE II: the preference ranking organization method for enrichment evaluation II for multi-attribute decision-making. Chapter 98 in Encyclopedia of Multi-Attribute Decision-Making (MADM), Elsevier, from p. 1359. doi 10.1016/B978-0-443-33275-3.00036-1 (worked example used as a test)
- Dezert, J., Tchamova, A., Han, D. and Tacnet, J.-M. (2020). The SPOTIS rank reversal free method for multi-criteria decision-making support. 23rd International Conference on Information Fusion (FUSION), IEEE. doi 10.23919/FUSION45008.2020.9190347 (read as the preprint; Eqs. 1-4 and the Section IV examples are used as tests)
- Chou, J.-S., Tsai, C.-F., Pham, A.-D. and Lu, Y.-H. (2014). Machine learning in concrete strength simulations: multi-nation data analytics. Constr. Build. Mater. 73:771-780, Eq. 18. doi 10.1016/j.conbuildmat.2014.09.054
- Cheng, M.-Y., Firdausi, P. M. and Prayogo, D. (2014). High-performance concrete compressive strength prediction using Genetic Weighted Pyramid Operation Tree (GWPOT). Eng. Appl. Artif. Intell. 29:104-113, Eqs. 11-12. doi 10.1016/j.engappai.2013.11.014
- Hwang, C.-L. and Yoon, K. (1981). Multiple Attribute Decision Making: Methods and Applications. Lecture Notes in Economics and Mathematical Systems 186, Springer. doi 10.1007/978-3-642-48318-9
- Gleckler, P. J., Taylor, K. E. and Doutriaux, C. (2008). Performance metrics for climate models. J. Geophys. Res. 113. doi 10.1029/2007JD008972
- Anil, S., Manikanta, V. and Pallakury, A. R. (2021). Unravelling the influence of subjectivity on ranking of CMIP6 based climate models: A case study. Int. J. Climatol. 41:5998-6016. doi 10.1002/joc.7164
- Wang, X. and Triantaphyllou, E. (2008). Ranking irregularities when evaluating alternatives by using some ELECTRE methods. Omega 36:45-63. doi 10.1016/j.omega.2005.12.003
- Diakoulaki, D., Mavrotas, G. and Papayannakis, L. (1995). Determining objective weights in multiple criteria problems: The CRITIC method. Comput. Oper. Res. 22(7):763-770, Eqs. 2 to 6 and the example of Section 5 (Tables 1 and 3, read in the original paper). doi 10.1016/0305-0548(94)00059-h
- Gómez, Barboza, Hidalgo and Alfaro (2024). Int. J. Climatol. 44:4907. doi 10.1002/joc.8619 (Figure 8 is the layout of the rank grid)
