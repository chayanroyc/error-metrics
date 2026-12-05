# Ranking candidates

`rank` scores each candidate with library metrics and orders the candidates. A candidate is one set of predictions, for example one model. `rank_table` orders a table `{candidate: {metric: value}}` that you already have, the shape `get_metrics` returns. Both return a `RankResult`.

```python
rank(observations, candidates, metrics, method="mean_rank", normalization="vector", weights=None,
     metric_params=None, nan_policy="drop_candidate", stability=False, n_draws=1000, seed=None,
     p=2.0, ideals=None)
rank_table(scores, metrics=None, method="mean_rank", normalization="vector", weights=None,
           ideals=None, nan_policy="drop_candidate", stability=False, n_draws=1000, seed=None, p=2.0)
```

`metrics` is required for `rank`. For `rank_table`, `None` uses every metric of the first candidate. `metric_params` is `{abbreviation: {keyword: value}}`, passed to `get_metrics`, for example `{"QuantileDecomposition": {"n_bins": 6}}`.

## What happens to each metric

Every value becomes a distance from the perfect value. Lower is better from then on.

- Perfect value 0 (MAE, RMSE, bias measures): the distance is `|value|`.
- Other perfect values (`R`, `NSE`, `KGE`, and `VAF` at 100): the distance is `|value - perfect|`.
- True ratios with perfect value 1: the distance is `|ln value|`, so a ratio of 2 and a ratio of 0.5 are equally far from perfect. These are `GMB`, `MBF`, the SD ratio and the mean ratio inside `KGE`, `KGE2012`, `KGEdp`, `LME`, `LCEf`, `RNP`, `SPAEF`, `Esp` and `WASPAEF`, and the activity ratio inside `INE` (`INE[5]`). A ratio of 0 or less cannot be scored and counts as NaN. The lists are `_RATIO_SCALARS` and `_RATIO_COMPONENTS` in `error_metrics/ranking.py`. `SBF` is not on them. It is a regression slope that can be zero or negative, so it is scored by `|value - 1|`.
- Tuple metrics: name a component with `"KGE[2]"` (0 is the first element). Without an index, only metrics whose first element is the overall score or the total are accepted. These are `KGE`, `KGE2012`, `KGEdp`, `RNP`, `LME`, `LCEf`, `DE`, `SPAEF`, `Esp`, `MSPAEF`, `WASPAEF`, `NSEdecomposition`, `INE`, `PeakTiming`, and the decompositions whose first element is the total. `SMAdecomposition` and `EventScores` need an index. The last element of `PeakTiming` is a count and is rejected. For `QuantileDecomposition`, the number of components follows `n_bins`, which you pass through `metric_params`.
- `STD`, `MEAN`, `MEDIAN`, `IQR` and `Gini` have no perfect value. Supply one with `ideals={"STD": 3.0}`. `ideals` also lets you rank custom metrics in `rank_table`. A metric named in `ideals` is always scored by `|value - ideal|`. `MEAN` and `MEDIAN` return tuples, so name them with an index (`"MEAN[0]"`) and key `ideals` the same way.

## Choosing a method

| Method | What it does | Strength | Weakness |
| --- | --- | --- | --- |
| `"mean_rank"` (default) | Ranks the candidates on each metric (ties share the average rank), then takes the weighted mean rank. Lower is better. | One very bad candidate cannot squeeze the others together. Needs no normalization. | Ignores how big the gaps are. |
| `"topsis"` | Discrete TOPSIS (Technique for Order Preference by Similarity to Ideal Solution; Hwang and Yoon 1981). Normalizes and weights the distances. Finds the best and the worst weighted value of each metric among the candidates. The score is the distance to the worst divided by the sum of the distances to the best and to the worst (0 to 1, higher is better). | Keeps the size of the gaps. | The candidate pool is the reference, so adding or removing a candidate can change the order of the others. |
| `"distance_to_perfect"` | Combines the normalized distances `d` with the weights `w` into `(sum of w * d^p)^(1/p)`. Lower is better. | Each step of the formula is visible. | The normalization uses the candidate pool, as in TOPSIS. |
| `"syi"` | Synthesis index (SyI; Chou et al. 2014, Eq. 18). For each metric, scales the candidates' distances from perfect between the best candidate (0) and the worst candidate (1). The score is the weighted mean of these scaled distances. Lower is better. | Keeps the size of the gaps, and each metric counts from 0 to 1. | The scale comes from the candidate pool, as in TOPSIS. One very bad candidate squeezes the others together. |

The exponent `p` (at least 1, default 2.0) sets how distance to perfect treats the metrics. With `p=2` the score is a weighted straight-line distance. With `p=1` it is a weighted sum. With `p=np.inf` it is the largest weighted distance, `max(w * d)`, so the worst metric decides.

To choose, use `"mean_rank"` when the size of a gap does not matter or one candidate is far worse than the others. Use `"topsis"` or `"distance_to_perfect"` when a candidate that is close on a metric should score almost the same as the leader. Use `p=np.inf` when one bad metric should disqualify a candidate.

`normalization` applies to TOPSIS and distance to perfect. `"syi"` always scales each metric between its best and worst candidate and ignores `normalization` and `p`. With the same weights, `"syi"` gives the same order as `"distance_to_perfect"` with `p=1` and `normalization="minmax"`.

- `"vector"` (default, textbook TOPSIS) divides each metric by the norm of its column.
- `"max"` divides by the column maximum.
- `"minmax"` maps the column to 0 to 1. The smallest difference between candidates is stretched to full size, so noise counts as much as real separation.

There is no option for no normalization.

Gómez et al. (2024, Sect. 2.3.1) rank models by the Euclidean (L2) norm of their criteria values as a control method. `"distance_to_perfect"` with `p=2` is a weighted L2 norm of normalized distances from the perfect value, so it differs from that control by the weights and the normalization step.
 `"mean_rank"` does not use `normalization`, and `result.normalization` is `None` for it.

**The methods can disagree.** The choice of metrics, normalization and method changes the rankings in published climate-model evaluations (Gleckler et al. 2008, doi 10.1029/2007JD008972; Anil et al. 2021, doi 10.1002/joc.7164). Read a ranking as one summary, and check the stability report before you act on a close result.

**Outlier candidates.** Under TOPSIS, distance to perfect and SyI, a candidate that is far worse than the rest sets the scale of the column. With any of the three normalizations, this compresses the gaps between the other candidates on that metric. Mean rank is not affected. If one candidate is hopeless, drop it and rank the rest, or use mean rank.

## Weights, NaN and edge cases

- `weights=None` gives equal weights. A dict gives every metric a weight of 0 or more, and the weights are scaled to sum to 1. A negative weight, all zeros, a missing metric or an unknown key raises `ValueError`.
- `nan_policy="drop_candidate"` (default) removes a candidate with a NaN or infinite value on any metric and warns (`MetricWarning`) with the candidate and the metric. `"drop_metric"` removes the metric instead and warns. `"raise"` raises `ValueError`. Infinity counts as NaN.
- A metric on which all remaining candidates have the same distance is dropped, and `result.notes` says so. Under `"syi"` such a metric scores 0 for every candidate and keeps its weight in the average, so it lowers every SyI score but does not change the order. Fewer than 2 candidates, or no metric left, raises `ValueError`.
- `rank` removes the pairs where the observation or any candidate is not finite, for every candidate, so all candidates are scored on the same pairs.
- The dominance check always runs, over the metrics with positive weight. If one candidate is at least as good as every other candidate on every such metric and better on one, `result.dominance["dominator"]` names it. With positive weights it is first by mean rank, TOPSIS and distance to perfect with finite `p`. With `p=np.inf` it is never ranked below the candidates it dominates, but it can tie with them. The dominator note appears in `result.notes` only when 2 or more metrics have positive weight.
- `result.notes` gets an entry when two chosen metrics share a calculation engine (from `MetricRegistry.taxonomy`), because they count twice.

## Stability report (`stability=True`)

The report is opt-in because it costs more time and, with random weights, depends on `seed`.

- **Weights** (`stability["weights"]`). With 3 or more metrics, `n_draws` weight sets are drawn uniformly from all weight sets that sum to 1 (a flat Dirichlet distribution). The draw ignores the weights you passed. The report gives each candidate's probability of rank 1, median rank, and 5th to 95th percentile rank range. With exactly 2 metrics, the weight on the first metric is swept from 0 to 1 instead, and the report gives the weight intervals where each candidate is first. For example, "'B' wins when KGEdp gets 20-100% of the weight". With 1 metric there is nothing to vary.
- **Method agreement** (`stability["method_agreement"]`). The Spearman rank correlation (the correlation of the candidate orders) between mean rank, TOPSIS and distance to perfect, plus the first candidate under each. With `method="syi"`, SyI is added to these comparisons. The three methods use the same distances, so their agreement is weaker evidence than agreement of unrelated methods.
- **Leave one metric out** (3 or more metrics). The order obtained when each metric is removed in turn. A winner that changes when one metric goes depends on that metric.
- **Leave one candidate out** (3 or more candidates). Whether the order of the remaining candidates changes after one candidate is removed. A change is a rank reversal (Wang and Triantaphyllou 2008, doi 10.1016/j.omega.2005.12.003, study it for ELECTRE methods). Mean rank can show it too, because ranks depend on the pool.

## Reading the printout

`print(result)` shows a header line with the method and the score direction, the ranking table, the `metrics:` line, one labelled line per check, and the number of notes. Candidate names are quoted so that names with "and" or commas stay clear. The example in the README shows every line.

**Dominated** means another candidate is no worse on any metric and better on at least one. With positive weights, a dominated candidate cannot be first under any weights, except that it can tie for first under `p=np.inf`. If any metric has weight 0, only the metrics with positive weight count, and the text says "weighted metric".

- `clearly better or worse` lists each dominated candidate and the candidates that dominate it. If one candidate dominates every other candidate, the line says so. If no candidate is dominated, it says "no candidate is dominated by another".
- `if metric importance varies` gives how often each candidate is first when the weights are drawn at random. Shares are whole percentages, with "<1%" and ">99%" at the extremes (rounding half up) and "never" for zero. Ties count for each tied candidate, so the shares can add to more than 100%, and the line says so. With 2 metrics it gives the share of the weight on the first metric for which each candidate wins. With 1 metric it says there is nothing to vary.
- `other ranking methods` names the first candidate under mean rank, TOPSIS and distance to perfect (and SyI when `method="syi"`).
- `if one metric is left out` says whether the first place changes when each metric is removed on its own. It needs 3 or more metrics. The line names the metrics that cannot be checked.
- `if one candidate is left out` says whether the order of the other candidates changes when each candidate is removed on its own. It needs 3 or more candidates.
- `verdict` sums up the checks in one line.
  - A candidate that dominates all others and is alone in first place is "the clear winner". If the chosen method ties the dominator with other candidates, the line says so and recommends a finite `p` or another method.
  - Without `stability=True`, the line says the ranking was not checked.
  - With `stability=True`, a single candidate "wins consistently across these checks" when it is first under every method, in every checked leave-one-metric-out run, and in at least 90% of the random weightings (or over the whole weight range with 2 metrics). The 90% limit is a fixed rule, not a statistical test.
  - Otherwise the line says "no clear winner between" and lists every candidate that came first in any check.

Lines for checks that were not computed are left out. Lists of more than 5 names are cut to "and N more". The full numbers are in `result.stability` and `result.dominance`.

## Rank grid and figure

`result.rank_grid()` returns a read-only `RankGrid`. Rows are candidates, best first (the order of the result). Columns are the metrics, then "mean rank", "TOPSIS" and "distance to perfect" (and "SyI" when `method="syi"`). `grid.ranks` is a 2-D integer array. The layout follows Figure 8 of Gómez et al. (2024, Int. J. Climatol. 44:4907, doi 10.1002/joc.8619), which shows per-metric ranks next to the overall rank from each combining method.

- 1 is best in every column. Tied candidates share the lower rank (1, 1, 3), with the same relative tolerance as the main ranking.
- A metric column ranks the candidates by their distance from the perfect value on that metric alone. The metric weights do not enter it, so a metric with weight 0 still has a column. A metric dropped for being constant has no column, and `result.notes` says so.
- A method column is the full overall rank of that method, computed with the weights, normalization and `p` of the result. The column of the method you chose equals `result.ranks`. The ranks of all three methods are in `result.method_ranks` on every result, with or without `stability=True`.
- Save the grid with `grid.to_csv("ranks.csv")`, or with `np.savetxt("ranks.csv", grid.ranks, fmt="%d", delimiter=",")` for the numbers alone. `grid.as_rows()` gives a header row and one list per candidate.

`plot_ranks(result, ax=None, cmap="Blues_r", annotate=True)` draws the grid as a heatmap and returns the matplotlib Axes. `result` can be a `RankResult` or a `RankGrid`. Rank 1 is darkest, each cell shows its rank number when `annotate=True`, a gap separates the metric columns from the method columns, and the colourbar is labelled "rank (1 = best)". The function never calls `plt.show()`. matplotlib is optional (`pip install "error-metrics[plot]"`). Without it the call raises `ImportError`, and `import error_metrics` never loads matplotlib.

![Rank grid for the README example](figures/rank_grid_example.png)

The figure shows the README example (data from `default_rng(42)`, metrics `KGEdp`, `KendallTau` and `RMSE`).

## Not supported

Ranking over repeats (cross-validation folds, years, sites) is not supported.

## References

- Chou, J.-S., Tsai, C.-F., Pham, A.-D. and Lu, Y.-H. (2014). Machine learning in concrete strength simulations: multi-nation data analytics. Constr. Build. Mater. 73:771-780, Eq. 18. doi 10.1016/j.conbuildmat.2014.09.054
- Cheng, M.-Y., Firdausi, P. M. and Prayogo, D. (2014). High-performance concrete compressive strength prediction using Genetic Weighted Pyramid Operation Tree (GWPOT). Eng. Appl. Artif. Intell. 29:104-113, Eqs. 11-12. doi 10.1016/j.engappai.2013.11.014
- Hwang, C.-L. and Yoon, K. (1981). Multiple Attribute Decision Making: Methods and Applications. Lecture Notes in Economics and Mathematical Systems 186, Springer. doi 10.1007/978-3-642-48318-9
- Gleckler, P. J., Taylor, K. E. and Doutriaux, C. (2008). Performance metrics for climate models. J. Geophys. Res. 113. doi 10.1029/2007JD008972
- Anil, S., Manikanta, V. and Pallakury, A. R. (2021). Unravelling the influence of subjectivity on ranking of CMIP6 based climate models: A case study. Int. J. Climatol. 41:5998-6016. doi 10.1002/joc.7164
- Wang, X. and Triantaphyllou, E. (2008). Ranking irregularities when evaluating alternatives by using some ELECTRE methods. Omega 36:45-63. doi 10.1016/j.omega.2005.12.003
- Gómez, Barboza, Hidalgo and Alfaro (2024). Int. J. Climatol. 44:4907. doi 10.1002/joc.8619 (Figure 8 is the layout of the rank grid)
