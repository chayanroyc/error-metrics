# Ranking candidates

`rank(observations, candidates, metrics, ...)` scores each candidate with the library metrics and orders the candidates. `rank_table(scores, ...)` orders a table `{candidate: {metric: value}}` that you already have (the shape `get_metrics` returns). Both return a `RankResult`.

## What happens to each metric

Every value becomes a distance from the perfect value, and lower is better from then on.

- Perfect value 0 (MAE, RMSE, bias measures): distance is `|value|`.
- Other perfect values (`R`, `NSE`, `KGE`, `VAF` at 100 and so on): distance is `|value - perfect|`.
- True ratios with perfect value 1 (`GMB`, `MBF`, and the SD ratio and mean ratio inside `KGE`, `KGE2012`, `KGEdp`, `LME`, `LCEf`, `RNP`, `SPAEF`, `Esp`, `WASPAEF`, and the activity ratio inside `INE`): distance is `|ln value|`, so a ratio of 2 and a ratio of 0.5 are equally bad. A ratio of 0 or less cannot be scored and is treated as NaN. The list is the constant `_RATIO_COMPONENTS` and `_RATIO_SCALARS` in `error_metrics/ranking.py`. `SBF` is not on it: it is a regression slope that can be zero or negative. For the same reason, the forecast information `INE[3]` is not on it.
- Tuple metrics: name a component with `"KGE[2]"` (0 is the first element). Without an index, only metrics whose first element is the overall score or total are accepted (KGE, KGE2012, KGEdp, RNP, LME, LCEf, DE, SPAEF, Esp, MSPAEF, WASPAEF, NSEdecomposition, INE, and the decompositions whose first element is the total). `SMAdecomposition` and `PeakTiming` need an index, and the last element of `PeakTiming` is a count and is rejected. For `QuantileDecomposition` the number of components follows `n_bins` of the call (pass it through `metric_params`).
- `STD`, `MEAN`, `MEDIAN`, `IQR` and `Gini` have no perfect value. Supply one with `ideals={"STD": 3.0}`. `ideals` also lets `rank_table` rank custom metrics. A metric named in `ideals` is always scored by `|value - ideal|`. `rank` takes `ideals` too. `MEAN` and `MEDIAN` return tuples, so name them with an index (`"MEAN[0]"`) and key `ideals` the same way.

## Choosing a method

| Method | What it does | Strength | Weakness |
| --- | --- | --- | --- |
| `"mean_rank"` (default) | Ranks the candidates on each metric (ties share the average rank), then takes the weighted mean rank. | One very bad candidate cannot squeeze the others together. Needs no normalization. | Ignores how big the gaps are. |
| `"topsis"` | Discrete TOPSIS (Hwang and Yoon 1981): normalize and weight the distances, find the best and worst value per metric among the candidates, score each candidate by closeness to the best (0 to 1, higher is better). | Keeps the size of the gaps. | Uses the candidate pool as the reference, so adding or removing a candidate can change the order of the others. |
| `"distance_to_perfect"` | Combines the normalized distances `d` from the perfect value with the weights `w` into `(sum of w * d^p)^(1/p)`. A lower score is better. With `p=2` (default) the score is a weighted straight-line distance. With `p=1` it is a weighted sum. With `p=np.inf` it is the largest weighted distance, `max(w * d)`, so the worst metric decides. | Each step of the formula is visible. | The normalization uses the candidate pool, as in TOPSIS. |

`normalization` applies to TOPSIS and distance to perfect: `"vector"` (default, textbook TOPSIS: divide by the column norm), `"max"` (divide by the column maximum), `"minmax"` (map to 0 to 1; the smallest difference between candidates is stretched to full size, so noise counts as much as real separation). There is no "none" because a 0 to 100 metric would swamp the rest.

Gomez et al. (2024) rank with an L2 norm of unnormalized components, so `"distance_to_perfect"` with `p=2` is related to it but differs by the normalization step.

**The methods can disagree.** The choice of metrics, normalization and method changes rankings in published climate-model evaluations (Gleckler et al. 2008, doi 10.1029/2007JD008972; Anil et al. 2021, doi 10.1002/joc.7164). Read a ranking as one summary, and check the stability report before acting on a close result.

**Outlier candidates.** Under TOPSIS and distance to perfect, a candidate that is far worse than the rest sets the scale of the column. Under `"vector"` and `"max"`, that compresses every gap between the other candidates on that metric. Mean rank is not affected. If one candidate is hopeless, drop it and rank the rest, or use mean rank.

## Weights, NaN and edge cases

- `weights=None` gives equal weights. A dict gives every metric a weight of 0 or more; the weights are scaled to sum 1. A negative weight, all zeros, a missing metric or an unknown key raises `ValueError`.
- `nan_policy="drop_candidate"` (default) removes a candidate with a NaN or infinite value on any metric and warns (`MetricWarning`) with the candidate and metric. `"drop_metric"` removes the metric instead. `"raise"` raises. Infinity is treated as NaN.
- A metric on which all remaining candidates have the same distance is dropped with a note. Fewer than 2 candidates, or no metric left, raises `ValueError`.
- `rank` removes pairs where the observation or any candidate is not finite, for every candidate, so all candidates are scored on the same pairs.
- The dominance check is always done, over metrics with positive weight. If one candidate is at least as good as every other on every such metric and better on one, `result.dominance["dominator"]` names it. With positive weights it is first by mean rank, TOPSIS and distance to perfect with finite `p`. With `p=np.inf` it is never ranked below the candidates it dominates but can tie with them. No note is written when only one metric is left.
- A note appears when two chosen metrics share a calculation engine (from `MetricRegistry.taxonomy`), because they count twice.

## Stability report (`stability=True`)

It is opt-in because it costs more and, with random weights, depends on `seed`.

- **Weights** (`stability["weights"]`). With 3 or more metrics, `n_draws` weight sets are drawn flat over all possible weights (weight-agnostic; it ignores the weights you passed). It reports each candidate's probability of rank 1, median rank and 5th to 95th percentile rank range. With exactly 2 metrics the weight on the first metric is swept from 0 to 1 instead, and the report gives the weight intervals where each candidate is first, for example "B is first when the weight on KGEdp is between 0.2 and 1.0". With 1 metric there is nothing to vary.
- **Method agreement** (`stability["method_agreement"]`). Spearman rank correlation between the orders of mean rank, TOPSIS and distance to perfect, plus who is first under each. The three methods share the same inputs, so agreement is weaker evidence than agreement of unrelated methods.
- **Leave one metric out** (3 or more metrics). The order obtained when each metric is removed in turn. A winner that changes when one metric goes depends on that metric.
- **Leave one candidate out** (3 or more candidates). Whether the relative order of the remaining candidates changes after one candidate is removed (a rank reversal; see Wang and Triantaphyllou 2008, doi 10.1016/j.omega.2005.12.003, who study it for ELECTRE methods). Mean rank can show it too, since ranks depend on the pool.

## Reading the printout

`print(result)` shows the ranking table, then one labelled line per check. Candidate names are quoted so names containing "and" or commas stay clear.

**Dominated** means: another candidate is no worse on any metric and better on at least one. A dominated candidate can never be first under any weights, so it is "clearly worse". If any metric has weight 0, only metrics with positive weight count and the text says "weighted metric".

- `clearly better or worse` lists each dominated candidate and the candidates that dominate it. If one candidate dominates every other, the line says so. If no candidate is dominated, it says "no candidate is dominated by another".
- `if metric importance varies` gives how often each candidate is first when the weights are drawn at random (whole percentages, "<1%" and ">99%" at the extremes, rounding half up, "never" for zero). Ties count for each tied candidate, so the shares can add to more than 100%, and the line says so. With 2 metrics it gives the share of the weight on the first metric for which each candidate wins. With 1 metric there is nothing to vary.
- `other ranking methods` names the first candidate under mean rank, TOPSIS, and distance to perfect. The three methods use the same distances, so their agreement is weaker evidence than agreement of unrelated methods.
- `if one metric is left out` says whether the first place changes when each metric is removed on its own. It needs 3 or more metrics. The line names the metrics that cannot be checked.
- `if one candidate is left out` says whether the order of the other candidates changes when each candidate is removed on its own. It needs 3 or more candidates.
- `verdict` sums up the checks in one line. A candidate that dominates all others is "the clear winner". Otherwise, if stability was computed and the same single candidate is first under every method, every checked leave-one-metric-out run and at least 90% of the random weightings (or over the whole weight range with 2 metrics), it "wins consistently across these checks". Otherwise it says "no clear winner between" and lists every candidate that came first in any check. Without `stability=True` it says the ranking was not checked. The 90% limit is a fixed rule, not a statistical test.

Lines for checks that were not computed are left out. Lists of more than 5 names are cut to "and N more". The full numbers are in `result.stability` and `result.dominance`.

## Rank grid and figure

`result.rank_grid()` returns a read-only `RankGrid`: rows are candidates (best first, the order of the result), columns are the metrics followed by "mean rank", "TOPSIS" and "distance to perfect", and `grid.ranks` is a 2-D integer array. The idea comes from Figure 8 of Gómez et al. (2024, Int. J. Climatol. 44:4907, doi 10.1002/joc.8619), which shows per-metric ranks next to the overall rank from each combining method. The grid here differs from their figure in detail and does not copy its styling.

- 1 is best in every column. Tied candidates share the lower rank (1, 1, 3), with the same relative tolerance as the main ranking.
- A metric column ranks candidates by distance from the perfect value on that metric alone. The metric weights do not enter it, so a metric with weight 0 still has a column. A metric dropped for being constant (same distance for every candidate) has no column, and `result.notes` says so.
- A method column is that method's full overall rank, computed with the weights, normalization and `p` of the result. The column of the method you chose equals `result.ranks`. The three sets of ranks are stored in `result.method_ranks` on every result, with or without `stability=True`.
- Save it with `grid.to_csv("ranks.csv")`, or `np.savetxt("ranks.csv", grid.ranks, fmt="%d", delimiter=",")` for the numbers alone. `grid.as_rows()` gives a header row and one list per candidate.

`plot_ranks(result, ax=None, cmap="Blues_r", annotate=True)` draws the grid as a heatmap (rank 1 darkest, rank number in each cell, a gap between the metric and method columns, a colourbar labelled "rank (1 = best)") and returns the matplotlib Axes. It never calls `plt.show()`. matplotlib is optional: `pip install "error-metrics[plot]"`; without it the call raises `ImportError`, and `import error_metrics` never loads matplotlib.

![Rank grid for the README example](figures/rank_grid_example.png)

The figure comes from the README example (seed 42, metrics KGEdp, KendallTau and RMSE).

## Planned

Ranking over repeats (cross-validation folds, years, sites) is planned and is not in this version. When added, repeats that are folds of one dataset will not be treated as independent.

## References

- Hwang, C.-L. and Yoon, K. (1981). Multiple Attribute Decision Making: Methods and Applications. Lecture Notes in Economics and Mathematical Systems 186, Springer. doi 10.1007/978-3-642-48318-9
- Gleckler, P. J., Taylor, K. E. and Doutriaux, C. (2008). Performance metrics for climate models. J. Geophys. Res. 113. doi 10.1029/2007JD008972
- Anil, S., Manikanta, V. and Pallakury, A. R. (2021). Unravelling the influence of subjectivity on ranking of CMIP6 based climate models: A case study. Int. J. Climatol. 41:5998-6016. doi 10.1002/joc.7164
- Wang, X. and Triantaphyllou, E. (2008). Ranking irregularities when evaluating alternatives by using some ELECTRE methods. Omega 36:45-63. doi 10.1016/j.omega.2005.12.003
- Gómez, Barboza, Hidalgo and Alfaro (2024). Int. J. Climatol. 44:4907. doi 10.1002/joc.8619 (Figure 8 is the idea behind the rank grid)
