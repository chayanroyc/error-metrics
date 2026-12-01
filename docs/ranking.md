# Ranking candidates

`rank(observations, candidates, metrics, ...)` scores each candidate with the library metrics and orders the candidates. `rank_table(scores, ...)` orders a table `{candidate: {metric: value}}` that you already have (the shape `get_metrics` returns). Both return a `RankResult`.

## What happens to each metric

Every value becomes a distance from the perfect value, and lower is better from then on.

- Perfect value 0 (MAE, RMSE, bias measures): distance is `|value|`.
- Other perfect values (`R`, `NSE`, `KGE`, `VAF` at 100 and so on): distance is `|value - perfect|`.
- True ratios with perfect value 1 (`GMB`, `MBF`, and the SD ratio and mean ratio inside `KGE`, `KGE2012`, `KGEdp`, `LME`, `LCEf`, `RNP`, `SPAEF`, `Esp`, `WASPAEF`): distance is `|ln value|`, so a ratio of 2 and a ratio of 0.5 are equally bad. A ratio of 0 or less cannot be scored and is treated as NaN. The list is the constant `_RATIO_COMPONENTS` and `_RATIO_SCALARS` in `error_metrics/ranking.py`. `SBF` is not on it: it is a regression slope that can be zero or negative.
- Tuple metrics: name a component with `"KGE[2]"` (0 is the first element). Without an index, only metrics whose first element is the overall score or total are accepted (KGE, KGE2012, KGEdp, RNP, LME, LCEf, DE, SPAEF, Esp, MSPAEF, WASPAEF, NSEdecomposition, and the decompositions whose first element is the total). `SMAdecomposition` and `PeakTiming` need an index, and the last element of `PeakTiming` is a count and is rejected. For `QuantileDecomposition` the number of components follows `n_bins` of the call (pass it through `metric_params`).
- `STD`, `MEAN`, `MEDIAN`, `IQR` and `Gini` have no perfect value. Supply one with `ideals={"STD": 3.0}`. `ideals` also lets `rank_table` rank custom metrics. A metric named in `ideals` is always scored by `|value - ideal|`. `rank` takes `ideals` too. `MEAN` and `MEDIAN` return tuples, so name them with an index (`"MEAN[0]"`) and key `ideals` the same way.

## Choosing a method

| Method | What it does | Strength | Weakness |
| --- | --- | --- | --- |
| `"meanrank"` (default) | Ranks the candidates on each metric (ties share the average rank), then takes the weighted mean rank. | One very bad candidate cannot squeeze the others together. Needs no normalization. | Ignores how big the gaps are. |
| `"topsis"` | Discrete TOPSIS (Hwang and Yoon 1981): normalize and weight the distances, find the best and worst value per metric among the candidates, score each candidate by closeness to the best (0 to 1, higher is better). | Keeps the size of the gaps. | Uses the candidate pool as the reference, so adding or removing a candidate can change the order of the others. |
| `"compromise"` | Weighted L-p distance from the perfect point after normalization, `(sum w * d^p)^(1/p)` for finite `p`, lower is better, with `d` the normalized distances. `p=2` is the Euclidean case; `p=1` is a weighted mean; `np.inf` is the weighted Chebyshev form `max(w * d)`. | Simple and transparent. | Same pool dependence as TOPSIS. |

`normalization` applies to TOPSIS and compromise: `"vector"` (default, textbook TOPSIS: divide by the column norm), `"max"` (divide by the column maximum), `"minmax"` (map to 0 to 1; the smallest difference between candidates is stretched to full size, so noise counts as much as real separation). There is no "none" because a 0 to 100 metric would swamp the rest.

Gomez et al. (2024) rank with an L2 norm of unnormalized components, so `compromise` with `p=2` is related to it but differs by the normalization step.

**The methods can disagree.** The choice of metrics, normalization and method changes rankings in published climate-model evaluations (Gleckler et al. 2008, doi 10.1029/2007JD008972; Anil et al. 2021, doi 10.1002/joc.7164). Read a ranking as one summary, and check the stability report before acting on a close result.

**Outlier candidates.** Under TOPSIS and compromise, a candidate that is far worse than the rest sets the scale of the column. Under `"vector"` and `"max"`, that compresses every gap between the other candidates on that metric. Mean rank is not affected. If one candidate is hopeless, drop it and rank the rest, or use mean rank.

## Weights, NaN and edge cases

- `weights=None` gives equal weights. A dict gives every metric a weight of 0 or more; the weights are scaled to sum 1. A negative weight, all zeros, a missing metric or an unknown key raises `ValueError`.
- `nan_policy="drop_candidate"` (default) removes a candidate with a NaN or infinite value on any metric and warns (`MetricWarning`) with the candidate and metric. `"drop_metric"` removes the metric instead. `"raise"` raises. Infinity is treated as NaN.
- A metric on which all remaining candidates have the same distance is dropped with a note. Fewer than 2 candidates, or no metric left, raises `ValueError`.
- `rank` removes pairs where the observation or any candidate is not finite, for every candidate, so all candidates are scored on the same pairs.
- The dominance check is always done, over metrics with positive weight. If one candidate is at least as good as every other on every such metric and better on one, `result.dominance["dominator"]` names it. With positive weights it is first by mean rank, TOPSIS and compromise with finite `p`. With `p=np.inf` it is never ranked below the candidates it dominates but can tie with them. No note is written when only one metric is left.
- A note appears when two chosen metrics share a calculation engine (from `MetricRegistry.taxonomy`), because they count twice.

## Stability report (`stability=True`)

It is opt-in because it costs more and, with random weights, depends on `seed`.

- **Weights** (`stability["weights"]`). With 3 or more metrics, `n_draws` weight sets are drawn flat over all possible weights (weight-agnostic; it ignores the weights you passed). It reports each candidate's probability of rank 1, median rank and 5th to 95th percentile rank range. With exactly 2 metrics the weight on the first metric is swept from 0 to 1 instead, and the report gives the weight intervals where each candidate is first, for example "B is first when the weight on KGEdp is between 0.2 and 1.0". With 1 metric there is nothing to vary.
- **Method agreement** (`stability["method_agreement"]`). Spearman rank correlation between the orders of mean rank, TOPSIS and compromise, plus who is first under each. The three methods share the same inputs, so agreement is weaker evidence than agreement of unrelated methods.
- **Leave one metric out** (3 or more metrics). The order obtained when each metric is removed in turn. A winner that changes when one metric goes depends on that metric.
- **Leave one candidate out** (3 or more candidates). Whether the relative order of the remaining candidates changes after one candidate is removed (a rank reversal; see Wang and Triantaphyllou 2008, doi 10.1016/j.omega.2005.12.003, who study it for ELECTRE methods). Mean rank can show it too, since ranks depend on the pool.

## Reading the printout

`print(result)` shows the ranking table, then a short summary. Candidate names are quoted so names containing "and" or commas stay clear.

- **Dominance.** Either one candidate "is at least as good as every other candidate on every metric", or lists of candidates "matched or beaten on every metric" by others (no worse anywhere, worse on at least one), or "no candidate is beaten on every metric". If any metric has weight 0, the text says "weighted metric", because only metrics with positive weight count.
- **First under shaken weights.** Share of random weight sets in which each candidate is first, as whole percentages ("<1%" and ">99%" for the extremes, rounding half up). Ties count for each tied candidate, so shares can add to more than 100%, and the line says so. With 2 metrics it prints the weight intervals where each candidate is first. With 1 metric it says there is nothing to shake.
- **First by method.** Who is first under mean rank, TOPSIS and compromise.
- **Drop one metric.** Whether the set of first-place candidates changes when a metric is removed (3 or more metrics). Metrics that cannot be checked are named.
- **Drop one candidate.** Whether at least one pair of the others swaps order when a candidate is removed (3 or more candidates).

Lines for checks that were not computed are left out, and without `stability=True` the summary says so. Lists of more than 5 names are cut to "and N more", with the largest hidden share. The full numbers are in `result.stability` and `result.dominance`.

## Planned

Ranking over repeats (cross-validation folds, years, sites) is planned and is not in this version. When added, repeats that are folds of one dataset will not be treated as independent.

## References

- Hwang, C.-L. and Yoon, K. (1981). Multiple Attribute Decision Making: Methods and Applications. Lecture Notes in Economics and Mathematical Systems 186, Springer. doi 10.1007/978-3-642-48318-9
- Gleckler, P. J., Taylor, K. E. and Doutriaux, C. (2008). Performance metrics for climate models. J. Geophys. Res. 113. doi 10.1029/2007JD008972
- Anil, S., Manikanta, V. and Pallakury, A. R. (2021). Unravelling the influence of subjectivity on ranking of CMIP6 based climate models: A case study. Int. J. Climatol. 41:5998-6016. doi 10.1002/joc.7164
- Wang, X. and Triantaphyllou, E. (2008). Ranking irregularities when evaluating alternatives by using some ELECTRE methods. Omega 36:45-63. doi 10.1016/j.omega.2005.12.003
