[Home](../README.md) | [Usage](usage.md) | [Metrics](metrics.md) | [Ranking](ranking.md) | [Error sources](error-sources.md) | [Intervals](intervals.md) | [Weights](weights.md) | [Groups](groups.md) | [All pages](../README.md#documentation)

# Numerical notes

This page explains how the library handles rounding, very large values and very small values, and how the weighted, ranked and grouped results are tested. You do not need it for ordinary data.

- [Very large values](#very-large-values)
- [Very small values](#very-small-values)
- [Overflow with weights](#overflow-with-weights)
- [How the weighted values are checked](#how-the-weighted-values-are-checked)
- [How the TOPSIS (Kuo) score is checked](#how-the-topsis-kuo-score-is-checked)
- [How the group results are checked](#how-the-group-results-are-checked)

## Very large values

`KGEdp[3]`, `LCCC` and `lambda` subtract one mean from the other.
With values near the largest float (about 1.8e308) and two
nearly equal means, that difference keeps only the rounding error of the
means, about 1e-16 times the largest value. `MB` averages the pairwise
differences and avoids this. When the largest difference is more than 2^20
times the mean difference, or the differences cancel to their rounding error,
`MB` adds the values with `math.fsum`, which rounds once. Predictions
[1e16, 42, -1e16] against observations [0, 1, 0] give 13.666666666666666,
and [1e16, 1, 1, -1e16] against [1, 1, 1, 1] give -0.5.

## Very small values

Tiny values keep their digits. When the largest absolute value of the
predictions and observations is above 0 and below 2^-200 (about 6e-61),
the 61 metrics with a registered `scale_degree` (see [CONTRIBUTING.md](../CONTRIBUTING.md)) are
computed on the data multiplied by a power of two and the value is scaled
back. Squares and products of values below about 1e-156 would otherwise fall
into the subnormal range and lose digits. `RMSE` for predictions
1, 2, 4, 3.5, 5.2 and observations 1, 2, 3, 4, 5 times 1e-170 gives
5.0793700396801185e-171, where 0.1 gave 0.0. These cases are measured.

- One tiny series next to an ordinary one is covered for the correlation
  and for the standard deviation of one series. The Pearson `r` (so `R`,
  `R2`, `CI`, `RED`, the KGE family and `LME`), the standard deviations,
  the least-squares slope of `SBF`, `MAEdecomposition`, `MSDdecomposition`
  and the decompositions of `KSdecomposition` and `NSEdecomposition` are
  computed on each series multiplied by its own power of two (`r` does not
  change when one series is multiplied by a positive number), and the
  default prominence of `PeakTiming` (the standard deviation of the
  observations) is computed the same way. Take 50 random points
  (`rng = np.random.default_rng(7)`, `o = rng.normal(5, 1, 50)`,
  `p = o + rng.normal(0.3, 0.6, 50)`) and multiply only the observations,
  or only the predictions, by 2^s. `R` is 0.8598105073271148 for every s
  tested from -514 to -1000. 0.1 gave 0.8598265386594615 at s = -530 and
  1.0 for s = -540 and below. With predictions 3, 3, 4, 6, 5, 9, 7, 8 times
  2^-600 and observations 2, 3, 5, 4, 6, 8, 7, 9, `R` is 0.8887886398864688
  (0.1: 1.0), `CI` is 0.3400582622174316 (0.1: 0.3826086956521739) and `RED`
  is 1.4185795594954487 (0.1: 1.0), the exact values.
- With only the observations tiny, the next metrics are still NaN with a
  `MetricWarning` where the exact value fits in a float: the score of `KGE`,
  `KGE2012`, `KGEdp`, `LME` and `LCEf`, `RED`, `U95` and `RD` (the score of
  `LCEf` also with only the predictions tiny). The weighted
  `KGE`, `KGE2012`, `KGEdp`, `LME` and `LCEf` (with `point_weights`) are NaN in
  every component then, with a warning that names an OverflowError. `GTcriteria` and `Rm` have no
  registered `scale_degree`; they lose digits near 2^-530 and are NaN with a
  warning below that. `INE` is NaN with a warning as soon as the spread of the
  observations is about 1e-12 of the predictions, because it then counts as 0. A result that is `1 - ratio` with the ratio within
  1e-157 of 1 (`EV`, `VAF`, `WIA` and `lambda` with one series tiny) is
  0.0 where the exact value is about 1e-160 (`EV` is 4.7e-160 for the first
  data set of tests/_weights_reference.py with the predictions times 2^-530).
- Extreme `point_weights` can make a weighted square subnormal even for
  ordinary data, and the rule scales the data, not the weights. With weights
  [1, 1e-300], predictions [1, 1.0000000001] and observations [1, 1],
  `RMSE` is 9.99994e-161, where the exact value is 1.00000008e-160.
- A value too small to store as a float is 0.0 with no warning. `MSE` of the
  50 points above, both series multiplied by 2^s, is 0.0 at s = -537 and
  below (tested to -1000), because its true value is below 2^-1075.

## Overflow with weights

Weights sum to 1, so a weighted mean of values that fit in a float cannot overflow, and a weighted sum is such a mean. Squares and products of large values can still overflow, as they do without weights. The library then runs the metric again on the data divided by a power of two (an exact division) and scales the result back. The weights are not scaled, because they are not data. This is the same rescaled retry as for data without weights, and the same test decides when it applies.

## How the weighted values are checked

Tests check every metric whose registry fact `weighted` is True. They establish these properties.

- Repeated rows. Integer weights give the same value as the pairs repeated that many times.
- Scale. The weights multiplied by a constant give the same value.
- Equal weights. Equal weights give the unweighted value, bit for bit, on fixed test data sets for edge cases, overflow, very small and very large scales, and masked arrays.
- Call routes. Unequal weights change the result of a metric call, `get_metrics`, `all_metrics`, intervals and `rank`, or the call raises `ValueError`.

Two test-only metrics, one correct and one that ignores its weights, run through the same checks. The correct one passes and the other fails.

**Exact references.** For 73 of the 78 weighted metrics, `tests/_weights_reference.py` holds the definition written with Python `Fraction` numbers, which are exact rational numbers, and with `Decimal` numbers of 60 digits where a square root appears. Each reference equals the library value without weights (all weights 1) to 1e-12, and equals the reference on repeated rows exactly. The test data lie on a grid of quarters, and the weights are integers or halves whose largest value and sum are powers of two, so the normalisation of the library is exact in floating point. The weighted library value must lie within a stated number of ulps of the exact value.

An ulp (unit in the last place) is the gap between two neighbouring floating-point numbers. The tests measure it as `2.22e-16 × max(1, |reference|)`. The bounds are:

| Metrics | Bound | Why |
| --- | --- | --- |
| `MB`, `MAE`, `MAGE`, `CRPS`, `MSE` (the `EXACT` set) | 0 ulp | The value is a weighted mean of products and sums of grid values. With these weights every share, product and partial sum is exactly representable, so no rounding happens and any difference is a wrong formula. |
| Metrics with a square root (`RMSE`, `RMSD`, `RRSE`, `RMSPE`, `CRMSE`, `STD`, `SD`, `R`, `CI`) | 4 ulp (`SQRT_ULPS`) | The library rounds a root, and the test squares it, which rounds a second time. The largest distance measured is 1.5 ulp. |
| Components of metrics that return several components, such as `KGE` and `GTcriteria` | 4 ulp (`DEFAULT_ULPS`) | A component that is a root (r, alpha, beta) is compared through its signed square. The largest distance measured is 2 ulp. |
| `MLP` and `PLP` of `SMAdecomposition` (`WIDE_PARTS` in the test) | 16 ulp | Each is a difference of two nearly equal products when the correlation is high, so the rounding of each product is magnified against the small difference. The largest distance measured is 10.2 ulp. |
| Every other metric (`DEFAULT_ULPS`) | 4 ulp | The value divides one exact sum by another, which rounds once, and subtracting from 1 or scaling by a constant adds a rounding each. |

A wrong formula differs by far more than these bounds. `GMB`, `GMAE`, `GRMSE`, `MSLE` and `MAAPE` contain a logarithm or an arctangent, so they have no rational reference. The properties above cover them.

**Hypothesis.** Hypothesis is a Python library that generates many random inputs and checks a rule on each. `tests/test_point_weights_hypothesis.py` runs three properties for every weighted metric on random data with ties, zeros and values of very different size: integer weights equal repeated rows, weights are scale-free, and equal weights (with or without zero-weight pairs) equal the unweighted value of the remaining pairs. The data lie on a power-of-two grid, so the inputs are exact. Each property runs 25 examples per metric with a fixed seed (`derandomize=True`), so a run repeats exactly. For the first two properties the tolerance for each component is a relative 1e-7 plus an absolute floor of 1e-7 × `s ** k`; when that floor overflows or underflows, the component is compared by the relative tolerance alone. For the third property the values must be identical. Here `s` is the largest absolute data value and `k` is the scale degree of the component, the power by which it grows when all data are multiplied by a constant (0 for a ratio, so the floor is then 1e-7). The tolerance is wider than in the tests above because Hypothesis finds ill-conditioned inputs, where a small change in the data changes the result by a large relative amount, such as a ratio of two nearly equal sums. A missing or wrongly scaled weight changes values by a relative 1e-2 or more and still fails.

**Limits.** Three cases change by more than rounding when the weights change by a tiny amount. Each comes from the formula, and the same change happens without weights when the data move by a tiny amount.

- `MRAE` leaves out a pair whose observation lies within rounding of the mean of the observations. An observation just outside that range gives a term of order 1/|obs - mean|, so weights that differ by 1e-13 can change `MRAE` from 0.75 to about 5e12.
- The slope of `SMAdecomposition` is sign(r) × (standard deviation of the predictions) / (standard deviation of the observations). When the true correlation r is exactly 0, rounding leaves r slightly above or below 0, so the slope is 0 or about plus or minus the ratio of the standard deviations.
- `INE` with a climatology that is about 1e9 times larger than the data loses about 7 significant digits in its information and noise components, because the fit subtracts two nearly equal values.

## How the TOPSIS (Kuo) score is checked

The road examples of Section 5 (Tables 5 and 6) cannot be reproduced from the printed decision matrices. With `w_plus = 1`, applying Section 2 (vector normalization of the benefit and cost columns, then weighting) and Eq. 4 gives the orders A4, A1, A2, A3 and A2, A1, A3, A4, while the paper prints A1, A4, A3, A2 and A1, A2, A4, A3. Sum, max and min-max normalization do not give the printed orders either. These two examples are therefore not used as tests. Example 1 (p. 157) is reproduced.

## How the group results are checked

Tests in `tests/test_grouped.py` and `tests/test_rank_groups.py` compare every result with a value that the grouped code does not compute.

- **Scores of a group.** With `groups="rows"`, the per-group `RMSE` equals `np.sqrt(((a - b) ** 2).mean(axis=1))`. One group that holds all points gives the `get_metrics` value for every registered metric, with and without weights. Arrays, lists, pandas objects and masked arrays give the same groups. Permuting or relabelling the groups changes no summary. Shuffling the rows inside a group changes only the metrics that read the time order.
- **Weights.** Equal point weights equal no weights bit for bit. A metric without a weighted form is refused for unequal weights on all kept weights, not per group. The weighted mean over the groups uses the mean point weight of each group.
- **Summaries.** Equal-weight quantiles equal `np.quantile(v, q, method="inverted_cdf")`, except where `q k` is a whole number up to rounding, where the library takes the lower score and NumPy takes the next one (the 0.07 example in [The quantile rule](groups.md#the-quantile-rule)). With NumPy 2 the weighted quantiles are also compared with `np.quantile(..., weights=...)`. Weighted quantiles are compared with an exact `Fraction` calculation. The trimmed mean equals `scipy.stats.trim_mean` for equal weights. The standard deviation equals `np.std`. Weighted trimmed means, `worst`, `best`, ties, `share_within` (also for ratio metrics), `min`, `max` and `rms` are compared with cases worked out by hand. The tests include one-point groups, groups emptied by NaN, all groups NaN, `INE` climatology cut per group, and time-order metrics with interleaved labels.
- **Intervals.** Every draw takes whole groups with their scores and weights. A group drawn twice counts twice. `summarize` gives the intervals of a new call with the same seed, also for a `Generator` seed and for a bit generator subclass. In 120 runs of a 90% interval on synthetic scores with a known population mean, median and 0.9 quantile, the share of intervals that contain the true value lies between 0.74 and 0.99.
- **All-groups path.** It equals the per-group path in every bit for groups of every size from 1 to 1000, with and without weights, on messy labelled data. A changed formula for `MAE` or `MB` makes the check decline that metric. A metric that gains a warning for data outside its domain is declined.
- **`rank`.** With `groups=None` the results equal a stored snapshot of seeded `rank` results (`tests/rank_groups_none_golden.json`). With groups, `rank` equals `rank_table` on the `grouped_metrics` summaries for ten summaries and three methods. The exception is `"mean"` and `"trimmed_mean"` of a ratio metric, where `rank` takes the geometric mean and `grouped_metrics` the arithmetic mean (see Ratio metrics in the [groups guide](groups.md)). The resampling tests check that every candidate gets the same draws and that the scores of the groups are computed once.

For a summary function, the tests check that it gets the scores without NaN and weights that sum to 1.
