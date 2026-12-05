# Changelog

## Unreleased (0.2.0)

The package version is `0.2.0.dev0`. The registry has 113 metrics. Read "Breaking changes" first when you upgrade from 0.1.x.

### Breaking changes

#### Return values and defaults

- `get_metrics` and `all_metrics` return full precision by default (`round_factor=None`). Pass an integer of 0 or more to round floats, including floats inside tuples.
- Results are plain Python floats (tuple elements too), not NumPy scalars.
- `rank` and `rank_table` default to `method="promethee"` (PROMETHEE II with the usual criterion) instead of `"mean_rank"`. The score is now the net flow, higher is better, and equals `n + 1 - 2 x (weighted mean rank)` for n candidates. The order, ranks, ties, dominance and stability results are unchanged, because the two methods order candidates identically. `result.method` is `"promethee"`, `result.higher_is_better` is True and `result.method_details` is filled. In `method_ranks`, the rank grid and the `other ranking methods` line, PROMETHEE II now comes first and mean rank second. Pass `method="mean_rank"` for the old scores.
- The printout of `RankResult` is redesigned: a heading (candidates, metrics, method, direction), a `Metrics:` line, the table with `#`, `candidate` and `score`, the `Verdict:` line, a `How robust is this?` section with one line per check marked ✓ (agrees with the leader), ~ (mixed) or · (information only), and the note texts instead of "see .notes". The verdict wording changed ("'A' is best, and every check below agrees", "'A' is best, unless some metrics matter much more than others", "'A' is best, but not firmly"). The 5% challenger rule and every verdict case are unchanged. `RankResult`, `RankGrid` and `ErrorSourcesResult` also have `_repr_html_` for Jupyter, and `ErrorSourcesResult` prints a heading `Error sources: MSE ...` and its notes. Scores print with one common number of decimals (2, or more only to keep distinct scores apart), the resampling and weight lines list only candidates that were first at least once, and the note "PROMETHEE II with the usual criterion ... orders the candidates exactly as mean rank does" no longer appears (it fired on every default call; the docs explain it). Code that parses the printed text must be updated; the attributes are unchanged. The rank grid and `method_ranks` list PROMETHEE II first.
- `get_metrics` and `all_metrics` return a `MetricResult` (new, `error_metrics.MetricResult`), a subclass of `dict`, instead of a plain `dict`. The keys and values are unchanged, and indexing, iteration, `len`, `==`, `json.dumps`, `copy` and `pickle` work as before (`type(result) is dict` is now False; `isinstance(result, dict)` is True). `repr` and `print` show a table with the columns `metric`, `value`, `perfect` (the value of a perfect forecast, `none` for a metric with no fixed ideal) and `meaning` (the registry description, shortened to fit 100 columns). A tuple metric shows its score on the metric row when the first component is an overall score, then one indented row per component, with the names of its docstring (`KGE`: `r`, `alpha`, `beta`). A metric without an overall score (`SMAdecomposition`, `EventScores`, `GTcriteria`, `MEAN`, `MEDIAN`) prints a heading row and every component beneath it. A component name such as `"SMAdecomposition[0]"` is one row with the meaning of that component. Floats print with `round_factor` decimals, or 2 when it is None, with no `-0.00`. A value of 1e6 or more, or a nonzero value that would print as 0.00, uses 4 significant digits, and NaN prints as `nan` with one line that says a `MetricWarning` gives the reason. The values in the dict keep full precision, so read them with `result["MAE"]` or `dict(result)`. Code that parses the printed text must be updated. `MetricResult` also has `_repr_html_` for Jupyter, with names escaped.
- `repr` of `MetricInfo` is one line, `MetricInfo(MAE, 'Mean Absolute Error', method=mean_absolute_error, perfect=0)`, instead of the dataclass text with the function address. The fields and the constructor are unchanged. In Jupyter it shows a table with the description and the components of a tuple metric.
- `get_metrics` no longer catches exceptions. Data problems still give NaN and a `MetricWarning`. Argument errors and bugs now raise.
- An unknown metric name raises `ValueError` and lists the closest matches. The call checks all arguments before it computes any metric.
- `ErrorMetrics(None, None)` raises `ValueError("inputs contain no numeric values")`.
- Complex values for `p`, `m`, `n_bins` and `normed` raise a `ValueError` that says the value must be a real number. `NMAEp(p=1j)` raised `TypeError` before.

#### Removed and renamed metrics

- `NAE` is removed. Use `FAE`, which computes the same formula. The registry and `get_metrics` raise `ValueError` for `NAE`.
- `nESkew`, `nEKurt`, `RMBF`, `RNMBF` and `TAcc` are removed. No published source defines them.
- `MSDdec` is now `MSDdecomposition`. `SMA` is now `SMAdecomposition`, and its method `sma_metrics()` is now `sma_decomposition()`. The old names raise a `ValueError` that names the new one, in the registry and in `get_metrics`.
- The `BM` argument `c` (default 2) is removed. See `BM` below.

#### Changed formulas

Each metric now computes its published formula. Example values are old -> new.

- `VAF`: now 100 * (1 - Var(obs - pred) / Var(obs)), equal to `EV` * 100. It was 100 * the regression slope. Obs 1 to 5, pred 2, 4, 6, 8, 10: 200.0 -> 0.0.
- `MAGE`: now mean(|pred - obs|), equal to `MAE` (Yu et al. 2006). It was normalized by the observation. Obs 1, 2, 4, pred 2, 2, 2: 0.5 -> 1.0.
- `NMBF`: now Gustafson and Yu (2012) eq 4, with ideal 0 (was 1). Means of different signs, or a prediction mean of 0, give NaN. Mean pred 5, mean obs 1: 5.0 -> 4.0. Mean pred 1, mean obs 5: 0.2 -> -4.0. Mean pred 1, mean obs -5: -0.2 -> NaN.
- `CRM`: formula unchanged. Means of different signs now give NaN (Gustafson and Yu 2012). Pred 1, 1, obs -2, -3: -1.4 -> NaN.
- `R2`: now the squared Pearson correlation (Moriasi et al. 2007), range [0, 1]. It was 1 - SSE/SST, which is `NSE`. Obs 1 to 5, pred 2, 4, 6, 8, 10: -4.5 -> 1.0.
- `MASE`: the argument `m` now sets the lag of the scale. Obs 1, 3, 2, 4, 3, 5, pred = obs + 1: m = 2 gives 0.625 -> 1.0. m = 1 is unchanged at 0.625. `N <= m` gives NaN.
- `WIAr`: the A > B branch is now B/A - 1 (Willmott et al. 2012). Obs 1, 2, 3, pred 3, 0, 5: 0.3333 -> -0.3333.
- `lambda`: adds the Duveiller et al. (2016) kappa (0 if covariance >= 0, else 2|covariance|) to the denominator, so the range is [0, 1]. It equaled `LCCC` before. Obs [1, 2, 3], pred [3, 2, 1]: -1.0 -> 0.0. `LCCC` stays -1.0. With positive covariance, `lambda` still equals `LCCC`.
- `FAC2`: now the share of points with obs/pred in [0.5, 2], a fraction from 0 to 1 (best 1). It was multiplied by 100 and used pred/obs. A (0, 0) pair is now a hit. It was a miss. Obs [1, 2, 4, 0], pred [2, 5, 4, 0]: 50.0 -> 0.75.
- `BM`: the unsourced factor c (default 2) is removed from mu, as in Kyriakidis et al. (2015) eq 6. A value of 0 now means no better than random pairing. It was 0.5. Range [-1, 1]. Obs 1, 2, pred 2, 1: 0.0 -> -1.0.
- `A10`: now the share of points with obs/pred in [0.9, 1.1]. It was |error/obs| <= 0.1. A (0, 0) pair is a hit. Obs 100, pred 111: 0.0 -> 1.0. Obs 100, pred 90.5: 1.0 -> 0.0.
- `DE`: now sqrt(B_rel_mean^2 + B_area^2 + (r - 1)^2) (Schwemmle et al. 2021), range [0, inf), best 0. It returned 1 minus that. Obs 1, 2, 3, 4, 10, pred 2, 2, 4, 3, 12: 0.6302 -> 0.3698.
- `U2`: now Theil's (1966) form on changes, sqrt(sum (pred_t - obs_t)^2) / sqrt(sum (obs_t - obs_(t-1))^2) over t = 2..N, so a forecast that repeats the previous observation scores 1. It was RMSE / RMS(obs) on raw values (Kyriakidis et al. 2015 eq 3). The data must be in time order. Constant nonzero observations now give NaN. Obs 10, 11, 12, pred 10, 10, 11: 0.074 -> 1.0.
- `RAE`: now sum|pred - obs| / sum|obs - mean(obs)| (mlr3measures). Constant observations are undefined. It was the uncentered L2 ratio. Same input as `U2`: 0.2320 -> 0.4167.
- `OVER`: now integrates max(|F_obs - F_pred| - 1.63/sqrt(N), 0) (Gueymard 2014 eq 15; Espinar et al. 2009). It was the one-sided area max(F_pred - F_obs, 0) with no cutoff. The name is now "OVER Statistic" (was "Over-estimation Metric"). Obs 1, 2, 3, 4, pred = obs + 10: raw 0.0 -> 1.295, normalized 0.0 -> 12.2227. `CPI` follows: 7.5 -> 7.82375.
- `AD`: now the two-sample Anderson-Darling rank statistic A2akN in midrank form (Scholz and Stephens 1987 eq 7), range [0, inf), best 0. It weighted only by the observation ECDF with a 1e-10 stabilizer and had no published source. `scipy.stats.anderson_ksamp` reports the standardized T = (A2 - 1)/sigma_N instead. Pred 2, 2, 4, 3, 12, obs 1, 2, 3, 4, 10: 400000000.25 -> 0.282.
- `MNAE`: now divides by |obs|, as Zheng et al. (2026) section 4.1.1 define it. The result is the same for positive observations. `MNAE` now equals `RE` and shares its engine. Obs -2, 4, pred -1, 5: -0.125 -> 0.375.
- `RED`: now the published relative Euclidean distance, sqrt(((mean(pred) - mean(obs)) / mean(obs))^2 + ((std(pred) - std(obs)) / std(obs))^2 + (r - 1)^2), equal to 1 - `KGE`. It was the root mean square of the pointwise relative errors. Obs 1, 3, pred 2, 6: 1.0 -> 1.4142. Points with obs = 0 are no longer dropped. A zero observation mean gives NaN.

#### Changed results at edge cases

- One edge-case rule applies to every registered metric (details under Changed). A perfect forecast returns the best value, NaN replaces infinity, and a `MetricWarning` names the cause.
- `LCCC` uses population moments (`2*cov/(var_p + var_o + bias^2)`), so a flat series that misses gives 0 instead of NaN.
- `SD` is a two-pass residual standard deviation, and `U95` follows. `TS` is NaN when the residual spread is zero relative to the bias.
- `MSLE` returns NaN for any value below 0.
- `MBF`, `NMAEp`, `MFB` and `MFE` return NaN with a warning for data problems instead of raising `ValueError`. Invalid arguments (`p`, `n_bins`, `normed`, `RSE` `p`, `MASE` `m`) still raise.
- `dCor` with zero distance variance, `iqRMSE` with zero IQR, and `KLD` with a zero sum now return NaN. They returned 0, inf and 0.
- `SMA` slope, `SMA` intercept and `MLP` are NaN when the observations are constant or r is undefined. They returned 0. `RSE` with non-positive degrees of freedom is NaN.
- `LME` and `LCEf` return NaN instead of +/-inf when a component is undefined.
- `RNP` alpha is NaN when the prediction mean is 0, because the flow duration curve divides by that mean. It returned 1.0.
- `KSI` and `OVER` with `normed=True` return NaN with a warning when the pooled value range overflows. They returned 0.0.

### Added

#### Metrics

- Eleven metrics from the review by Naser and Alavi (2023, Table 1), each with its source in the docstring: `MSE`, `SSE`, `RelSE` (relative squared error, equal to 1 - `NSE`, so called `RelSE` because `RSE` is the Residual Standard Error), `RRSE`, `GMAE`, `GRMSE`, `MSPE`, `RMSPE`, `MRAE`, `RD` and `FBmean`.
  - `GMAE` and `GRMSE` are the same value, exp(mean(log|error|)). One error of exactly 0 gives 0.
  - `MSPE` and `RMSPE` follow Hyndman and Koehler (2006), p = 100 * error / obs. The review prints scales that are 100 and 10 times smaller. Pairs with obs = 0 are skipped with a `MetricWarning`.
  - `MRAE` is mean(|error| / |obs - mean(obs)|) as in the review. It is not the Armstrong and Collopy (1992) `MRAE`. Observations equal to the observation mean, up to rounding, are skipped with a `MetricWarning`.
  - `RD` is Eq. 8 of Krause et al. (2005), not bounded below. Any observation of 0 gives NaN.
  - `FBmean` is Eq. 1 of Chang and Hanna (2004) from the two means, positive for underprediction. The registered `FB` is a different formula (pointwise, Yu et al. 2006) with the opposite sign and is unchanged.
- `GTcriteria` (`golbraikh_tropsha_criteria()`): the five statistics of Golbraikh and Tropsha (2002) for external predictivity, (R^2, k, k', R0^2, R0'^2). The docstring lists the acceptance thresholds of Golbraikh et al. (2003), Eqs. 11 to 15. The function does not test them, and q^2 needs training-set cross-validation, so it is not computed. Eq. 6a and 6b are not self-consistent as printed. The library uses R0^2 = 1 - sum((y - k y~)^2) / sum((y - mean(y))^2) and R0'^2 = 1 - sum((y~ - k' y)^2) / sum((y~ - mean(y~))^2).
- `Rm` (`modified_squared_correlation()`): r_m^2 = r^2 (1 - sqrt(|r^2 - r0^2|)) of Roy and Roy (2008). Roy and Roy give no formula for r0^2. The library uses the R0^2 of `GTcriteria`. A value above 0.5 is their threshold for good external predictability.
- `rank` and `rank_table` take `method="syi"`: the synthesis index of Chou et al. (2014), Eq. 18. Each metric's distances from perfect are min-max scaled across the candidates (0 best, 1 worst) and averaged with the weights. `normalization` and `p` are not used. The `RI` of Cheng et al. (2014), Eqs. 11 and 12, is 1 - SyI for the same measures. The registry grows to 113 metrics.
- `PinballLoss` (`pinball_loss(alpha=None)`): mean pinball (quantile) loss, mean(alpha * max(o - p, 0) + (1 - alpha) * max(p - o, 0)). Under-prediction costs `alpha` per unit and over-prediction costs `1 - alpha`. `alpha` is required and must be a finite real number strictly between 0 and 1. `alpha = 0.5` gives `MAE / 2`, and `PinballLoss(alpha) + PinballLoss(1 - alpha) = MAE`. Values agree with scikit-learn `mean_pinball_loss`. Sources: Koenker and Bassett (1978), doi 10.2307/1913643; Gneiting and Raftery (2007), doi 10.1198/016214506000001437; Gneiting (2011), doi 10.1198/jasa.2011.r10138.
- `EventScores` (`event_scores(threshold=None, inclusive=True)`) and `contingency_table(threshold, inclusive=True)`: binary event scores from a 2x2 table of hits (a), false alarms (b), misses (c) and correct negatives (d). An event is a value >= `threshold` (> when `inclusive=False`) in both series, after non-finite pairs are dropped. `threshold` is required.
  - `event_scores` returns (FBI, POD, FAR, POFD, CSI, ETS, HSS, PSS, SEDI). Only the components with a zero denominator are NaN. SEDI is also NaN when the hit rate or the false alarm rate is 0 or 1.
  - `contingency_table` returns (a, b, c, d) as ints and is not registered.
  - PSS is not the library's `TSS` (Taylor Skill Score).
  - In `rank`, `FBI` is scored by |FBI - 1|, because FBI is 0 when no event is predicted.
  - Sources: Hogan and Mason (2012), doi 10.1002/9781119960003.ch3; Peirce (1884); Gilbert (1884); Heidke (1926); Ferro and Stephenson (2011), doi 10.1175/WAF-D-10-05030.1.
- `INE` (`information_noise(climatology=None, subtract_mean=True, weights=None)`): splits the forecast error into an information error (IE, along the observed anomaly) and a noise error (NE, at right angles to it). The two satisfy total^2 = IE^2 + NE^2. The metric returns (total, IE, NE, FI, ACC, SDAF/SDAV). Source: Bonavita and Geer (2026), Quarterly Journal of the Royal Meteorological Society 152:e70109, Eq. 1-15 and Appendix A.
  - `weights` is None (equal weights) or an array of non-negative point weights such as cos(latitude). It is given for the original inputs and cut to the kept pairs. Every mean becomes a weighted mean (Eq. A1-A12).
  - `climatology` is None, a number or an array. An array is given for the original inputs and cut to the kept pairs after non-finite pairs are dropped.
  - `subtract_mean=False` gives the uncentred form and needs a climatology. With no climatology, FI is the least-squares slope of the predictions on the observations.
  - IE^2 equals the `amplitude` component of `error_sources`. NE^2 equals its `nonlinearity` plus `random` components at lag 0.
  - In `rank`, an array climatology or weights is cut to the pairs kept for all candidates, and the activity ratio is ranked as a ratio.
- `WASPAEF` (`wasserstein_spatial_efficiency()`): Wasserstein Spatial Efficiency, a distance (0 is best) from the Pearson correlation, the SD ratio and an order-2 Wasserstein term between the two series, each centred and scaled to SD 1, plus the mean gap in units of the observation SD. It returns (WASPAEF, r, c, phi). Source: Gómez, Barboza, Hidalgo and Alfaro (2024), Sect. 2.1.3-2.1.4.
  - The library sorts each series and averages the squared differences. The paper prints an unsorted sum without 1/n.
  - The paper text does not state the centring. This reading reproduces Fig. 4 (60 of 60 readings, `docs/spatial-behaviour.md`). The score does not change when the same constant is added to both series. The docstring lists each reading.
  - Karpasitis et al. (2026) call it WSPAEF and compute it differently.
- `MSPAEF` (`modified_spatial_efficiency()`), `SPAEF` (`spatial_efficiency(n_bins=None)`) and `Esp` (`spatial_pattern_efficiency()`): single scores for how well a predicted map matches an observed map. The maps are passed flattened to 1-D, with no area weighting. Each returns the score first, then its components: (MSPAEF, r, NRMSE, G, D), (SPAEF, r, CV ratio, histogram intersection) and (Esp, Spearman rho, CV ratio, z-score term). Sources: Karpasitis, Hadjinicolaou and Zittis (2026) Eq. 7-9 (checked against the authors' Zenodo code); Demirel et al. (2018) Eq. 7; Dembélé et al. (2020) Eq. 4-7. SPAEF uses common histogram bins for both maps, unlike the authors' reference code. Taxonomy: coupling `mixed`, aspect `composite`.
- `PeakTiming` (`peak_timing(window=3, distance=100, prominence=None)`): time offset between the observed peaks and the highest prediction near each. It returns (mean absolute offset, number of peaks used) in time steps. Source: Kratzert, Klotz, Hochreiter and Nearing (2021), Appendix B; reference implementation NeuralHydrology `mean_peak_timing` (BSD-3-Clause). It is the first metric with taxonomy aspect `timing`.
- `AIndex` (`a_index(tolerance=0.20)`): share of points with obs/pred in [1 - tolerance, 1 + tolerance]. The tolerance must satisfy 0 < tolerance < 1. `A20` is `AIndex` with tolerance 0.20. Obs 100, pred 85: ratio 1.176, a hit for `AIndex` and `A20`, a miss for `A10`.
- Error decompositions:
  - `BVdecomposition` (`bias_variance_decomposition()`): MSE split into squared bias and error variance. Returns (MSE, Bias^2, Var(e)). Hodson, Over and Foks (2021), eq 13.
  - `BDSdecomposition` (`bias_distribution_sequence_decomposition()`): MSE split into squared bias, a distribution component (wrong values) and a sequence component (wrong order). Returns (MSE, Bias^2, Distribution, Sequence). Hodson et al. (2021), eq 23-31.
  - `QuantileDecomposition` (`quantile_decomposition(n_bins=4)`): MSE split by observation quantile bins. Returns (MSE, share_1, ..., share_k). Hodson et al. (2021), eq 32-35.
  - `MAEdecomposition` (`mae_decomposition()`): MAE shared among bias, proportionality and unsystematic components. Returns (MAE, MAE_b, MAE_p, MAE_u). Robeson and Willmott (2023), eq 8-17.
  - `MSEsystematic` (`mse_systematic_unsystematic()`): MSE split into systematic and unsystematic components from the OLS fit of predictions on observations. Returns (MSE, MSE_s, MSE_u). Willmott (1981); Robeson and Willmott (2023), eq 4-6.
  - `KSdecomposition` (`kobayashi_salam_decomposition()`): MSD split into squared bias, squared difference of standard deviations and lack of correlation, plus each share of the MSD. Returns (MSD, SB, SDSD, LCS, SB/MSD, SDSD/MSD, LCS/MSD). Kobayashi and Salam (2000), eq 13-24.
  - `NSEdecomposition` (`nse_decomposition()`): skill score against the observation mean (NSE) as correlation strength minus conditional bias minus unconditional bias. Returns (SS, A, B, C). Murphy (1988), eq 11-12.

#### Ranking and diagnosis

- `rank`, `rank_table` and `RankResult` (`error_metrics/ranking.py`): rank candidate predictions on several metrics. Each metric value becomes its distance from the perfect value. Ratio metrics such as `GMB`, `MBF` and the SD and mean ratios inside `KGE` use `|ln value|`. Then `"mean_rank"` (default), `"topsis"` (Hwang and Yoon 1981) or `"distance_to_perfect"` (weighted L-p distance) combine the distances. Options: weights, three normalizations, NaN policies, tuple components by index (`"KGE[2]"`), custom perfect values (`ideals`), an always-on dominance check, and an opt-in `stability=True` report (weight sweep or random weights, method agreement, leave-one-metric-out, leave-one-candidate-out). Ranking over repeats is not included. See `docs/ranking.md`.
- The rank grid, `result.method_ranks` and the `other ranking methods` line of the stability report always include the SyI order, whichever `method` you chose. Before, SyI appeared only with `method="syi"`, so `rank_grid()` has 4 method columns and `stability["method_agreement"]` compares 4 methods on every result. The README worked example now ranks on `list(CORE_SET)` and its figure shows all 4 methods.
- `RankResult.rank_grid()` and `plot_ranks(result, ax=None, cmap="Blues_r", annotate=True)`: a grid of each candidate's rank on every metric and under mean rank, TOPSIS, distance to perfect and SyI, and a heatmap of it (idea from Figure 8 of Gómez et al. 2024, doi 10.1002/joc.8619). `RankResult.method_ranks` holds the full overall ranks of all four methods on every result. matplotlib is optional (`pip install "error-metrics[plot]"`).
- Review fixes for ranking: SPOTIS ties depend on a candidate's own score only (absolute 1e-12 bins), including when no metric separates the candidates; a SPOTIS value outside its bounds raises unless it is off by pure rounding (4 machine epsilons of the larger absolute bound) and bounds whose width overflows raise; resamples in which every metric is undefined are left out of the shares, counted in `resampling["n_every_metric_undefined"]` and reported in the printout; the verdict never rests on resampling alone, and a dominator that is first in under 90% of the resamples is reported with its challengers. The docs list the tie tolerance of each method and state that the road examples of Kuo (2017) cannot be reproduced.
- `rank(..., n_resamples=None, blocks=None)`: a data-resampling (bootstrap) check of the winner (Efron 1979). Each resample draws pairs, recomputes every metric of every candidate on the same drawn pairs, and ranks again with the chosen method. `blocks=None` draws single pairs, an integer `L` draws contiguous blocks of `L` points (moving-block bootstrap, Künsch 1989) for ordered data, and an array of one label per observation draws whole groups. The result is `RankResult.resampling` (share of resamples in which each candidate is first, ranks of every resample, counts of undefined and unranked resamples). The printout gains an `if the data are resampled:` line, and the verdict also needs at least 90% of the resamples for a single winner. A metric that is undefined in a resample follows `nan_policy`. A resample in which no metric separates the candidates is a tie: each tied candidate counts as first. Labels with a missing value (NaN, NaT, None, pandas NA) raise. Ranking `MASE`, `PCD`, `PeakTiming` or `U2` with `blocks=None` warns, because single-pair resampling destroys the time order they use. `n_resamples` defaults to 1000 when `stability=True`, so `rank(..., stability=True)` now takes longer: for 3 candidates on `list(CORE_SET)`, about 1.3 s at 120 points and 16 s at 10000 points, against 0.03 s and 0.04 s before. Pass `n_resamples=0` for the old behavior. With fewer than 10 finite pairs the check is skipped with a note. The resamples use their own random stream, so the weight results for a given `seed` do not change.
- Four more ranking methods in `rank` and `rank_table`, each checked against the formulas of its paper (equation numbers in `docs/ranking.md`):
  - `method="topsis_kuo"` with `w_plus` (default 0.5): the TOPSIS of Kuo (2017), Eq. 4, ranking index `w_plus * D-_i / sum(D-) - (1 - w_plus) * D+_i / sum(D+)` on the separations of `"topsis"`. Higher is better, range -1 to 1. `w_plus` may be 0 or 1.
  - `method="vikor"` with `v` (default 0.5): Opricovic and Tzeng (2004), Eqs. 1-3. `result.method_details` holds S, R and Q. The acceptance conditions of the paper are reported in a note and never change the order. If S, R or a metric has no spread over the candidates, that term counts as 0.
  - `method="promethee"` with `promethee_thresholds={metric: (q, p)}`: PROMETHEE II of Brans and Vincke (1985), net flow of weighted pairwise preferences. The default usual criterion gives exactly the mean-rank order. A constant metric keeps its weight in the net flow, and net flows that differ only by rounding noise are ties. A threshold pair selects the linear preference with an indifference area (Eq. 3.9, s = q, s + r = p). `result.method_details` holds the outgoing, incoming and net flows.
  - `method="spotis"` with `spotis_bounds={metric: (min, max)}`: Dezert et al. (2020), Eqs. 1-4. The score of a candidate is its weighted distance from the perfect value scaled by the absolute bounds of each metric, so adding or removing a candidate cannot change the order of the others. Metrics with one fixed documented range (`KendallTau`, `BM`, `R`, `A10` and others, listed in `docs/ranking.md`) take it automatically. A metric without bounds raises `ValueError` under `method="spotis"`, a value outside its bounds raises `ValueError`, and the perfect value must lie inside the bounds. Bounds are checked for every metric, and a constant metric keeps its term in the score (Eq. 4 sums over every criterion).
- Documentation: the sources of `"mean_rank"` (Borda count, Borda 1781; average ranks, Demšar 2006) and `"distance_to_perfect"` (compromise programming, Yu 1973 and Zeleny 1982) are cited in the README methods table, `docs/ranking.md` and the `ranking.py` module docstring, which now lists all eight methods. The note that PROMETHEE II with the usual criterion gives exactly the mean-rank order is stated and tested.
- Every result carries the orders under the seven methods that need nothing extra (mean rank, TOPSIS, TOPSIS (Kuo), distance to perfect, SyI, VIKOR, PROMETHEE II) in `method_ranks`, the rank grid, the `other ranking methods` line and `plot_ranks`. SPOTIS is added only when every metric has bounds. When `spotis_bounds` covers some metrics but not all, a note says which are missing. The rank grid has three more columns than with four methods, and the verdict `wins consistently` now needs every method to agree. When there is no single firm winner, the verdict names the leader and then only the candidates that are first under some method, when one metric is left out, or in at least 5% of the weightings or resamples (a reporting convention), instead of every candidate that ever came first.
- `error_sources(observations, predictions, max_lag=None, time_step=None, n_blocks=5, n_boot=500, seed=None, block_length=None)` and `ErrorSourcesResult` (`error_metrics/diagnose.py`): splits the MSE of one prediction series into timing, bias, amplitude, nonlinearity and random components that add up to it. The result has a plain-language printout, the MSE-versus-lag curve, a shape note and an RMSE/MAE outlier indicator. It is not a registered metric. See `docs/error-sources.md` and `experiments/error_sources/`.
  - Timing follows Ebert and McBride (2000), Sect. 2.3. The lag is chosen on the mean-removed MSE. The lag is used only if it cuts that MSE by 5% and its 90% moving-block-bootstrap range (Künsch 1989) excludes 0. A best shift at the search edge is reported (`lag_at_edge`, `best_lag`) and not used.
  - Amplitude follows Hoffman et al. (1995). Bias plus amplitude and the linear residual equal the two components of `MSEsystematic` (Willmott 1981).
  - The nonlinearity step (a cross-validated isotonic curve against a straight line) and the outlier indicator are this library's own methods.
  - Validation: 119 of 120 checks pass on 60-day synthetic hourly series.
- `CORE_SET = ("MB", "MAE", "MRAE", "SMAdecomposition[0]", "SBF", "KendallTau", "KSI", "BM")`: a starting set of eight metrics, one for each question: bias, error size, relative error size, spread, gain, pattern, distribution, and overall. It replaces the earlier five-name set. A robustness test of 500 seeds on 45 kinds of synthetic paired data picked the metrics (`experiments/metric_robustness/`, `docs/metric-robustness.md`). The test winner differs from the pick for error size (`SMAdecomposition[3]`), gain (`LCEf[5]`) and pattern (`BDSdecomposition[3]`). The core set takes the standalone metric there. Distribution is a measured tie between `KSI` and `BDSdecomposition[2]`, and `KSI` is chosen because it can be called by name.
- `BM` computes the mean absolute difference over all prediction-observation pairs by sorting the predictions and using prefix sums. Time is O(N log N) and memory is O(N), where the earlier version built an N x N array (about 80 GB at 100,000 points). Results agree with the earlier formula to a relative difference of 1e-12.
- `dCor` computes the same biased (V-statistic) distance correlation by sorting, prefix sums and a merge-sort pass (Huo and Szekely 2016; Chaudhuri and Hu 2019; method as in the `dcor` package, no new dependency). Time is O(N log N) and memory is O(N), where the earlier version built N x N arrays. Results agree with the earlier formula to a relative difference of 2e-11 on tests with ties, integers, offsets of 1e6, scales from 1e-8 to 1e8, heavy tails and outliers, and, when dCor is near 0, to about 1e-17 for N up to 20,000 (for example 1000 points with one nonzero value in each series: exact value 1/999, relative error 9e-18; the float sums alone gave 3e-9). When the float sums could lose about 1e-9 or more to cancellation (checked on every call), N up to 20,000 is recomputed with exact integer arithmetic, which costs about 14 microseconds per point; larger N keeps the float result, which can differ from the exact value by about 1e-9 relative for unrelated series of 200,000 points and by about 1e-7 relative (4e-11 absolute) for very sparse series of 30,000 points. The merge-sort pass now groups blocks with a 16-bit radix sort, so 200,000 points take about 0.32 s instead of 0.39 s. Both series are shifted by their mean and scaled by a power of 2 first, so values beyond 1e154 or below 1e-162 no longer give NaN.
- `get_metrics` accepts a component name such as `"KGE[2]"` for a tuple metric. It returns that component as one number under the key `"KGE[2]"`. The base metric is computed once when both `"KGE"` and `"KGE[2]"` are requested. `params` is keyed by the base name. An index out of range, or an index on a metric that returns one number, raises `ValueError`. `rank` and `rank_table` use the same name parser, and `rank_table` accepts the output of `get_metrics` with component keys.

#### Registry and taxonomy

- Metric facts (perfect value, required arguments, tuple layout, component labels, ratio components, domain notes) are declared on each metric with `MetricRegistry.register(..., best=..., requires=..., ...)`. Inconsistent facts raise at registration. A custom metric needs none. The module tables (`REQUIRED_PARAMS`, `_BEST_VALUES` and the rest) are read-only views of the facts, built at import. Writing to them raises.
- `REQUIRED_PARAMS` lists the metrics that need an argument (`EventScores`: `threshold`, `PinballLoss`: `alpha`). `all_metrics()` skips each of them unless `params` has an entry for it.
- `get_metrics` takes a `params` argument, `{abbreviation: {keyword: value}}`, and passes each entry to that metric. A key that is not in `metric_names`, or a keyword the metric does not accept, raises `ValueError` before anything is computed.
- Metric taxonomy: every record in `audit/metrics.yaml` has a validated `taxonomy` object. `docs/metric-taxonomy.md` is generated from it, with tables of confirmed duplicates, candidate duplicates and literature gaps. `tests/test_taxonomy.py` re-runs the invariance probes against the stored labels.
- `MetricRegistry.taxonomy(abbr)` and `MetricRegistry.filter(**criteria)` expose the taxonomy labels at runtime. The labels ship in the generated module `error_metrics/_taxonomy.py`. `python scripts/audit_metrics.py render --write` regenerates it, and `render --check` fails when it is stale.

#### Warnings

- `MetricWarning` (a `RuntimeWarning` subclass) is exported from `error_metrics`.
- A metric warns when it gets data it is not made for. Values are unchanged. Example: `FB` with obs 1, pred -0.5 still gives -6.0, now with a warning.
  - Negative values: `FB`, `FBmean`, `FAE`, `FAC2`, `FoM`, `KLD`.
  - Opposite-sign means: `NMSE`.
  - A negative observation mean: `RMSD`, `MAD`, `SD`.
  - Skipped zero observations: `MAPE`, `RE`, `MNAE`, `MPE`, `MNB`, `MSPE`, `RMSPE`.
  - Observations equal to the observation mean left out: `MRAE`.
  - Observations of 0 or below left out of the bias components: `DE` (the correlation component still uses every pair).
  - Fewer points than bins: `SUSE`, `PHI`.

#### Experiment

- `spatial_behaviour` experiment (`experiments/spatial_behaviour/`): checks how `SPAEF`, `Esp`, `MSPAEF` and `WASPAEF` respond to correlation, standard-deviation ratio and mean gap. It uses the synthetic maps of Gomez et al. (2024), Sect. 2.2, and Karpasitis et al. (2026), Sect. 2.2-2.4 and 3.1 (authors' script `Metric_evaluation.py`). Nothing in the experiment is imported by the package. See `docs/spatial-behaviour.md`.
  - Library `SPAEF` matches Gomez Fig. 2 in 60 of 60 cells (G1). Library `WASPAEF` matches Gomez Fig. 4 in 60 of 60 cells (G2).
  - Karpasitis behaviour rules: 13 of 13 pass.
  - The Karpasitis arm has no `WASPAEF` rules. Karpasitis et al. state their results for their own WSPAEF, which they compute differently from the Gomez form the library follows.

### Changed

- One edge-case rule applies to every registered metric. The outermost registered metric call applies it, so direct calls and `get_metrics` behave the same.
  1. A perfect forecast (exact equality after preprocessing) returns the metric's best value, with a `MetricWarning` when the formula does not give that value.
  2. Otherwise, a defined formula returns its number.
  3. Otherwise, the result is NaN with a `MetricWarning` that names the metric and the cause. A separate warning can also report dropped invalid pairs.
  - Infinities are never returned. `ZeroDivisionError` and `OverflowError` never escape.
  - Descriptive metrics (`IQR`, `STD`, `MEAN`, `MEDIAN`) and `Gini` are exempt from the perfect-forecast value.
  - A value outside a metric's intended domain returns the formula's number plus a `MetricWarning`.
- Signed means and sums that are zero up to rounding (`|sum| <= 4*sqrt(n)*eps*sum|x|`) are treated as zero.
- `PCD` and `MASE` warn with `MetricWarning` when invalid pairs were dropped. `GMB`'s nonpositive-value warning is now a `MetricWarning`.
- `MetricWarning` text is short plain sentences that follow ASD-STE100 structure rules (no semicolons, at most 20 words per sentence). `iqRMSE` names a zero IQR as the cause.
- `rank`, `rank_table` and `error_sources` accept `Decimal` and `Fraction` numbers (weights, ideals, `p`, scores, `time_step`) like the metrics do. Results match the same numbers given as floats. A weight, ideal, `p` or `n_draws` that is NaN, too large for a float, a string or a bool raises `ValueError`. NaN scores still follow `nan_policy`.
- `PHI` and `SUSE` accept NumPy integers for `n_bins`, as `MASE` already does for `m`. `phi(n_bins=np.int64(10))` raised `ValueError` before.
- `NSE` (with `EC`, `SS` and `NNSE`), `NSEdecomposition` and `KSdecomposition` scale both series by the largest absolute value first, so tiny or huge values no longer give NaN or an all-zero result. Pred 1, 2, 4 and obs 1, 2, 3 times 1e-170: `NSE` NaN -> 0.5, and `KSdecomposition` all zeros -> shares as at scale 1.
  - When the true `NSE` is below about -1e308 (observations that vary far less than the errors), the warning says so instead of "divides by 0 or overflows".
  - `KSdecomposition` returns NaN with a warning for each squared-unit component that still overflows or underflows to 0 when the scale is undone.
- `statsmodels` is no longer a dependency. `KSI`, `OVER` and `CPI` compute the empirical CDF with NumPy, using the same arithmetic as the statsmodels `ECDF`. An old-versus-new check of all 90 metrics on 1019 inputs found no difference in any value or warning.

### Fixed

- Observations and predictions are no longer paired by flat position when their shapes or labels differ. This can break code that relied on positional pairing. `rank` now requires every candidate to have the shape of the observations, as `ErrorMetrics` always did (`rank(a, {"x": a.T})` for a 2-by-3 `a`, and a 1-D candidate for 2-D observations, were accepted before; `(n,)` against `(n, 1)` raises, as in `ErrorMetrics`). Per-point arrays (`INE` `weights` and `climatology`) and `blocks` labels in `rank` must have the shape of the observations or be 1-D with one value per observation. When both inputs are pandas objects, `ErrorMetrics`, `rank` and `error_sources` require equal indexes (same labels, same order; DataFrame columns too) and raise `ValueError` with a `reindex` hint otherwise. `ErrorMetrics(pd.Series([1., 2, 3], index=[0, 1, 2]), pd.Series([3., 2, 1], index=[2, 1, 0]))` gave a `MAE` of 1.33 by position, where the labels give 0. When both inputs are xarray DataArrays, dims and coordinate values must be equal. Nothing is aligned silently. If only one input has an index, the values pair by position as before. pandas and xarray are detected by duck typing and are not dependencies.
- Degenerate inputs no longer crash only when `bottleneck` is installed. Reductions go through an internal shim that returns NumPy scalars (`np.float64`) in both cases. Before, with `bottleneck` installed, inputs such as constant series or zero denominators raised `ZeroDivisionError` or `OverflowError` from Python floats. They now return NumPy `nan` or `inf`, as already happened without `bottleneck`.
  - The two backends still differ in last-digit rounding, about 1e-16.
  - The edge-case rule removes the other known differences: the extra `RuntimeWarning`s that NumPy emits (for example "Mean of empty slice") and the amplified case of an observed mean that is zero up to rounding.
- `DE` looks up `np.trapezoid` at call time and falls back to `np.trapz`.
- NumPy masked arrays are no longer silently unmasked. `ErrorMetrics`, `rank` (observations, candidates and masked per-point arguments such as the `INE` weights) and `error_sources` treat a masked entry as missing, exactly like NaN: the pair is dropped, and an order-dependent metric sees a gap and not a closed series. Integer masked arrays work. Masked `blocks` labels raise like NaN labels. A mask of False changes nothing. Before, the data under the mask was used (`ErrorMetrics(np.ma.array([1, 999, 3], mask=[0, 1, 0]), [1, 2, 3])` gave a `MAE` of 332.33, now 0).

### Documentation

- Every metric docstring states its formula, range, best value, NaN cases and sources. Each source in `audit/metrics.yaml` was checked against Crossref. `tests/test_docstring_sources.py` fails if a docstring drops one.
- `SUSE`, `PHI` and `NMAEp` cite Wu et al. (2026), which defines all three as computed here. The audit claim that `SUSE` is divided by ln(n_bins) had no source and is removed.
- `MNAE` cites Zheng et al. (2026) for its name.
- `CI` and `iqRMSE` sources are corrected. The dead link for `CI` is replaced. `iqRMSE` cites the metrica and HydroErr definitions.
- The help text for `SBF`, `U95`, `PHI`, `dCor`, `TSS` and `CRMSE` states the limits the audit found. Example: for `SBF`, pred = obs + 10 still scores 1.
- Audit findings: 26 documentation and test findings that the 0.2.0 docstrings cover are marked consistent. Variant and overlap findings say where both forms are documented. Open: 0 validation gaps, 21 definition variants, 2 overlaps, 0 documentation gaps.

### Internal

- Metrics with the same formula share one private engine (`NSE`/`EC`/`SS`, `MAE`/`CRPS`/`MAGE`, `MFE`/`FAE`, `MAPE`/`RE`, `MPE`/`MNB`, `MBD`/`CRM`, `EV`/`VAF`, `LCCC`/`lambda`, `KGE`/`RED`). `KGE` values and warnings are unchanged.
- Characterization tests that pinned `ZeroDivisionError` assert the `nan` and `inf` results.
- The tests and `scripts/audit_metrics.py` derive metric counts from the live registry and inventory.
- Set `ERROR_METRICS_BLOCK_BOTTLENECK=1` to run the whole test suite on the NumPy path even where `bottleneck` is installed (`tests/conftest.py`).

### Known limitations

- Warning capture inside metrics uses `warnings.catch_warnings`, which is not thread-safe in Python. Results are unaffected.
