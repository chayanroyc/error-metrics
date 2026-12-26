[Home](../README.md) | [Usage](usage.md) | [Metrics](metrics.md) | [Ranking](ranking.md) | [Error sources](error-sources.md) | [Intervals](intervals.md) | [Weights](weights.md) | [Groups](groups.md) | [All pages](../README.md#documentation)

# Metric Audit Findings

This page is generated from the 119 reviewed records in `audit/metrics.yaml`. It groups the findings by type. It does not change any finding or any metric.

## Review priority

Each finding type has one priority. High is a possible defect. Medium is a definition variant or a validation gap. Low is a documentation gap, a test gap, an overlap, or a consistent result.

| Priority | Findings |
| --- | ---: |
| High | 0 |
| Medium | 28 |
| Low | 90 |

## Possible defects

| Metric record | Evidence | Impact | Recommended action |
| --- | --- | --- | --- |

## Definition variants

| Metric record | Evidence | Impact | Recommended action |
| --- | --- | --- | --- |
| [ `KendallTau` ](metric-audit.md#metric-kendalltau) | Runtime uses SciPy's default tau-b. The docstring names tau-b, describes its tie-adjusted pair count, and says it equals tau-a, (concordant - discordant) / total pairs, when there are no ties. | Results with ties differ from the untied tau-a formula even though tau-b is a standard variant. The docstring says so. | None. Both forms are documented in the 0.2.0 docstring. |
| [ `EV` ](metric-audit.md#metric-ev) | The package's shared safe division maps all constant-target denominators to NaN. The raw formula is already NaN for zero residual variance (perfect or constant-offset predictions), but is negative infinity for positive residual variance; some APIs instead force finite scores. The docstring states that the result is NaN when the observations are constant and that some libraries return a finite score. | The implementation collapses raw negative-infinity varying-prediction cases into NaN, while raw 0/0 cases return NaN except exact agreement, which returns 1 by rule. | None. Both forms are documented in the 0.2.0 docstring. |
| [ `NMSE` ](metric-audit.md#metric-nmse) | The generic name NMSE does not identify the implemented air-quality product-of-means normalization among several established normalizations. The docstring names the air-quality form, gives the product-of-means denominator, and says other fields normalize by variance, energy, or range. | Users can compare incompatible quantities under the same abbreviation. | None. The exact denominator and application domain are documented in the 0.2.0 docstring. |
| [ `CRM` ](metric-audit.md#metric-crm) | The numerator sign is opposite Loague and Green. The docstring says positive means over-prediction and that Loague and Green subtract the other way. | Bias direction is reversed. | None. Both forms are documented in the 0.2.0 docstring. |
| [ `MASE` ](metric-audit.md#metric-mase) | Scaling uses evaluation observations rather than a training series. The docstring says the scale averages over the evaluation series itself, not a training series. | Results can differ from forecast MASE. | None. Both forms are documented in the 0.2.0 docstring. |
| [ `R2` ](metric-audit.md#metric-r2) | scikit-learn r2_score computes 1 - SSE/SST, which is NSE here; R2 is the squared correlation. | Values differ from scikit-learn whenever predictions are biased or scaled. | None. Both forms are documented in the 0.2.0 docstring. Use NSE for the scikit-learn value. |
| [ `MNB` ](metric-audit.md#metric-mnb) | Runtime returns a fraction rather than percent units. The docstring gives the units as fraction and says to multiply by 100 for percent. | Values differ by factor 100 from percent reports. | None. Documented in the 0.2.0 docstring. |
| [ `FB` ](metric-audit.md#metric-fb) | Runtime follows Yu et al. 2006 Table I (pointwise mean of 2(M-O)/(M+O), model minus observation). Chang and Hanna 2004 eq 1 is the other published version (ratio of means, observation minus prediction). | Aggregation and sign differ between the two published definitions. | None. Both forms are documented in the 0.2.0 docstring. |
| [ `MFB` ](metric-audit.md#metric-mfb) | A (0,0) pair contributes zero and remains in N, unlike legacy FB which omits it. The docstring says a (0, 0) pair contributes 0 and stays in the count, unlike FB. | MFB and FB differ when zero pairs occur despite sharing the ordinary-data formula. | None. The distinction is documented in the 0.2.0 docstring. |
| [ `MFE` ](metric-audit.md#metric-mfe) | A (0,0) pair counts as zero, whereas FAE omits it. The docstring says a (0, 0) pair contributes 0 and stays in the count, unlike FAE. | MFE and FAE differ only for zero pairs or negative-domain validation. | None. The distinction is documented in the 0.2.0 docstring. |
| [ `MBD` ](metric-audit.md#metric-mbd) | The implementation is percentage relative MBD despite the unqualified dimensional name. | Output units and scale differ from MBD by division by the observation mean and factor 100. | None. The 0.2.0 docstring documents the percent units. The name is kept, as in Gueymard (2014) (user decision 2026-11-28). |
| [ `RMSD` ](metric-audit.md#metric-rmsd) | The implementation returns percentage relative RMSD despite the unqualified dimensional name. | Scale and units differ from canonical RMSD. | None. The 0.2.0 docstring documents the percent units. The name is kept, as in Gueymard (2014) (user decision 2026-11-28). |
| [ `MAD` ](metric-audit.md#metric-mad) | Runtime adds signed-mean normalization and factor 100 to dimensional mean absolute difference. | Output units, scale, and range differ from the registered name. | None. The 0.2.0 docstring documents the percent units. The name is kept, as in Gueymard (2014) (user decision 2026-11-28). |
| [ `SD` ](metric-audit.md#metric-sd) | Runtime computes percent-normalized population residual spread without a degrees-of-freedom correction. The docstring says the divisor is N and that the NIST regression residual SD divides by the degrees of freedom. | It differs from fitted-model residual standard deviation and is insensitive to constant bias. | None. Both forms are documented in the 0.2.0 docstring. |
| [ `U95` ](metric-audit.md#metric-u95) | Runtime uses percentage-normalized components rather than dimensional SD and RMSE. The docstring gives the formula 1.96 * sqrt(SD^2 + RMSD^2) and says SD and RMSD are the percent forms. | Output is a relative percent composite rather than data-unit uncertainty. | None. Documented in the 0.2.0 docstring. |
| [ `KSI` ](metric-audit.md#metric-ksi) | Runtime uses a left-rectangle sum on the pooled discontinuity grid and fixed 1.63 critical factor. Source presentations describe the integral and commonly trapezoidal numerical evaluation. The docstring gives sum(D * dx) on the pooled grid and Ac = 1.63 / sqrt(N) * (x_max - x_min). | Discrete numerical values and normalization depend on grid and convention. | None. Documented in the 0.2.0 docstring. |
| [ `SUSE` ](metric-audit.md#metric-suse) | Runtime uses the natural log and equal-width bins, as the authors code does. Wu et al. (2026) treat the number of bins as a sensitivity parameter, with 10 as the default. The docstring gives nats, common bins spanning all values, and separate bins over each series' own range. | Values are resolution- and convention-dependent. | None. Documented in the 0.2.0 docstring. |
| [ `IQR` ](metric-audit.md#metric-iqr) | Runtime inherits NumPy's installed default quantile interpolation, one of multiple accepted sample-quantile conventions. The docstring says linear interpolation between ranks and that other interpolation methods give different values for small samples. | Small-sample IQR can vary across conventions or dependency-era defaults. | None. Documented in the 0.2.0 docstring. |
| [ `MBF` ](metric-audit.md#metric-mbf) | Runtime computes prediction mean divided by observation mean; the cited MBF source uses the reciprocal orientation. The docstring gives the ratio of means, says the cited precipitation paper uses the reciprocal, and says the result is NaN when either mean is 0 or negative. | Over- and underprediction interpretation reverses across otherwise recognizable MBF definitions. | None. Both forms are documented in the 0.2.0 docstring. |
| [ `CPI` ](metric-audit.md#metric-cpi) | Gueymard 2014 eq 16 expresses KSI, OVER and RMSE in percent; runtime requests raw KSI and raw OVER and uses raw RMSE (Solar Forecast Arbiter form). | Runtime CPI has data units and is not comparable to the all-percent index. | Document the raw-unit variant (done in the docstring). Any change to the percent form needs separate approval. |
| [ `Gini` ](metric-audit.md#metric-gini) | Runtime returns an unnormalized discrete ranking Gini rather than a [0,1] normalized Gini coefficient. The docstring says the score is unnormalized, not in [0, 1], depends on the observations, and gives tied predictions the mean over all orders of the tied pairs. | Perfect ranking depends on outcome prevalence (0.3 in the characterization), and reversed ranking is negative. | None. Documented in the 0.2.0 docstring. |
| [ `GMAE` ](metric-audit.md#metric-gmae) | One exact zero error sets the value to 0, the best value, for an imperfect forecast. | Users must not read GMAE = 0 as a perfect forecast. The docstring says so. | None. The docstring Notes state the zero rule. |
| [ `MSPE` ](metric-audit.md#metric-mspe) | The review's printed MSPE differs from the Hyndman and Koehler scale by a factor of 100, and Hyndman and Koehler do not define MSPE. | The library uses mean(p_t^2) and states the difference. | None. The docstring Notes state the difference. |
| [ `RMSPE` ](metric-audit.md#metric-rmspe) | The review's printed RMSPE differs from the Hyndman and Koehler scale by a factor of 10. | The library follows Hyndman and Koehler and states the difference. | None. The docstring Notes state the difference. |
| [ `MRAE` ](metric-audit.md#metric-mrae) | The review's MRAE is not the Armstrong and Collopy MRAE, and the library uses the review's formula under the review's name. | Users who expect the benchmark-relative MRAE get a different number. The docstring says so. | None. The docstring Notes state the difference. |
| [ `RD` ](metric-audit.md#metric-rd) | Because the numerator divides by each observation and the denominator by the mean, RD is not bounded below. | Obs 10, 0.1, 9.9, 3, 4 with pred 10, 5, 9.9, 3, 4 give a large negative value. The docstring states the range. | None. The docstring Notes state the range. |
| [ `GTcriteria` ](metric-audit.md#metric-gtcriteria) | Eq. 6a and 6b of Golbraikh and Tropsha (2002) are not self-consistent as printed, and the 2003 paper names the two directions the other way round. | The library implements the forms that match Fig. 1 of the 2002 paper. Values differ from a literal reading of the printed equations. The docstring Notes say how. | None. The docstring Notes state the difference. |
| [ `Rm` ](metric-audit.md#metric-rm) | Roy and Roy (2008) do not give a formula for r0^2, so the direction of the regression through the origin is an assumption. | Rm can differ from published values that used the other direction. | None. The docstring Notes state the assumption. |

## Validation gaps

| Metric record | Evidence | Impact | Recommended action |
| --- | --- | --- | --- |

## Duplicate and overlap groups

| Metric record | Evidence | Impact | Recommended action |
| --- | --- | --- | --- |
| [ `EC` ](metric-audit.md#metric-ec) | EC, NSE and SS share one engine and return identical values. The EC, NSE and SS docstrings each name the shared engine. | Three identities return the same number. | None. The overlap is documented in the 0.2.0 docstrings. |
| [ `NMBF` ](metric-audit.md#metric-nmbf) | For positive means NMBF is MBF - 1 when MBF >= 1 and 1 - 1/MBF otherwise. The NMBF docstring gives the formula, the sign rule and the NaN domain. It calls NMBF a symmetric bias factor but does not name MBF. | NMBF and MBF carry related information with different symmetry and domain handling. | None. Documented in the 0.2.0 docstring. |
| [ `GRMSE` ](metric-audit.md#metric-grmse) | The formula reduces to GMAE, and both metrics call one engine so they are exactly equal. | GRMSE adds no information beyond GMAE. | None. Both names stay because the review lists both. |
| [ `FBCH` ](metric-audit.md#metric-fbch) | The abbreviation FB is already registered for the pointwise Yu et al. (2006) formula with the opposite sign, so the Chang and Hanna form is registered as FBCH. | Users get both forms under different names. | None. The abbreviation FBCH is settled in 0.2.0, and FBmean raises a ValueError that names FBCH. |
| [ `NMAEF` ](metric-audit.md#metric-nmaef) | NMAEF is the pair of NMBF. Both use the same means, the same sign rule and the same undefined cases. | A user who reads NMBF without NMAEF sees the bias factor but not the error factor. | None. Documented in the 0.2.0 docstring. |
| [ `MdAPE` ](metric-audit.md#metric-mdape) | MAPE is the mean of the same percentages, and both skip zero observations with the same warning. | MdAPE is less affected than MAPE by a few very large percentage errors. | None. Documented in the 0.2.0 docstring. |
| [ `MSA` ](metric-audit.md#metric-msa) | SSPB uses the same log ratios. MSA is the median of their sizes and SSPB the median with its sign. | MSA gives the size of the typical error and SSPB its direction, both as a percent. | None. Documented in the 0.2.0 docstring. |
| [ `SSPB` ](metric-audit.md#metric-sspb) | GMB is exp(mean(ln Q)) as a ratio with ideal 1. SSPB takes the median of the same log ratios and reports a signed percent with ideal 0. | SSPB is less affected than GMB by a few pairs with very large ratios. | None. Documented in the 0.2.0 docstring. |

## Test gaps

| Metric record | Evidence | Impact | Recommended action |
| --- | --- | --- | --- |

## Documentation gaps

| Metric record | Evidence | Impact | Recommended action |
| --- | --- | --- | --- |
| [ `SSE` ](metric-audit.md#metric-sse) | The review words the SSE definition as squared differences from the observation mean, which contradicts its formula. | The formula (squared prediction errors) is implemented, and the docstring says why the review text is not followed. | None. The docstring Notes record the discrepancy. |

## Open work by tier

Each item needs a separate decision before any behaviour changes. The tiers run from highest scientific risk to lowest, then by compatibility impact and dependency.

| Tier | Item | Scientific risk | Compatibility impact | Dependency | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | No possible defect is open. `FB` is a definition variant (Yu et al. 2006 and Chang and Hanna 2004 define it differently). | High if a defect is found: formula, sign, domain, or ideal value. | High: values, ranges, exceptions, names, or parameters can change. | A decision on the correct definition, and a migration plan. | Needs a decision |
| 2 | Done for the validation gaps. Since 0.2.0, a metric given data outside its domain returns the formula's value and adds a `MetricWarning`. | Low: values are unchanged and only the warning is new. | Low: code that turns warnings into errors sees new errors. | None. | Done |
| 3 | Mostly done in the 0.2.0 docstrings: standard variants and units, the order of tuple components, effective-sample rules, and the overlap groups `MAE`/`MAGE`, `EV`/`VAF` and `NSE`/`SS`. Open: the definition variants and overlaps, for example `KSI` and the `MBF`/`NMBF` cross-reference. The characterization tests stay. | Low for documentation. Higher if an alias is deprecated. | Low for documentation and tests. Possibly high for a registry cleanup. | Naming decisions from Tier 1. Registry changes are a separate item. | Needs a decision for registry changes |
