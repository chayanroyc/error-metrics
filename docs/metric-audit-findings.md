# Metric Audit Findings and Phase 2 Proposal

This synthesis is generated from the 90 reviewed records in `audit/metrics.yaml`. It does not revise individual findings or approve runtime changes.

## Review-priority summary

Priority is a synthesis triage: High covers possible defects, Medium covers definition variants and validation gaps, and Low covers documentation, tests, overlaps, and consistent results.

| Priority | Findings |
| --- | ---: |
| High | 0 |
| Medium | 35 |
| Low | 54 |

## Evidence-backed possible defects

| Metric record | Evidence | Impact | Reviewed future action |
| --- | --- | --- | --- |

## Definition variants

| Metric record | Evidence | Impact | Reviewed future action |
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
| [ `MBD` ](metric-audit.md#metric-mbd) | The implementation is percentage relative MBD despite the unqualified dimensional name. | Output units and scale differ from MBD by division by the observation mean and factor 100. | The 0.2.0 docstring documents the percent-of-observation-mean normalization and units. Renaming the metric needs separate approval. |
| [ `RMSD` ](metric-audit.md#metric-rmsd) | The implementation returns percentage relative RMSD despite the unqualified dimensional name. | Scale and units differ from canonical RMSD. | The 0.2.0 docstring documents the percent-of-observation-mean normalization and units. Renaming the metric needs separate approval. |
| [ `MAD` ](metric-audit.md#metric-mad) | Runtime adds signed-mean normalization and factor 100 to dimensional mean absolute difference. | Output units, scale, and range differ from the registered name. | The 0.2.0 docstring documents the percent-of-observation-mean normalization and units. Renaming the metric needs separate approval. |
| [ `SD` ](metric-audit.md#metric-sd) | Runtime computes percent-normalized population residual spread without a degrees-of-freedom correction. The docstring says the divisor is N and that the NIST regression residual SD divides by the degrees of freedom. | It differs from fitted-model residual standard deviation and is insensitive to constant bias. | None. Both forms are documented in the 0.2.0 docstring. |
| [ `U95` ](metric-audit.md#metric-u95) | Runtime uses percentage-normalized components rather than dimensional SD and RMSE. The docstring gives the formula 1.96 * sqrt(SD^2 + RMSD^2) and says SD and RMSD are the percent forms. | Output is a relative percent composite rather than data-unit uncertainty. | None. Documented in the 0.2.0 docstring. |
| [ `KSI` ](metric-audit.md#metric-ksi) | Runtime uses a left-rectangle sum on the pooled discontinuity grid and fixed 1.63 critical factor. Source presentations describe the integral and commonly trapezoidal numerical evaluation. The docstring gives sum(D * dx) on the pooled grid and Ac = 1.63 / sqrt(N) * (x_max - x_min). | Discrete numerical values and normalization depend on grid and convention. | Name the left-rectangle rule in the docstring and say what N means in the critical area. |
| [ `SUSE` ](metric-audit.md#metric-suse) | Runtime uses the natural log and equal-width bins, as the authors code does. Wu et al. (2026) treat the number of bins as a sensitivity parameter, with 10 as the default. The docstring gives nats, common bins spanning all values, and separate bins over each series' own range. | Values are resolution- and convention-dependent. | None. Documented in the 0.2.0 docstring. |
| [ `IQR` ](metric-audit.md#metric-iqr) | Runtime inherits NumPy's installed default quantile interpolation, one of multiple accepted sample-quantile conventions. The docstring says linear interpolation between ranks and that other interpolation methods give different values for small samples. | Small-sample IQR can vary across conventions or dependency-era defaults. | None. Documented in the 0.2.0 docstring. |
| [ `nESkew` ](metric-audit.md#metric-neskew) | Runtime normalizes by signed max(prediction), so all-negative predictions reverse skewness sign although positive rescaling normally leaves skewness invariant. | Reported asymmetry direction depends on prediction sign convention. | The 0.2.0 docstring documents the signed max(prediction) normalization and its sign effect. Confirming the source and any change to the normalization need separate approval. |
| [ `MBF` ](metric-audit.md#metric-mbf) | Runtime computes prediction mean divided by observation mean; the cited MBF source uses the reciprocal orientation. The docstring gives the ratio of means, says the cited precipitation paper uses the reciprocal, and says the result is NaN when either mean is 0 or negative. | Over- and underprediction interpretation reverses across otherwise recognizable MBF definitions. | None. Both forms are documented in the 0.2.0 docstring. |
| [ `CPI` ](metric-audit.md#metric-cpi) | Gueymard 2014 eq 16 expresses KSI, OVER and RMSE in percent; runtime requests raw KSI and raw OVER and uses raw RMSE (Solar Forecast Arbiter form). | Runtime CPI has data units and is not comparable to the all-percent index. | Document the raw-unit variant (done in the docstring). Any change to the percent form needs separate approval. |
| [ `Gini` ](metric-audit.md#metric-gini) | Runtime returns an unnormalized discrete ranking Gini rather than a [0,1] normalized Gini coefficient. The docstring says the score is unnormalized, not in [0, 1], depends on the observations, and depends on input order for tied predictions. | Perfect ranking depends on outcome prevalence (0.3 in the characterization), and reversed ranking is negative. | The unnormalized signed scale, the data-dependent range and the tie behavior are documented in the 0.2.0 docstring. Still open: state any restriction on the outcome (observation) domain. The docstring gives a range only for nonnegative observations. |

## Validation gaps

| Metric record | Evidence | Impact | Reviewed future action |
| --- | --- | --- | --- |
| [ `NMSE` ](metric-audit.md#metric-nmse) | The implementation accepts opposite-sign means and returns a negative normalized squared error, while zero means return NaN with a MetricWarning. | Without a positive-mean domain, lower-is-better and nonnegative-error interpretations break down. | Documented in the 0.2.0 docstring. Consider explicit domain validation only in a separately reviewed behavior change. |
| [ `MNB` ](metric-audit.md#metric-mnb) | Zero observations are silently omitted. | Effective sample size changes. | Zero omission is documented in the 0.2.0 docstring. Whether to warn about or reject zero observations is still open. |
| [ `MNAE` ](metric-audit.md#metric-mnae) | The method accepts negative observations, allowing an absolute-error score below zero. | The implemented range and interpretation differ outside the positive concentration domain. | Negative-observation behavior is documented in the 0.2.0 docstring. Whether to validate the positive-observation domain is still open. |
| [ `FB` ](metric-audit.md#metric-fb) | Signed inputs are accepted although the bounded interpretation assumes nonnegative concentrations. | Values can exceed [-2,2]. | Behavior for negative inputs is documented in the 0.2.0 docstring. Whether to validate the nonnegative domain is still open. |
| [ `FAE` ](metric-audit.md#metric-fae) | Negative inputs are accepted although nonnegativity is needed for the advertised bounded absolute-error interpretation. | FAE can be negative or exceed 2. | Behavior for negative inputs is documented in the 0.2.0 docstring. Whether to validate the input domain is still open. |
| [ `GMB` ](metric-audit.md#metric-gmb) | Nonpositive pairs are omitted after a warning instead of rejecting the input. | The statistic may describe only a subset of the pairs. The docstring says pairs with a value of 0 or less are skipped with a warning. | Effective-sample behavior is documented in the 0.2.0 docstring. Whether to require strictly positive inputs is still open. |
| [ `FAC2` ](metric-audit.md#metric-fac2) | Zero-observation and negative pairs remain in N rather than enforcing a positive ratio domain. | Pairs with one zero fail and negative ratios fail. | Zero-pair handling is documented in the 0.2.0 docstring. Negative pairs are not mentioned. Whether to validate the positive domain is still open. |
| [ `RMSD` ](metric-audit.md#metric-rmsd) | The denominator is signed rather than absolute. | Negative-mean observations produce a negative error magnitude. | The signed denominator is documented in the 0.2.0 docstring. Whether to restrict the reference domain is still open. |
| [ `MAD` ](metric-audit.md#metric-mad) | The normalizer is the signed observation mean. | Negative means make an absolute error negative and zero means are undefined. | The signed denominator is documented in the 0.2.0 docstring. Whether to validate the positive-mean domain is still open. |
| [ `SD` ](metric-audit.md#metric-sd) | The denominator is the signed observation mean. | Negative means reverse sign and zero means return NaN. | The signed denominator is documented in the 0.2.0 docstring. Whether to validate the positive-mean domain is still open. |
| [ `SUSE` ](metric-audit.md#metric-suse) | n_bins is validated but no sample-size suitability rule is enforced. | Many empty bins can make small-sample entropy unstable while still returning a value. | Document bin-count sensitivity without changing runtime behavior. |
| [ `FoM` ](metric-audit.md#metric-fom) | Negative values are accepted although the min/max overlap is only bounded and area-like for nonnegative fields. | FoM may be outside 0-100 or misleading for signed data. | Behavior for negative data is documented in the 0.2.0 docstring. Whether to validate the nonnegative domain needs separate approval. |
| [ `KLD` ](metric-audit.md#metric-kld) | Runtime silently converts signed arbitrary vectors to categorical distributions by absolute value and normalization. | Sign information is discarded and ordering semantics are easy to misread. | Document D(observation\|\|prediction), positional-category semantics, absolute conversion, and zero-sum behavior. |

## Duplicate and overlap groups

| Metric record | Evidence | Impact | Reviewed future action |
| --- | --- | --- | --- |
| [ `EC` ](metric-audit.md#metric-ec) | EC, NSE and SS share one engine and return identical values. The EC, NSE and SS docstrings each name the shared engine. | Three identities return the same number. | None. The overlap is documented in the 0.2.0 docstrings. |
| [ `NMBF` ](metric-audit.md#metric-nmbf) | For positive means NMBF is MBF - 1 when MBF >= 1 and 1 - 1/MBF otherwise. The NMBF docstring gives the formula, the sign rule and the NaN domain. It calls NMBF a symmetric bias factor but does not name MBF. | NMBF and MBF carry related information with different symmetry and domain handling. | Name MBF in the NMBF docstring as the related metric. |

## Test gaps

| Metric record | Evidence | Impact | Reviewed future action |
| --- | --- | --- | --- |

## Documentation gaps

| Metric record | Evidence | Impact | Reviewed future action |
| --- | --- | --- | --- |
| [ `MNAE` ](metric-audit.md#metric-mnae) | No primary or authoritative source was identified that uniquely defines the exact MNAE name. The docstring gives the formula mean(\|pred - obs\| / obs), skipping pairs where obs = 0, and says the signed-observation denominator is as in Yu et al. (2006) Table I. It also says no source was found that defines MNAE exactly. | The registry name alone does not establish the denominator or units. The docstring states both. | Cite a domain-specific definition of the name MNAE if one is found. |
| [ `SBF` ](metric-audit.md#metric-sbf) | A slope of one does not establish agreement when the unreported fitted intercept is nonzero. | Users may overinterpret the ideal value. | Document that slope assesses proportional response, not agreement alone. |
| [ `U95` ](metric-audit.md#metric-u95) | The name does not state the assumptions required for 95% coverage. | Users may interpret the index as a calibrated interval. | Describe U95 as a model-evaluation composite, not guaranteed coverage. |
| [ `PHI` ](metric-audit.md#metric-phi) | The registered name says Percentage although runtime returns the conventional normalized fraction without multiplying by 100. The docstring says so. The docstring defines n_bins but does not state that the value is sensitive to the bin count. | Users may interpret 0.5 as 0.5 percent instead of 50 percent. The bin sensitivity is not yet documented. | Document that the value depends on n_bins. |
| [ `nESkew` ](metric-audit.md#metric-neskew) | The Correndo et al. attribution could not be verified. The docstring says so and states bias-corrected sample skewness (SciPy bias=False) and the need for at least 3 finite values. | Users lack a traceable scientific identity. The small-sample behavior is documented. | Correct the attribution if a source is found. |
| [ `nEKurt` ](metric-audit.md#metric-nekurt) | The Correndo et al. attribution could not be verified. The docstring says so and states bias-corrected excess kurtosis (SciPy fisher=True, bias=False) and the need for at least 4 finite values. | Users lack a traceable scientific identity. The values differ by three from Pearson convention and from biased estimates. The docstring says it is excess kurtosis. | Correct the attribution if a source is found. |
| [ `MAPE` ](metric-audit.md#metric-mape) | Runtime silently omits zero actuals rather than treating canonical MAPE as undefined for the dataset. | Errors at zeros are invisible and the averaging population changes. | Zero omission and asymmetry are documented in the 0.2.0 docstring. An explicit zero policy needs a separately approved runtime change. |
| [ `TAcc` ](metric-audit.md#metric-tacc) | No source for the exact formula was located. The docstring gives the formula 1 - \|b_obs - b_pred\| / \|b_obs\|, with b the least-squares slope against the position index, and says no published definition is recorded. | Its scientific identity is unclear. The formula and units are documented. | Source the formula if a published definition is found. |
| [ `dCor` ](metric-audit.md#metric-dcor) | Runtime uses the biased empirical estimator and returns NaN for degenerate constant inputs. The docstring gives dCov^2(x, y) = mean(A * B) with double-centered distance matrices and says the result is NaN for constant series. It does not call the estimator biased. | Finite-sample values differ from unbiased variants. | Say in the docstring that the estimator is the biased one. |
| [ `TSS` ](metric-audit.md#metric-tss) | Runtime fixes the Taylor-score exponent and reference correlation. The docstring gives exponent four and R0 = 1 in the formula. It does not state which standard deviation convention is used. | Values cannot be compared safely with generalized Taylor skill-score variants unless conventions are known. The exponent and R0 are now documented. | Document the population-SD convention. |
| [ `CRMSE` ](metric-audit.md#metric-crmse) | The docstring says each series has its own mean removed and that a constant offset has no effect. It says any two constant series return 0 even when their levels differ. It does not say to pair CRMSE with a bias summary. | A zero score can occur for predictions with an arbitrarily large constant offset. The docstring says so. | Add a note to the docstring to pair CRMSE with a bias summary. |

## Unresolved source questions

These are provenance questions preserved by the batch research, not inferred resolutions:

- `MNAE`: the docstring takes the signed-observation formula from Yu et al. (2006) Table I, but no source defining the exact name MNAE was located ([batch 3](research/metric-audit-batch-3.md)).
- `nESkew` and `nEKurt`: the stated Correndo et al. attribution could not be verified ([batch 6](research/metric-audit-batch-6.md)).
- `RMBF`: no independent primary source for the exact unsigned transformation under this name was established ([batch 6](research/metric-audit-batch-6.md)).
- `RNMBF`: the docstring says no published source defines this metric, and it is defined in this library.
- `TAcc`: no source for the exact fitted-slope formula was located ([batch 8](research/metric-audit-batch-8.md)).

## Non-binding Phase 2 proposal

Every proposal below requires separate approval. Ordering reflects scientific risk first, then compatibility impact and implementation dependency; it is not authorization to change behavior.

| Tier | Proposal | Scientific risk | Compatibility impact | Dependency | Approval |
| --- | --- | --- | --- | --- | --- |
| 1 | No open possible defects remain; `FB` is recorded as a definition variant (Yu et al. 2006 versus Chang and Hanna 2004). | High if one is found: possible formula, sign, domain, or ideal-value defects. | High: values, ranges, exceptions, names, or parameter behavior may change. | Scientific decision and migration policy before code. | Separate approval required |
| 2 | Define shared domain and denominator policies, then address metric-specific validation gaps such as positive-domain ratios, zero means, constant series, sample size, boolean flags, and degrees of freedom. | Medium: invalid inputs can still yield misleading values or NaN. | Medium to high: new validation or explicit edge results can break callers. | Tier 1 decisions plus a package-wide compatibility policy. | Separate approval required |
| 3 | Done in the 0.2.0 docstrings for most metrics: standard variants and units, tuple/component order, effective-sample rules, and the overlap groups `MAE`/`MAGE`, `EV`/`VAF`, and `NSE`/`SS`. Still open: the findings that stay as documentation gaps or variants (for example `KSI`, `PHI`, `dCor`, `TSS`, `CRMSE`, `TAcc`, `nESkew`, `nEKurt`, and the `MBF`/`NMBF` cross-reference). Keep the characterization coverage. | Low when documentation-only; higher if aliases are deprecated. | Low for documentation and tests; potentially high for registry cleanup. | Can start after Tier 1 naming decisions; registry changes remain separate. | Separate approval required |
