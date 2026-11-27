# Changelog

## Unreleased (0.2.0)

### Changed

- Degenerate inputs no longer crash only when `bottleneck` is installed.
  Reductions now go through an internal shim that returns NumPy scalars
  (`np.float64`) in both cases. Previously, with bottleneck installed,
  inputs such as constant series or zero denominators raised
  `ZeroDivisionError` or `OverflowError` from Python floats. They now return
  NumPy `nan` or `inf`, as already happened without bottleneck. Known
  remaining differences between the two backends: last-digit rounding
  (amplified when an observed mean is zero up to rounding), and NumPy emits
  some `RuntimeWarning`s (for example "Mean of empty slice") that bottleneck
  does not. The edge-case rule (below) removes the warning difference and the
  amplified zero-mean case; differences around 1e-16 remain.
- Characterization tests that pinned `ZeroDivisionError` now assert the
  `nan`/`inf` results.
- Hardcoded metric counts in tests and `scripts/audit_metrics.py` are derived
  from the live registry and inventory.
- Version is now `0.2.0.dev0`.

### Added (edge-case rule)

- `MetricWarning` (a `RuntimeWarning` subclass), exported from `error_metrics`.
- One edge-case rule, applied by the outermost registered metric call (direct
  calls and `get_metrics`): a perfect forecast (exact equality after
  preprocessing) returns the metric's best value, with a `MetricWarning` when
  the formula itself does not give it; otherwise a defined formula returns its
  number; otherwise the result is NaN with a `MetricWarning` naming the metric
  and the cause (a separate warning may also report dropped invalid pairs). Infinities are never returned, and
  `ZeroDivisionError`/`OverflowError` never escape. Descriptive metrics (IQR,
  STD, MEAN, MEDIAN) and Gini are exempt from the perfect-forecast value.
- Signed means and sums that are zero up to rounding (`|sum| <= 4*sqrt(n)*eps*sum|x|`)
  are treated as zero.

### Changed (edge-case rule)

- LCCC uses population moments (`2*cov/(var_p + var_o + bias^2)`), so a flat
  series that misses gives 0 instead of NaN.
- SD is a two-pass residual standard deviation; U95 follows. TS is NaN when the
  residual spread is zero relative to the bias.
- nESkew/nEKurt use an exact zero check on the maximum prediction (works in
  units of 1e-12) and return NaN for constant normalized errors.
- TAcc uses a closed-form slope without the 1e-10 stabilizer; flat observed
  trend or fewer than 2 points gives NaN with a warning.
- MSLE returns NaN for any value below 0. MBF, RMBF, NMAEp, MFB and MFE return
  NaN with a warning for data problems instead of raising `ValueError`;
  invalid arguments (`p`, `c`, `n_bins`, `normed`, RSE `p`, MASE `m`) still raise.
- PCD, MASE and TAcc warn with `MetricWarning` when invalid pairs were dropped.
- dCor with zero distance variance, iqRMSE with zero IQR, and KLD with a zero
  sum now return NaN (were 0, inf and 0).
- SMA slope, intercept and MLP are NaN when observations are constant or r is
  undefined (were 0). RSE with non-positive degrees of freedom is NaN.
- LME and LCEf return NaN instead of +/-inf when a component is undefined.
- GMB's nonpositive-value warning is now a `MetricWarning`.
- `ErrorMetrics(None, None)` raises `ValueError("inputs contain no numeric values")`.
- DE looks up `np.trapezoid` at call time (falls back to `np.trapz`).
- `MetricWarning` text is now short plain sentences that follow ASD-STE100
  structure rules (no semicolons, at most 20 words per sentence). iqRMSE now
  names a zero IQR as the cause.

### Known limitations

- Warning capture inside metrics uses `warnings.catch_warnings`, which is not
  thread-safe in Python; results are unaffected.

### Testing

- Set `ERROR_METRICS_BLOCK_BOTTLENECK=1` to run the whole test suite on the
  NumPy path even in an environment where bottleneck is installed
  (`tests/conftest.py`).
