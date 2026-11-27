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
  does not. Both are addressed by the edge-case rule in the next step.
- Characterization tests that pinned `ZeroDivisionError` now assert the
  `nan`/`inf` results.
- Hardcoded metric counts in tests and `scripts/audit_metrics.py` are derived
  from the live registry and inventory.
- Version is now `0.2.0.dev0`.

### Testing

- Set `ERROR_METRICS_BLOCK_BOTTLENECK=1` to run the whole test suite on the
  NumPy path even in an environment where bottleneck is installed
  (`tests/conftest.py`).
