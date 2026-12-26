# Contributing

Keep each pull request to one change. Add or update tests for any change in behavior. Run the development commands. In the pull request, describe the change and how you tested it.

## Development

To install the library for development, run the tests, and build it, run these commands.

```bash
python -m pip install -e ".[dev]"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
python -m build
```

## Add a new metric

The example adds a scalar metric. The decorator `MetricRegistry.register` adds the method to the registry with a name, an abbreviation, and a description. The example is not part of the installed library.

```python
@MetricRegistry.register("Mean Signed Cubic Error", "MSCE", "Mean cubed residual")
def mean_signed_cubic_error(self) -> float:
    return float(np.nanmean((self.predictions - self.observations) ** 3))
```

`register` raises `ValueError` for the name of a removed metric (`SMA`), for the name of a component (`KGE[2]`), and for an argument without a default that is not declared. Declare such an argument with `requires=` and `best=`, for example `best=0.0, requires=("threshold",)`. When you declare `best`, the result must have the same shape: one number, or a tuple of the same length.

Add one test for the value and one test for the registry entry.

```python
def test_mean_signed_cubic_error():
    metrics = ErrorMetrics([2.0, 4.0], [1.0, 2.0])

    assert metrics.get_metrics(["MSCE"])["MSCE"] == 4.5


def test_mean_signed_cubic_error_registry_mapping():
    metric = MetricRegistry.get_metric("MSCE")

    assert metric.name == "Mean Signed Cubic Error"
    assert metric.function.__name__ == "mean_signed_cubic_error"
    assert metric.description == "Mean cubed residual"
```

A metric that ships in the library goes into the matching family module `error_metrics/_metrics/<family>.py`, as a method of its mixin class, with its facts (`best=` and so on) on the `register` decorator. A tuple metric also declares `components=`, one `(name, meaning)` pair per entry of the result, with the names of the `Returns:` tuple of the docstring. `get_metrics` uses them to label the rows of its table, and `tests/test_metric_result.py` checks them. A metric whose value scales as a fixed power of the data declares `scale_degree=k`, where multiplying both series by any c > 0 multiplies the value by c**k: 1 for `RMSE` and `MAE`, 2 for `MSE`, 0 for `R` and `KGE`. When such a metric is NaN only because a sum of the data overflows, the library computes it again on the data divided by a power of two and scales the result back. When the largest absolute value of the data is above 0 and below 2^-200, the library computes the value on the data multiplied by a power of two for the same reason, because squares and products of tiny values lose digits. A metric with a fixed threshold, a logarithm, an added constant or a parameter in data units keeps the default `None`. Every new metric also declares `weighted=True` or `weighted=False`. Declare `True` only when the weighted form passes the registry-parametrized tests in `tests/test_point_weights_metrics.py` (integer weights equal repeated rows, the scale of the weights does not matter, equal weights give the unweighted value, and the weights carry through intervals and `rank`), and, where the value is rational, add an exact reference to `tests/_weights_reference.py`. A metric that declares `False` raises `ValueError` when it gets unequal weights. Then add its abbreviation to `_ORDER` in `error_metrics/core.py` (the import fails without it), add its record to the audit YAML, add a row with its purpose and range to the reference table in `docs/metrics.md` and its abbreviation to the "Metric families" table in that file, and run `python scripts/audit_metrics.py render --write`.

`grouped_metrics` needs no entry for a new metric, because it scores every metric group by group through `ErrorMetrics`. This is the per-group path. For `MAE`, `MAGE`, `CRPS`, `MSE`, `RMSE` and `MB`, an all-groups path scores all groups at once, and the call uses it only while it equals the per-group value bit for bit. If you change how one of these six computes its value, `test_the_plan_claims_all_six_metrics_and_no_others` in `tests/test_grouped.py` fails until the all-groups path gives the same bits again. A shortcut that scores a metric without `ErrorMetrics` (the all-groups path, the `rank` table, the BCa jackknife) must hand data to `ErrorMetrics` where `_is_tiny_scale` in `error_metrics/_helpers.py` is true for the group, draw or subset.

Before you open a pull request, do these steps.

- [ ] Add the method to a family mixin in `error_metrics/_metrics/`, and its abbreviation to `_ORDER`.
- [ ] Register a unique name, abbreviation, and description.
- [ ] Add its purpose and range row and its family entry to `docs/metrics.md`.
- [ ] Check the inputs, the denominators, and the options.
- [ ] Add tests for the value, for bad inputs, and for the registry entry.
- [ ] If the metric warns on a result that is not NaN, for example when it skips pairs, add the exact warning text to `DOMAIN_WARNINGS` in `tests/test_edge_case_rule.py`. If it has a `domain_note`, also add its abbreviation to `test_table_names_exactly_the_approved_metrics` in `tests/test_domain_warnings.py`.
- [ ] Run the full test suite and the build with the development commands.

## Keep the docs in step with the code

`docs/.last-checked` holds the commit that the hand-written docs were last checked against. `scripts/docs_sync.py` never edits a doc. It reports.

Before a release, follow these steps.

1. Run `python scripts/docs_sync.py status`. The report lists the public names that are new, changed, or removed in `error_metrics/` since that commit, and the lines in `README.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, and `docs/*.md` that mention each name.
2. Update the docs that the report points to. If a name appears in no doc, decide whether it needs one.
3. Commit the doc changes.
4. Run `python scripts/docs_sync.py mark` and commit `docs/.last-checked`.

`mark` refuses to run while `error_metrics/` or the docs have uncommitted changes. Add `--force` to override. The generated files `docs/metric-taxonomy.md` and `docs/metric-details.md` are outside this check. Run `python scripts/audit_metrics.py render --write` to update them and the metric table in `docs/metrics.md`.
