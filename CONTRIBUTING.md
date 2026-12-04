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

Add one test for the value and one test for the registry entry.

```python
def test_mean_signed_cubic_error():
    metrics = ErrorMetrics([2.0, 4.0], [1.0, 2.0])

    assert metrics.mean_signed_cubic_error() == 4.5


def test_mean_signed_cubic_error_registry_mapping():
    metric = MetricRegistry.get_metric("MSCE")

    assert metric.name == "Mean Signed Cubic Error"
    assert metric.function.__name__ == "mean_signed_cubic_error"
    assert metric.description == "Mean cubed residual"
```

A metric that ships in the library goes into the matching family module `error_metrics/_metrics/<family>.py`, as a method of its mixin class, with its facts (`best=` and so on) on the `register` decorator. Then add its abbreviation to `_ORDER` in `error_metrics/core.py` (the import fails without it), add its record to the audit YAML, and run `python scripts/audit_metrics.py render --write`.

Before you open a pull request, do these steps.

- [ ] Add the method to a family mixin in `error_metrics/_metrics/`, and its abbreviation to `_ORDER`.
- [ ] Register a unique name, abbreviation, and description.
- [ ] Check the inputs, the denominators, and the options.
- [ ] Add tests for the value, for bad inputs, and for the registry entry.
- [ ] Run the full test suite and the build with the development commands.
