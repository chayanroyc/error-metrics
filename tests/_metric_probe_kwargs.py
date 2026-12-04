"""Example argument values for metrics that cannot run without an argument.

The metrics that need arguments, and their names, are declared on the registry
(requires=...). The values here are test data. alpha is not 0.5, because the
taxonomy probes measure swap_invariant and penalty_symmetric.
"""
from error_metrics.core import _spec

ARGUMENT_VALUES = {"threshold": 3.0, "alpha": 0.9}
# The taxonomy probes need a threshold that makes the paired EventScores table non-degenerate.
PROFILES = {"taxonomy_probe": {"threshold": 10.0}}


def required_kwargs(abbr, profile=None):
    """Keyword arguments that make the metric runnable. Fails for an argument name with no example value."""
    names = _spec(abbr).requires
    missing = [n for n in names if n not in ARGUMENT_VALUES]
    assert not missing, f"{abbr} requires {missing}; add example values to tests/_metric_probe_kwargs.py"
    values = {**ARGUMENT_VALUES, **PROFILES.get(profile, {})}
    return {n: values[n] for n in names}
