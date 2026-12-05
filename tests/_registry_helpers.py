"""Metric sets that the registry declares, defined once for the tests."""
from error_metrics import MetricRegistry
from error_metrics.core import NO_IDEAL, _spec

ALL_METRICS = frozenset(MetricRegistry.get_all_metrics())
# Metrics with no fixed ideal value (best=NO_IDEAL on the registration).
EXEMPT = frozenset(a for a in ALL_METRICS if _spec(a).best is NO_IDEAL)
# Metrics that cannot run without an argument (requires=... on the registration).
NEEDS_ARGUMENT = frozenset(a for a in ALL_METRICS if _spec(a).requires)

# Deliberate pins, kept in this one place. They guard against a wrong
# best=NO_IDEAL or requires=... on a registration, which the registry-derived
# sets above cannot catch on their own. Edit them only when a metric truly
# gains or loses a fixed ideal or a required argument.
EXPECTED_EXEMPT = frozenset({"IQR", "STD", "MEAN", "MEDIAN", "Gini", "DiagRatios"})
EXPECTED_NEEDS_ARGUMENT = frozenset({"EventScores", "ClassScores", "DiagRatios", "PinballLoss"})
