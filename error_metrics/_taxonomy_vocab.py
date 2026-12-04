"""Controlled vocabulary of the metric taxonomy (stdlib only, private).

Single home for the axis names and allowed labels; used by core filters and
by scripts/audit_metrics.py validation.
"""

TAXONOMY_AXES = (
    "coupling", "aspect", "error_form", "scaling", "scaling_order", "aggregation",
    "swap_invariant", "penalty_symmetric",
)
TAXONOMY_FIELDS = TAXONOMY_AXES + ("properties", "shares_engine_with", "note")
TAXONOMY_PROPERTY_FIELDS = (
    "requires_nonnegative",
    "requires_positive",
    "requires_nonzero_obs",
    "requires_nonzero_mean",
    "requires_time_order",
    "min_n",
    "outlier_sensitivity",
    "units",
    "output_shape",
)
TAXONOMY_BOOLEAN_PROPERTIES = TAXONOMY_PROPERTY_FIELDS[:5]
TAXONOMY_VALUES = {
    "coupling": {
        "unpaired", "paired_point", "paired_pattern", "sequential", "mixed",
        "univariate",
    },
    "aspect": {
        "accuracy", "bias", "spread", "association", "distribution_shape",
        "timing", "composite", "decomposed", "summary",
    },
    "error_form": {
        "signed", "absolute", "squared", "log_ratio", "hit_rate", "rank",
        "distribution_distance", "dependence", "moments", "not_applicable",
    },
    "scaling": {
        "none", "observations", "pred_plus_obs", "obs_spread_or_mean_baseline",
        "persistence_baseline", "dimensionless_by_construction",
    },
    "scaling_order": {"per_point", "after_aggregation", "not_applicable"},
    "aggregation": {
        "mean", "median", "geometric_mean", "sum", "max", "not_applicable",
    },
}
TAXONOMY_PROPERTY_VALUES = {
    "outlier_sensitivity": {"high", "moderate", "low"},
    "units": {"data", "squared_data", "percent", "none", "mixed"},
    "output_shape": {"scalar", "additive_tuple", "tuple"},
}
# Scalings that divide by a reference quantity. Only these have a scaling order.
TAXONOMY_SCALED = {
    "observations", "pred_plus_obs", "obs_spread_or_mean_baseline",
    "persistence_baseline",
}
