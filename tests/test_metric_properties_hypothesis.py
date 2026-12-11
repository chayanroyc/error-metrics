"""Library-wide property tests with Hypothesis, one test per (property, metric).

Five properties hold for every metric that the property applies to (definitions in tests/_hypothesis_helpers.py):

row_order  permuting the pairs (and the per-point arguments) changes no component; metrics that need time order are left out.
perfect    with predictions equal to observations the registry's "formula alone gives ..." text never names a
           finite value other than the ideal one (NaN is allowed on constant data); metrics with no ideal are left out.
scaling    value(c * pred, c * obs) = c ** k * value(pred, obs) for the registered scale_degree k.
range      the value stays inside the closed interval of ranking._FIXED_RANGES.
constant   constant observations, constant predictions or two constants: no component is rounding noise where the
           exact value is 0, and R, SpearmanR and KendallTau are NaN.

The data lie on a power-of-two grid times a factor (see MANTISSAS), 4 to 12 pairs, exponents -30 to 30. The run is
derandomized with MAX_EXAMPLES examples per test. Each property is also run on test-only metrics: a correct
one that must pass and a wrong one per property that must fail, so that the checks are known to catch a violation.

A metric that fails a property because of a defect of the library is listed in KNOWN_BUGS with a reason and the
smallest failing case found by the stress run (pinned as an explicit example, so the failure shows within the few
examples of the suite). The test is then a strict xfail: it turns red once the defect is fixed, which is the signal
to delete the entry. EXEMPT lists metrics a property does not apply to, with the reason.
"""
import contextlib

import pytest

hypothesis = pytest.importorskip("hypothesis")

import numpy as np  # noqa: E402

import _hypothesis_helpers as HH  # noqa: E402
from error_metrics import MetricRegistry  # noqa: E402
from error_metrics.ranking import _FIXED_RANGES  # noqa: E402

MAX_EXAMPLES = 30

# (metric, property) -> reason the property does not apply.
EXEMPT = {
    ("PCD", "perfect"): "documented: a flat step is not a correct direction, so the formula alone gives less than 1 on "
                        "a perfect forecast with a plateau; the docstring says the result is then set to 1 with a warning",
    ("SPAEF", "row_order"): "its histogram overlap g bins z-scores, and on tied data a z-score lies on a bin edge: the mean "
                            "differs by 1 ulp between row orders and moves that value to the next bin (checked: z = 0.69810346290004, "
                            "1e-16 from an interior edge), so g jumps by one count",
}

# (metric, property) -> (reason, smallest failing case as a dict for Case.from_dict). Filled from the stress run.
KNOWN_BUGS = {
    ("PeakTiming", "perfect"): (
        "a flat-topped observed peak is matched to the first point of the predicted plateau (the documented tie rule), so "
        "the formula alone gives offset 1 for predictions equal to the observations; the registry hides that on exact "
        "equality only (one prediction away from the peak changed, the result is (1.0, 1))",
        dict(kind="positive", pred=[0.25, 0.25, 0.5, 0.5, 0.5, 0.25, 0.25], obs=[0.25, 0.25, 0.5, 0.5, 0.5, 0.25, 0.25],
             perm=list(range(7)), c=1.0)),
    ("SMAdecomposition", "perfect"): (
        "on perfect data of size about 1e4 and above the formula gives rounding noise in component 4 (1.4e-6 at 2e5), above the "
        "registry's absolute tolerance 1e-9, so a spurious 'formula alone gives' warning is emitted; the returned value is right",
        dict(kind="positive", pred=[4096.0, 4096.0, 8192.0, 16384.0], obs=[4096.0, 4096.0, 8192.0, 16384.0],
             perm=[0, 1, 2, 3], c=1.0)),
    ("CRM", "row_order"): (
        "CRM tests pred_mean * obs_mean < 0 directly, so a prediction mean that is 0 up to rounding (the library's own "
        "_pred_mean_is_zero flag is True) gives NaN or -1 depending on the row order",
        dict(kind="signed", pred=[-0.1, -0.2, 0.3, 0.7, -0.7], obs=[1.0] * 5, perm=[0, 1, 3, 4, 2], c=1.0)),
    ("CRM", "scaling"): (
        "same defect as CRM row_order: this data gives -1, the same data times 3 gives NaN",
        dict(kind="signed", pred=[-0.05, 0.07500000000000001, 0.125, -0.15000000000000002], obs=[0.0, 0.0, 0.0, 0.025],
             perm=[0, 1, 2, 3], c=3.0)),
    ("DE", "constant"): (
        "B_area is 1.1e-16 for two constant series, where the exact value is 0 (b_rel - mean(b_rel) is rounding noise)",
        dict(kind="two_constants", pred=[0.025] * 6, obs=[0.05625] * 6, perm=list(range(6)), c=1.0)),
    ("KLD", "constant"): (
        "two constant series give 1.7e-16 where the docstring says the result is 0 (obs / sum(obs) and pred / sum(pred) differ in the last bit)",
        dict(kind="two_constants", pred=[0.025] * 3, obs=[0.075] * 3, perm=[0, 1, 2], c=1.0)),
    ("BDSdecomposition", "constant"): (
        "Sequence is 2.7e-20 for constant observations, where the exact value is 0 (Var(e) - Var(w) is rounding noise)",
        dict(kind='constant_obs', pred=[0.05, 0.025, 0.025, 0.025], obs=[0.025, 0.025, 0.025, 0.025], perm=[0, 1, 2, 3], c=1.0)),
    ("PHI", "range"): (
        "PHI is 1.0000000000000002, above its upper bound 1: the probabilities of a complete overlap add to a hair above 1 and nothing clamps",
        dict(kind='signed', pred=[0.0, 0.25, 0.25, -0.25, -0.25, -0.25, -0.25, 0.5, 0.5, -0.5, -0.75], obs=[0.0, 0.25, 0.25, -0.25, -0.25, -0.25, -0.25, 0.5, -0.5, -0.75, 0.5], perm=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], c=1.0)),
    ("lambda", "range"): (
        "lambda is -2.2e-16, below its lower bound 0: the covariance is 0 up to rounding but computed positive (3.5e-18), so it takes the 1 - MSE / D branch, which has no clamp (the covariance < 0 branch returns exactly 0)",
        dict(kind="positive", pred=[0.16666666666666666, 0.3333333333333333, 0.5, 0.08333333333333333],
             obs=[0.75, 0.25, 0.75, 0.5833333333333333], perm=[0, 1, 2, 3], c=1.0)),
    ("WIA", "range"): (
        "WIA is -2.2e-16, below its lower bound 0: 1 - SSE / denominator with SSE equal to the denominator in exact arithmetic, no clamp",
        dict(kind='positive', pred=[0.08333333333333333, 0.08333333333333333, 0.16666666666666666, 0.5], obs=[0.5, 0.5, 0.6666666666666666, 0.08333333333333333], perm=[0, 1, 2, 3], c=1.0)),
}


def _applicable(prop):
    return sorted(a for a in MetricRegistry.get_all_metrics()
                  if HH.applicable(a, prop) and (a, prop) not in EXEMPT)


def _params():
    out = []
    for prop in HH.PROPERTIES:
        for abbr in _applicable(prop):
            marks = []
            if (abbr, prop) in KNOWN_BUGS:
                marks = [pytest.mark.xfail(strict=True, raises=HH.Violation, reason=KNOWN_BUGS[(abbr, prop)][0])]
            out.append(pytest.param(prop, abbr, id=f"{prop}-{abbr}", marks=marks))
    return out


@pytest.mark.parametrize("prop, abbr", _params())
def test_metric_property(prop, abbr):
    pinned = [HH.Case.from_dict(KNOWN_BUGS[(abbr, prop)][1])] if (abbr, prop) in KNOWN_BUGS else []
    HH.run_property(abbr, prop, max_examples=MAX_EXAMPLES, pinned=pinned)


def test_every_property_applies_to_many_metrics():
    counts = {prop: len(_applicable(prop)) for prop in HH.PROPERTIES}
    total = len(MetricRegistry.get_all_metrics())
    assert counts["constant"] == total
    assert counts["row_order"] >= 100 and counts["perfect"] >= 100 and counts["scaling"] >= 55, counts
    assert counts["range"] >= len(_FIXED_RANGES) - 1, counts
    assert set(_FIXED_RANGES) <= set(MetricRegistry.get_all_metrics())


def test_exempt_and_known_bug_entries_name_metrics_the_property_applies_to():
    for abbr, prop in list(EXEMPT) + list(KNOWN_BUGS):
        assert HH.applicable(abbr, prop), (abbr, prop)
    assert not set(EXEMPT) & set(KNOWN_BUGS)


# ---- the properties on test-only metrics ----

def _good(self):
    return float(np.mean(np.abs(self.diff)))


def _order_dependent(self):
    return float(np.mean(self.diff * np.arange(len(self.diff))))  # depends on the position of each pair


def _perfect_not_zero(self):
    return float(np.mean(np.abs(self.diff))) + 1.0  # ideal 0, but 1 on a perfect forecast


def _wrong_degree(self):
    return float(np.mean(self.diff ** 2))  # degree 2, registered as degree 1


def _out_of_range(self):
    return 1.5  # the range given for it is [0, 1]


def _noisy_variance(self):
    """Variance of the observations with the mean as sum * (1 / n): not the exact value on a constant series."""
    n = len(self.observations)
    mean = float(np.sum(self.observations)) * (1.0 / n)
    return float(np.mean((self.observations - mean) ** 2))


def _zero_on_constant(self):
    return 0.0 if np.ptp(self.observations) == 0 else float(np.mean(np.abs(self.diff)))


TEST_METRICS = {
    "TGOOD": ("Test good metric", _good, dict(best=0.0, scale_degree=1)),
    "TORDER": ("Test order dependent", _order_dependent, dict(best=0.0, scale_degree=1)),
    "TPERF": ("Test perfect not ideal", _perfect_not_zero, dict(best=0.0)),
    "TSCALE": ("Test wrong degree", _wrong_degree, dict(best=0.0, scale_degree=1)),
    "TRANGE": ("Test out of range", _out_of_range, dict(best=0.0)),
    "TNOISE": ("Test noisy variance", _noisy_variance, dict(best=0.0, scale_degree=2)),
    "TZERO": ("Test zero on constant", _zero_on_constant, dict(best=0.0)),
}
BOUNDS = {"TGOOD": (0.0, 1e300), "TRANGE": (0.0, 1.0)}
# metric -> (property, options of that property)
MUTANTS = {
    "TORDER": ("row_order", {}),
    "TPERF": ("perfect", {}),
    "TSCALE": ("scaling", {}),
    "TRANGE": ("range", {"bounds": BOUNDS}),
    "TNOISE": ("constant", {}),
    "TZERO": ("constant", {"nan_required": frozenset({"TZERO"})}),
}


@contextlib.contextmanager
def _test_metrics(*names):
    for abbr in names:
        title, function, facts = TEST_METRICS[abbr]
        MetricRegistry.register(title, abbr, "test only", weighted=False, **facts)(function)
    try:
        yield
    finally:
        for abbr in names:
            MetricRegistry._unregister(abbr)


@pytest.mark.parametrize("prop", HH.PROPERTIES)
def test_the_properties_hold_for_a_correct_metric(prop):
    options = {"bounds": BOUNDS} if prop == "range" else {}
    with _test_metrics("TGOOD"):
        assert HH.applicable("TGOOD", prop, BOUNDS)
        HH.run_property("TGOOD", prop, max_examples=MAX_EXAMPLES, **options)


@pytest.mark.parametrize("abbr", sorted(MUTANTS))
def test_each_property_catches_its_wrong_metric(abbr):
    prop, options = MUTANTS[abbr]
    with _test_metrics(abbr):
        assert HH.applicable(abbr, prop, BOUNDS)
        with pytest.raises(HH.Violation):
            HH.run_property(abbr, prop, max_examples=MAX_EXAMPLES, **options)


def test_the_test_metrics_are_removed_afterwards():
    with _test_metrics(*TEST_METRICS):
        pass
    assert not set(TEST_METRICS) & set(MetricRegistry.get_all_metrics())
