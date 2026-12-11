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
    ("PeakTiming", "perfect"): "documented tie rule: a flat-topped observed peak is matched to the first point of the "
                               "predicted plateau, so with obs [0.25, 0.25, 0.5, 0.5, 0.5, 0.25, 0.25] a prediction with the "
                               "same plateau but a first value of 0.125 scores offset 1 instead of 0; the registry hides that "
                               "only when the predictions equal the observations exactly, so the formula alone gives offset 1 there",
    ("SPAEF", "row_order"): "its histogram overlap g bins z-scores, and on tied data a z-score lies on a bin edge: the mean "
                            "differs by 1 ulp between row orders and moves that value to the next bin (checked: z = 0.69810346290004, "
                            "1e-16 from an interior edge), so g jumps by one count",
}

# (metric, property) -> (reason, smallest failing case as a dict for Case.from_dict). An entry is a strict xfail pinned to
# its case.
KNOWN_BUGS = {
    ("CRM", "row_order"): (
        "CRM tests pred_mean * obs_mean < 0 directly, so a prediction mean that is 0 up to rounding (the library's own "
        "_pred_mean_is_zero flag is True) gives NaN or -1 depending on the row order",
        dict(kind="signed", pred=[-0.1, -0.2, 0.3, 0.7, -0.7], obs=[1.0] * 5, perm=[0, 1, 3, 4, 2], c=1.0)),
    ("CRM", "scaling"): (
        "same defect as CRM row_order: this data gives -1, the same data times 3 gives NaN",
        dict(kind="signed", pred=[-0.05, 0.07500000000000001, 0.125, -0.15000000000000002], obs=[0.0, 0.0, 0.0, 0.025],
             perm=[0, 1, 2, 3], c=3.0)),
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
