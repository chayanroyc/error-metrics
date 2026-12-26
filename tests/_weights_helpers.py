"""Shared pieces of the point_weights tests: test-only weighted metrics, data, and the property checkers.

The checkers (``check_duplicate_rows``, ``check_scale`` ...) are written once. The tests run them for every
metric the registry marks ``weighted=True``, and also for the metrics registered here, so that the checkers
and the infrastructure (intervals, BCa, rank, the overflow retry) are exercised before and independently of
any library metric being weighted.
"""
import contextlib
import inspect
import warnings

import numpy as np

from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning
from error_metrics._helpers import _Undefined
from error_metrics.core import NO_IDEAL, _spec
from _metric_probe_kwargs import required_kwargs
from test_row_shuffle import _kinds as taxonomy_kinds, _tied_data

RTOL = 1e-9


def weighted_metrics():
    """The abbreviations of the registered metrics that declare weighted=True, sorted."""
    return sorted(a for a in MetricRegistry.get_all_metrics() if _spec(a).weighted)


def refused_metrics():
    """The abbreviations of the registered metrics that declare weighted=False, sorted."""
    return sorted(a for a in MetricRegistry.get_all_metrics() if not _spec(a).weighted)


# ---- test-only metrics ----

RECORDED = []  # the normalised weights (or None) seen by TREC, one entry per call


def _twmae(self):
    return float(self._data_mean(np.abs(self.diff)))


def _twmse(self):
    value = self._data_mean(self.diff ** 2)
    if not np.isfinite(value):
        raise _Undefined("a sum of squares overflows")
    return float(value)


def _twvar(self):
    """(weighted variance of the residual, weighted bias): uses the stored means and weights."""
    mean = self._data_mean(self.diff)
    variance = self._data_mean((self.diff - mean) ** 2)
    return float(variance), float(self.pred_mean - self.obs_mean)


def _tbad(self):
    return float(np.mean(np.abs(self.diff)))  # ignores the weights although it declares weighted=True


def _trec(self):
    RECORDED.append(None if self._w is None else self._w.copy())
    return float(self._data_mean(np.abs(self.diff)))


def _tref(self):
    return float(np.mean(np.abs(self.diff)))


def _tnested(self):
    """Calls a refused metric from inside a weighted one (the refusal must not be bypassed by nesting)."""
    return float(MetricRegistry.get_metric("TREF").function(self))


CUSTOM = {
    "TWMAE": ("Test weighted MAE", _twmae, dict(best=0.0, scale_degree=1, weighted=True)),
    "TWMSE": ("Test weighted MSE", _twmse, dict(best=0.0, scale_degree=2, weighted=True)),
    "TWVAR": ("Test weighted variance and bias", _twvar,
              dict(best=(0.0, 0.0), overall_first=True, scale_degree=(2, 1), weighted=True)),
    "TBAD": ("Test metric that ignores weights", _tbad, dict(best=0.0, weighted=True)),
    "TREC": ("Test recorder", _trec, dict(best=0.0, weighted=True)),
    "TREF": ("Test refused metric", _tref, dict(best=0.0, weighted=False)),
    "TNEST": ("Test nested call", _tnested, dict(best=0.0, weighted=True)),
}
GOOD_CUSTOM = ("TWMAE", "TWMSE", "TWVAR")


@contextlib.contextmanager
def custom_metrics(*names):
    """Register the named test-only metrics and remove them afterwards.

    With no name, every metric but TNEST is registered: TNEST raises whenever the weights are set, so it
    breaks any call that runs every metric.
    """
    names = names or tuple(a for a in CUSTOM if a != "TNEST")
    RECORDED.clear()
    for abbr in names:
        title, function, facts = CUSTOM[abbr]
        MetricRegistry.register(title, abbr, "test only", **facts)(function)
    try:
        yield names
    finally:
        for abbr in names:
            MetricRegistry._unregister(abbr)
        RECORDED.clear()


# ---- data and arguments ----

DATA_KINDS = ("continuous", "positive", "zeros", "zero_predictions", "signed", "constant_obs", "constant_both",
              "zero_mean")

# Metrics whose value is 0 as soon as one error is exactly 0 (a geometric mean of the errors). The tied
# whole-number kinds always have such an error, so the weights could never change the value there. They also
# get the "continuous" kind, whose errors are never 0.
ZERO_ERROR_COLLAPSES = ("GMAE", "GRMSE")


def tied_kinds(abbr):
    """The kinds of data a metric accepts (taxonomy labels), plus constant and zero-mean data.

    A metric without taxonomy (a test-only one) gets the three plain kinds.
    """
    try:
        kinds = list(taxonomy_kinds(abbr))
    except (KeyError, ValueError):
        kinds = ["positive", "zeros", "signed"]
    extra = ["constant_obs", "constant_both"]
    if "signed" in kinds:
        extra.append("zero_mean")
    if abbr in ZERO_ERROR_COLLAPSES:
        kinds = ["continuous"] + kinds
    return kinds + extra


def data(kind, n, seed):
    """(pred, obs, w_unit) of one kind. Whole numbers with many ties. For kind zero_mean the weights must be symmetric.
    Values stay below about 1e3, so no sum of the repeated rows overflows. With weights a sum is a weighted mean
    and cannot overflow, so near the float range a weighted value and the repeated-rows value differ by design.
    """
    if kind in ("positive", "zeros", "zero_predictions", "signed"):
        return _tied_data(kind, n, seed)
    rng = np.random.default_rng(seed)
    if kind == "continuous":  # positive, no ties, and no pair with prediction equal to observation
        obs = rng.gamma(4, 1.5, n) + 0.5
        return obs * np.exp(rng.normal(0, 0.3, n)), obs
    if kind == "constant_obs":
        return np.round(rng.gamma(4, 1.5, n)).clip(1), np.full(n, 4.0)
    if kind == "constant_both":
        return np.full(n, 4.0), np.full(n, 4.0)
    if kind == "zero_mean":
        half = n // 2
        base = np.round(rng.normal(0, 3, half))
        base[0] = 3
        noise = np.round(rng.normal(0, 2, half))
        obs = np.r_[base, -base]
        pred = np.r_[np.round(0.8 * base) + noise, -np.round(0.8 * base) - noise]
        return pred, obs
    raise ValueError(kind)


def counts_for(kind, n, zeros=False):
    """Integer weights 1..4 (or 0..4 with zeros), mirrored on the two halves for the zero-mean kind."""
    modulus = 5 if zeros else 4
    shift = 0 if zeros else 1
    if kind == "zero_mean":
        half = n // 2
        base = (np.arange(half) * 3 + 1) % modulus + shift
        base[0] = max(int(base[0]), 1)
        return np.r_[base, base]
    counts = (np.arange(n) * 7 + 2) % modulus + shift
    counts[0] = max(int(counts[0]), 1)
    return counts


EXTRA_ARGUMENTS = {
    "NMAEp": [{"p": 1.0}, {"p": 3.0}],
    "AIndex": [{"tolerance": 0.1}, {"tolerance": 0.3}],
    "PinballLoss": [{"alpha": 0.5}, {"alpha": 0.1}],
    "INE": [{"climatology": "per-point"}, {"climatology": "per-point", "subtract_mean": False}],
}
PER_POINT = ("climatology",)
# Arguments a weighted metric may have beyond these tables: its own weights (INE) are tested separately.
OWN_WEIGHT_ARGUMENTS = {"INE": {"weights"}}


def argument_sets(abbr, n, seed=5):
    """Keyword arguments to try: the required ones, then the non-default sets of EXTRA_ARGUMENTS."""
    base = required_kwargs(abbr)
    sets = [base]
    rng = np.random.default_rng(seed)
    for extra in EXTRA_ARGUMENTS.get(abbr, []):
        item = dict(base)
        for key, value in extra.items():
            item[key] = np.round(rng.normal(0, 1, n)) if value == "per-point" else value
        sets.append(item)
    return sets


def covered_argument_names(abbr):
    names = set(required_kwargs(abbr))
    for extra in EXTRA_ARGUMENTS.get(abbr, []):
        names |= set(extra)
    return names | OWN_WEIGHT_ARGUMENTS.get(abbr, set())


def argument_names(abbr):
    """The keyword names of a metric function beyond self."""
    parameters = list(inspect.signature(MetricRegistry.get_metric(abbr).function).parameters.values())[1:]
    return {p.name for p in parameters if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}


def repeat_arguments(arguments, counts):
    return {k: (np.repeat(v, counts) if k in PER_POINT else v) for k, v in arguments.items()}


# ---- calling ----

def components(value):
    return np.array(value if isinstance(value, (tuple, list)) else [value], dtype=float)


def run(abbr, pred, obs, w=None, arguments=None):
    """The components of one metric from get_metrics, without warnings. Raises what the call raises."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        em = ErrorMetrics(pred, obs, point_weights=w)
        value = em.get_metrics([abbr], params={abbr: arguments} if arguments else None)[abbr]
    return components(value)


# Scale degrees of metrics that register none because their overflow retry does not apply (INE rescales its own
# data), but whose components scale with the data. INE: total, IE and NE are in data units, FI, ACC and the
# ratio have none. Without these degrees the floor would be 1, far below the rounding noise of a component that
# is exactly 0 in one run when the data are near 1e300.
UNREGISTERED_DEGREES = {"INE": (1, 1, 1, 0, 0, 0)}


def data_floor(abbr, pred, obs, n_components):
    """The smallest value that counts as nonzero for each component: rtol-free, in the units of the component.

    A component that equals 0 in one run can be rounding noise in the other, so it is compared with a floor of
    ``scale ** degree`` where scale is the largest absolute value of the data and degree is the metric's
    scale_degree for that component (0 for a ratio or a metric without a degree). The floor is per
    component, so a large component of a tuple does not loosen the tolerance of a small one.
    """
    values = np.concatenate([np.ma.filled(np.ma.asarray(x, dtype=float), np.nan).ravel() for x in (pred, obs)])
    values = np.abs(values[np.isfinite(values)])
    scale = np.float64(values.max() if values.size else 1.0)
    degree = _spec(abbr).scale_degree
    if degree is None:
        degree = UNREGISTERED_DEGREES.get(abbr)
    degrees = list(degree) if isinstance(degree, tuple) else [degree] * n_components
    degrees = (degrees + [None] * n_components)[:n_components]
    with np.errstate(all="ignore"):
        floors = [scale ** d if d is not None else np.float64(1.0) for d in degrees]
    # A floor that overflows or underflows is dropped: that component is then compared relatively only.
    return np.array([f if np.isfinite(f) and f > 0 else 0.0 for f in floors])


def assert_close(got, expected, rtol=RTOL, label="", floor=None):
    """Same NaN pattern, and each finite component equal within rtol of itself plus rtol of its floor.

    floor is an array with one value per component (see ``data_floor``). With no floor a component
    that is 0 in ``expected`` must be 0 in ``got``.
    """
    assert got.shape == expected.shape, (label, got, expected)
    assert (np.isnan(got) == np.isnan(expected)).all(), (label, got, expected)
    finite = np.isfinite(expected)
    atol = np.zeros(expected.shape) if floor is None else rtol * np.asarray(floor, dtype=float)
    ok = np.abs(got[finite] - expected[finite]) <= rtol * np.abs(expected[finite]) + atol[finite]
    assert ok.all(), (label, got, expected)


# ---- checkers (each raises AssertionError) ----

def check_duplicate_rows(abbr, sizes=(24, 9)):
    """Integer weights (also with zeros) give the same value as repeating each pair that many times."""
    compared = 0
    for n in sizes:
        for kind in tied_kinds(abbr):
            pred, obs = data(kind, n, 11 + n)
            for zeros in (False, True):
                counts = counts_for(kind, n, zeros)
                for arguments in argument_sets(abbr, len(pred)):
                    got = run(abbr, pred, obs, counts, arguments)
                    expected = run(abbr, np.repeat(pred, counts), np.repeat(obs, counts), None,
                                   repeat_arguments(arguments, counts))
                    compared += bool(np.isfinite(expected).any())
                    assert_close(got, expected, label=f"{abbr} duplicate rows, {kind}, n={n}, zeros={zeros}",
                                 floor=data_floor(abbr, pred, obs, got.size))
    assert compared, f"{abbr} gave no finite value on any data set, so the duplicate-rows check proved nothing"


def check_scale(abbr, sizes=(24, 9)):
    """Weights times 7.3 or over 1e6 give the same values; half-integer weights equal twice-integer weights."""
    for n in sizes:
        for kind in tied_kinds(abbr):
            pred, obs = data(kind, n, 3 + n)
            fractional = counts_for(kind, n).astype(float) + 0.5
            for arguments in argument_sets(abbr, len(pred)):
                base = run(abbr, pred, obs, fractional, arguments)
                for factor in (7.3, 1e-6, 2.0 ** 40):
                    assert_close(run(abbr, pred, obs, fractional * factor, arguments), base, rtol=1e-12,
                                 label=f"{abbr} weights x {factor}, {kind}, n={n}",
                                 floor=data_floor(abbr, pred, obs, base.size))
                assert_close(run(abbr, pred, obs, 2 * fractional, arguments), base, rtol=1e-12,
                             label=f"{abbr} doubled weights, {kind}, n={n}",
                             floor=data_floor(abbr, pred, obs, base.size))


def _messages(function):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            value = function()
        except Exception as exc:  # the error type and text are part of what must not change
            value = ("raised", type(exc).__name__, str(exc))
    return value, [(w.category, str(w.message)) for w in caught]


def same_value(a, b):
    """Exact equality through tuples, with NaN equal to NaN."""
    if isinstance(a, (tuple, list)):
        return isinstance(b, (tuple, list)) and len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return (a != a and b != b) or a == b
    return a == b


def check_equal_weights_match_unweighted(abbr, cases):
    """For each (name, pred, obs): equal weights give the same value and the same warnings as no weights."""
    function = MetricRegistry.get_metric(abbr).function
    arguments = required_kwargs(abbr)
    for name, (pred, obs) in cases.items():
        n = np.size(pred)
        plain, plain_warnings = _messages(lambda: function(ErrorMetrics(pred, obs), **arguments))
        for factor in (1.0, 2.5):
            equal, equal_warnings = _messages(
                lambda: function(ErrorMetrics(pred, obs, point_weights=np.full(n, factor)), **arguments))
            assert same_value(plain, equal), (abbr, name, plain, equal)
            assert plain_warnings == equal_warnings, (abbr, name, plain_warnings, equal_warnings)


def _assert_inside_zero_mean_tolerance(reference, weights, margin=0.5):
    """The exact weighted mean of each zero-mean series is within ``margin`` times the zero-mean tolerance.

    ``reference`` is the unweighted ErrorMetrics. The weighted sum is computed exactly (Fractions), over
    the normalised weights the library stores, and compared with 4 sqrt(n) eps times the weighted sum of the
    absolute values, the tolerance of ``_signed_sum_is_zero``.
    """
    from fractions import Fraction
    from error_metrics._pairs import normalised_weights
    w = normalised_weights(np.asarray(weights, dtype=float))
    assert w is not None, "the perturbed weights must differ"
    for flag, values in ((reference._obs_mean_is_zero, reference.observations),
                         (reference._pred_mean_is_zero, reference.predictions)):
        if not flag:
            continue
        total = abs(sum(Fraction(float(wi)) * Fraction(float(v)) for wi, v in zip(w, values)))
        scale = sum(Fraction(float(wi)) * abs(Fraction(float(v))) for wi, v in zip(w, values))
        tolerance = 4 * np.sqrt(len(values)) * np.finfo(float).eps * float(scale)
        assert float(total) <= margin * tolerance, (
            f"perturbed weights move a zero mean to {float(total):.3g}, tolerance {tolerance:.3g}; use a smaller perturbation")


# Metrics that divide each error by |obs - mean(obs)|, and skip an observation that equals the mean up to rounding.
DIVIDES_BY_DEVIATION = frozenset({"MRAE"})


def _assert_inside_at_mean_tolerance(reference, weights, margin=0.5):
    """Each observation that is at the observation mean stays within ``margin`` times the tolerance of the weighted mean.

    ``reference`` is the unweighted ErrorMetrics. The weighted mean is computed exactly (Fractions) over the
    normalised weights the library stores, and compared with 4 sqrt(n) eps max|obs|, the tolerance of
    ``_obs_at_mean``.
    """
    from fractions import Fraction
    from error_metrics._pairs import normalised_weights
    w = normalised_weights(np.asarray(weights, dtype=float))
    assert w is not None, "the perturbed weights must differ"
    obs = reference.observations
    mean = sum(Fraction(float(wi)) * Fraction(float(v)) for wi, v in zip(w, obs))
    tolerance = 4 * np.sqrt(len(obs)) * np.finfo(float).eps * float(np.max(np.abs(obs)))
    for value in obs[reference._obs_at_mean]:
        assert float(abs(Fraction(float(value)) - mean)) <= margin * tolerance, (
            f"perturbed weights move the mean away from an observation by {float(abs(Fraction(float(value)) - mean)):.3g}, "
            f"tolerance {tolerance:.3g}; use a smaller perturbation")


def check_nearly_equal_weights(abbr, cases, rtol=1e-6):
    """Weights that differ by 1e-13 from equal give the same value (to rtol) and the same warning texts."""
    function = MetricRegistry.get_metric(abbr).function
    arguments = required_kwargs(abbr)
    for name, (pred, obs) in cases.items():
        n = np.size(pred)
        weights = 1.0 + 1e-13 * (np.arange(n) % 3)
        if n < 2:
            continue
        plain, plain_warnings = _messages(lambda: function(ErrorMetrics(pred, obs), **arguments))
        reference = ErrorMetrics(pred, obs)
        if reference._obs_mean_is_zero or reference._pred_mean_is_zero:
            # The data sit on the zero-mean edge: the mean is 0 only up to the rounding tolerance
            # (4 sqrt(n) eps of the mean absolute value). Weights that differ by 1e-13 give a mean near 1e-14
            # of the data scale, which is above that tolerance and so truly not 0. A perturbation below the
            # tolerance keeps the data on the edge; the margin is checked, so the test cannot go flaky.
            weights = 1.0 + 1e-15 * (np.arange(n) % 3)
            _assert_inside_zero_mean_tolerance(reference, weights)
        elif abbr in DIVIDES_BY_DEVIATION and reference._obs_at_mean.any():
            # The same edge for a metric that divides by |obs - mean(obs)| (MRAE): an observation that equals the
            # mean up to the rounding tolerance is skipped, and weights 1e-13 apart move the weighted mean
            # (and with it the term, which is 1 / |obs - mean|) well outside that tolerance. A smaller
            # perturbation keeps the point at the mean; the margin is checked.
            weights = 1.0 + 1e-15 * (np.arange(n) % 3)
            _assert_inside_at_mean_tolerance(reference, weights)
        near, near_warnings = _messages(lambda: function(ErrorMetrics(pred, obs, point_weights=weights), **arguments))
        a, b = components(plain), components(near)
        assert_close(b, a, rtol=rtol, label=f"{abbr} {name}", floor=data_floor(abbr, np.asarray(pred), np.asarray(obs), a.size))
        assert [m for _, m in plain_warnings] == [m for _, m in near_warnings], (abbr, name, plain_warnings, near_warnings)


def strong_weights(n):
    """Weights from 1 to 32 in powers of two, in a repeating order."""
    return 2.0 ** (np.arange(n) * 5 % 6)


def unequal_weights(n):
    """Strongly unequal weights (1, 2, 4, 8, 3, 6, 12, 5 ...), never all equal."""
    return np.array([1.0, 2.0, 4.0, 8.0, 3.0, 6.0, 12.0, 5.0])[np.arange(n) % 8] + (np.arange(n) // 8)


def weighted_differs(abbr, n=40):
    """True when unequal weights change at least one component of the metric on at least one data kind."""
    for kind in tied_kinds(abbr):
        if kind in ("constant_obs", "constant_both", "zero_mean"):
            continue
        pred, obs = data(kind, n, 17)
        for arguments in argument_sets(abbr, len(pred)):
            plain = run(abbr, pred, obs, None, arguments)
            weighted = run(abbr, pred, obs, unequal_weights(n), arguments)
            if np.isnan(plain).tolist() != np.isnan(weighted).tolist():
                return True
            finite = np.isfinite(plain)
            if finite.any() and not np.allclose(weighted[finite], plain[finite], rtol=1e-9, atol=0):
                return True
    return False


# Metrics that read the observations only. rank compares candidates that share the observations, so every candidate
# gets the same value and rank raises "No metric is left". The other entry points are still checked for them.
OBSERVATION_ONLY = frozenset({"STD"})

# Metrics that rank through a component other than the first: MEAN[0] is the observation mean, the same for every
# candidate, and MEAN[1] is the prediction mean.
RANK_COMPONENT = {"MEAN": 1}


def rank_arguments(abbr):
    """(metric name, ideals) that let rank use the first component of a metric (RANK_COMPONENT names another), or None for a metric it cannot rank."""
    best = _spec(abbr).best
    if best is NO_IDEAL:
        name = abbr if not _spec(abbr).nan_length else f"{abbr}[{RANK_COMPONENT.get(abbr, 0)}]"
        return name, {name: 0.0}
    if isinstance(best, tuple):
        return (abbr if _spec(abbr).overall_first else f"{abbr}[0]"), None
    return abbr, None


def metric_warning_texts(caught):
    return [str(w.message) for w in caught if issubclass(w.category, MetricWarning)]
