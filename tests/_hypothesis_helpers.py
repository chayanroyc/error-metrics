"""Shared pieces of the Hypothesis tests: the data grid, the metric property checkers and their case strategies.

``grid`` builds data of one kind from integer draws. The point_weights tests (test_point_weights_hypothesis.py)
and the library-wide property tests (test_metric_properties_hypothesis.py) both use it. The property
checkers live here, and not in the test file, so that the in-suite tests and the stress script
(one-off, many examples) run the same code.

Properties (each takes one ``Case`` and raises ``Violation``, an AssertionError, when it fails):

row_order  permuting the pairs, and the per-point arguments with them, changes no component.
perfect    with predictions equal to observations the registry returns the ideal value, and when it
           reports that the formula alone gives something else, that something else is NaN on constant data.
scaling    value(c * pred, c * obs) = c ** k * value(pred, obs) for the scale_degree k of the metric.
range      the value stays inside the closed interval the documentation gives (ranking._FIXED_RANGES).
constant   on constant data no component is rounding noise where the exact value is 0 (a nonzero value
           below 1e-7 of the data floor), and R, SpearmanR and KendallTau are NaN.

All comparisons use the tolerance of the point_weights tests: relative 1e-7, plus 1e-7 of ``data_floor``
for a component that is near 0. Counts (integer entries of a tuple) must match exactly.
"""
import collections
import dataclasses
import re
import warnings

import numpy as np
from hypothesis import HealthCheck, example, given, seed as hypothesis_seed, settings, strategies as st

import _weights_helpers as H
from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning
from error_metrics.core import NO_IDEAL, _spec
from error_metrics.ranking import _FIXED_RANGES

RTOL = 1e-7
PROPERTIES = ("row_order", "perfect", "scaling", "range", "constant")
CONSTANT_KINDS = ("constant_obs", "constant_pred", "two_constants")
NAN_ON_CONSTANT = frozenset({"R", "SpearmanR", "KendallTau"})  # no defined value for a series with no spread
# Factors that make the data non-dyadic. The grid values k / 4 * 2 ** e are exact in binary, so the mean of a
# constant series is exact and the rounding of a mean, a sum or a deviation never shows. A factor such as
# 0.1 or 1/3 makes the same series carry rounding.
MANTISSAS = (1.0, 0.1, 1.0 / 3.0, 0.7, 1.1, 3.0 / 7.0)
# Factors c of the scaling property: exact powers of 4, and two that are not exact in binary.
SCALES = tuple(4.0 ** j for j in range(-8, 9) if j) + (3.0, 0.1)


# ---- data ----

def grid(kind, k_pred, k_obs, exponent):
    """Data of one kind from integer draws: values k / 4 (ties are likely), scaled by 2 ** exponent.

    constant_obs holds one observation value, constant_both one value for both series, and zero_mean mirrors the
    first half of each series with the opposite sign, so that a weight pattern mirrored the same way gives
    a mean of exactly 0. constant_pred holds one prediction value and observations that take two values.
    two_constants holds two different constants, one per series.
    """
    p, o = np.array(k_pred, dtype=float) / 4, np.array(k_obs, dtype=float) / 4
    if kind == "continuous":  # positive, and every prediction differs from its observation (no exact-zero error)
        o = np.abs(o) + 0.25
        p = o + 0.125 * (1 + np.abs(p))
    elif kind in ("positive", "constant_obs", "constant_both", "constant_pred", "two_constants"):
        p, o = np.abs(p) + 0.25, np.abs(o) + 0.25
        if kind == "constant_obs":
            o = np.full_like(o, o[0])
        elif kind == "constant_both":
            p = o = np.full_like(o, o[0])
        elif kind == "constant_pred":
            # The first observation is above the prediction constant (so no series is perfect) and the odd ones
            # above that (so the observations are not constant).
            p = np.full_like(p, p[0])
            o[0] = p[0] + 0.25 * (1 + o[0])
            o[1::2] = o[0] + 0.25 * (1 + o[1::2])
        elif kind == "two_constants":
            p = np.full_like(p, p[0])
            o = np.full_like(o, p[0] + 0.25 * (1 + o[0]))  # always above the prediction constant
    elif kind == "zeros":
        p, o = np.abs(p), np.abs(o)
    elif kind == "zero_predictions":
        p, o = np.abs(p), np.abs(o) + 0.25
    elif kind == "zero_mean":
        h = len(p) // 2
        p, o = np.r_[p[:h], -p[:h]], np.r_[o[:h], -o[:h]]
    return np.ldexp(p, exponent), np.ldexp(o, exponent)


@dataclasses.dataclass
class Case:
    """One generated data set. perm and c are used by the row_order and scaling properties."""
    kind: str
    pred: np.ndarray
    obs: np.ndarray
    perm: np.ndarray
    c: float

    def __repr__(self):
        return (f"Case(kind={self.kind!r}, pred={self.pred.tolist()}, obs={self.obs.tolist()}, "
                f"perm={self.perm.tolist()}, c={self.c!r})")

    def as_dict(self):
        return dict(kind=self.kind, pred=self.pred.tolist(), obs=self.obs.tolist(),
                    perm=self.perm.tolist(), c=self.c)

    @classmethod
    def from_dict(cls, d):
        return cls(d["kind"], np.array(d["pred"], dtype=float), np.array(d["obs"], dtype=float),
                   np.array(d["perm"], dtype=int), float(d["c"]))


def build_case(prop, kind, k_pred, k_obs, exponent, mantissa, perm, c):
    """The case of one set of draws. Valid by construction: only the perfect property has pred equal to obs."""
    pred, obs = grid(kind, k_pred, k_obs, exponent)
    if prop == "perfect":
        pred = obs.copy()
    else:
        if np.array_equal(pred, obs):  # all draws equal: move one pair (and its mirror for zero-mean data) apart
            step = np.ldexp(0.25, exponent)
            pred[0] += step
            if kind == "zero_mean":
                pred[len(pred) // 2] -= step
        if prop == "constant" and kind in ("constant_obs", "constant_pred"):
            # The mean of the series that varies must not equal the constant: a mean bias, a mean ratio or a
            # normalised bias is then 0 by coincidence, and computed from inexact data (0.1 times a grid value)
            # it is noise that is no defect of the metric.
            varied, constant = (pred, obs[0]) if kind == "constant_obs" else (obs, pred[0])
            step = np.ldexp(0.25, exponent)
            for _ in range(4):
                if abs(float(np.mean(varied)) - constant) > 1e-6 * max(abs(constant), step):
                    break
                varied[0] += step
        pred, obs = pred * mantissa, obs * mantissa
    return Case(kind, pred, obs, np.asarray(perm, dtype=int), c)


def properties_of(abbr):
    """The taxonomy properties of a metric; a metric without taxonomy (a test-only one) gets plain ones."""
    try:
        return MetricRegistry.taxonomy(abbr)["properties"]
    except (KeyError, ValueError):
        return {"min_n": 1, "requires_time_order": False, "units": "data"}


def kinds_for(abbr, prop):
    """The data kinds a property runs on. constant_both (pred equal to obs) is for the perfect property only."""
    if prop == "perfect":
        return tuple(H.tied_kinds(abbr))
    if prop == "constant":
        return CONSTANT_KINDS
    return tuple(k for k in H.tied_kinds(abbr) if k != "constant_both") + ("constant_pred", "two_constants")


def case_strategy(abbr, prop, max_n=12):
    """Cases of n from max(4, min_n) to max_n pairs, exponents -30..30, every kind the property uses."""
    min_n = properties_of(abbr)["min_n"]

    @st.composite
    def strategy(draw):
        n = draw(st.integers(max(4, min_n), max(max_n, min_n)))
        kind = draw(st.sampled_from(kinds_for(abbr, prop)))
        exponent = draw(st.integers(-30, 30))
        n_eff = 2 * (n // 2) if kind == "zero_mean" else n
        k_pred = draw(st.lists(st.integers(-8, 8), min_size=n_eff, max_size=n_eff))
        k_obs = draw(st.lists(st.integers(-8, 8), min_size=n_eff, max_size=n_eff))
        perm = draw(st.permutations(list(range(n_eff))))
        c = draw(st.sampled_from(SCALES))
        mantissa = 1.0 if prop == "perfect" else draw(st.sampled_from(MANTISSAS))
        return build_case(prop, kind, k_pred, k_obs, exponent, mantissa, perm, c)

    return strategy()


# ---- applicability ----

def applicable(abbr, prop, bounds=_FIXED_RANGES):
    """True when the property is defined for the metric."""
    if prop == "row_order":
        return not properties_of(abbr)["requires_time_order"]
    if prop == "perfect":
        return _spec(abbr).best is not NO_IDEAL and _spec(abbr).best is not None
    if prop == "scaling":
        return _spec(abbr).scale_degree is not None
    if prop == "range":
        return abbr in bounds
    return prop == "constant"


# ---- calling ----

class Violation(AssertionError):
    """A property fails. got and expected are what the property compared (None when it compared none)."""

    def __init__(self, prop, label, got=None, expected=None, arguments=None):
        super().__init__(f"{prop}: {label}: got {got}, expected {expected}")
        self.prop, self.label, self.got, self.expected, self.arguments = prop, label, got, expected, arguments


def _call(abbr, pred, obs, arguments):
    """(components, positions of the integer entries, error text). Warnings are dropped; an exception is returned as text."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            value = ErrorMetrics(pred, obs).get_metrics([abbr], params={abbr: arguments} if arguments else None)[abbr]
        except Exception as exc:  # whether a call raises is part of what the properties compare
            return None, (), f"{type(exc).__name__}: {exc}"
    ints = tuple(i for i, v in enumerate(value) if isinstance(v, (int, np.integer)) and not isinstance(v, bool)) \
        if isinstance(value, (tuple, list)) else ()
    return H.components(value), ints, None


def _compare(prop, label, got, expected, floor, arguments, ints=(), mask=None, rtol=RTOL):
    """assert_close of the components selected by mask, counts exact; failures raise Violation."""
    if mask is not None:
        got, expected, floor = got[mask], expected[mask], np.asarray(floor)[mask]
    try:
        H.assert_close(got, expected, rtol=rtol, label=label, floor=floor)
        for i in ints:
            if mask is None or mask[i]:
                j = i if mask is None else int(np.count_nonzero(mask[:i]))
                assert got[j] == expected[j] or (np.isnan(got[j]) and np.isnan(expected[j])), (label, "count", got, expected)
    except AssertionError:
        raise Violation(prop, label, got.tolist(), expected.tolist(), arguments) from None


def _arguments(abbr, case, per_point=True):
    """The argument sets of the metric for the case.

    A per-point argument (the climatology of INE) is in the units of the data, so it is multiplied by the power
    of 2 at or below the largest |value|; a threshold becomes half of that power of 2. per_point=False leaves out the sets that have one (INE with a climatology
    has anomalies that vary even for a constant series, so a series with no spread is not what it sees).
    """
    top = float(np.max(np.abs(np.concatenate([case.pred, case.obs]))))
    unit = 2.0 ** np.floor(np.log2(top)) if top > 0 else 1.0
    out = []
    for arguments in H.argument_sets(abbr, len(case.pred)):
        if not per_point and any(k in H.PER_POINT for k in arguments):
            continue
        # An event threshold is in data units too. 0.5 * unit lies inside the data (the values of a case lie between
        # 0.25 and 2.25 times a power of 2, times a factor), while the fixed 3.0 of the probe values would put every
        # value on one side.
        out.append({k: (v * unit if k in H.PER_POINT else 0.5 * unit if k == "threshold" else v)
                    for k, v in arguments.items()})
    return out


def noise_floor(abbr, pred, obs, n_components):
    """The size below which a nonzero component of constant data is rounding noise: 1e-7 of this.

    The scale_degree of the metric gives the units of each component. A metric with no registered degree takes
    them from the taxonomy: data, data squared, or a pure number (floor 1).
    """
    if _spec(abbr).scale_degree is not None or abbr in H.UNREGISTERED_DEGREES:
        return H.data_floor(abbr, pred, obs, n_components)
    degree = {"data": 1, "squared_data": 2}.get(properties_of(abbr)["units"])
    scale = np.max(np.abs(np.concatenate([pred, obs])))
    return np.full(n_components, float(scale ** degree) if degree else 1.0)


# ---- the properties ----

def check_row_order(abbr, case, notes=None, **_):
    n = len(case.pred)
    for arguments in _arguments(abbr, case):
        base, ints, error = _call(abbr, case.pred, case.obs, arguments)
        shuffled = {k: (v[case.perm] if k in H.PER_POINT else v) for k, v in arguments.items()}
        got, _, got_error = _call(abbr, case.pred[case.perm], case.obs[case.perm], shuffled)
        if error or got_error:
            if (error or "").split(":")[0] != (got_error or "").split(":")[0]:
                raise Violation("row_order", f"{abbr} raises on one order only", got_error, error, sorted(arguments))
            if notes is not None:
                notes[f"raises {error.split(':')[0]}"] += 1
            continue
        _compare("row_order", f"{abbr} order {case.perm.tolist()}", got, base,
                 H.data_floor(abbr, case.pred, case.obs, base.size), sorted(arguments), ints)


_FORMULA = re.compile(r"is set to (.*) because the predictions equal the observations\. The formula alone gives (.*)\.$",
                      re.S)


def _parse_formula(text):
    """The numbers of the 'formula alone gives' text; NaN for the word NaN."""
    if text == "NaN":
        return None
    items = text[1:-1].split(", ") if text.startswith("(") else [text]
    return [float(item) for item in items]


def check_perfect(abbr, case, notes=None, **_):
    best = _spec(abbr).best
    constant = bool(np.ptp(case.obs) == 0)
    for arguments in _arguments(abbr, case):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                ErrorMetrics(case.obs.copy(), case.obs.copy()).get_metrics(
                    [abbr], params={abbr: arguments} if arguments else None)
            except Exception as exc:
                raise Violation("perfect", f"{abbr} raises on perfect data", f"{type(exc).__name__}: {exc}", None,
                                sorted(arguments)) from None
        for item in caught:
            if not issubclass(item.category, MetricWarning):
                continue
            found = _FORMULA.search(str(item.message))
            if not found:
                continue
            formula = _parse_formula(found.group(2))
            if formula is None:
                if notes is not None:
                    notes[f"{case.kind}{' (constant)' if constant else ''}: formula NaN"] += 1
                continue
            ideal = list(best) if isinstance(best, tuple) else [best]
            if len(formula) == len(ideal) + 1 and _spec(abbr).trailing_count:
                formula = formula[:-1]  # a count after the ideal entries has no ideal
            floor = H.data_floor(abbr, case.obs, case.obs, len(ideal))
            rounding = len(formula) == len(ideal) and (np.abs(np.array(formula) - np.array(ideal)) <= RTOL * floor).all()
            # The registry compares with atol 1e-9, which is not scale aware: a formula within rounding of the ideal
            # still warns when the data are large. The value is right, the warning is spurious; it has its own label.
            raise Violation("perfect", f"{abbr} formula alone differs from the ideal value"
                            + (" by rounding only (spurious warning)" if rounding else ""), formula,
                            list(best) if isinstance(best, tuple) else best, sorted(arguments))


def check_scaling(abbr, case, notes=None, **_):
    degree = _spec(abbr).scale_degree
    c = case.c
    for arguments in _arguments(abbr, case):
        base, ints, error = _call(abbr, case.pred, case.obs, arguments)
        got, _, got_error = _call(abbr, c * case.pred, c * case.obs, arguments)
        if error or got_error:
            if (error or "").split(":")[0] != (got_error or "").split(":")[0]:
                raise Violation("scaling", f"{abbr} raises on one scale only", got_error, error, sorted(arguments))
            continue
        degrees = list(degree) if isinstance(degree, tuple) else [degree] * base.size
        mask = np.array([d is not None for d in degrees])
        if not mask.any():
            continue
        factor = np.array([c ** d if d is not None else 1.0 for d in degrees])
        with np.errstate(all="ignore"):
            expected = base * factor
        _compare("scaling", f"{abbr} c={c!r}", got, expected,
                 H.data_floor(abbr, c * case.pred, c * case.obs, base.size), sorted(arguments), ints, mask)


def check_range(abbr, case, notes=None, bounds=_FIXED_RANGES, **_):
    low, high = bounds[abbr]
    for arguments in _arguments(abbr, case):
        got, _, error = _call(abbr, case.pred, case.obs, arguments)
        if error:
            continue
        finite = got[np.isfinite(got)]
        bad = finite[(finite < low) | (finite > high)]
        if bad.size:
            over = max(float(np.max(np.maximum(low - bad, bad - high))), 0.0)
            tiny = over <= 1e-9 * max(1.0, abs(low), abs(high))
            raise Violation("range", f"{abbr} outside [{low}, {high}]" + (" by rounding only" if tiny else ""),
                            got.tolist(), [low, high], sorted(arguments))


def _with_changed_series(case):
    """(pred, obs) with the series that varies moved at its first point; the constant series is kept."""
    pred, obs = case.pred.copy(), case.obs.copy()
    varied = obs if case.kind == "constant_pred" else pred
    varied[0] += 0.5 * float(np.max(np.abs(varied)))
    return pred, obs


def check_constant(abbr, case, notes=None, nan_required=NAN_ON_CONSTANT, **_):
    for arguments in _arguments(abbr, case, per_point=False):
        got, _, error = _call(abbr, case.pred, case.obs, arguments)
        if error:
            if notes is not None:
                notes[f"{case.kind}: raises {error.split(':')[0]}"] += 1
            continue
        if abbr in nan_required:
            if not np.isnan(got).all():
                raise Violation("constant", f"{abbr} must be NaN on a constant series", got.tolist(), "NaN",
                                sorted(arguments))
            continue
        if notes is not None and np.isnan(got).any():
            notes[f"{case.kind}: NaN"] += 1
        if _spec(abbr).scale_degree is None and np.max(np.abs(case.obs)) < 2.0 ** -4:
            continue  # no registered degree: a value below 1e-7 can be genuine for data this small (MSLE of 1e-3)
        floor = noise_floor(abbr, case.pred, case.obs, got.size)
        noise = np.isfinite(got) & (got != 0) & (np.abs(got) <= 1e-7 * floor)
        if noise.any() and case.kind != "two_constants":
            # One series varies. A component that is 0 only because of the values of that series (the sums |p - o|
            # and 2 sum |o - mean| happen to be equal) is not 0 because a series is constant: it stays 0 only
            # when the varied series changes, so keep the components that are still near 0 on changed data.
            moved = _call(abbr, *_with_changed_series(case), arguments)[0]
            if moved is None or moved.shape != got.shape:
                noise[:] = False
            else:
                moved_floor = noise_floor(abbr, *_with_changed_series(case), got.size)
                noise &= np.abs(moved) <= 1e-7 * moved_floor
        if noise.any():
            raise Violation("constant", f"{abbr} gives rounding noise where the exact value is 0", got.tolist(),
                            0.0, sorted(arguments))


CHECKERS = {"row_order": check_row_order, "perfect": check_perfect, "scaling": check_scaling,
            "range": check_range, "constant": check_constant}


# ---- running a property under Hypothesis ----

def run_property(abbr, prop, *, max_examples, max_n=12, derandomize=True, seed=None, holder=None, notes=None,
                 pinned=(), **options):
    """Run one property of one metric on generated cases; raises Violation (shrunk) when it fails.

    options go to the checker (bounds, nan_required). pinned is a list of Case run first as explicit examples.
    holder, a dict, receives the last failing case under "case" and the exception under "error"; Hypothesis
    runs the shrunk example last, so after the call it holds the minimal case.
    """
    checker = CHECKERS[prop]

    def body(case):
        if holder is not None:
            holder["calls"] = holder.get("calls", 0) + 1
        try:
            checker(abbr, case, notes=notes, **options)
        except AssertionError as exc:
            if holder is not None:
                holder["case"], holder["error"] = case, exc
            raise

    body.__name__ = f"{prop}_{abbr}"
    run = settings(derandomize=derandomize, database=None, deadline=None, max_examples=max_examples,
                   suppress_health_check=list(HealthCheck), report_multiple_bugs=False)(
        given(case_strategy(abbr, prop, max_n))(body))
    for case in pinned:
        run = example(case)(run)
    if seed is not None:
        run = hypothesis_seed(seed)(run)
    run()


def new_notes():
    return collections.Counter()
