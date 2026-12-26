"""The metric registry, the per-metric facts and the edge-case rule that wraps every metric."""

import copy
import inspect
import numpy as np
import threading
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from typing import Any, Dict, List, Tuple, Callable, Optional

from ._helpers import MetricWarning, _ArgumentError, _REMOVED_METRICS, _Undefined, _because_of, _fmt, _name_list, _points, split_component
from ._taxonomy import TAXONOMY as _TAXONOMY
from ._taxonomy_vocab import TAXONOMY_AXES as _TAXONOMY_AXES
from ._text import _NUMBER_CELL, _TEXT_CELL


@dataclass(repr=False)
class MetricInfo:
    """Information about a metric including its name, function, and description.

    ``repr`` gives one line: the abbreviation, the name, the method of ``ErrorMetrics`` and the
    perfect value. In Jupyter the object shows as a small table that adds the description and,
    for a tuple metric, its components.
    """
    name: str
    function: Callable
    description: str
    abbreviation: str

    def __repr__(self) -> str:
        method = getattr(self.function, "__name__", None) or "?"
        return (f"MetricInfo({self.abbreviation}, {self.name!r}, method={method}, "
                f"perfect={_perfect_text(_spec(self.abbreviation))})")

    def _repr_html_(self) -> str:
        """The metric as an HTML table for Jupyter."""
        from html import escape as e
        facts = _spec(self.abbreviation)
        method = getattr(self.function, "__name__", None) or "?"
        rows = [("abbreviation", self.abbreviation), ("name", self.name), ("method", f"ErrorMetrics.{method}"),
                ("description", self.description), ("perfect", _perfect_text(facts))]
        out = ["<table class='metric-info'><tbody>"]
        out.extend(f"<tr><th style='{_TEXT_CELL}'>{e(k)}</th><td style='{_TEXT_CELL}'>{e(str(v))}</td></tr>"
                   for k, v in rows)
        out.append("</tbody></table>")
        if facts.components:
            out.append(f"<table class='metric-components'><thead><tr><th style='{_NUMBER_CELL}'>component</th>"
                       + "".join(f"<th style='{_TEXT_CELL}'>{h}</th>" for h in ("name", "perfect", "meaning"))
                       + "</tr></thead><tbody>")
            for i in range(len(facts.components) if facts.per_bin_default is None else 2):
                name, meaning = _component_label(self.abbreviation, i)
                perfect = _perfect_cell(_ideal_at(self.abbreviation, i))
                out.append(f"<tr><td style='{_NUMBER_CELL}'>{i}</td>"
                           + "".join(f"<td style='{_TEXT_CELL}'>{e(v)}</td>" for v in (name, perfect, meaning)) + "</tr>")
            out.append("</tbody></table>")
        return "".join(out)
# Report the public classes under their historical module path.
MetricInfo.__module__ = "error_metrics.core"


class _NoIdeal:
    """Type of NO_IDEAL: the best value of a metric that has no fixed ideal."""
    __slots__ = ()

    def __repr__(self):
        return "NO_IDEAL"


# IQR, STD, MEAN, MEDIAN and Gini have no fixed ideal (audit/metrics.yaml, output.ideal_value).
NO_IDEAL = _NoIdeal()


@dataclass(frozen=True)
class _MetricFacts:
    """Facts about one metric, declared on its MetricRegistry.register decorator.

    best: the perfect value (a float, or a tuple of floats for tuple metrics), or NO_IDEAL.
        None means undeclared; only custom metrics registered without facts have it.
    per_bin_default: for a metric whose best value is all zeros with one more entry than its
        n_bins argument (the total plus one share per bin), the default n_bins. best holds the
        default form and _best_value_for gives the form for the n_bins of the call.
    trailing_count: the result has one more entry after the ideal ones, a count with no ideal
        (PeakTiming returns (mean |offset|, peaks used)). A perfect forecast keeps
        the count of the formula, or 0 when the formula is undefined.
    nan_length: length of the all-NaN tuple of a tuple metric with no fixed ideal.
    requires: keyword names the metric cannot run without. all_metrics() skips the metric
        unless params has an entry for it.
    overall_first: for a tuple metric, True when element 0 is the overall score (it may be named
        without an index when ranking), False when it must be named with an index. None for
        other metrics.
    ratio: for a scalar metric, True when it is a true ratio with perfect value 1 (scored by
        |ln value| when ranking). For a tuple metric, the frozenset of indices of such components.
    domain_note: check (self, value, args, kwargs, abbr) -> warning text or None for data
        outside the intended domain of the metric. The value is never changed.
    per_point: names of the array arguments with one value per observation (INE). Ranking
        cuts them to the kept pairs.
    components: for a tuple metric, one (name, meaning) pair of text per entry of the result, in
        order. The name is the one in the "Returns:" tuple of the docstring and the meaning is
        what the docstring says about it ("" when it says nothing). A per-bin metric
        (per_bin_default) lists entry 0 and one template pair for the others, in which "{k}"
        stands for the number of the entry (QuantileDecomposition: "share_{k}"). The printout of
        get_metrics labels the component rows with it. None for a scalar metric and for a custom
        tuple metric registered without labels, whose components then print as "[0]", "[1]", ...
    scale_degree: the degree k with value(c * pred, c * obs) = c ** k * value(pred, obs) for every
        c > 0, or None. None means the metric is not exactly homogeneous (it has a fixed threshold, a
        logarithm, an added constant or a parameter in data units) and gets no rescaled retry. An int
        gives k for a scalar metric, and for a tuple metric the same k for every component. A tuple
        of int or None gives one k per component of a tuple metric, None for a component that is not
        homogeneous. When the metric is NaN because a sum, a sum of squares or a sum of products of
        the data overflows, the registry computes it again on the data divided by one power of two
        and multiplies the result back (see ``_apply_edge_case_rule``). A metric with a parameter in
        data units, such as a threshold, declares None.
    weighted: True when the metric has a weighted form, so that it runs on an ``ErrorMetrics`` built with
        point_weights. False when it has none: it then raises ValueError with point_weights set, and
        all_metrics skips it. None means undeclared. Every built-in metric declares True or False, and a
        custom metric that declares nothing counts as False.
    """
    best: Any = None
    per_bin_default: Optional[int] = None
    trailing_count: bool = False
    nan_length: Optional[int] = None
    requires: Tuple[str, ...] = ()
    overall_first: Optional[bool] = None
    ratio: Any = False
    domain_note: Optional[Callable] = None
    per_point: Tuple[str, ...] = ()
    components: Optional[Tuple[Tuple[str, str], ...]] = None
    scale_degree: Any = None
    weighted: Optional[bool] = None

    @property
    def ideal(self):
        """The best value, or None when the metric has no fixed ideal."""
        return None if self.best is None or self.best is NO_IDEAL else self.best

    def is_ratio(self, index=None) -> bool:
        """True when the scalar (index None) or the component at index is a true ratio."""
        if isinstance(self.ratio, frozenset):
            return index in self.ratio
        return bool(self.ratio) and index is None


_NO_FACTS = _MetricFacts()


def _spec(abbr: str) -> _MetricFacts:
    """Facts of one metric. A metric registered without facts gets empty facts (no fixed ideal)."""
    return MetricRegistry._facts.get(abbr, _NO_FACTS)


def _ideal_at(abbr: str, index: Optional[int]):
    """Perfect value of a scalar metric (index None) or of one component, or None when there is no fixed ideal.

    A per-bin metric has 0 for every component. A count after the ideal entries (PeakTiming) has none.
    """
    best = _spec(abbr).ideal
    if best is None:
        return None
    if not isinstance(best, tuple):
        return best if index is None else None
    if _spec(abbr).per_bin_default is not None:
        return 0.0
    if index is None or index >= len(best):
        return None
    return best[index]


def _perfect_cell(value) -> str:
    """One perfect value as text; "none" when the metric has no fixed ideal."""
    return "none" if value is None else f"{value:g}"


def _perfect_text(facts: "_MetricFacts") -> str:
    """The perfect value of a metric as text: a number, a tuple of numbers, or "none"."""
    best = facts.ideal
    if best is None:
        return "none"
    if isinstance(best, tuple):
        items = [f"{b:g}" for b in best] + (["none"] if facts.trailing_count else [])
        return "(" + ", ".join(items) + ("" if facts.per_bin_default is None else ", ...") + ")"
    return f"{best:g}"


def _component_label(abbr: str, index: int) -> Tuple[str, str]:
    """(name, meaning) of component ``index`` of a tuple metric; ("[i]", "") when it has no label."""
    labels = _spec(abbr).components
    if not labels:
        return f"[{index}]", ""
    if index < len(labels) and (_spec(abbr).per_bin_default is None or index == 0):
        return labels[index]
    if _spec(abbr).per_bin_default is not None and index >= 1:
        name, meaning = labels[-1]
        return name.replace("{k}", str(index)), meaning.replace("{k}", str(index))
    return f"[{index}]", ""


_state = threading.local()


def _component_requests(pairs) -> Dict[str, frozenset]:
    """{base: indices} for each base that ``pairs`` of (base, component index or None) ask for by component only.

    A base that any pair asks for by its bare name (index None) is left out, so a bare request keeps
    the NaN warning of the whole metric.
    """
    asked: Dict[str, Optional[set]] = {}
    for base, index in pairs:
        if index is None:
            asked[base] = None
        elif asked.get(base, set()) is not None:
            asked.setdefault(base, set()).add(index)
    return {base: frozenset(indices) for base, indices in asked.items() if indices is not None}


@contextmanager
def _requested_components(requests):
    """Tell the metric calls inside the block which components of a tuple metric the caller reads.

    ``requests`` is the result of ``_component_requests``. A metric that is undefined warns about
    the components in it only; a metric that is not in it warns as before. A request that an
    enclosing block has made for the same metric stays in force, because ``rank`` asks
    ``get_metrics`` for whole metrics and reads only some of their components. The previous
    requests are restored on exit.
    """
    previous = getattr(_state, "requests", None)
    _state.requests = {**requests, **(previous or {})}
    try:
        yield
    finally:
        _state.requests = previous

# The rescaled retry of a metric is checked against a second one on data divided by 2 ** 8 more.
_RETRY_CHECK_STEP = 8
_RETRY_AGREEMENT = 1e-12


def _is_finite(value) -> bool:
    try:
        return bool(np.isfinite(value))
    except TypeError:
        return True


def _is_undefined_value(value) -> bool:
    if isinstance(value, tuple):
        return any(not _is_finite(v) for v in value)
    return not _is_finite(value)


def _without_infinities(value):
    if isinstance(value, tuple):
        return tuple(np.nan if np.isinf(v) else v for v in value)
    return np.nan if np.isinf(value) else value


def _matches_best(value, best, floors=None) -> bool:
    """True when the value equals the best value up to rounding noise (rtol 1e-9).

    ``floors`` has one entry per component: the absolute tolerance is 1e-9 * floor, where the floor is
    scale ** degree for a component with a nonzero scale_degree (see ``_noise_floors``). Without a
    floor, or where it is 0, the absolute tolerance is 1e-9.
    """
    if isinstance(best, tuple):
        if not isinstance(value, tuple) or len(value) != len(best):
            return False
        atol = 1e-9 if floors is None else _absolute_tolerance(floors, len(best))
        return bool(np.all(np.abs(np.asarray(value, dtype=float) - np.asarray(best, dtype=float))
                           <= atol + 1e-9 * np.abs(np.asarray(best, dtype=float))))
    if isinstance(value, tuple):
        return False
    atol = 1e-9 if floors is None else _absolute_tolerance(floors, 1)[0]
    return bool(np.isclose(value, best, rtol=1e-9, atol=atol))


def _absolute_tolerance(floors, length):
    """1e-9 times the floor of each component; 1e-9 where the floor is missing, 0 or not finite."""
    floors = (list(floors) + [None] * length)[:length]
    return np.array([1e-9 * f if f is not None and np.isfinite(f) and f > 0 else 1e-9 for f in floors])


def _noise_floors(self, degree, length):
    """The size of the data in the units of each component: scale ** degree with scale the largest absolute value.

    A component with a scale_degree of 0, None or a ratio has no floor (None): it is compared with the
    absolute tolerance 1e-9. A floor that overflows or underflows is also None.
    """
    degrees = list(degree) if isinstance(degree, tuple) else [degree] * length
    degrees = (degrees + [None] * length)[:length]
    if not any(d for d in degrees):
        return None
    values = np.abs(np.concatenate((np.asarray(self.predictions, dtype=float).ravel(),
                                    np.asarray(self.observations, dtype=float).ravel())))
    values = values[np.isfinite(values)]
    scale = np.float64(values.max() if values.size else 1.0)
    with np.errstate(all="ignore"):
        return [scale ** d if d else None for d in degrees]


def _best_value_for(abbr, args, kwargs):
    """Best value of one call. Its length follows n_bins for per-bin metrics."""
    facts = _spec(abbr)
    default_bins = facts.per_bin_default
    if default_bins is None:
        return facts.ideal
    return (0.0,) * (int(kwargs.get("n_bins", args[0] if args else default_bins)) + 1)


def _best_output(best):
    if isinstance(best, tuple):
        return tuple(b if type(b) is int else float(b) for b in best)
    return float(best)


def _negative_values_note(text):
    """Domain check for metrics meant for values of 0 or more."""
    def check(self, value, args, kwargs, abbr):
        if (self.predictions < 0).any() or (self.observations < 0).any():
            return f"{abbr} got negative values. {text}"
        return None
    return check


def _negative_value_note(self, value, args, kwargs, abbr):
    """Domain check for metrics that must not be negative (RMSD, MAD, SD, NMSE)."""
    if value < 0:
        if abbr == "NMSE":
            return (f"{abbr} is negative because the prediction and observation "
                    "means have opposite signs.")
        return f"{abbr} is negative because the observation mean is negative."
    return None


def _skipped_zero_note(self, value, args, kwargs, abbr):
    """Domain check for the percentage metrics that skip observations of 0."""
    zeros = int((self.observations == 0).sum())
    if 0 < zeros < self.N:
        return f"{abbr} skipped {_points(zeros)} where the observation is 0."
    return None


def _skipped_mean_note(self, value, args, kwargs, abbr):
    """Domain check for MRAE: observations equal to the observation mean are skipped."""
    equal = int(self._obs_at_mean.sum())
    if 0 < equal < self.N:
        return f"{abbr} skipped {_points(equal)} where the observation equals the observation mean."
    return None


def _nonpositive_obs_note(self, value, args, kwargs, abbr):
    """Domain check for DE: observations of 0 or below are left out of the flow duration components."""
    dropped = int((self.observations <= 0).sum())
    if 0 < dropped < self.N:
        return f"{abbr} left out {_points(dropped)} with an observation of 0 or below from its bias components. The correlation component still uses them."
    return None


def _few_points_note(self, value, args, kwargs, abbr):
    """Domain check for SUSE, PHI and QuantileDecomposition: fewer points than bins."""
    n_bins = kwargs.get("n_bins", args[0] if args else _spec(abbr).per_bin_default or 10)
    n_bins = int(n_bins)
    if self.N < n_bins:
        empty = n_bins - self.N
        bins = "1 bin is" if empty == 1 else f"{empty} bins are"
        return (f"{abbr} has {_points(self.N)} but {n_bins} bins, "
                f"so at least {bins} empty.")
    return None


def _attempt(self, func, args, kwargs):
    """Run one metric function. Returns (value, undefined, reason, caught warnings)."""
    undefined_reason = None
    undefined = False
    value = None
    with warnings.catch_warnings(record=True) as caught, np.errstate(all="ignore"):
        warnings.simplefilter("always")
        try:
            value = func(self, *args, **kwargs)
        except _ArgumentError:
            raise
        except _Undefined as exc:
            undefined, undefined_reason = True, exc.reason
            if exc.value is not None:
                value = exc.value
        except ArithmeticError as exc:
            undefined = True
            undefined_reason = _because_of(exc)
        if not undefined and _is_undefined_value(value):
            undefined = True
    return value, undefined, undefined_reason, caught


def _is_float(value) -> bool:
    return isinstance(value, (float, np.floating)) and not isinstance(value, (bool, np.bool_))


def _on_original_scale(value, degree, shift):
    """A value computed on data divided by 2 ** shift, as it is on the original data.

    A scalar gives a float, a tuple gives a tuple of floats. A component without a degree, or that is
    not a finite float, gives NaN. ``np.ldexp`` multiplies by 2 ** (degree * shift) exactly, and gives inf
    when the product is beyond the float range.
    """
    def one(v, k):
        # An inf on the divided data is a division by 0 or an overflow there, not a value to scale back.
        return float(np.ldexp(v, k * shift)) if k is not None and _is_float(v) and np.isfinite(v) else np.nan

    if isinstance(value, tuple):
        degrees = degree if isinstance(degree, tuple) else (degree,) * len(value)
        return tuple(one(v, k) for v, k in zip(value, degrees)) if len(degrees) == len(value) else None
    return None if isinstance(degree, tuple) else one(value, degree)


def _agree(a, b) -> bool:
    """True when two floats are equal (also both inf) or differ by at most 1e-12 of the larger."""
    if a == b:
        return True
    return bool(np.isfinite(a) and np.isfinite(b) and abs(a - b) <= _RETRY_AGREEMENT * max(abs(a), abs(b)))


def _unscale(first, retried, checked, degree, shift, step):
    """Merge the value on the original data (first) with the values from the two retries.

    retried was computed on data divided by 2 ** shift and checked on data divided by
    2 ** (shift + step). Dividing by a power of two is exact, so the two agree to the last digit unless
    a product on one of them fell into the subnormal range and lost digits. A component with a
    degree is taken from retried when checked gives the same value (to 1e-12), so a value with
    lost digits is never returned. This includes a component that is finite in first, because an
    overflowing intermediate can make it finite and wrong (a share divided by an infinite total is 0).
    A component without a degree, or whose two retries differ, keeps its value from first.

    Returns (value, repaired, overflowed). overflowed is True when both retries put a component
    beyond the float range, so the true value cannot be stored. repaired is True when at least one
    component agrees between the two retries, so the retry gives the reason for any NaN that is left.
    """
    a = _on_original_scale(retried, degree, shift)
    b = _on_original_scale(checked, degree, shift + step)
    if a is None or b is None:
        return first, False, False
    if isinstance(a, tuple):
        base = first if isinstance(first, tuple) and len(first) == len(a) else (np.nan,) * len(a)
        out, repaired, overflowed = [], False, False
        for old, x, y in zip(base, a, b):
            if not _agree(x, y):
                out.append(old)
            elif np.isfinite(x):
                out.append(x)
                repaired = True
            elif np.isinf(x):
                # The true component is beyond the float range, so a finite first value is wrong.
                out.append(np.nan)
                overflowed = True
            else:
                out.append(old)
        return tuple(out), repaired, overflowed
    if not _agree(a, b):
        return first, False, False
    if np.isfinite(a):
        return a, True, False
    return first, False, bool(np.isinf(a))


def _from_tiny_copy(first, scaled, degree, shift):
    """Merge the value on tiny data (first) with the value on the data multiplied by a power of two (scaled).

    ``scaled`` was computed on data divided by 2 ** shift (shift is negative), so a component with a degree is
    its value on the original data times 2 ** (degree * shift), a scaling that is exact except where it rounds a
    result into the subnormal range once. The copy is the data of scale 1 up to a power of two, so a component
    that is NaN on the copy is NaN on the original data too, also where the first attempt is finite and wrong
    (a product of two tiny means that underflows to 0 hides their signs). A component is taken from the copy when
    it is NaN there, or finite and its scaled-back value is not 0 for a nonzero copy value. A true 0.0 is a result,
    and a subnormal result is the correctly rounded value. A component that keeps the value of the first attempt
    is one without a degree, one that is not a float or is infinite on the copy, and one whose true value is too
    small to store (it keeps the value and the warning of the first attempt).

    Returns (value, taken, kept). taken is True when at least one component comes from the copy and kept is True
    when at least one keeps its first value.
    """
    a = _on_original_scale(scaled, degree, shift)
    if a is None:
        return first, False, True
    tupled = isinstance(a, tuple)
    parts = a if tupled else (a,)
    copy_parts = scaled if tupled else (scaled,)
    degrees = (degree if isinstance(degree, tuple) else (degree,) * len(parts))
    base = (first if isinstance(first, tuple) and len(first) == len(parts) else (np.nan,) * len(parts)) if tupled else (first,)
    out, taken, kept = [], False, False
    for old, x, v, k in zip(base, parts, copy_parts, degrees):
        if k is None or not _is_float(v) or np.isinf(v):
            out.append(old)
            kept = True
        elif np.isnan(v) or (np.isfinite(x) and not (x == 0 and v != 0)):
            out.append(np.nan if np.isnan(v) else x)
            taken = True
        else:
            out.append(old)
            kept = True
    return (tuple(out) if tupled else out[0]), taken, kept


def _apply_edge_case_rule(self, abbr, func, args, kwargs):
    """Compute one metric and apply the edge-case rule to its result.

    A metric with a scale_degree that is NaN because a sum of the data overflows is computed again
    on the data divided by one power of two (the shift of ``_rescaling_shift``). The value on the
    original data is ``2 ** (degree * shift)`` times the value on the divided data. A second
    computation on data divided by a power of two that is ``_RETRY_CHECK_STEP`` bits larger must
    give the same value, which shows that no product fell into the subnormal range and lost digits.
    When the retry is not possible, is NaN as well or fails the check, the result and the warning
    are those of the first attempt. A true value beyond the float range gives NaN with the reason
    "the result overflows".

    A metric with a scale_degree on tiny data (``_is_tiny_scale`` of the largest value, which includes data whose
    first attempt is finite and wrong) is also computed on the data multiplied by a power of two
    (``ErrorMetrics._tiny_shift``), and each component is taken from that copy (``_from_tiny_copy``) unless the copy is
    NaN or its scaled-back value is 0 for a nonzero copy value. A component that comes from the copy carries the
    warnings and the domain note of the copy, and none of the first attempt.
    """
    value, undefined, undefined_reason, caught = _attempt(self, func, args, kwargs)
    cause_source = self  # the object whose data names the possible causes of a NaN with no stated reason
    note_source = self   # the object whose data the domain note counts
    degree = _spec(abbr).scale_degree
    if undefined and degree is not None and not self._is_perfect:
        shift = self._rescaling_shift()
        if shift is not None:
            twin = self._rescaled(shift)
            retried, _, retry_reason, retry_caught = _attempt(twin, func, args, kwargs)
            checked = _attempt(self._rescaled(shift + _RETRY_CHECK_STEP), func, args, kwargs)[0]
            with np.errstate(all="ignore"):
                merged, repaired, overflowed = _unscale(value, retried, checked, degree, shift, _RETRY_CHECK_STEP)
            if overflowed:
                value, undefined, undefined_reason, caught = merged, True, "the result overflows", retry_caught
            elif repaired:
                value, caught = merged, retry_caught
                undefined = _is_undefined_value(value)
                # A component that is still NaN is NaN for a reason that the retry shows, not for the overflow.
                undefined_reason = retry_reason if undefined else None
                cause_source = twin
    if degree is not None and not self._is_perfect:
        shift = self._tiny_shift()
        if shift is not None:
            twin = self._rescaled(shift)
            scaled, scaled_undefined, scaled_reason, scaled_caught = _attempt(twin, func, args, kwargs)
            with np.errstate(all="ignore"):
                merged, taken, kept = _from_tiny_copy(value, scaled, degree, shift)
            if scaled is None and scaled_undefined:
                # The copy is undefined for every component, as the data of scale 1 are. Its reason and causes apply.
                value, undefined, undefined_reason, caught = None, True, scaled_reason, scaled_caught
                cause_source = note_source = twin
            elif taken:
                # The components that come from the copy carry the warnings and the domain note of the copy. A NaN
                # component of the copy has the reason and the causes of the copy. A component that keeps the value
                # of the first attempt keeps its reason, so the NaN of a result too small to store still says so.
                value, caught, note_source = merged, scaled_caught, twin
                undefined = _is_undefined_value(value)
                if not undefined:
                    undefined_reason = None
                elif not kept:
                    undefined_reason, cause_source = scaled_reason, twin
    # Pass through our own and non-RuntimeWarning warnings; drop NumPy/SciPy noise.
    for item in caught:
        category = item.category
        if issubclass(category, RuntimeWarning) and not issubclass(category, MetricWarning):
            continue
        warnings.warn(item.message, stacklevel=3)

    facts = _spec(abbr)
    best = _best_value_for(abbr, args, kwargs)
    if best is not None and (not undefined or isinstance(value, tuple)):  # an undefined tuple metric may give one NaN
        _check_result_shape(abbr, value, best, facts)
    if facts.trailing_count:
        counted = (isinstance(value, tuple) and len(value) == len(best) + 1
                   and bool(np.isfinite(value[-1])))
        best = best + (int(value[-1]) if counted else 0,)
    if best is not None and self._is_perfect:
        if not undefined and _matches_best(
                value, best, _noise_floors(self, facts.scale_degree, len(best) if isinstance(best, tuple) else 1)):
            return _best_output(best)
        if undefined:
            formula = "NaN"
        else:
            formula = _fmt(value)
        warnings.warn(
            f"{abbr} is set to {_fmt(_best_output(best))} because the predictions equal the observations. "
            f"The formula alone gives {formula}.",
            MetricWarning,
            stacklevel=3,
        )
        return _best_output(best)

    if undefined:
        if isinstance(value, tuple):
            result = _without_infinities(value)
        else:
            length = (len(best) if isinstance(best, tuple)
                      else facts.nan_length)
            result = (np.nan,) * length if length else np.nan
        label, plural = abbr, False
        asked = (getattr(_state, "requests", None) or {}).get(abbr)
        if asked is not None and isinstance(result, tuple):
            # Only components were requested: warn about those that are NaN, and not at all when they are finite.
            nan_components = [i for i in sorted(asked) if i < len(result) and not _is_finite(result[i])]
            if not nan_components:
                return result
            label = _name_list([f"{abbr}[{i}]" for i in nan_components])
            plural = len(nan_components) > 1
        verb = "are" if plural else "is"
        if undefined_reason:
            text = f"{label} {verb} NaN because {undefined_reason}."
        else:
            text = f"{label} {verb} NaN. {cause_source._undefined_causes_text()}"
        warnings.warn(text, MetricWarning, stacklevel=3)
        return result
    check = facts.domain_note
    if check is not None:
        note = check(note_source, value, args, kwargs, abbr)
        if note:
            warnings.warn(note, MetricWarning, stacklevel=3)
    return value


def _no_weighted_form_text(abbr) -> str:
    """Text of the error for a metric without a weighted form, called on data with point_weights."""
    return f"{abbr} has no weighted form in this library; leave point_weights out to compute it"


def _validate_facts(facts_by_abbr, registry=None, require_weighted=False) -> None:
    """Raise ValueError when the facts of a metric contradict each other or its signature.

    registry maps abbreviation to MetricInfo and is used to read the keyword names and the
    n_bins default of each function. It defaults to the metrics registered so far.
    require_weighted is True for the built-in metrics, which must declare ``weighted`` as True or False.
    """
    registry = MetricRegistry._metrics if registry is None else registry
    for abbr, facts in facts_by_abbr.items():
        def bad(reason, abbr=abbr):
            raise ValueError(f"Facts of metric {abbr}: {reason}.")

        best = facts.best
        info = registry.get(abbr)
        params = inspect.signature(info.function).parameters if info is not None else None
        if best is None:
            bad("best is not declared (use NO_IDEAL for a metric with no fixed ideal)")
        is_tuple = isinstance(best, tuple)
        if is_tuple and not best:
            bad("best is an empty tuple")
        if not (best is NO_IDEAL or is_tuple or isinstance(best, (int, float))):
            bad(f"best must be a number, a tuple of numbers or NO_IDEAL, got {best!r}")
        if is_tuple and not all(isinstance(b, (int, float)) for b in best):
            bad(f"best must hold numbers only, got {best!r}")
        if facts.nan_length is not None and best is not NO_IDEAL:
            bad("nan_length only applies to NO_IDEAL metrics")
        if is_tuple != (facts.overall_first is not None):
            bad("overall_first must be True or False for a tuple metric and None otherwise")
        if facts.trailing_count and not is_tuple:
            bad("trailing_count needs a tuple best")
        if facts.per_bin_default is not None:
            n = facts.per_bin_default
            if not is_tuple or best != (0.0,) * (n + 1):
                bad(f"per_bin_default={n} needs best to be {n + 1} zeros")
            if params is not None:
                declared = params["n_bins"].default if "n_bins" in params else None
                if declared != n:
                    bad(f"per_bin_default={n} but the n_bins default of the method is {declared!r}")
        ratio = facts.ratio
        if isinstance(ratio, frozenset):
            if not is_tuple:
                bad("ratio indices need a tuple best")
            for i in ratio:
                if not isinstance(i, int) or not 0 <= i < len(best):
                    bad(f"ratio index {i!r} is outside 0..{len(best) - 1}")
                if best[i] != 1.0:
                    bad(f"ratio index {i} has best {best[i]}, not 1.0")
        elif ratio is True:
            if is_tuple or best != 1.0:
                bad("ratio=True needs a scalar best of 1.0")
        elif ratio is not False:
            bad("ratio must be a bool or a frozenset of indices")
        if not (isinstance(facts.requires, tuple) and all(isinstance(r, str) for r in facts.requires)):
            bad("requires must be a tuple of names")
        if not (isinstance(facts.per_point, tuple) and all(isinstance(r, str) for r in facts.per_point)):
            bad("per_point must be a tuple of names")
        if facts.domain_note is not None and not callable(facts.domain_note):
            bad("domain_note must be callable")
        labels = facts.components
        if labels is not None:
            if not (isinstance(labels, tuple) and all(
                    isinstance(c, tuple) and len(c) == 2 and all(isinstance(t, str) for t in c) and c[0]
                    for c in labels)):
                bad("components must be a tuple of (name, meaning) pairs of text, each name not empty")
            if is_tuple and facts.per_bin_default is not None:
                if len(labels) != 2 or "{k}" not in labels[1][0]:
                    bad("a per-bin metric needs components of two pairs, the second with a name that holds '{k}'")
            elif is_tuple:
                if len(labels) != len(best) + (1 if facts.trailing_count else 0):
                    bad(f"components has {len(labels)} pairs but the result has "
                        f"{len(best) + (1 if facts.trailing_count else 0)} entries")
            elif best is NO_IDEAL and facts.nan_length is not None:
                if len(labels) != facts.nan_length:
                    bad(f"components has {len(labels)} pairs but the result has {facts.nan_length} entries")
            else:
                bad("components only applies to a tuple metric")
        degree = facts.scale_degree
        if degree is not None:
            def is_int(x):
                return isinstance(x, int) and not isinstance(x, bool)
            if isinstance(degree, tuple):
                if not degree or not all(d is None or is_int(d) for d in degree):
                    bad("scale_degree must be None, an int, or a tuple of int or None")
                if not is_tuple or facts.per_bin_default is not None or len(degree) != len(best) + (
                        1 if facts.trailing_count else 0):
                    bad("a scale_degree tuple needs a tuple metric with one entry per component")
            elif not is_int(degree):
                bad("scale_degree must be None, an int, or a tuple of int or None")
        if facts.weighted is None:
            if require_weighted:
                bad("weighted is not declared (use True or False)")
        elif not isinstance(facts.weighted, bool):
            bad("weighted must be True or False")
        if params is not None:
            for name in (*facts.requires, *facts.per_point):
                if name not in params:
                    bad(f"{name!r} is not an argument of the metric function")


def _check_registration(abbreviation, func, requires, removed) -> None:
    """Raise ValueError for a metric that ``get_metrics`` could not find or ``all_metrics`` could not run."""
    if abbreviation in removed:
        raise ValueError(f"A metric cannot be registered as {abbreviation!r}: {removed[abbreviation]}")
    base, index = split_component(abbreviation)
    if index is not None:
        raise ValueError(f"A metric cannot be registered as {abbreviation!r}, because that names a component of {base!r}.")
    needed = tuple(p.name for p in list(inspect.signature(func).parameters.values())[1:]
                   if p.default is p.empty and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY))
    missing = [name for name in needed if name not in requires]
    if missing:
        raise ValueError(f"Metric {abbreviation!r} needs {_name_list([repr(name) for name in missing])}. Register it with "
                         f"requires={needed!r} and best=<perfect value or NO_IDEAL>, or give the argument a default.")


def _check_result_shape(abbr, value, best, facts) -> None:
    """Raise ValueError when the result is not a number, or a tuple as long as declared, as the best value says."""
    want = len(best) + bool(facts.trailing_count) if isinstance(best, tuple) else None
    got = len(value) if isinstance(value, tuple) else None
    if got != want:
        def text(n):
            return "one number" if n is None else f"a tuple of {n}"
        raise ValueError(f"{abbr} returned {text(got)}, but its best value is declared for {text(want)}.")


class _FunctionInfo:
    """Minimal stand-in for MetricInfo while a metric is being registered."""
    def __init__(self, function):
        self.function = function


class MetricRegistry:
    """Registry for error metrics to make the system extensible."""
    _metrics: Dict[str, MetricInfo] = {}
    _removed: Dict[str, str] = _REMOVED_METRICS
    _facts: Dict[str, _MetricFacts] = {}

    @classmethod
    def register(cls, name: str, abbreviation: str, description: str = "", **facts):
        """Decorator to register a new metric.

        Keyword-only facts (best, per_bin_default, trailing_count, nan_length, requires,
        overall_first, ratio, domain_note, per_point, components, scale_degree, weighted) are described in _MetricFacts. A
        custom metric needs none of them, except requires (with best) when its function has an argument
        without a default. ValueError refuses such an argument that is not declared, the name of a removed
        metric, and a name like "KGE[2]", which names a component.

        The registered function is wrapped so that the edge-case rule (perfect
        forecast value, NaN plus one MetricWarning when undefined, never inf)
        is applied once, by the outermost metric call.
        """
        metric_facts = _MetricFacts(**facts)

        def decorator(func):
            _check_registration(abbreviation, func, metric_facts.requires, cls._removed)
            if abbreviation in cls._metrics:
                existing = cls._metrics[abbreviation]
                if existing.function.__qualname__ != func.__qualname__:
                    raise ValueError(
                        f"Metric abbreviation '{abbreviation}' is already registered to "
                        f"'{existing.name}' ({existing.function.__qualname__}); cannot also "
                        f"register '{name}' ({func.__qualname__}) under the same abbreviation."
                    )

            @wraps(func)
            def wrapper(self, *args, **kwargs):
                # Before the depth guard, so that no nested call can compute a refused metric on weighted data.
                if getattr(self, "_w", None) is not None and not _spec(abbreviation).weighted:
                    raise _ArgumentError(_no_weighted_form_text(abbreviation))
                if getattr(_state, "depth", 0):
                    return func(self, *args, **kwargs)
                _state.depth = 1
                try:
                    return _apply_edge_case_rule(self, abbreviation, func, args, kwargs)
                finally:
                    _state.depth = 0

            if facts:
                _validate_facts({abbreviation: metric_facts}, {abbreviation: _FunctionInfo(wrapper)})
            cls._facts[abbreviation] = metric_facts
            cls._metrics[abbreviation] = MetricInfo(
                name=name,
                function=wrapper,
                description=description,
                abbreviation=abbreviation
            )
            return wrapper
        return decorator

    @classmethod
    def _unregister(cls, abbreviation: str) -> None:
        """Remove a metric and its facts (used by tests that register temporary metrics)."""
        cls._metrics.pop(abbreviation, None)
        cls._facts.pop(abbreviation, None)

    @classmethod
    def get_metric(cls, abbreviation: str) -> MetricInfo:
        """Get metric information by abbreviation."""
        if abbreviation in cls._removed:
            raise ValueError(cls._removed[abbreviation])
        if abbreviation not in cls._metrics:
            raise KeyError(f"Metric {abbreviation} not found in registry")
        return cls._metrics[abbreviation]

    @classmethod
    def get_all_metrics(cls) -> Dict[str, MetricInfo]:
        """Get all registered metrics."""
        return cls._metrics.copy()

    @classmethod
    def taxonomy(cls, abbreviation: str) -> Dict[str, Any]:
        """Return a copy of the taxonomy labels of one metric.

        Keys: coupling, aspect, error_form, scaling, scaling_order, aggregation,
        swap_invariant, penalty_symmetric, properties, shares_engine_with, note.
        See docs/metric-taxonomy.md for the meaning of each label.

        Raises:
            ValueError: the abbreviation was removed from the library.
            KeyError: the abbreviation is not registered.
        """
        cls.get_metric(abbreviation)
        return copy.deepcopy(_TAXONOMY[abbreviation])

    @classmethod
    def filter(cls, **criteria: Any) -> List[str]:
        """Return the sorted abbreviations of the metrics that match every criterion.

        A criterion is a top-level axis (``coupling``, ``aspect``, ``error_form``,
        ``scaling``, ``scaling_order``, ``aggregation``, ``swap_invariant``,
        ``penalty_symmetric``) or a property name (``requires_nonnegative``,
        ``requires_positive``, ``requires_nonzero_obs``, ``requires_nonzero_mean``,
        ``requires_time_order``, ``min_n``, ``outlier_sensitivity``, ``units``,
        ``output_shape``), or ``weighted``: True for the metrics that accept
        unequal ``point_weights``, False for those that refuse them. Values are
        compared by equality. With no criteria, every metric is returned.

        Example: ``MetricRegistry.filter(aspect="bias", requires_positive=False)``.

        Raises:
            ValueError: unknown key or a value no metric carries; the message
                lists the allowed ones.
        """
        records = {a: _TAXONOMY[a] for a in cls._metrics if a in _TAXONOMY}
        records = {a: {**r, "properties": {**r["properties"], "weighted": _spec(a).weighted}}
                   for a, r in records.items()}
        props = sorted({k for r in records.values() for k in r["properties"]})
        for key, value in criteria.items():
            if key in _TAXONOMY_AXES:
                seen = {r[key] for r in records.values()}
            elif key in props:
                seen = {r["properties"][key] for r in records.values()}
            else:
                raise ValueError(
                    f"Unknown taxonomy key {key!r}. Allowed: "
                    f"{', '.join(list(_TAXONOMY_AXES) + props)}.")
            if not any(type(v) is type(value) and v == value for v in seen):
                allowed = ", ".join(repr(v) for v in sorted(seen, key=repr))
                raise ValueError(f"No metric has {key}={value!r}. Allowed values: {allowed}.")

        def matches(record):
            for key, value in criteria.items():
                have = record[key] if key in _TAXONOMY_AXES else record["properties"][key]
                if have != value or type(have) is not type(value):
                    return False
            return True

        return sorted(a for a, r in records.items() if matches(r))
MetricRegistry.__module__ = "error_metrics.core"
