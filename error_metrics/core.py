#!/usr/bin/env python3

import numpy as np
try:
    import bottleneck as _bottleneck
    _HAS_BOTTLENECK = True
except ImportError:
    _bottleneck = None
    _HAS_BOTTLENECK = False


def _make_nan_reducer(name):
    """Wrap a nan-reduction so results do not depend on bottleneck.

    bottleneck returns Python scalars for 0-d results while NumPy returns
    NumPy scalars. Python floats raise on division by zero or overflow, so
    0-d results are normalized to NumPy scalars; array results are unchanged.
    """
    backend = _bottleneck if _HAS_BOTTLENECK else np
    func = getattr(backend, name)

    def reducer(a, *args, **kwargs):
        result = func(a, *args, **kwargs)
        if np.ndim(result) == 0 and not isinstance(result, np.generic):
            result = np.asarray(result)[()]
        return result

    reducer.__name__ = name
    reducer.__qualname__ = name
    return reducer


class _NanReductions:
    """Internal shim exposing the nan-reductions used by this module."""
    nanmean = staticmethod(_make_nan_reducer("nanmean"))
    nansum = staticmethod(_make_nan_reducer("nansum"))
    nanstd = staticmethod(_make_nan_reducer("nanstd"))
    nanmedian = staticmethod(_make_nan_reducer("nanmedian"))
    nanmax = staticmethod(_make_nan_reducer("nanmax"))
    nanvar = staticmethod(_make_nan_reducer("nanvar"))


bn = _NanReductions()
import copy
import decimal
import difflib
import inspect
import math
import numbers
from typing import Any, Dict, List, Tuple, Union, Callable, Optional
from dataclasses import dataclass
from functools import cached_property, wraps
import threading
from types import MappingProxyType
import warnings
from scipy.spatial.distance import pdist, squareform

from ._pairs import cut_by_mask as _cut_by_mask, finite_mask as _finite_mask
from ._taxonomy import TAXONOMY as _TAXONOMY

_EPS = float(np.finfo(float).eps)
_LARGE_VALUE = 1e150  # squares of larger values overflow double precision


class MetricWarning(RuntimeWarning):
    """Warning about a metric value that is undefined or set by rule."""


class _Undefined(Exception):
    """Raised inside a metric when its result is undefined for the inputs.

    The reason is a short clause that completes "X is NaN because ...".
    """

    def __init__(self, reason: str, value=None):
        super().__init__(reason)
        self.reason = reason
        # A tuple result with NaN in the undefined parts; the edge-case rule returns it.
        self.value = value


def _fmt(value) -> str:
    """Format a float or a tuple of floats without NumPy type names."""
    if isinstance(value, tuple):
        return "(" + ", ".join(_fmt(v) for v in value) + ")"
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    try:
        return repr(float(value))
    except (TypeError, ValueError):
        return str(value)


def _name_list(names) -> str:
    """Join names as "A", "A and B" or "A, B and C"."""
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _points(n: int) -> str:
    return f"{n} point" if n == 1 else f"{n} points"


def _steps(n: int) -> str:
    return f"{n} step" if n == 1 else f"{n} steps"


def _because_of(exc: BaseException) -> str:
    """Clause "of a {Type}: {text}" for an exception, with no double period."""
    kind = type(exc).__name__
    article = "an" if kind[:1].upper() in "AEIOU" else "a"
    text = str(exc).strip().rstrip(".")
    return f"of {article} {kind}: {text}" if text else f"of {article} {kind}"


class _ArgumentError(ValueError):
    """Raised for invalid metric arguments; never converted to NaN."""


_REMOVED_METRICS = {
    "NAE": "NAE was removed in 0.2.0. Use FAE, which computes the same formula.",
    "MSDdec": "MSDdec was renamed in 0.2.0. Use MSDdecomposition.",
    "SMA": "SMA was renamed in 0.2.0. Use SMAdecomposition.",
}


def _reject_complex(value, name: str) -> None:
    """Raise _ArgumentError when a numeric argument is a complex number."""
    if isinstance(value, (complex, np.complexfloating)):
        raise _ArgumentError(f"{name} must be a real number, not a complex number")


_SPATIAL_TOO_EXTREME = ("the ratio of the standard deviations (or of the coefficients of variation) is too extreme "
                     "to store the score as a float")
_SKILL_TOO_NEGATIVE = "the skill score is below about -1e308, too large to store as a float"


def _safe_divide(numerator: float, denominator: float) -> float:
    """Return numerator divided by denominator, or NaN for a zero denominator."""
    if denominator == 0:
        return np.nan
    return numerator / denominator


def _sum_is_zero(values) -> bool:
    """True when the sum of signed data is zero up to rounding error (4*sqrt(n)*eps*sum|x|)."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return True
    total = np.sum(values)
    scale = np.sum(np.abs(values))
    return bool(abs(total) <= 4 * np.sqrt(values.size) * _EPS * scale)


def _bin_edges(data: np.ndarray, n_bins: int) -> np.ndarray:
    """Histogram bin edges; undefined when the data range cannot be binned."""
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            edges = np.histogram_bin_edges(data, bins=n_bins)
    except ValueError as exc:
        raise _Undefined(
            f"the values are too large for histogram bins. NumPy says: {str(exc).rstrip('.')}"
        ) from exc
    # NumPy 1.x returns nonfinite edges here instead of raising, as NumPy 2 does.
    if not np.all(np.isfinite(edges)):
        raise _Undefined("the values are too large for histogram bins")
    return edges


def _ecdf(sample: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Empirical CDF of sample at x: the share of sample values <= x.

    Uses the same arithmetic as statsmodels ECDF (side="right"), so the
    values match it exactly.
    """
    ordered = np.sort(sample)
    n = len(ordered)
    steps = np.r_[0.0, np.linspace(1.0 / n, 1, n)]
    return steps[np.searchsorted(ordered, x, side="right")]


def _ad_ksamp(samples, midrank: bool = True) -> float:
    """Unstandardized k-sample Anderson-Darling statistic (Scholz and Stephens 1987).

    midrank=True returns A2akN (eq 7, the midrank ECDF, the average of the left
    and right limits). midrank=False returns A2kN (eq 6, the right-continuous
    ECDF). Ties are handled exactly as in scipy.stats._morestats
    (_anderson_ksamp_midrank and _anderson_ksamp_right, BSD-3-Clause); this is
    an independent NumPy implementation of the same equations.
    """
    samples = [np.sort(np.asarray(s, dtype=float).ravel()) for s in samples]
    k = len(samples)
    n = np.array([s.size for s in samples], dtype=float)
    if k < 2 or np.any(n == 0):
        raise _Undefined("a sample has no values")
    z = np.sort(np.concatenate(samples))
    big_n = float(z.size)
    zstar = np.unique(z)
    if zstar.size < 2:
        raise _Undefined("all values are equal, so the ranks carry no information")

    left = z.searchsorted(zstar, "left")
    right = z.searchsorted(zstar, "right")
    if midrank:
        lj = (right - left).astype(float)
        bj = left + lj / 2.0
        denominator = bj * (big_n - bj) - big_n * lj / 4.0
        keep = slice(None)
    else:
        keep = slice(None, -1)  # the largest value has B_j = N and no term
        lj = (right - left)[keep].astype(float)
        bj = np.cumsum(right - left)[keep].astype(float)
        denominator = bj * (big_n - bj)

    total = 0.0
    for sample, n_i in zip(samples, n):
        s_right = sample.searchsorted(zstar[keep], "right").astype(float)
        if midrank:
            s_left = sample.searchsorted(zstar[keep], "left")
            m_ij = s_right - (s_right - s_left) / 2.0
        else:
            m_ij = s_right
        inner = lj / big_n * (big_n * m_ij - bj * n_i) ** 2 / denominator
        total += inner.sum() / n_i
    if midrank:
        total *= (big_n - 1.0) / big_n
    return float(total)


def _mean(x: np.ndarray) -> float:
    """Mean that is exactly the common value for a constant array."""
    if x.size and x.min() == x.max():
        return x[0]
    return bn.nanmean(x)


def _std(x: np.ndarray, mean: float) -> float:
    """Population standard deviation by the two-pass formula."""
    return np.sqrt(bn.nanmean((x - mean) ** 2))


@dataclass
class MetricInfo:
    """Information about a metric including its name, function, and description."""
    name: str
    function: Callable
    description: str
    abbreviation: str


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
        (PeakTiming returns (mean |offset|, mean offset, peaks used)). A perfect forecast keeps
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


_state = threading.local()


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


def _matches_best(value, best) -> bool:
    if isinstance(best, tuple):
        if not isinstance(value, tuple) or len(value) != len(best):
            return False
        return bool(np.allclose(value, best, rtol=1e-9, atol=1e-9))
    if isinstance(value, tuple):
        return False
    return bool(np.isclose(value, best, rtol=1e-9, atol=1e-9))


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


def _apply_edge_case_rule(self, abbr, func, args, kwargs):
    """Compute one metric and apply the edge-case rule to its result."""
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

    # Pass through our own and non-RuntimeWarning warnings; drop NumPy/SciPy noise.
    for item in caught:
        category = item.category
        if issubclass(category, RuntimeWarning) and not issubclass(category, MetricWarning):
            continue
        warnings.warn(item.message, stacklevel=3)

    facts = _spec(abbr)
    best = _best_value_for(abbr, args, kwargs)
    if facts.trailing_count:
        counted = (isinstance(value, tuple) and len(value) == len(best) + 1
                   and bool(np.isfinite(value[-1])))
        best = best + (int(value[-1]) if counted else 0,)
    if best is not None and self._is_perfect:
        if not undefined and _matches_best(value, best):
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
        if undefined_reason:
            text = f"{abbr} is NaN because {undefined_reason}."
        else:
            text = f"{abbr} is NaN. {self._undefined_causes_text()}"
        warnings.warn(text, MetricWarning, stacklevel=3)
        if isinstance(value, tuple):
            return _without_infinities(value)
        length = (len(best) if isinstance(best, tuple)
                  else facts.nan_length)
        return (np.nan,) * length if length else np.nan
    check = facts.domain_note
    if check is not None:
        note = check(self, value, args, kwargs, abbr)
        if note:
            warnings.warn(note, MetricWarning, stacklevel=3)
    return value


_TAXONOMY_AXES = (
    "coupling", "aspect", "error_form", "scaling", "scaling_order", "aggregation",
    "swap_invariant", "penalty_symmetric",
)

CORE_SET = ("KGEdp", "KendallTau")
"""Default starting set of metrics: ``KGEdp`` and ``KendallTau``.

``KGEdp`` responds to offset, amplitude and pairing errors; ``KendallTau`` is a
rank correlation that responds to timing, noise and outliers. Both stay defined
on zero-mean data. The result is partial: noise, outliers and shape were not
recovered by any metric subset tested, and timing is recovered better by a
peak cross-correlation lag, which this library does not have. Evidence, method
and limits: ``docs/metric-selection.md``. Use as
``ErrorMetrics(pred, obs).get_metrics(list(CORE_SET))``.
"""


def _validate_facts(facts_by_abbr, registry=None) -> None:
    """Raise ValueError when the facts of a metric contradict each other or its signature.

    registry maps abbreviation to MetricInfo and is used to read the keyword names and the
    n_bins default of each function. It defaults to the metrics registered so far.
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
        if params is not None:
            for name in (*facts.requires, *facts.per_point):
                if name not in params:
                    bad(f"{name!r} is not an argument of the metric function")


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
        overall_first, ratio, domain_note, per_point) are described in _MetricFacts. A
        custom metric needs none of them.

        The registered function is wrapped so that the edge-case rule (perfect
        forecast value, NaN plus one MetricWarning when undefined, never inf)
        is applied once, by the outermost metric call.
        """
        metric_facts = _MetricFacts(**facts)

        def decorator(func):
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
        """Return the sorted abbreviations whose taxonomy matches every criterion.

        A criterion is a top-level axis (``coupling``, ``aspect``, ``error_form``,
        ``scaling``, ``scaling_order``, ``aggregation``, ``swap_invariant``,
        ``penalty_symmetric``) or a property name (``requires_nonnegative``,
        ``requires_positive``, ``requires_nonzero_obs``, ``requires_nonzero_mean``,
        ``requires_time_order``, ``min_n``, ``outlier_sensitivity``, ``units``,
        ``output_shape``). Values are compared by equality. With no criteria,
        every metric is returned.

        Example: ``MetricRegistry.filter(aspect="bias", requires_positive=False)``.

        Raises:
            ValueError: unknown key or a value no metric carries; the message
                lists the allowed ones.
        """
        records = {a: _TAXONOMY[a] for a in cls._metrics if a in _TAXONOMY}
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

class ErrorMetrics:
    """Class for calculating various error metrics between predictions and observations."""
    
    def __init__(self, predictions: Union[np.ndarray, List[float]], 
                 observations: Union[np.ndarray, List[float]]):
        """
        Initialize ErrorMetrics with predictions and observations.
        
        Args:
            predictions: Array-like of predicted values
            observations: Array-like of observed values
        """
        predictions = self._as_float_array(predictions)
        observations = self._as_float_array(observations)
        if predictions.shape != observations.shape:
            raise ValueError(
                "predictions and observations must have the same shape; got "
                f"{predictions.shape} and {observations.shape}."
            )
        self._input_shape = predictions.shape
        self.predictions = predictions.ravel()
        self.observations = observations.ravel()
        self._preprocess_data()
        
        self.N = len(self.predictions)
        if self.N == 0:
            raise ValueError("No valid data points after preprocessing")
            
        self.diff = self.predictions - self.observations
        self.sum_ = self.predictions + self.observations
        self.pred_mean = _mean(self.predictions)
        self.obs_mean = _mean(self.observations)

    @staticmethod
    def _as_float_array(values) -> np.ndarray:
        if values is None:
            raise ValueError("inputs contain no numeric values")
        array = np.asarray(values, dtype=float)
        if array.size and np.isnan(array).all():
            raw = np.asarray(values, dtype=object).ravel()
            if all(item is None for item in raw):
                raise ValueError("inputs contain no numeric values")
        return array

    @cached_property
    def _is_perfect(self) -> bool:
        """True when predictions exactly equal observations after preprocessing."""
        return bool(np.array_equal(self.predictions, self.observations))

    @cached_property
    def _common_scale(self) -> float:
        """Largest absolute value over predictions and observations."""
        return float(np.max(np.abs(np.concatenate((self.predictions, self.observations)))))

    @cached_property
    def _obs_var(self) -> float:
        return bn.nanmean((self.observations - self.obs_mean) ** 2)

    @cached_property
    def _pred_var(self) -> float:
        return bn.nanmean((self.predictions - self.pred_mean) ** 2)

    @cached_property
    def _obs_std(self) -> float:
        return np.sqrt(self._obs_var)

    @cached_property
    def _pred_std(self) -> float:
        return np.sqrt(self._pred_var)

    @cached_property
    def _obs_mean_is_zero(self) -> bool:
        return _sum_is_zero(self.observations)

    @cached_property
    def _pred_mean_is_zero(self) -> bool:
        return _sum_is_zero(self.predictions)

    def _over_obs_mean(self, numerator: float) -> float:
        """Divide by the observation mean; NaN when the mean is zero up to rounding."""
        if self._obs_mean_is_zero:
            return np.nan
        return numerator / self.obs_mean

    @cached_property
    def _residual_mean(self) -> float:
        return _mean(self.diff)

    @cached_property
    def _residual_std(self) -> float:
        """Two-pass standard deviation of the residual."""
        return _std(self.diff, self._residual_mean)

    def _undefined_causes(self) -> List[str]:
        """Cheaply detect why a metric may be undefined for these inputs."""
        p, o = self.predictions, self.observations
        causes = []
        all_zero = not np.any(o)
        if self.N < 2:
            return ["there are fewer than 2 points"]
        else:
            if o.min() == o.max() and not all_zero:
                causes.append("all observations are equal")
            if p.min() == p.max():
                causes.append("all predictions are equal")
        if all_zero:
            causes.append("all observations are 0")
        elif self._obs_mean_is_zero:
            causes.append("the observation mean is 0")
        elif np.any(o == 0):
            causes.append("some observations are 0")
        if np.any(p < 0) or np.any(o < 0):
            causes.append("some values are negative")
        if max(np.max(np.abs(p)), np.max(np.abs(o))) > _LARGE_VALUE:
            causes.append("some values are above 1e150")
        return causes

    def _undefined_causes_text(self) -> str:
        causes = self._undefined_causes() or ["the formula divides by 0 or overflows"]
        label = "Possible cause" if len(causes) == 1 else "Possible causes"
        return f"{label}: {', '.join(causes)}."

    def _gap_sentence(self) -> str:
        return " Inner gaps make the time steps uneven." if self._inner_gap else ""

    def _preprocess_data(self):
        """Remove NaNs and infinities from predictions and observations."""
        mask = _finite_mask(self.predictions, self.observations)
        self._keep_mask = mask
        self._n_dropped = int((~mask).sum())
        kept = np.flatnonzero(mask)
        self._inner_gap = bool(kept.size and (~mask[kept[0]:kept[-1] + 1]).any())
        self.predictions = self.predictions[mask]
        self.observations = self.observations[mask]

    @cached_property
    def _pearson_r(self) -> float:
        if self.N < 2:
            return np.nan
        return np.corrcoef(self.predictions, self.observations)[0, 1]

    @cached_property
    def _linreg(self) -> Tuple[float, float]:
        x = self.predictions
        y = self.observations
        x_mean = self.pred_mean
        y_mean = self.obs_mean
        denominator = bn.nansum((x - x_mean) ** 2)
        if denominator == 0 or not np.isfinite(denominator):
            return np.nan, np.nan
        numerator = bn.nansum((x - x_mean) * (y - y_mean))
        b1 = _safe_divide(numerator, denominator)
        b0 = y_mean - b1 * x_mean
        ss_total = bn.nansum((y - y_mean) ** 2)
        if ss_total == 0 or not np.isfinite(ss_total):
            return b1, np.nan
        ss_residual = bn.nansum((y - (b0 + b1 * x)) ** 2)
        r2 = 1 - _safe_divide(ss_residual, ss_total)
        return b1, r2

    # ---- Shared private engines (not registered). Each registered metric keeps its
    # own name, docstring and source and calls one of these. ----

    def _skill_vs_mean_baseline(self) -> float:
        """1 - SSE / SST with the observation mean as baseline; shared by NSE, EC and SS."""
        scale = self._common_scale
        if scale == 0:
            return np.nan
        pred = self.predictions / scale
        obs = self.observations / scale
        ss_res = bn.nansum((pred - obs) ** 2)
        ss_tot = bn.nansum((obs - _mean(obs)) ** 2)
        raw_obs = self.observations
        if np.all(raw_obs == raw_obs[0]):
            return 1 - _safe_divide(ss_res, ss_tot)
        with np.errstate(over="ignore", divide="ignore"):
            ratio = ss_res / ss_tot if ss_tot > 0 else np.inf
        if not np.isfinite(ratio):
            # Observations vary, but far less than the errors: the score is below -1e308.
            raise _Undefined(_SKILL_TOO_NEGATIVE)
        return 1 - ratio

    def _mean_absolute_error_value(self) -> float:
        """mean(|pred - obs|); shared by MAE, MAGE and CRPS."""
        return bn.nanmean(np.abs(self.diff))

    def _mean_fractional_absolute_error(self, negative_values: str, zero_denominator: str) -> float:
        """2 * mean(|pred - obs| / (pred + obs)); shared by MFE and FAE.

        negative_values: "reject" raises _Undefined when any value is negative
        (MFE); "allow" computes the formula as it stands (FAE).
        zero_denominator: "as_zero" counts a pair with pred + obs = 0 as 0 (MFE);
        "skip" leaves the formula alone, so 0/0 is dropped and x/0 is infinite (FAE).
        """
        if negative_values == "reject" and (
                np.any(self.predictions < 0) or np.any(self.observations < 0)):
            raise _Undefined("some values are negative")
        if zero_denominator == "as_zero":
            denominator = self.sum_
            ratio = np.divide(2.0 * np.abs(self.diff), denominator,
                              out=np.zeros_like(self.diff), where=denominator != 0)
            return float(bn.nanmean(ratio))
        return 2 * bn.nanmean(np.abs(self.diff) / self.sum_)

    def _mean_percentage_error(self, scale: float) -> float:
        """scale * mean((pred - obs) / obs), skipping obs = 0; shared by MPE (100) and MNB (1)."""
        safe_obs = np.where(self.observations == 0, np.nan, self.observations)
        return scale * bn.nanmean(self.diff / safe_obs)

    def _mean_absolute_percentage_error(self, scale: float) -> float:
        """scale * mean(|pred - obs| / |obs|), skipping obs = 0; shared by MAPE (100), RE (1) and MNAE (1)."""
        safe_obs = np.where(self.observations == 0, np.nan, self.observations)
        return scale * bn.nanmean(np.abs(self.diff / safe_obs))

    def _bias_over_obs_mean(self, scale: float, same_sign_means: bool) -> float:
        """scale * mean(pred - obs) / mean(obs); shared by MBD (100) and CRM (1).

        NaN when the observation mean is 0. same_sign_means=True (CRM) raises
        _Undefined when the prediction and observation means differ in sign and
        forms the ratio from the two sums, as CRM always has; False (MBD)
        applies no sign rule and divides the mean residual by the mean.
        """
        if self._obs_mean_is_zero:
            return np.nan
        if same_sign_means:
            if self.pred_mean * self.obs_mean < 0:
                raise _Undefined("the prediction and observation means have different signs")
            sum_observations = bn.nansum(self.observations)
            return scale * _safe_divide(
                bn.nansum(self.predictions) - sum_observations, sum_observations)
        return scale * (bn.nanmean(self.diff) / self.obs_mean)

    def _mean_bias_factor_value(self) -> float:
        """mean(pred) / mean(obs) for positive means (the MBF formula)."""
        if (self._pred_mean_is_zero or self._obs_mean_is_zero
                or self.pred_mean <= 0 or self.obs_mean <= 0):
            raise _Undefined("the prediction or observation mean is 0 or negative")
        return float(self.pred_mean / self.obs_mean)

    def _concordance(self, kappa: bool) -> float:
        """2 Cov / (Var(obs) + Var(pred) + (mean(pred) - mean(obs))^2); shared by LCCC and lambda.

        kappa=True (lambda, Duveiller et al. 2016) adds kappa = 2|Cov| to the
        denominator when Cov < 0, which makes the value exactly 0. For
        Cov >= 0 both are the same formula, written as 2 Cov / D for LCCC and
        1 - MSE / D for lambda. A zero denominator gives 1.0 with kappa and
        NaN without it.
        """
        covariance = bn.nanmean(
            (self.predictions - self.pred_mean) * (self.observations - self.obs_mean)
        )
        if kappa and covariance < 0:
            # With kappa = 2|Cov| the denominator equals MSE exactly; return 0.0, not a rounding residue.
            return 0.0
        denominator = self._pred_var + self._obs_var + (self.pred_mean - self.obs_mean) ** 2
        if kappa:
            if denominator == 0:
                return 1.0
            return 1 - (bn.nanmean(self.diff ** 2) / denominator)
        return _safe_divide(2 * covariance, denominator)

    @MetricRegistry.register("Mean Bias", "MB", "Mean Bias", best=0.0)
    def mean_bias(self) -> float:
        """Mean Bias (MB).

        Average signed difference between the predictions and the observations.

        Formula: mean(pred - obs), which equals mean(pred) - mean(obs).
        Range: (-inf, +inf). Best value: 0. Units: same as data.
        Sign: positive means predictions are higher than observations. Some fields subtract the other way (obs - pred), which flips the sign.
        Undefined (NaN with a warning) when: no case. Inputs with no finite pair raise ValueError.

        References:
            U.S. Environmental Protection Agency (2009). Reassessment of the Interagency Workgroup on Air Quality Modeling Phase 2 Summary Report. https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=P1004TD4.TXT
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/MBE.html (same formula and sign; permetrics calls it MBE).
        """
        return self.pred_mean - self.obs_mean

    @MetricRegistry.register("Mean Absolute Error", "MAE", "Mean Absolute Error", best=0.0)
    def mean_absolute_error(self) -> float:
        """Mean Absolute Error (MAE).

        Average size of the difference between predictions and observations, ignoring direction.

        Formula: mean(|pred - obs|)
        Range: [0, +inf). Best value: 0. Units: same as data.
        Undefined (NaN with a warning) when: no case for finite data.
        Shares its engine with MAGE and CRPS (same formula; differs only in name).

        References:
            scikit-learn maintainers (undated). Metrics and scoring: Mean absolute error. https://scikit-learn.org/stable/modules/model_evaluation.html#mean-absolute-error
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/MAE.html (same formula).
        """
        return self._mean_absolute_error_value()

    @MetricRegistry.register("Median Absolute Error", "MedAE", "Median Absolute Error", best=0.0)
    def median_absolute_error(self) -> float:
        """Median Absolute Error (MedAE).

        Middle value of the absolute differences. A few large errors move it less than they move MAE.

        Formula: median(|pred - obs|). For an even number of points, the median is the mean of the two middle values.
        Range: [0, +inf). Best value: 0. Units: same as data.
        Undefined (NaN with a warning) when: no case for finite data.

        References:
            scikit-learn maintainers (undated). median_absolute_error. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.median_absolute_error.html
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/MedAE.html (same formula).
        """
        return bn.nanmedian(np.abs(self.diff))

    @MetricRegistry.register("Root Mean Squared Error", "RMSE", "Root Mean Squared Error", best=0.0)
    def root_mean_squared_error(self) -> float:
        """Root Mean Squared Error (RMSE).

        Square root of the average squared difference. Large errors count more than in MAE.

        Formula: sqrt(mean((pred - obs)^2))
        Range: [0, +inf). Best value: 0. Units: same as data.
        Undefined (NaN with a warning) when: a residual is too large to square without overflow.

        References:
            scikit-learn maintainers (undated). root_mean_squared_error. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.root_mean_squared_error.html
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/RMSE.html (same formula).
        """
        return np.sqrt(bn.nanmean(self.diff ** 2))

    @MetricRegistry.register("Correlation Coefficient", "R", "Pearson correlation coefficient", best=1.0)
    def correlation_coefficient(self) -> float:
        """Pearson Correlation Coefficient (R).

        Strength of the linear relationship between predictions and observations.

        Formula: numpy.corrcoef(pred, obs)[0, 1]
        Range: [-1, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: there are fewer than 2 points, or either series is constant.
        Exception: predictions exactly equal to the observations return 1, even when both series are constant. A warning is added only when the formula alone would give NaN (constant series or a single point).

        References:
            NumPy maintainers (undated). numpy.corrcoef. https://numpy.org/doc/stable/reference/generated/numpy.corrcoef.html
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/R.html (same formula).
        """
        return self._pearson_r

    @MetricRegistry.register(
        "Spearman Rank Correlation", "SpearmanR", "Spearman rank correlation coefficient",
        best=1.0,
    )
    def spearman_r(self) -> float:
        """Spearman Rank Correlation (SpearmanR).

        Strength of the monotonic relationship between predictions and observations, computed on their ranks.

        Formula: scipy.stats.spearmanr(pred, obs)[0]. Ties follow the SciPy default of the installed version.
        Range: [-1, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: there are too few points, or either series is constant.

        References:
            Spearman, C. (1904). The Proof and Measurement of Association between Two Things. https://doi.org/10.2307/1412159
            SciPy maintainers (undated). scipy.stats.spearmanr. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html
        """
        from scipy import stats
        return stats.spearmanr(self.predictions, self.observations)[0]

    @MetricRegistry.register(
        "Kendall Tau Correlation", "KendallTau", "Kendall's tau rank correlation coefficient",
        best=1.0,
    )
    def kendall_tau(self) -> float:
        """Kendall Tau Correlation (KendallTau).

        Agreement between the order of the predictions and the order of the observations, from pair counts.

        Formula: scipy.stats.kendalltau(obs, pred, nan_policy="omit") with the default variant tau-b.
        Tau-b is (concordant pairs - discordant pairs) divided by a tie-adjusted pair count. With no ties it equals tau-a, (concordant - discordant) / total pairs.
        Range: [-1, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: fewer than 2 points remain, or either series is entirely tied.

        References:
            Kendall, M. G. (1938). A New Measure of Rank Correlation. https://doi.org/10.1093/biomet/30.1-2.81
            SciPy maintainers (undated). scipy.stats.kendalltau. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kendalltau.html
        """
        from scipy.stats import kendalltau
        correlation, _ = kendalltau(self.observations, self.predictions, nan_policy='omit')
        return correlation

    @MetricRegistry.register("Lin's Concordance Correlation", "LCCC", "Measure of agreement", best=1.0)
    def lccc(self) -> float:
        """Lin's Concordance Correlation Coefficient (LCCC).

        Agreement between predictions and observations along the 1:1 line. It drops when the means differ, the spreads differ, or the correlation is low.

        Formula: 2 * cov(pred, obs) / (var(pred) + var(obs) + (mean(pred) - mean(obs))^2), using population moments.
        Range: [-1, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: the denominator is 0, which needs both series constant with equal values.
        Shares its engine with lambda (same formula; differs in the Duveiller kappa term for a negative covariance, and at a zero denominator lambda gives 1 and LCCC gives NaN).

        References:
            Lin, L. I-K. (1989). A Concordance Correlation Coefficient to Evaluate Reproducibility. https://doi.org/10.2307/2532051
        """
        return self._concordance(kappa=False)

    def _explained_variance_ratio(self) -> float:
        """Return 1 - Var(obs - pred) / Var(obs); shared by EV and VAF."""
        return 1 - _safe_divide(bn.nanvar(self.diff), self._obs_var)

    @MetricRegistry.register("Explained Variance", "EV", "Proportion of variance explained", best=1.0)
    def ev(self) -> float:
        """Explained Variance (EV).

        Share of the observation variance that the predictions explain. A constant offset in the predictions does not lower it.

        Formula: 1 - var(pred - obs) / var(obs), using population variances.
        Range: (-inf, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: the observations are constant. Some libraries return a finite score in that case.
        Shares its engine with VAF (same formula; differs only in scale, 1 versus 100).

        References:
            scikit-learn maintainers (undated). Metrics and scoring: Explained variance score. https://scikit-learn.org/stable/modules/model_evaluation.html#explained-variance-score
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/EVS.html (same formula; permetrics calls it EVS).
        """
        return self._explained_variance_ratio()

    @MetricRegistry.register(
        "Normalized Mean Square Error", "NMSE", "Normalized mean square error",
        best=0.0,
        domain_note=_negative_value_note,
    )
    def nmse(self) -> float:
        """Normalized Mean Square Error (NMSE).

        Mean squared error divided by the product of the prediction mean and the observation mean. This is the air-quality form. Other fields normalize by variance, energy, or range.

        Formula: mean((pred - obs)^2) / (mean(pred) * mean(obs))
        Range: [0, +inf) when the two means have the same sign. Negative when the signs differ, with a warning. Best value: 0. Units: none.
        Undefined (NaN with a warning) when: the prediction mean or the observation mean is 0.

        References:
            Poli, A. A. and Cirillo, M. C. (1993). On the use of the normalized mean square error in evaluating dispersion model performance. https://doi.org/10.1016/0960-1686(93)90410-Z
            Chang, J. C. and Hanna, S. R. (2004). Air quality model performance evaluation. https://doi.org/10.1007/s00703-003-0070-7
        """
        if self._obs_mean_is_zero or self._pred_mean_is_zero:
            return np.nan
        return _safe_divide(bn.nanmean(self.diff**2), self.pred_mean * self.obs_mean)

    @MetricRegistry.register("Coefficient of Residual Mass", "CRM", "Coefficient of Residual Mass", best=0.0)
    def coefficient_of_residual_mass(self) -> float:
        """Coefficient of Residual Mass (CRM).

        Total prediction error as a fraction of the total observations.

        Formula: (sum(pred) - sum(obs)) / sum(obs)
        Range: [-1, +inf). The means must have the same sign, so sum(pred) / sum(obs) is at least 0. Best value: 0. Units: fraction.
        Sign: positive means over-prediction. Loague and Green (1991) subtract the other way (obs - pred), so their sign is opposite.
        Undefined (NaN with a warning) when: the observation mean is 0, or the prediction and observation means have different signs (Gustafson and Yu 2012).
        Shares its engine with MBD (same formula; differs only in scale, 1 versus 100, and the different-sign rule).

        References:
            Loague, K. and Green, R. E. (1991). Statistical and graphical methods for evaluating solute transport models: Overview and application. J. Contam. Hydrol. 7:51-73. https://doi.org/10.1016/0169-7722(91)90038-3
            Yu and coauthors (2006). New unbiased symmetric metrics for evaluation of air quality models. Atmos. Sci. Lett. 7:26-34, Table I (NMB = sum(M - O)/sum(O), which CRM computes). https://doi.org/10.1002/asl.125
            Gustafson and Yu (2012). Generalized approach for using unbiased symmetric metrics with negative values. Atmos. Sci. Lett. 13:262-267. https://doi.org/10.1002/asl.393
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/CRM.html (same formula; both have the opposite sign to Loague and Green).
        """
        return self._bias_over_obs_mean(scale=1, same_sign_means=True)

    @MetricRegistry.register(
        "Relative Error", "RE", "Relative Error",
        best=0.0,
        domain_note=_skipped_zero_note,
    )
    def relative_error(self) -> float:
        """Relative Error (RE).

        Average absolute error as a fraction of the observation.

        Formula: mean(|pred - obs| / |obs|), skipping pairs where obs = 0.
        Range: [0, +inf). Best value: 0. Units: fraction.
        Undefined (NaN with a warning) when: every observation is 0.
        Pairs with obs = 0 are skipped with a warning, unless every observation is 0.
        Shares its engine with MAPE and MNAE (same formula; differs from MAPE only in scale, 1 versus 100, and from MNAE only in name).

        References:
            scikit-learn maintainers (undated). mean_absolute_percentage_error. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_percentage_error.html
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/MRE.html (same formula; permetrics calls it MRE).
        """
        return self._mean_absolute_percentage_error(scale=1)

    @MetricRegistry.register("Efficiency Coefficient", "EC", "Efficiency Coefficient", best=1.0)
    def efficiency_coefficient(self) -> float:
        """Efficiency Coefficient (EC).

        Skill of the predictions compared with predicting the observation mean every time.

        Formula: 1 - sum((pred - obs)^2) / sum((obs - mean(obs))^2)
        Range: (-inf, 1]. Best value: 1. Units: none.
        Values are scaled by the largest absolute value first, so huge or tiny values do not overflow or underflow.
        Undefined (NaN with a warning) when: the observations are constant. Also NaN when the observations vary far less than the errors, so the score is below about -1e308 and cannot be stored as a float.
        Shares its engine with NSE and SS (same formula; differs only in name). R2 differs: since 0.2.0 it is the squared Pearson r.

        References:
            Nash, J. E. and Sutcliffe, J. V. (1970). River flow forecasting through conceptual models part I. https://doi.org/10.1016/0022-1694(70)90255-6
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/EC.html (same formula; it is Nash-Sutcliffe efficiency).
        """
        return self._skill_vs_mean_baseline()

    @MetricRegistry.register("Mean Absolute Scaled Error", "MASE", "Mean Absolute Scaled Error", best=0.0)
    def mean_absolute_scaled_error(self, m: int = 1) -> float:
        """Mean Absolute Scaled Error (MASE).

        Mean absolute error divided by the mean absolute change of the observations over a lag of m steps.

        Formula: mean(|obs_t - pred_t|) / mean(|obs_t - obs_{t-m}|), where the scale averages over t = m+1..N of the evaluation series itself, not a training series.
        Range: [0, +inf). Best value: 0. Units: none.
        Undefined (NaN with a warning) when: N <= m, or every observation equals the observation m steps before.
        Pairs with NaN or infinity are dropped with a warning. Inner gaps make the time steps uneven.

        Args:
            m: Seasonal lag, an integer >= 1 (default 1 for non-seasonal data). Other values raise ValueError.

        References:
            Hyndman and Koehler (2006). Another look at measures of forecast accuracy. Int. J. Forecast. 22:679-688. https://doi.org/10.1016/j.ijforecast.2006.03.001
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/MASE.html (same formula and scaling with the evaluation series).
        """
        _reject_complex(m, "m")
        if isinstance(m, (bool, np.bool_)) or not isinstance(m, (int, np.integer)) or m < 1:
            raise _ArgumentError("m must be an integer >= 1")
        m = int(m)
        if self._n_dropped:
            warnings.warn(
                f"MASE skipped {_points(self._n_dropped)} with NaN or infinite values."
                + self._gap_sentence(),
                MetricWarning,
                stacklevel=2,
            )
        if self.N <= m:
            verb = "is" if self.N == 1 else "are"
            raise _Undefined(f"{_points(self.N)} {verb} too few for m = {m}")

        mae = bn.nanmean(np.abs(self.diff))
        scale = bn.nanmean(np.abs(self.observations[m:] - self.observations[:-m]))
        if scale == 0:
            raise _Undefined(f"each observation equals the observation {_steps(m)} before")
        return _safe_divide(mae, scale)

    @MetricRegistry.register(
        "Mean Arctangent Absolute Percentage Error", "MAAPE", "Mean Arctangent Absolute Percentage Error",
        best=0.0,
    )
    def mean_arctangent_absolute_percentage_error(self) -> float:
        """Mean Arctangent Absolute Percentage Error (MAAPE).

        Average of the arctangent of the absolute percentage error. The arctangent keeps each term finite when an observation is 0 or small.

        Formula: mean(arctan(|pred - obs| / |obs|)). A pair with obs = 0 and pred != 0 contributes pi / 2. A (0, 0) pair contributes 0.
        Range: [0, pi / 2]. Best value: 0. Units: radians.
        Undefined (NaN with a warning) when: no case for finite data.

        References:
            Kim and Kim (2016). A new metric of absolute percentage error for intermittent demand forecasts. https://doi.org/10.1016/j.ijforecast.2015.12.003
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/MAAPE.html (same formula; this library follows the permetrics code).
        """
        absolute_error = np.abs(self.diff)
        zero_observation = self.observations == 0
        contributions = np.empty_like(absolute_error)

        nonzero_observation = ~zero_observation
        contributions[nonzero_observation] = np.arctan(
            absolute_error[nonzero_observation]
            / np.abs(self.observations[nonzero_observation])
        )
        contributions[zero_observation] = np.where(
            absolute_error[zero_observation] == 0,
            0.0,
            np.pi / 2,
        )

        return float(bn.nanmean(contributions))

    def _ratio_share(self, lo: float, hi: float) -> float:
        """Share of points with observation / prediction in [lo, hi].

        A (0, 0) pair is a hit. A pair with exactly one zero is a miss. A ratio
        that is not finite is a miss. The denominator is N.
        """
        obs, pred = self.observations, self.predictions
        both_nonzero = (obs != 0) & (pred != 0)
        ratio = np.divide(obs, pred, out=np.zeros_like(obs), where=both_nonzero)
        hit = both_nonzero & np.isfinite(ratio) & (ratio >= lo) & (ratio <= hi)
        hit = hit | ((obs == 0) & (pred == 0))
        return float(np.mean(hit))

    def _a_index(self, tolerance: float) -> float:
        """Share of points with obs / pred in [1 - tolerance, 1 + tolerance]."""
        return self._ratio_share(1 - tolerance, 1 + tolerance)

    @MetricRegistry.register("A10 Index", "A10", "A10 Index", best=1.0)
    def a10_index(self) -> float:
        """A10 Index (A10).

        Share of points whose observation-to-prediction ratio lies within 10 percent of 1.

        Formula: (1 / N) * count(0.9 <= obs / pred <= 1.1)
        A (0, 0) pair is a hit. A zero on one side only is a miss. A negative ratio is a miss.
        Range: [0, 1]. Best value: 1. Units: fraction.
        Undefined (NaN with a warning) when: no case for finite data.
        Le et al. (2022) credit the index to Apostolopoulou et al. (2019, 2020) and Asteris and Mokos (2019).

        References:
            Getachew and coauthors (2026). Data-informed multi-scale prediction of compressive strength in concrete with ground recycled cement. Mater. Today Commun. 53:115277, eq 7. https://doi.org/10.1016/j.mtcomm.2026.115277
            Le and coauthors (2022). Correlating the Unconfined Compressive Strength of Rock with the Compressional Wave Velocity Effective Porosity and Schmidt Hammer Rebound Number Using Artificial Neural Networks. Rock Mech. Rock Eng. 55:6805-6840, eq 9. https://doi.org/10.1007/s00603-022-02992-8
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/A10.html (the code uses the same obs / pred ratio band; the formula on its docs page does not).
        """
        return self._a_index(0.10)

    @MetricRegistry.register("Confidence Index", "CI", "Confidence Index", best=1.0)
    def confidence_index(self) -> float:
        """Confidence Index (CI).

        Product of the Pearson correlation and Willmott's index of agreement.

        Formula: CI = R * WIA
        Range: [-1, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: R is undefined (fewer than 2 points, or either series constant).
        Conceição (2004) rates CI with the criterion of Camargo and Sentelhas (1997): above 0.85 optimal, 0.76-0.85 very good, 0.66-0.75 good, 0.51-0.65 fair, 0.41-0.50 poor and below 0.40 very poor. Band labels vary between later papers.

        References:
            Camargo and Sentelhas (1997). Avaliação do desempenho de diferentes métodos de estimativa da evapotranspiração potencial no Estado de São Paulo, Brasil. Revista Brasileira de Agrometeorologia 5(1):89-97. No DOI exists; the repository record is https://repositorio.usp.br/item/000977579 (metadata only; the full text was not read).
            Conceição (2004). XXXIII Congresso Brasileiro de Engenharia Agrícola (CONBEA). https://www.alice.cnptia.embrapa.br/alice/bitstream/doc/539628/1/ID5869.pdf (quotes c = r * d from Camargo and Sentelhas (1997)).
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/CI.html (same formula).
        """
        # Calculate Pearson correlation (R)
        r = self.correlation_coefficient()
        
        # Calculate Willmott's Index (WI)
        wi = self.willmotts_index_of_agreement()
        
        # Calculate Confidence Index
        return r * wi

    @MetricRegistry.register("Max Error", "ME", "Max Error", best=0.0)
    def max_error(self) -> float:
        """Max Error (ME).

        Largest absolute difference between a prediction and its observation.

        Formula: max(|pred - obs|)
        Range: [0, +inf). Best value: 0. Units: same as data.
        Undefined (NaN with a warning) when: no case for finite data.

        References:
            scikit-learn maintainers (undated). max_error. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.max_error.html
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/ME.html (same formula).
        """
        # Calculate absolute differences
        abs_diff = np.abs(self.diff)
        
        # Return maximum error
        return bn.nanmax(abs_diff)

    @MetricRegistry.register("Coefficient of Determination", "R2", "R-squared", best=1.0)
    def coefficient_of_determination(self) -> float:
        """Coefficient of Determination (R2).

        Squared Pearson correlation between predictions and observations.

        Formula: R2 = r^2, where r is the Pearson correlation of pred and obs.
        Range: [0, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: there are fewer than 2 points, or either series is constant.
        Note: scikit-learn r2_score computes 1 - SSE/SST, which is NSE in this library.

        References:
            Moriasi and coauthors (2007). Model evaluation guidelines for systematic quantification of accuracy in watershed simulations. Trans. ASABE 50(3):885-900. https://doi.org/10.13031/2013.23153
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 5. https://doi.org/10.1016/j.rser.2014.07.117
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/R2.html (differs: permetrics computes 1 - SSE/SST; this library uses the squared Pearson r since 0.2.0).
        """
        return float(self._pearson_r ** 2)

    @MetricRegistry.register(
        "Mean Normalized Bias", "MNB", "Mean Normalized Bias",
        best=0.0,
        domain_note=_skipped_zero_note,
    )
    def mean_normalized_bias(self) -> float:
        """Mean Normalized Bias (MNB).

        Average signed error as a fraction of each observation.

        Formula: mean((pred - obs) / obs), skipping pairs where obs = 0.
        Range: (-inf, +inf). Best value: 0. Units: fraction (multiply by 100 for percent).
        Sign: positive means predictions are higher than observations.
        Undefined (NaN with a warning) when: every observation is 0.
        Pairs with obs = 0 are skipped with a warning, unless every observation is 0.
        Shares its engine with MPE (same formula; differs only in scale, 1 versus 100).

        References:
            U.S. EPA (2009). Reassessment of the Interagency Workgroup on Air Quality Modeling Phase 2 Summary Report. https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=P1004TD4.TXT
        """
        return self._mean_percentage_error(scale=1)

    @MetricRegistry.register(
        "Mean Normalized Absolute Error", "MNAE", "Mean Normalized Absolute Error",
        best=0.0,
        domain_note=_skipped_zero_note,
    )
    def mean_normalized_absolute_error(self) -> float:
        """Mean Normalized Absolute Error (MNAE).

        Average absolute error divided by each observation.

        Formula: mean(|pred - obs| / |obs|), skipping pairs where obs = 0.
        Range: [0, +inf). Best value: 0. Units: fraction.
        Undefined (NaN with a warning) when: every observation is 0.
        Pairs with obs = 0 are skipped with a warning, unless every observation is 0.
        Shares its engine with RE (same value) and MAPE (100 times it).
        Not the same as MAGE, which is mean(|pred - obs|) in data units.
        Variant: before 0.2.0 this library divided by the signed observation, so a negative observation gave a negative term. Yu et al. (2006) Table I give that form for positive concentrations, where the two agree.

        References:
            scikit-learn maintainers (2026). mean_absolute_percentage_error. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_percentage_error.html (nearby comparison only.)
            Yu and coauthors (2006). New unbiased symmetric metrics for evaluation of air quality models. Atmos. Sci. Lett. 7:26-34, Table I. https://doi.org/10.1002/asl.125
            Zheng, Helian, Lane, Sun and Donald (2026). Learning to count small and clustered objects with application to bacterial colonies. arXiv:2604.20030, section 4.1.1. https://doi.org/10.48550/arXiv.2604.20030
        """
        return self._mean_absolute_percentage_error(scale=1)

    @MetricRegistry.register(
        "Fractional Bias", "FB", "Measure of relative bias",
        best=0.0,
        domain_note=_negative_values_note(
        "FB is meant for values of 0 or more, where it lies in [-2, 2]."),
    )
    def fb(self) -> float:
        """Fractional Bias (FB).

        Average of the per-point fractional difference, scaled to lie in [-2, 2] for nonnegative data.

        Formula: 2 * mean((pred - obs) / (pred + obs)), a mean over points. A (0, 0) pair is dropped from the mean.
        Range: [-2, 2] for nonnegative inputs. Unbounded with negative inputs, which also give a warning. Best value: 0. Units: none.
        Sign: positive means predictions are higher than observations.
        Undefined (NaN with a warning) when: a pair has pred + obs = 0 with nonzero values, or every pair is (0, 0).
        Variant: Chang and Hanna (2004) eq 1 uses a ratio of means and obs - pred. This function follows Yu et al. (2006) Table I.

        References:
            Chang and Hanna (2004). Air quality model performance evaluation. Meteorol. Atmos. Phys. 87:167-196. https://doi.org/10.1007/s00703-003-0070-7
            Yu and coauthors (2006). New unbiased symmetric metrics for evaluation of air quality models. Atmos. Sci. Lett. 7:26-34. https://doi.org/10.1002/asl.125
        """
        return 2 * bn.nanmean(self.diff / self.sum_)

    @MetricRegistry.register(
        "Fractional Absolute Error", "FAE", "Measure of relative absolute error",
        best=0.0,
        domain_note=_negative_values_note(
        "FAE is meant for values of 0 or more, where it lies in [0, 2]."),
    )
    def fae(self) -> float:
        """Fractional Absolute Error (FAE).

        Average of the per-point absolute fractional difference.

        Formula: 2 * mean(|pred - obs| / (pred + obs)). A (0, 0) pair is dropped from the mean.
        Range: [0, 2] for nonnegative inputs. Negative inputs can give negative terms and a warning. Best value: 0. Units: none.
        Undefined (NaN with a warning) when: a pair has pred + obs = 0 with nonzero values, or every pair is (0, 0).
        Shares its engine with MFE (same formula; differs only in zero handling and negative values: FAE skips a (0, 0) pair and accepts negative values).
        Other names: FE, fractional gross error. NAE (removed in 0.2.0) was the same formula.

        References:
            Boylan and Russell (2006). PM and light extinction model performance metrics, goals, and criteria for three-dimensional air quality models. https://doi.org/10.1016/j.atmosenv.2005.09.087
        """
        return self._mean_fractional_absolute_error("allow", "skip")

    @MetricRegistry.register("Mean Fractional Bias", "MFB", "Pointwise mean fractional bias", best=0.0)
    def mean_fractional_bias(self) -> float:
        """Mean Fractional Bias (MFB).

        Average of the per-point fractional difference for nonnegative data.

        Formula: mean(2 * (pred - obs) / (pred + obs)). A (0, 0) pair contributes 0 and stays in the count, unlike FB, which drops it.
        Range: [-2, 2]. Best value: 0. Units: none.
        Sign: positive means predictions are higher than observations.
        Undefined (NaN with a warning) when: any value is negative.

        References:
            Boylan and Russell (2006). PM and light extinction model performance metrics, goals, and criteria for three-dimensional air quality models. https://doi.org/10.1016/j.atmosenv.2005.09.087
        """
        if np.any(self.predictions < 0) or np.any(self.observations < 0):
            raise _Undefined("some values are negative")
        denominator = self.predictions + self.observations
        ratio = np.divide(2.0 * self.diff, denominator, out=np.zeros_like(self.diff), where=denominator != 0)
        return float(bn.nanmean(ratio))

    @MetricRegistry.register(
        "Mean Fractional Error", "MFE", "Pointwise mean fractional absolute error",
        best=0.0,
    )
    def mean_fractional_error(self) -> float:
        """Mean Fractional Error (MFE).

        Average of the per-point absolute fractional difference for nonnegative data.

        Formula: mean(2 * |pred - obs| / (pred + obs)). A (0, 0) pair contributes 0 and stays in the count, unlike FAE, which drops it.
        Range: [0, 2]. Best value: 0. Units: none.
        Undefined (NaN with a warning) when: any value is negative.
        Shares its engine with FAE (same formula; differs only in zero handling and negative values: MFE counts a (0, 0) pair as 0 and rejects negative values).
        Other names: FE. NAE (removed in 0.2.0) was the same formula, apart from the (0, 0) rule.

        References:
            Boylan and Russell (2006). PM and light extinction model performance metrics, goals, and criteria for three-dimensional air quality models. https://doi.org/10.1016/j.atmosenv.2005.09.087
        """
        return self._mean_fractional_absolute_error("reject", "as_zero")

    @MetricRegistry.register("Mean Absolute Gross Error", "MAGE", "Mean Absolute Gross Error", best=0.0)
    def mean_absolute_gross_error(self) -> float:
        """Mean Absolute Gross Error (MAGE).

        Average absolute difference, in data units.

        Formula: mean(|pred - obs|). It has the same value as MAE.
        Range: [0, +inf). Best value: 0. Units: same as data.
        Undefined (NaN with a warning) when: no case for finite data.
        Shares its engine with MAE (same formula; differs only in name).
        Normalized gross-error metrics divide by the observation. See MNAE.

        References:
            Yu and coauthors (2006). New unbiased symmetric metrics for evaluation of air quality models. Atmos. Sci. Lett. 7:26-34, Table I. https://doi.org/10.1002/asl.125
            U.S. EPA (2002). Meteorological Model Evaluation Protocol. https://www.epa.gov/sites/default/files/2020-10/documents/tesche_2002_evaluation_protocol.pdf
        """
        return self._mean_absolute_error_value()

    @MetricRegistry.register(
        "Geometric Mean Bias", "GMB", "Geometric Mean Bias",
        best=1.0,
        ratio=True,
    )
    def geometric_mean_bias(self) -> float:
        """Geometric Mean Bias (GMB).

        Typical multiplicative bias, as the geometric mean of the ratio of prediction to observation.

        Formula: exp(mean(ln(pred / obs))), over pairs where both values are above 0.
        Range: (0, +inf). Best value: 1. Units: none.
        Sign: above 1 means over-prediction. Below 1 means under-prediction. Some air-dispersion sources reverse the ratio.
        Undefined (NaN with a warning) when: no pair has both values above 0. Pairs with a value of 0 or less are skipped with a warning.

        References:
            International Atomic Energy Agency (2014). Atmospheric Dispersion in Nuclear Power Plant Siting and Emergency Planning. https://www-pub.iaea.org/MTCD/Publications/PDF/TE-1738_web.pdf
        """
        # Check for non-positive values
        nonpositive = (self.predictions <= 0) | (self.observations <= 0)
        if np.all(nonpositive):
            raise _Undefined("no point has both values above 0")
        if np.any(nonpositive):
            warnings.warn(
                f"GMB skipped {_points(int(nonpositive.sum()))} with a value of 0 or less.",
                MetricWarning,
                stacklevel=2,
            )
        
        # Calculate ratio, handling non-positive values
        ratio = self.predictions / self.observations
        ratio = np.where((self.predictions <= 0) | (self.observations <= 0), np.nan, ratio)
        
        # Calculate geometric mean bias
        log_ratio = np.log(ratio)
        return np.exp(bn.nanmean(log_ratio))

    @MetricRegistry.register(
        "Factor of Observations 2", "FAC2", "Factor of Observations 2",
        best=1.0,
        domain_note=_negative_values_note("FAC2 is meant for values of 0 or more."),
    )
    def factor_of_observations2(self) -> float:
        """Factor of Observations 2 (FAC2).

        Share of points whose observation-to-prediction ratio lies between 0.5 and 2.

        Formula: FAC2 = (1 / N) * count(0.5 <= obs / pred <= 2)
        Chang and Hanna (2004) eq 6 use pred / obs in [0.5, 2]. That band is closed under inversion, so obs / pred gives the same count. A (0, 0) pair is a hit. A zero on one side only is a miss. A negative ratio is a miss. Negative values give a warning.
        Range: [0, 1]. Best value: 1. Units: fraction. Before 0.2.0 the value was multiplied by 100 and a (0, 0) pair was a miss.
        Undefined (NaN with a warning) when: no case for finite data.

        References:
            Chang and Hanna (2004). Air quality model performance evaluation. Meteorol. Atmos. Phys. 87:167-196. https://doi.org/10.1007/s00703-003-0070-7
            International Atomic Energy Agency (2014). Atmospheric Dispersion in Nuclear Power Plant Siting and Emergency Planning. https://www-pub.iaea.org/MTCD/Publications/PDF/TE-1738_web.pdf
        """
        return self._ratio_share(0.5, 2.0)

    @MetricRegistry.register("Mean Bias Difference", "MBD", "Mean Bias Difference", best=0.0)
    def mean_bias_difference(self) -> float:
        """Mean Bias Difference (MBD).

        Mean signed error as a percentage of the observation mean. Unqualified MBD in the literature is often in data units. This one is relative.

        Formula: 100 * mean(pred - obs) / mean(obs)
        Range: (-inf, +inf). Best value: 0. Units: percent of the observation mean.
        Sign: positive means predictions are higher when the observation mean is positive. A negative observation mean reverses it. Some sources use obs - pred.
        Undefined (NaN with a warning) when: the observation mean is 0 (up to rounding).
        Shares its engine with CRM (same formula; differs only in scale, 100 versus 1, and the different-sign rule: MBD has none).
        Gueymard (2014) eq 1 prints no 1/N, which looks like a typo in the paper. This library uses the mean.

        References:
            Riihelä and coauthors (2018). Validation of the SARAH-E Satellite-Based Surface Solar Radiation Estimates over India. Remote Sensing 10:392. https://doi.org/10.3390/rs10030392
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 1. https://doi.org/10.1016/j.rser.2014.07.117
        """
        return self._bias_over_obs_mean(scale=100, same_sign_means=False)

    @MetricRegistry.register(
        "Root Mean Square Difference", "RMSD", "Root Mean Square Difference",
        best=0.0,
        domain_note=_negative_value_note,
    )
    def root_mean_square_difference(self) -> float:
        """Root Mean Square Difference (RMSD).

        Root mean square error as a percentage of the observation mean. The literature often reports RMSD in data units. This one is relative.

        Formula: 100 * sqrt(mean((pred - obs)^2)) / mean(obs)
        Range: [0, +inf) when the observation mean is positive. Negative when the observation mean is negative, with a warning. Best value: 0. Units: percent of the observation mean.
        Undefined (NaN with a warning) when: the observation mean is 0 (up to rounding).
        The denominator is the signed mean, not its absolute value.

        References:
            Riihelä and coauthors (2018). Validation of the SARAH-E Satellite-Based Surface Solar Radiation Estimates over India. Remote Sensing 10:392. https://doi.org/10.3390/rs10030392
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 2. https://doi.org/10.1016/j.rser.2014.07.117
        """
        return 100 * self._over_obs_mean(np.sqrt(bn.nanmean(self.diff ** 2)))

    @MetricRegistry.register(
        "Mean Absolute Difference", "MAD", "Mean Absolute Difference",
        best=0.0,
        domain_note=_negative_value_note,
    )
    def mean_absolute_difference(self) -> float:
        """Mean Absolute Difference (MAD).

        Mean absolute error as a percentage of the observation mean. The literature often reports MAD in data units. This one is relative.

        Formula: 100 * mean(|pred - obs|) / mean(obs)
        Range: [0, +inf) when the observation mean is positive. Negative when the observation mean is negative, with a warning. Best value: 0. Units: percent of the observation mean.
        Undefined (NaN with a warning) when: the observation mean is 0 (up to rounding).
        The denominator is the signed mean, not its absolute value.
        Other names: MAD also abbreviates median absolute deviation, which this is not.
        Gueymard (2014) eq 3 prints no 1/N, which looks like a typo in the paper. This library uses the mean.

        References:
            NIST/SEMATECH (2012). Motivation: How do we Construct a Goodness-of-fit Metric for a Model? https://www.itl.nist.gov/div898/handbook/pri/section5/pri5992.htm
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 3. https://doi.org/10.1016/j.rser.2014.07.117
        """
        return 100 * self._over_obs_mean(bn.nanmean(np.abs(self.diff)))

    @MetricRegistry.register(
        "Standard Deviation of Residual", "SD", "Standard Deviation of Residual",
        best=0.0,
        domain_note=_negative_value_note,
    )
    def standard_deviation_of_residual(self) -> float:
        """Standard Deviation of Residual (SD).

        Spread of the errors (pred - obs) around their own mean, as a percentage of the observation mean. A constant offset in the predictions does not change it.

        Formula: 100 * std(pred - obs) / mean(obs), with the population standard deviation (divisor N).
        Range: [0, +inf) when the observation mean is positive. Negative when the observation mean is negative and the residuals vary, with a warning. Best value: 0. Units: percent of the observation mean.
        Undefined (NaN with a warning) when: the observation mean is 0 (up to rounding).
        The regression residual SD in the NIST handbook divides by the degrees of freedom. This one does not.

        References:
            NumPy maintainers (2026). numpy.std. https://numpy.org/doc/stable/reference/generated/numpy.std.html
            NIST/SEMATECH (2012). Cumulative residual standard deviation plot. https://www.itl.nist.gov/div898/handbook/pri/section5/pri599.htm
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 4. https://doi.org/10.1016/j.rser.2014.07.117
        """
        return 100 * self._over_obs_mean(self._residual_std)

    @MetricRegistry.register("Slope of Best-Fit Line", "SBF", "Slope of Best-Fit Line", best=1.0)
    def slope_of_best_fit_line(self) -> float:
        """Slope of Best-Fit Line (SBF).

        Slope of the least-squares line that regresses predictions on observations (pred = a + b * obs). A value of 1 means the predictions change one for one with the observations.

        Formula: sum((pred - mean(pred)) * (obs - mean(obs))) / sum((obs - mean(obs))^2)
        Range: (-inf, +inf). Best value: 1. Units: none.
        Undefined (NaN with a warning) when: the observations are constant.
        Regressing observations on predictions gives a different slope. This function does not.
        A slope of 1 shows that the predictions change one for one with the observations, not that they agree. The intercept a can be nonzero: pred = obs + 10 gives a slope of 1.

        References:
            NIST/SEMATECH (2012). Linear Least Squares Regression. https://www.itl.nist.gov/div898/handbook/pmd/section1/pmd141.htm
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 6. https://doi.org/10.1016/j.rser.2014.07.117
        """
        numerator = bn.nansum((self.predictions - self.pred_mean) * (self.observations - self.obs_mean))
        denominator = bn.nansum((self.observations - self.obs_mean) ** 2)
        return _safe_divide(numerator, denominator)

    @MetricRegistry.register("Uncertainty at 95%", "U95", "Uncertainty at 95%", best=0.0)
    def uncertainty_95(self) -> float:
        """Uncertainty at 95% (U95).

        Uncertainty score named for the 95 percent level, built from the SD and RMSD metrics with the normal-distribution factor 1.96.

        Formula: 1.96 * sqrt(SD^2 + RMSD^2), where SD and RMSD are the percent forms in this library.
        Range: [0, +inf). Best value: 0. Units: percent of the observation mean.
        Undefined (NaN with a warning) when: the observation mean is 0 (up to rounding), which makes SD and RMSD undefined.
        The components are signed relative values. Squaring removes the sign, so a negative observation mean still gives a nonnegative result.
        RMSD^2 = SD^2 + MBD^2, so the spread is counted twice. For unbiased normal errors U95 is about 2.77 standard deviations and covers about 99.4 percent of them. It is a summary score for comparing models, not a 95 percent interval.

        References:
            Haque and coauthors (2025). Machine learning models for mechanical properties prediction of basalt fiber-reinforced concrete incorporating graphical user interface. Scientific Reports 15:37029. https://doi.org/10.1038/s41598-025-20304-2
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 7. https://doi.org/10.1016/j.rser.2014.07.117
        """
        sd = self.standard_deviation_of_residual()
        rmsd = self.root_mean_square_difference()
        return 1.96 * np.sqrt(sd ** 2 + rmsd ** 2)

    @MetricRegistry.register("t-Statistic", "TS", "t-Statistic", best=0.0)
    def t_statistic(self) -> float:
        """t-Statistic (TS).

        Size of the mean error relative to the spread of the errors, scaled by the number of points. A large value means the bias is large compared with its scatter.

        Formula: sqrt(N - 1) * |mean(pred - obs)| / std(pred - obs), with the population standard deviation. This equals sqrt((N - 1) * MBE^2 / (RMSE^2 - MBE^2)).
        Range: [0, +inf). Best value: 0. Units: none.
        Sign: none. The absolute value discards the direction of the bias.
        Undefined (NaN with a warning) when: the observation mean is 0 (up to rounding), there is one point, or every error is the same nonzero value.
        It is a score, not a significance test. No p-value or critical value is computed, and the formula assumes nothing beyond the population standard deviation of the errors.

        References:
            Jacovides and Kontoyiannis (1995). Statistical procedures for the evaluation of evapotranspiration computing models. https://doi.org/10.1016/0378-3774(95)01152-9
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 8. https://doi.org/10.1016/j.rser.2014.07.117
        """
        mbd = self.mean_bias_difference()
        sd = self.standard_deviation_of_residual()
        if np.isnan(mbd) or np.isnan(sd):
            return np.nan
        bias = self._residual_mean
        if bias != 0 and self._residual_std <= self.N * _EPS * abs(bias):
            raise _Undefined("all prediction errors are equal")
        return _safe_divide(np.sqrt(self.N - 1) * abs(mbd), abs(sd))

    @MetricRegistry.register("Nash-Sutcliffe Efficiency", "NSE", "Nash-Sutcliffe Efficiency", best=1.0)
    def nash_sutcliffe_efficiency(self) -> float:
        """Nash-Sutcliffe Efficiency (NSE).

        Squared error of the predictions compared with the squared error of always predicting the observation mean. A value of 0 means no better than the observation mean.

        Formula: 1 - sum((pred - obs)^2) / sum((obs - mean(obs))^2)
        Range: (-inf, 1]. Best value: 1. Units: none.
        Values are scaled by the largest absolute value first, so huge or tiny values do not overflow or underflow.
        Undefined (NaN with a warning) when: the observations are constant. Also NaN when the observations vary far less than the errors, so the score is below about -1e308 and cannot be stored as a float.
        Shares its engine with EC and SS (same formula; differs only in name).

        References:
            Nash and Sutcliffe (1970). River flow forecasting through conceptual models part I. https://doi.org/10.1016/0022-1694(70)90255-6
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/NSE.html (same formula).
        """
        return self._skill_vs_mean_baseline()

    @MetricRegistry.register("Normalized NSE", "NNSE", "Normalized Nash-Sutcliffe Efficiency", best=1.0)
    def normalized_nse(self) -> float:
        """Normalized Nash-Sutcliffe Efficiency (NNSE).

        NSE mapped onto (0, 1]. An NSE of 0 gives 0.5, and an NSE of 1 gives 1.

        Formula: 1 / (2 - NSE)
        Range: (0, 1]. Best value: 1. Units: none.
        Values are scaled by the largest absolute value first, so huge or tiny values do not overflow or underflow.
        Undefined (NaN with a warning) when: NSE is undefined, which means the observations are constant. Also NaN when the observations vary far less than the errors, so NSE is below about -1e308 and cannot be stored as a float.

        References:
            Smith and coauthors (2020). Hyper Resolution Modeling of Urban Flood Inundation. NOAA Technical Report NWS 56, section 8.2, which defines NNSE. https://doi.org/10.25923/9t55-tn77
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/NNSE.html (same formula).
        """
        nse = self._skill_vs_mean_baseline()
        return _safe_divide(1, 2 - nse)

    @MetricRegistry.register("Relative Absolute Error", "RAE", "Relative Absolute Error", best=0.0)
    def relative_absolute_error(self) -> float:
        """Relative Absolute Error (RAE).

        Total absolute error divided by the total absolute error of always predicting the observation mean. A value of 1 means no better than the observation mean.

        Formula: sum(|pred - obs|) / sum(|obs - mean(obs)|)
        Range: [0, +inf). Best value: 0. Units: none.
        Undefined (NaN with a warning) when: the observations are constant.
        Equals 1 - LCE.

        References:
            mlr3measures maintainers (2026). Relative Absolute Error. https://mlr3measures.mlr-org.com/reference/rae.html
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/RAE.html (differs: permetrics uses sqrt(sum(d^2)) / sqrt(sum(obs^2)), and this library did too before 0.2.0).
        """
        numerator = bn.nansum(np.abs(self.diff))
        denominator = bn.nansum(np.abs(self.observations - self.obs_mean))
        return _safe_divide(numerator, denominator)

    @MetricRegistry.register("Variance Accounted For", "VAF", "Variance Accounted For", best=100.0)
    def variance_accounted_for(self) -> float:
        """Variance Accounted For (VAF).

        Percentage of the observation variance that the predictions account for. A constant offset in the predictions does not lower it.

        Formula: 100 * (1 - var(obs - pred) / var(obs)), using population variances.
        Range: (-inf, 100]. Best value: 100. Units: percent.
        Undefined (NaN with a warning) when: the observations are constant, or a value is above about 1e154 in magnitude, where the squares overflow (not every such input gives NaN).
        Shares its engine with EV (same formula; differs only in scale, 100 versus 1).

        References:
            permetrics maintainers (2025). permetrics v1.4.3 regression.py (VAF), the code this formula follows. https://github.com/thieu1995/permetrics
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/VAF.html (the code matches; the formula on that page does not).
        """
        return 100 * self._explained_variance_ratio()

    @MetricRegistry.register("Residual Standard Error", "RSE", "Residual Standard Error", best=0.0)
    def residual_standard_error(self, p: int = 1) -> float:
        """Residual Standard Error (RSE).

        Typical size of an error after correcting for the number of fitted predictors.

        Formula: sqrt(sum((pred - obs)^2) / (N - p - 1))
        Range: [0, +inf). Best value: 0. Units: same as data.
        Undefined (NaN with a warning) when: N - p - 1 <= 0.
        The predictions should come from the fitted model with p predictors, so that the degrees of freedom are right.

        Args:
            p: Number of predictors, an integer >= 0 (default 1). The intercept is not counted in p, because the formula already subtracts 1 for it. Other values raise ValueError.

        References:
            NIST/SEMATECH (2012). Residual standard deviation. https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd431.htm
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/RSE.html (differs: the permetrics default is p = N / 2, here p = 1).
        """
        _reject_complex(p, "p")
        if isinstance(p, (bool, np.bool_)) or not isinstance(p, (int, np.integer)) or p < 0:
            raise _ArgumentError("p must be an integer >= 0")
        # Calculate sum of squared residuals
        ss_res = bn.nansum(self.diff ** 2)
        
        # Calculate degrees of freedom (n - p - 1)
        df = self.N - p - 1
        if df <= 0:
            verb = "is" if self.N == 1 else "are"
            raise _Undefined(f"{_points(self.N)} {verb} too few for p = {int(p)}")
        
        # Calculate RSE
        return np.sqrt(ss_res / df)

    def _kge_distance(self) -> Tuple[float, float, float, float]:
        """Shared engine of KGE and RED. Return (distance, r, alpha, beta)."""
        std_obs = self._obs_std
        std_pred = self._pred_std
        r = self._pearson_r
        alpha = _safe_divide(std_pred, std_obs)
        beta = self._over_obs_mean(self.pred_mean)
        distance = np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
        return distance, r, alpha, beta

    @MetricRegistry.register(
        "Kling-Gupta Efficiency", "KGE", "Kling-Gupta Efficiency (2009 version)",
        best=(1.0, 1.0, 1.0, 1.0),
        overall_first=True,
        ratio=frozenset([2, 3]),
    )
    def kling_gupta_efficiency(self) -> Tuple[float, float, float, float]:
        """Kling-Gupta Efficiency, 2009 form (KGE).

        Distance from the ideal point (r, alpha, beta) = (1, 1, 1), which combines correlation, variability ratio and bias ratio.

        Formula: 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2), with r the Pearson correlation, alpha = std(pred) / std(obs), beta = mean(pred) / mean(obs).
        Returns: the tuple (KGE, r, alpha, beta).
        Range: score (-inf, 1]. Best value: 1 for the score, (1, 1, 1, 1) for the tuple. Units: none.
        Undefined (NaN with a warning) when: there are fewer than 2 points, either series is constant, or the observation mean is 0.
        The 2012 form is KGE2012.
        Shares its engine with RED (same formula; differs: RED is the distance, KGE is 1 minus it).

        References:
            Gupta, Kling, Yilmaz and Martinez (2009). Decomposition of the mean squared error and NSE performance criteria: Implications for improving hydrological modelling. https://doi.org/10.1016/j.jhydrol.2009.08.003
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/KGE.html (its KGE is the 2012 form, which is KGE2012 here, not this one).
        """
        distance, r, alpha, beta = self._kge_distance()
        return 1 - distance, r, alpha, beta

    @MetricRegistry.register(
        "Modified Kling-Gupta Efficiency", "KGE2012", "Kling-Gupta Efficiency (2012 version)",
        best=(1.0, 1.0, 1.0, 1.0),
        overall_first=True,
        ratio=frozenset([2, 3]),
    )
    def modified_kling_gupta_efficiency(self) -> Tuple[float, float, float, float]:
        """Modified Kling-Gupta Efficiency, 2012 form (KGE2012).

        Like KGE, but the variability term compares coefficients of variation instead of standard deviations, so it does not depend on the bias ratio.

        Formula: 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2), with r the Pearson correlation, alpha = (std(pred) / mean(pred)) / (std(obs) / mean(obs)), beta = mean(pred) / mean(obs).
        Returns: the tuple (KGE2012, r, alpha, beta). The paper calls alpha gamma.
        Range: score (-inf, 1]. Best value: 1 for the score, (1, 1, 1, 1) for the tuple. Units: none.
        Undefined (NaN with a warning) when: there are fewer than 2 points, either series is constant, or either mean is 0.

        References:
            Kling, Fuchs and Paulin (2012). Runoff conditions in the upper Danube basin under an ensemble of climate change scenarios. https://doi.org/10.1016/j.jhydrol.2012.01.011
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/KGE.html (same formula; permetrics calls it KGE).
        """
        std_obs = self._obs_std
        std_pred = self._pred_std
        r = self._pearson_r
        # Alpha is ratio of coefficients of variation (CV)
        cv_pred = np.nan if self._pred_mean_is_zero else std_pred / self.pred_mean
        cv_obs = self._over_obs_mean(std_obs)
        alpha = _safe_divide(cv_pred, cv_obs)
        beta = self._over_obs_mean(self.pred_mean)
        kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
        return kge, r, alpha, beta

    @MetricRegistry.register(
        "Kling-Gupta Efficiency Double Prime", "KGEdp", "Kling-Gupta Efficiency (Tang et al. 2021)",
        best=(1.0, 1.0, 1.0, 0.0),
        overall_first=True,
        ratio=frozenset([2]),
    )
    def kling_gupta_efficiency_double_prime(self) -> Tuple[float, float, float, float]:
        """Kling-Gupta Efficiency Double Prime (KGEdp).

        Like KGE, but the bias term is the mean difference divided by the observation standard deviation. It stays defined when the observation mean is 0.

        Formula: 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + beta_n^2), with r the Pearson correlation, alpha = std(pred) / std(obs), beta_n = (mean(pred) - mean(obs)) / std(obs).
        Returns: the tuple (KGEdp, r, alpha, beta_n). beta_n is squared directly because its ideal value is 0.
        Range: score (-inf, 1]. Best value: 1 for the score, (1, 1, 1, 0) for the tuple. Units: none.
        Undefined (NaN with a warning) when: there are fewer than 2 points, or either series is constant.

        References:
            Tang, Clark and Papalexiou (2021). SC-Earth: A Station-Based Serially Complete Earth Dataset from 1950 to 2019. https://doi.org/10.1175/JCLI-D-21-0067.1
        """
        std_obs = self._obs_std
        std_pred = self._pred_std
        r = self._pearson_r
        alpha = _safe_divide(std_pred, std_obs)
        # Normalized bias: (mean_pred - mean_obs) / std_obs
        beta_n = _safe_divide(self.pred_mean - self.obs_mean, std_obs)
        # Note: beta_n is squared directly, not (beta_n - 1)²
        kge_dp = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + beta_n ** 2)
        return kge_dp, r, alpha, beta_n

    @MetricRegistry.register(
        "Diagnostic Efficiency", "DE", "Diagnostic Efficiency (Schwemmle et al. 2021)",
        best=(0.0, 1.0, 0.0, 0.0),
        overall_first=True,
    )
    def diagnostic_efficiency(self) -> Tuple[float, float, float, float]:
        """Diagnostic Efficiency (DE).

        Combines a constant bias, a dynamic bias and a timing error. The two biases come from flow duration curves (FDC): the observations and the predictions are each sorted in descending order, separately.

        Formula: sqrt(B_rel_mean^2 + B_area^2 + (r - 1)^2), with B_rel = (pred_fdc - obs_fdc) / obs_fdc, B_rel_mean = mean(B_rel), B_area = trapezoid integral over [0, 1] of |B_rel - B_rel_mean|, and r the Pearson correlation.
        Returns: the tuple (DE, r, B_area, B_rel_mean).
        Range: [0, +inf). Best value: 0. Units: none.
        Undefined (NaN with a warning) when: either series is constant, or fewer than 2 pairs have obs > 0.
        Pairs with obs <= 0 are dropped before the FDCs are built, because eq 3 has no rule for zero flow. They still count in r.

        References:
            Schwemmle, Demand and Weiler (2021). Technical note: Diagnostic efficiency - specific evaluation of model performance. Hydrol. Earth Syst. Sci. 25:2187-2198, eq 1-6. https://doi.org/10.5194/hess-25-2187-2021
        """
        obs = self.observations
        sim = self.predictions
        
        # --- 1. Timing Error (r) ---
        # Check for constant arrays (zero variance)
        if self._obs_std == 0 or self._pred_std == 0:
            r = np.nan
        else:
            r = self._pearson_r
        
        # --- Pre-processing: Remove zeros before FDC construction ---
        valid = obs > 0
        if np.sum(valid) < 2:
            return np.nan, r, np.nan, np.nan
        
        obs_valid = obs[valid]
        sim_valid = sim[valid]
        
        # Sort independently in descending order for FDC
        obs_fdc = np.sort(obs_valid)[::-1]
        sim_fdc = np.sort(sim_valid)[::-1]
        
        # --- 2. Constant Error (B_rel_mean) ---
        # B_rel(i) = (Qsim(i) - Qobs(i)) / Qobs(i)
        b_rel = (sim_fdc - obs_fdc) / obs_fdc
        b_rel_mean = np.mean(b_rel)
        
        # --- 3. Dynamic Error (B_area) ---
        # Residual bias after removing constant error
        b_res = b_rel - b_rel_mean
        
        # Integrate using trapezoidal rule over normalized domain [0, 1]
        n = len(b_res)
        exceedance_prob = np.linspace(0, 1, n)
        integrate = getattr(np, "trapezoid", None) or np.trapz
        b_area = integrate(np.abs(b_res), exceedance_prob)
        
        # --- Final Calculation ---
        de = np.sqrt(b_rel_mean**2 + b_area**2 + (r - 1)**2)
        
        return de, r, b_area, b_rel_mean

    @MetricRegistry.register(
        "Liu Model Efficiency", "LME", "Liu Model Efficiency (Liu 2020)",
        best=(1.0, 1.0, 1.0, 1.0, 1.0),
        overall_first=True,
        ratio=frozenset([2, 3]),
    )
    def liu_model_efficiency(self) -> Tuple[float, float, float, float, float]:
        """Liu Model Efficiency (LME).

        Distance from the ideal point, where the correlation and variability ratio are merged into one slope term r * alpha.

        Formula: 1 - sqrt((r * alpha - 1)^2 + (beta - 1)^2), with r the Pearson correlation, alpha = std(pred) / std(obs), beta = mean(pred) / mean(obs).
        Returns: the tuple (LME, r, alpha, beta, r * alpha).
        Range: score (-inf, 1]. Best value: 1 for the score, (1, 1, 1, 1, 1) for the tuple. Units: none.
        Undefined (NaN with a warning) when: there are fewer than 2 points, either series is constant, or the observation mean is 0.

        References:
            Liu (2020). A rational performance criterion for hydrological model. https://doi.org/10.1016/j.jhydrol.2020.125488
        """
        r = self._pearson_r
        
        # Beta (Bias ratio) and alpha (variability ratio); NaN when undefined
        beta = self._over_obs_mean(self.pred_mean)
        alpha = _safe_divide(self._pred_std, self._obs_std)
        
        # Slope Term (r * alpha)
        # This represents the slope of the regression line (sim = k * obs + c)
        slope_term = r * alpha
        
        # LME Calculation
        # LME = 1 - sqrt((r*alpha - 1)² + (beta - 1)²)
        # We use Euclidean distance of the components from the ideal point (1, 1)
        euclidean_dist = np.sqrt((slope_term - 1) ** 2 + (beta - 1) ** 2)
        lme = 1 - euclidean_dist
        
        return lme, r, alpha, beta, slope_term

    @MetricRegistry.register(
        "Least-squares Combined Efficiency", "LCEf", "Least-squares Combined Efficiency (Lee & Choi 2022)",
        best=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        overall_first=True,
        ratio=frozenset([2, 3]),
    )
    def least_squares_combined_efficiency(self) -> Tuple[float, float, float, float, float, float]:
        """Least-squares Combined Efficiency (LCEf).

        Distance from the ideal point using both the forward slope r * alpha and the reverse slope r / alpha, so over- and underestimated variability count alike.

        Formula: 1 - sqrt((r * alpha - 1)^2 + (r / alpha - 1)^2 + (beta - 1)^2), with r the Pearson correlation, alpha = std(pred) / std(obs), beta = mean(pred) / mean(obs).
        Returns: the tuple (LCEf, r, alpha, beta, r * alpha, r / alpha).
        Range: score (-inf, 1]. Best value: 1 for the score, (1, 1, 1, 1, 1, 1) for the tuple. Units: none.
        Undefined (NaN with a warning) when: there are fewer than 2 points, either series is constant, or the observation mean is 0.
        Other names: the paper calls it LCE. The abbreviation LCEf avoids a clash with the Legates metric LCE.

        References:
            Lee and Choi (2022). A rebalanced performance criterion for hydrological model calibration. https://doi.org/10.1016/j.jhydrol.2021.127372
        """
        r = self._pearson_r
        
        # Beta (Bias ratio) and alpha (variability ratio); NaN when undefined
        beta = self._over_obs_mean(self.pred_mean)
        alpha = _safe_divide(self._pred_std, self._obs_std)
        
        # Slope Terms
        slope_1 = r * alpha  # Sim vs Obs slope
        slope_2 = _safe_divide(r, alpha)  # Obs vs Sim slope term (NaN for flat simulation)
        
        # LCEf = 1 - Euclidean distance of components from (1, 1, 1)
        euclidean_dist = np.sqrt(
            (slope_1 - 1) ** 2 +
            (slope_2 - 1) ** 2 +
            (beta - 1) ** 2
        )
        lcef = 1 - euclidean_dist
        
        return lcef, r, alpha, beta, slope_1, slope_2

    @MetricRegistry.register(
        "Willmott's Index of Agreement", "WIA", "Willmott's Index of Agreement",
        best=1.0,
    )
    def willmotts_index_of_agreement(self) -> float:
        """Willmott's Index of Agreement (WIA).

        Squared error relative to the largest error that the observation mean could produce. It is 1 for a perfect match.

        Formula: 1 - sum((pred - obs)^2) / sum((|pred - mean(obs)| + |obs - mean(obs)|)^2)
        Range: [0, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: a value is above about 1e154 in magnitude, where the squares overflow (not every such input gives NaN). The denominator is 0 only for exact constant agreement, which returns 1.

        References:
            Willmott (1981). On the validation of models. https://doi.org/10.1080/02723646.1981.10642213
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/WI.html (same formula).
        """
        numerator = bn.nansum((self.predictions - self.observations) ** 2)
        denominator = bn.nansum((np.abs(self.predictions - self.obs_mean) + 
                               np.abs(self.observations - self.obs_mean)) ** 2)
        return 1 - _safe_divide(numerator, denominator)

    @MetricRegistry.register(
        "Refined Index of Agreement", "WIAr", "Refined Index of Agreement (Willmott et al. 2012)",
        best=1.0,
    )
    def refined_index_of_agreement(self) -> float:
        """Refined Index of Agreement (WIAr).

        Willmott's refined index. It uses absolute errors, so large errors weigh less than in WIA.

        Formula: with A = sum(|pred - obs|) and B = 2 * sum(|obs - mean(obs)|), the value is 1 - A / B if A <= B, and B / A - 1 if A > B (eq 5).
        Range: [-1, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: no case for finite data. A = B = 0 happens only for exact constant agreement, which returns 1.
        Constant observations with a nonzero error give -1.

        References:
            Willmott, Robeson and Matsuura (2012). A refined index of model performance. Int. J. Climatol. 32(13):2088-2094. https://doi.org/10.1002/joc.2419
        """
        # Mean of observed values
        Om = self.obs_mean
        
        # Constant 'c' value
        c = 2
        
        # Components of the formula
        A = bn.nansum(np.abs(self.predictions - self.observations))
        B = c * bn.nansum(np.abs(self.observations - Om))
        
        if A <= B:
            dr = 1 - _safe_divide(A, B)
        else:
            dr = _safe_divide(B, A) - 1
        
        return dr

    @MetricRegistry.register(
        "Legates Coefficient of Efficiency", "LCE", "Legates Coefficient of Efficiency",
        best=1.0,
    )
    def legates_coefficient_of_efficiency(self) -> float:
        """Legates Coefficient of Efficiency (LCE).

        Absolute-error version of NSE. It compares the total absolute error with that of always predicting the observation mean.

        Formula: 1 - sum(|pred - obs|) / sum(|obs - mean(obs)|)
        Range: (-inf, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: the observations are constant.
        Equals 1 - RAE.
        Other names: E1 in the literature. The paper by Lee and Choi also uses LCE for a different metric, which is LCEf here.

        References:
            Legates and McCabe (1999). Evaluating the use of goodness-of-fit measures in hydrologic and hydroclimatic model validation. https://doi.org/10.1029/1998WR900018
        """
        numerator = bn.nansum(np.abs(self.predictions - self.observations))
        denominator = bn.nansum(np.abs(self.observations - self.obs_mean))
        return 1 - _safe_divide(numerator, denominator)

    @MetricRegistry.register(
        "Kolmogorov-Smirnov Test Integral", "KSI", "Measure of distribution similarity",
        best=0.0,
    )
    def ksi(self, normed: bool = True) -> float:
        """Kolmogorov-Smirnov Test Integral (KSI).

        Area between the empirical cumulative distribution functions (ECDF) of the observations and the predictions. It compares the two distributions and ignores the pairing of points.

        Formula: sum(D * dx), with D(x) = |F_obs(x) - F_pred(x)| on the pooled grid of all values. With normed=True the result is 100 * KSI / Ac, with Ac = 1.63 / sqrt(N) * (x_max - x_min) (Gueymard 2014, eq 12-14). With normed=False it is the raw area.
        The integral is a left-rectangle sum: each gap dx between neighbouring pooled values is weighted by D at its left end. N is the number of pairs kept after dropping nonfinite pairs, which is the size of each series, not of the pooled grid.
        Range: [0, +inf). Best value: 0. Units: percent of the critical area when normed, data units otherwise.
        Undefined (NaN with a warning) when: normed=True and all values are equal, so the critical area is 0, or normed=True and the pooled value range overflows.

        Args:
            normed: If True (default), return the normalized KSI in percent. Other values raise ValueError.

        References:
            Espinar and coauthors (2009). Analysis of different comparison parameters applied to solar radiation data from satellite and German radiometric stations. Solar Energy 83:118-125. https://doi.org/10.1016/j.solener.2008.07.009
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 12-14. https://doi.org/10.1016/j.rser.2014.07.117
            Solar Forecast Arbiter (2020). Solar Forecast Arbiter core 1.0.1, solarforecastarbiter/metrics/deterministic.py, kolmogorov_smirnov_integral (MIT license). https://solarforecastarbiter-core.readthedocs.io/en/1.0.1/_modules/solarforecastarbiter/metrics/deterministic.html
        """
        _reject_complex(normed, "normed")
        if not isinstance(normed, (bool, np.bool_)):
            raise _ArgumentError("normed must be a bool")
        x = np.unique(np.concatenate((self.observations, self.predictions)))
        y_o = _ecdf(self.observations, x)
        y_f = _ecdf(self.predictions, x)

        D = np.abs(y_o - y_f)
        ksi = np.sum(D[:-1] * np.diff(x))

        if normed:
            with np.errstate(over="ignore"):
                value_range = x.max() - x.min()
            if not np.isfinite(value_range):
                raise _Undefined("the value range overflows")
            Vc = _safe_divide(1.63, np.sqrt(len(self.observations)))
            a_critical = Vc * value_range
            return 100 * _safe_divide(ksi, a_critical)
        return ksi

    @MetricRegistry.register(
        "Percentage of Histogram Intersection", "PHI", "Histogram-overlap distribution similarity",
        best=1.0,
        domain_note=_few_points_note,
    )
    def phi(self, n_bins: int = 10) -> float:
        """Percentage of Histogram Intersection (PHI).

        Overlap of the histograms of the predictions and the observations. It compares the two distributions and ignores the pairing of points.

        Formula: sum over bins of min(p_pred, p_obs), where p is the share of points in each of n_bins equal-width bins spanning all values.
        Range: [0, 1]. Best value: 1. Units: fraction. Despite the name, it is not multiplied by 100.
        Undefined (NaN with a warning) when: the value range is too large to bin.
        The value depends on n_bins. Compare PHI values only when they use the same n_bins.
        Warns when there are fewer points than bins, because some bins must then be empty.

        Args:
            n_bins: Number of histogram bins, an integer >= 1 (default 10). NumPy integers are accepted. Other values raise ValueError.

        References:
            Swain and Ballard (1991). Color indexing. https://doi.org/10.1007/BF00130487
            Wu, Wei, Lu, Wei, Li, Zhang, Yuan, Liu and Dai (2026). Introducing the Model Fidelity Metric (MFM) for robust and diagnostic land surface model evaluation. Hydrology and Earth System Sciences 30:2651-2666, eq 11. https://doi.org/10.5194/hess-30-2651-2026
        """
        _reject_complex(n_bins, "n_bins")
        if isinstance(n_bins, (bool, np.bool_)) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
            raise _ArgumentError("n_bins must be an integer >= 1")
        n_bins = int(n_bins)
        edges = _bin_edges(np.concatenate((self.predictions, self.observations)), n_bins)
        pred_counts, _ = np.histogram(self.predictions, bins=edges)
        obs_counts, _ = np.histogram(self.observations, bins=edges)
        pred_probability = pred_counts / pred_counts.sum()
        obs_probability = obs_counts / obs_counts.sum()
        return float(np.sum(np.minimum(pred_probability, obs_probability)))

    @staticmethod
    def _shannon_entropy(data: np.ndarray, edges: np.ndarray) -> float:
        counts, _ = np.histogram(data, bins=edges)
        probabilities = counts / counts.sum()
        probabilities = probabilities[probabilities > 0]
        return float(-np.sum(probabilities * np.log(probabilities)))

    @MetricRegistry.register(
        "Scaled and Unscaled Shannon Entropy Difference", "SUSE", "Entropy-based variability similarity",
        best=0.0,
        domain_note=_few_points_note,
    )
    def suse(self, n_bins: int = 10) -> float:
        """Scaled and Unscaled Shannon Entropy Difference (SUSE).

        Difference between the Shannon entropy of the predictions and the observations, computed on histograms. A large value means the two series spread over the bins differently.

        Formula: max(scaled, unscaled), where H = -sum(p * ln(p)) over bins. scaled = |H(pred) - H(obs)| on common bins spanning all values. unscaled = |H(pred) - H(obs)| with each series binned over its own range.
        Range: [0, ln(n_bins)]. Best value: 0. Units: nats (natural log). It is not divided by ln(n_bins).
        Wu et al. (2026) eq 7-10 define it this way. The paper writes log without a base. The authors' code uses the natural log, as this library does.
        Undefined (NaN with a warning) when: the value range is too large to bin.
        Warns when there are fewer points than bins, because some bins must then be empty.
        Two different constant series both have entropy 0, so SUSE is 0 for them.

        Args:
            n_bins: Number of histogram bins, an integer >= 1 (default 10). NumPy integers are accepted. Other values raise ValueError.

        References:
            Pechlivanidis and coauthors (2014). Use of an entropy-based metric in multiobjective calibration to improve model performance. https://doi.org/10.1002/2013WR014537
            Pechlivanidis and coauthors (2016). Robust informational entropy-based descriptors of flow in catchment hydrology. https://doi.org/10.1080/02626667.2014.983516
            Shannon (1948). A Mathematical Theory of Communication. https://doi.org/10.1002/j.1538-7305.1948.tb01338.x
            Wu, Wei, Lu, Wei, Li, Zhang, Yuan, Liu and Dai (2026). Introducing the Model Fidelity Metric (MFM) for robust and diagnostic land surface model evaluation. Hydrology and Earth System Sciences 30:2651-2666, eq 7-10. https://doi.org/10.5194/hess-30-2651-2026
        """
        _reject_complex(n_bins, "n_bins")
        if isinstance(n_bins, (bool, np.bool_)) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
            raise _ArgumentError("n_bins must be an integer >= 1")
        n_bins = int(n_bins)
        common = _bin_edges(np.concatenate((self.predictions, self.observations)), n_bins)
        scaled = abs(self._shannon_entropy(self.predictions, common) - self._shannon_entropy(self.observations, common))
        pred_edges = _bin_edges(self.predictions, n_bins)
        obs_edges = _bin_edges(self.observations, n_bins)
        unscaled = abs(self._shannon_entropy(self.predictions, pred_edges) - self._shannon_entropy(self.observations, obs_edges))
        return float(max(scaled, unscaled))

    @MetricRegistry.register("OVER Statistic", "OVER", "KSI area above the critical value", best=0.0)
    def over_metric(self, normed: bool = True) -> float:
        """OVER Statistic (OVER).

        Area where the gap between the observation and prediction ECDFs exceeds the Kolmogorov-Smirnov critical value. It does not measure over-estimation. The gap counts in either direction.

        Formula: sum(max(D - Vc, 0) * dx), with D(x) = |F_obs(x) - F_pred(x)| on the pooled grid and Vc = 1.63 / sqrt(N). With normed=True the result is 100 * OVER / Ac, with Ac = Vc * (x_max - x_min) (Gueymard 2014, eq 15). With normed=False it is the raw area (the Solar Forecast Arbiter form).
        Range: [0, +inf). Best value: 0. Units: percent of the critical area when normed, data units otherwise.
        Undefined (NaN with a warning) when: normed=True and the pooled value range overflows. All values equal means exact agreement, which returns 0.

        Args:
            normed: If True (default), return the normalized OVER in percent. Other values raise ValueError.

        References:
            Espinar and coauthors (2009). Analysis of different comparison parameters applied to solar radiation data from satellite and German radiometric stations. Solar Energy 83:118-125. https://doi.org/10.1016/j.solener.2008.07.009
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 15. https://doi.org/10.1016/j.rser.2014.07.117
            Solar Forecast Arbiter core 1.0.1 (2020, MIT license), solarforecastarbiter/metrics/deterministic.py. https://solarforecastarbiter-core.readthedocs.io/en/1.0.1/_modules/solarforecastarbiter/metrics/deterministic.html
        """
        _reject_complex(normed, "normed")
        if not isinstance(normed, (bool, np.bool_)):
            raise _ArgumentError("normed must be a bool")
        x = np.unique(np.concatenate((self.observations, self.predictions)))
        D = np.abs(_ecdf(self.observations, x) - _ecdf(self.predictions, x))
        Vc = 1.63 / np.sqrt(len(self.observations))
        Dstar = np.where(D > Vc, D - Vc, 0.0)
        over = np.sum(Dstar[:-1] * np.diff(x))

        if normed:
            with np.errstate(over="ignore"):
                value_range = x.max() - x.min()
            if not np.isfinite(value_range):
                raise _Undefined("the value range overflows")
            a_critical = Vc * value_range
            if a_critical == 0:
                raise _Undefined("all values are equal, so the critical area is 0")
            return 100 * over / a_critical
        return over

    @MetricRegistry.register("Interquartile Range", "IQR", "Measure of statistical dispersion", best=NO_IDEAL)
    def IQR(self) -> float:
        """Interquartile Range (IQR).

        Spread of the middle half of the observations. Ignores prediction values, but drops observations whose paired prediction is NaN or infinite.

        Formula: percentile(obs, 75) - percentile(obs, 25), with linear interpolation between ranks.
        Range: [0, +inf). Best value: none (descriptive statistic). Units: same as data.
        Undefined (NaN with a warning) when: no case for finite data.
        Other interpolation methods give different values for small samples.

        References:
            NumPy developers (2026). numpy.percentile documentation. https://numpy.org/doc/stable/reference/generated/numpy.percentile.html
        """
        return np.percentile(self.observations, 75) - np.percentile(self.observations, 25)

    @MetricRegistry.register("Standard Deviation", "STD", "Measure of data spread", best=NO_IDEAL)
    def STD(self) -> float:
        """Standard Deviation (STD).

        Spread of the observations around their mean. Ignores prediction values, but drops observations whose paired prediction is NaN or infinite.

        Formula: sqrt(mean((obs - mean(obs))^2)), the population form with divisor N.
        Range: [0, +inf). Best value: none (descriptive statistic). Units: same as data.
        Undefined (NaN with a warning) when: a value is above about 1e154 in magnitude, where the squares overflow (not every such input gives NaN).
        The sample form with divisor N - 1 gives a larger value.

        References:
            NumPy developers (2026). numpy.std documentation. https://numpy.org/doc/stable/reference/generated/numpy.std.html
        """
        return self._obs_std

    def msd(self) -> float:
        """Calculate Mean Square Deviation. Available through msd_decomposition()."""
        return bn.nanmean(self.diff ** 2)

    def sb(self) -> float:
        """Calculate Systematic Bias. Available through msd_decomposition()."""
        return bn.nanmean(self.diff) ** 2

    @MetricRegistry.register(
        "Mean Bias Factor", "MBF", "Ratio of mean prediction to mean observation",
        best=1.0,
        ratio=True,
    )
    def mean_bias_factor(self) -> float:
        """Mean Bias Factor (MBF).

        Ratio of the mean prediction to the mean observation.

        Formula: mean(pred) / mean(obs)
        Range: (0, +inf). Best value: 1. Units: none.
        Sign: above 1 means predictions are higher on average. Chang and Hanna (2004) eq 10 gives the ratio of means. The cited precipitation paper uses the reciprocal, obs / pred.
        Undefined (NaN with a warning) when: either mean is 0 or negative.

        References:
            Bartuska and Beighley (2024). Assessing precipitation event characteristics throughout North Carolina derived from GPM IMERG data products. https://doi.org/10.3389/frwa.2024.1296586
            Chang and Hanna (2004). Air quality model performance evaluation. Meteorol. Atmos. Phys. 87:167-196, eq 10. https://doi.org/10.1007/s00703-003-0070-7
        """
        return self._mean_bias_factor_value()

    def _nmbf_value(self) -> float:
        """Return NMBF by Gustafson and Yu (2012) eq 4 from the two means."""
        m, o = self.pred_mean, self.obs_mean
        if self._obs_mean_is_zero:
            raise _Undefined("the observation mean is 0")
        if self._pred_mean_is_zero:
            raise _Undefined("the prediction mean is 0")
        if m * o < 0:
            raise _Undefined("the prediction and observation means have different signs")
        if abs(m) >= abs(o):
            return abs(m) / abs(o) - 1
        return 1 - abs(o) / abs(m)

    @MetricRegistry.register("Normalized Mean Bias Factor", "NMBF", "Measure of bias factor", best=0.0)
    def nmbf(self) -> float:
        """Normalized Mean Bias Factor (NMBF).

        Bias factor made symmetric: an over-prediction by a factor of 2 and an under-prediction by a factor of 2 give values of equal size and opposite sign.

        Formula: with M = mean(pred) and O = mean(obs), NMBF = |M| / |O| - 1 if |M| >= |O|, and 1 - |O| / |M| if |M| < |O| (Gustafson and Yu 2012, eq 4). For positive means this is Yu et al. (2006) eq 3.
        Related metric: MBF = M / O. For positive means, NMBF = MBF - 1 when MBF >= 1, and 1 - 1 / MBF otherwise.
        Range: (-inf, +inf). Best value: 0. Units: none.
        Sign: positive means the mean prediction is larger in magnitude than the mean observation.
        Undefined (NaN with a warning) when: either mean is 0, or the two means have different signs.

        References:
            Yu and coauthors (2006). New unbiased symmetric metrics for evaluation of air quality models. Atmos. Sci. Lett. 7:26-34. https://doi.org/10.1002/asl.125
            Gustafson and Yu (2012). Generalized approach for using unbiased symmetric metrics with negative values. Atmos. Sci. Lett. 13:262-267. https://doi.org/10.1002/asl.393
        """
        return self._nmbf_value()

    @MetricRegistry.register("Combined Performance Index", "CPI", "Overall performance measure", best=0.0)
    def cpi(self) -> float:
        """Combined Performance Index (CPI).

        One score that combines two distribution-gap measures (KSI and OVER) with twice the RMSE.

        Formula: (KSI + OVER + 2 * RMSE) / 4, with KSI and OVER raw (normed=False). All terms are in data units.
        This is the Solar Forecast Arbiter form. Gueymard (2014) eq 16 is the all-percent version, where every term is a percentage.
        Range: [0, +inf). Best value: 0. Units: same as data.
        Undefined (NaN with a warning) when: no case for finite data. The raw KSI and OVER have no normalizing denominator. Identical series return 0.

        References:
            Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 16. https://doi.org/10.1016/j.rser.2014.07.117
            Fernandez-Peruchena and coauthors (2020). Site-Adaptation of Modeled Solar Radiation Data: The SiteAdapt Procedure. Remote Sensing 12:2127. Uses normalized terms, (KSI + OVER + 2 relRMSD) / 4. https://doi.org/10.3390/rs12132127
            Solar Forecast Arbiter core 1.0.1 (2020, MIT license), solarforecastarbiter/metrics/deterministic.py. Computes (raw KSI + raw OVER + 2 RMSE) / 4. https://solarforecastarbiter-core.readthedocs.io/en/1.0.1/_modules/solarforecastarbiter/metrics/deterministic.html
        """
        ksi_val = self.ksi(normed=False)
        over_val = self.over_metric(normed=False)
        rmse_val = self.root_mean_squared_error()
        return (ksi_val + over_val + 2 * rmse_val) / 4

    @MetricRegistry.register("Relative Euclidean Distance", "RED", "Measure of relative distance", best=0.0)
    def red(self) -> float:
        """Relative Euclidean Distance (RED).

        Distance from a perfect match in relative mean, relative spread and correlation.

        Formula: sqrt(((mean(pred) - mean(obs)) / mean(obs))^2 + ((std(pred) - std(obs)) / std(obs))^2 + (r - 1)^2), with r the Pearson correlation and std the population standard deviation.
        Equals 1 - KGE.
        Range: [0, +inf). Best value: 0. Units: none.
        Undefined (NaN with a warning) when: there are fewer than 2 points, either series is constant, or the observation mean is 0. Exact agreement returns 0.
        Solar Forecast Arbiter sets the mean term to 0 when both means are 0. Here that case is NaN, because 0 / 0 is undefined.
        Shares its engine with KGE (same formula; differs: RED is the distance, KGE is 1 minus it).

        References:
            Wu, Liu and Betts (2012). Observationally based evaluation of NWP reanalyses in modeling cloud properties over the Southern Great Plains. J. Geophys. Res. Atmos. 117, D12202. https://doi.org/10.1029/2011JD016971
            Liu, Liu and Endo (2013). Evaluation of Surface Flux Parameterizations with Long-Term ARM Observations. Mon. Wea. Rev. 141:773-797. https://doi.org/10.1175/MWR-D-12-00095.1
            Electric Power Research Institute (2026). Solar Forecast Arbiter metric documentation. https://forecastarbiter.epri.com/metrics/
            Solar Forecast Arbiter core 1.0.1 (2020, MIT license), solarforecastarbiter/metrics/deterministic.py, relative_euclidean_distance. https://solarforecastarbiter-core.readthedocs.io/en/1.0.1/_modules/solarforecastarbiter/metrics/deterministic.html
        """
        return self._kge_distance()[0]

    @MetricRegistry.register(
        "Figure of Merit", "FoM", "Measure of model performance",
        best=100.0,
        domain_note=_negative_values_note(
        "FoM is meant for values of 0 or more, where it lies in [0, 100]."),
    )
    def figure_of_merit(self) -> float:
        """Figure of Merit (FoM).

        Overlap between the observed and predicted amounts, as a percent of their union. Each value is treated as an area.

        Formula: 100 * sum(overlap) / sum(overlap + missed + false), with overlap = min(obs, pred), missed = obs - overlap and false = pred - overlap. This equals 100 * sum(min(obs, pred)) / sum(max(obs, pred)).
        Range: [0, 100] for nonnegative data. Negative data can leave this range and give a warning. Best value: 100. Units: percent.
        Undefined (NaN with a warning) when: the union is 0, which means all values are 0. Exact all-zero agreement returns 100.

        References:
            Warner and coauthors (2004). User-Oriented Two-Dimensional Measure of Effectiveness for the Evaluation of Transport and Dispersion Models. J. Appl. Meteorol. 43:58-73. https://doi.org/10.1175/1520-0450(2004)043<0058:UTMOEF>2.0.CO;2 (intersection-over-union Figure of Merit in Space).
        """
        Aov = np.minimum(self.observations, self.predictions)
        Afn = np.maximum(self.observations - Aov, 0)
        Afp = np.maximum(self.predictions - Aov, 0)

        Aov_sum = bn.nansum(Aov)
        Afn_sum = bn.nansum(Afn)
        Afp_sum = bn.nansum(Afp)

        return 100 * _safe_divide(Aov_sum, Aov_sum + Afn_sum + Afp_sum)

    def nu(self) -> float:
        """Calculate Non-uniformity. Available through msd_decomposition()."""
        b1, _ = self.linear_regression()
        return (1 - b1) ** 2 * self._pred_var

    def lc(self) -> float:
        """Calculate Lack of Correlation. Available through msd_decomposition()."""
        _, r2 = self.linear_regression()
        return (1 - r2) * self._obs_var

    @MetricRegistry.register(
        "MSD Decomposition", "MSDdecomposition", "Mean Square Deviation decomposition (Gauch, Hwang and Fick 2003)",
        best=(0.0, 0.0, 0.0, 0.0),
        overall_first=True,
    )
    def msd_decomposition(self) -> Tuple[float, float, float, float]:
        """MSD Decomposition (MSDdecomposition).

        Splits the mean square deviation between predictions and observations into three additive parts.

        Formula: MSD = SB + NU + LC, with
            MSD = mean((pred - obs)^2)
            SB = mean(pred - obs)^2, the squared bias
            NU = (1 - b)^2 * Var(pred), where b is the slope of the regression of obs on pred
            LC = (1 - r2) * Var(obs), where r2 is the R-squared of that regression
        Var is the population variance (divide by N).
        Returns: the tuple (MSD, SB, NU, LC).
        Range: each part is nonnegative. Best value: (0, 0, 0, 0). Units: squared data units.
        Undefined (NaN with a warning) when: the predictions are constant (NU and LC are NaN), or the observations are constant (LC is NaN). Exact agreement returns (0, 0, 0, 0).

        References:
            Gauch, Hwang, and Fick (2003). Model evaluation by comparison of model-based predictions and measured values. Agronomy Journal 95(6):1442-1446. https://doi.org/10.2134/agronj2003.1442
        """
        total_msd = self.msd()
        sb_component = self.sb()
        nu_component = self.nu()
        lc_component = self.lc()
        return total_msd, sb_component, nu_component, lc_component

    @MetricRegistry.register("Skill Score vs Climatology", "SS", "Skill score against climatology", best=1.0)
    def skill_score_against_climatology(self) -> float:
        """Skill Score vs Climatology (SS).

        Gain over a reference forecast that always predicts the mean of the observations (the climatology).

        Formula: 1 - sum((pred - obs)^2) / sum((obs - mean(obs))^2)
        Range: (-inf, 1]. Best value: 1. Units: none. A score of 0 matches the climatology. A score below 0 is worse.
        Values are scaled by the largest absolute value first, so huge or tiny values do not overflow or underflow.
        Undefined (NaN with a warning) when: the observations are constant (zero denominator). Also NaN when the observations vary far less than the errors, so the score is below about -1e308 and cannot be stored as a float. Exact agreement returns 1.
        Shares its engine with NSE and EC (same formula; differs only in name).

        References:
            Nash and Sutcliffe (1970). River flow forecasting through conceptual models part I: A discussion of principles. Journal of Hydrology 10:282-290. https://doi.org/10.1016/0022-1694(70)90255-6
        """
        return self._skill_vs_mean_baseline()

    @MetricRegistry.register(
        "Anderson-Darling Distance", "AD", "Two-sample Anderson-Darling rank statistic (Scholz and Stephens 1987)",
        best=0.0,
    )
    def anderson_darling_distance(self) -> float:
        """Anderson-Darling Distance (AD).

        Two-sample Anderson-Darling rank statistic A2akN between the observations and the predictions. It compares the two distributions, not the pairs, so swapping the samples gives the same value.

        Formula (Scholz and Stephens 1987, eq 7, midrank form, k = 2 samples): A2 = (N - 1) / N * sum_i (1 / n_i) * sum_j (l_j / N) * (N * M_ij - n_i * B_j)^2 / (B_j * (N - B_j) - N * l_j / 4).
        N is the pooled count and n_i the size of sample i. The z_j are the distinct pooled values and l_j the count of pooled values equal to z_j. B_j is the count below z_j plus l_j / 2. M_ij is the count of sample i below z_j plus half the count equal to z_j.
        The result is unstandardized. scipy.stats.anderson_ksamp reports the standardized T = (A2 - (k - 1)) / sigma_N, which can be negative. This method returns A2.
        Range: [0, +inf). Best value: 0 (identical samples). Units: none.
        Undefined (NaN with a warning) when: all pooled values are equal. Exact agreement returns 0.
        The computing form follows scipy.stats.anderson_ksamp (BSD-3-Clause), midrank=True. The pre-0.2.0 formula had no published source.

        References:
            Scholz and Stephens (1987). K-Sample Anderson-Darling Tests. Journal of the American Statistical Association 82:918-924, eq 6 and eq 7. https://doi.org/10.1080/01621459.1987.10478517
            SciPy developers (2026). scipy.stats.anderson_ksamp, _anderson_ksamp_midrank and _anderson_ksamp_right in scipy/stats/_morestats.py (BSD-3-Clause). https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.anderson_ksamp.html
        """
        return _ad_ksamp([self.observations, self.predictions], midrank=True)

    @MetricRegistry.register(
        "Kullback-Leibler Divergence", "KLD", "Kullback-Leibler divergence",
        best=0.0,
        domain_note=_negative_values_note(
        "KLD uses their absolute values, so the signs are lost."),
    )
    def kullback_leibler_divergence(self) -> float:
        """Kullback-Leibler Divergence (KLD).

        Information lost when the predictions stand in for the observations, after both series are turned into probability distributions.

        Formula: sum(p_obs * ln(p_obs / p_pred)), with p = |x| / sum(|x|) for each series.
        Range: [0, +inf). Best value: 0. Units: none (natural logarithm).
        It is not symmetric. Signs are discarded, with a warning when any value is negative. Nonzero constant series of any size return 0.
        Undefined (NaN with a warning) when: either series sums to 0, or observation mass sits where prediction mass is 0 (the infinite value is returned as NaN). Exact all-zero agreement returns 0.

        References:
            Kullback and Leibler (1951). On information and sufficiency. Annals of Mathematical Statistics 22:79-86. https://doi.org/10.1214/aoms/1177729694
            SciPy developers (2026). scipy.special.rel_entr documentation (elementwise x * log(x / y) and its boundary cases). https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.rel_entr.html
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/KLD.html (permetrics uses the raw arrays and log base 2; this library normalizes each series and uses the natural log).
        """
        from scipy.special import rel_entr
    
        pred = self.predictions.copy()
        obs = self.observations.copy()
    
        # Convert to probability distributions
        pred = np.abs(pred)
        obs = np.abs(obs)
        
        pred_total = bn.nansum(pred)
        obs_total = bn.nansum(obs)
        if pred_total == 0 or obs_total == 0 or not np.isfinite(pred_total * obs_total):
            return np.nan
        pred = pred / pred_total
        obs = obs / obs_total
    
        return bn.nansum(rel_entr(np.abs(obs), pred))

    @MetricRegistry.register(
        "Mean Percentage Error", "MPE", "Mean percentage error",
        best=0.0,
        domain_note=_skipped_zero_note,
    )
    def mean_percentage_error(self) -> float:
        """Mean Percentage Error (MPE).

        Average signed error as a percent of the observation. It shows whether predictions run high or low.

        Formula: 100 * mean((pred - obs) / obs), over the pairs with obs != 0.
        Range: (-inf, +inf). Best value: 0. Units: percent.
        Sign: positive means predictions are higher than observations. Hyndman and Koehler (2006) take actual minus forecast, so their sign is opposite. permetrics also uses obs - pred.
        Undefined (NaN with a warning) when: every observation is 0. Exact all-zero agreement returns 0. Pairs with obs = 0 are dropped with a warning, unless every observation is 0.
        Shares its engine with MNB (same formula; differs only in scale, 100 versus 1).

        References:
            Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22:679-688. https://doi.org/10.1016/j.ijforecast.2006.03.001
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/MPE.html (opposite sign).
        """
        return self._mean_percentage_error(scale=100)

    @MetricRegistry.register(
        "Mean Absolute Percentage Error", "MAPE", "Mean absolute percentage error",
        best=0.0,
        domain_note=_skipped_zero_note,
    )
    def mean_absolute_percentage_error(self) -> float:
        """Mean Absolute Percentage Error (MAPE).

        Average size of the error as a percent of the observation.

        Formula: 100 * mean(|pred - obs| / |obs|), over the pairs with obs != 0.
        Range: [0, +inf). Best value: 0. Units: percent.
        It is asymmetric: an overestimate has no upper limit, an underestimate stops at 100 percent for nonnegative predictions.
        Undefined (NaN with a warning) when: every observation is 0. Exact all-zero agreement returns 0. Pairs with obs = 0 are dropped with a warning, unless every observation is 0.
        Shares its engine with RE and MNAE (same formula; differs only in scale, 100 versus 1).

        References:
            Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22:679-688. https://doi.org/10.1016/j.ijforecast.2006.03.001
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/MAPE.html (same formula; this library follows its docs page and reports percent).
        """
        return self._mean_absolute_percentage_error(scale=100)

    @MetricRegistry.register(
        "Symmetric Mean Absolute Percentage Error", "sMAPE", "Symmetric mean absolute percentage error",
        best=0.0,
    )
    def symmetric_mean_absolute_percentage_error(self) -> float:
        """Symmetric Mean Absolute Percentage Error (sMAPE).

        Average size of the error as a percent of the mean magnitude of the observation and the prediction.

        Formula: 100 * mean(|pred - obs| / ((|obs| + |pred|) / 2)), over the pairs where obs and pred are not both 0.
        Range: [0, 200]. Best value: 0. Units: percent.
        Undefined (NaN with a warning) when: every pair is (0, 0). Exact all-zero agreement returns 0.

        References:
            Makridakis and Hibon (2000). The M3-Competition: results, conclusions and implications. International Journal of Forecasting 16:451-476. https://doi.org/10.1016/S0169-2070(00)00057-1
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/SMAPE.html (same formula; this library follows its docs page and reports percent).
        """
        denom = (np.abs(self.observations) + np.abs(self.predictions)) / 2
        safe_denom = np.where(denom == 0, np.nan, denom)
        return 100 * bn.nanmean(np.abs(self.predictions - self.observations) / safe_denom)

    @MetricRegistry.register(
        "Continuous Ranked Probability Score", "CRPS", "Continuous ranked probability score",
        best=0.0,
    )
    def continuous_ranked_probability_score(self) -> float:
        """Continuous Ranked Probability Score (CRPS).

        Score for a probabilistic forecast. For a single-valued forecast it reduces to the mean absolute error, and this library computes only that case.

        Formula: mean(|pred - obs|)
        Range: [0, +inf). Best value: 0. Units: same as data.
        Undefined (NaN with a warning) when: no case for finite data.
        Shares its engine with MAE and MAGE (same formula; differs only in name).

        References:
            Gneiting and Raftery (2007). Strictly proper scoring rules, prediction, and estimation. Journal of the American Statistical Association 102:359-378. https://doi.org/10.1198/016214506000001437
        """
        return self._mean_absolute_error_value()

    @MetricRegistry.register(
        "Theil's Inequality Coefficient", "U2", "Theil's U2: error relative to a no-change forecast",
        best=0.0,
    )
    def theils_u2(self) -> float:
        """Theil's Inequality Coefficient (U2).

        Forecast error divided by the error of a no-change forecast, which predicts each point as the previous observation. The data must be in time order and evenly spaced.

        Formula: sqrt(sum((pred_t - obs_t)^2)) / sqrt(sum((obs_t - obs_(t-1))^2)), for t = 2 to N.
        This is Theil's ratio on predicted and observed changes. The predicted change is pred_t - obs_(t-1), the observed change is obs_t - obs_(t-1), and their difference is pred_t - obs_t. The first point has no previous observation, so it is not used.
        Range: [0, +inf). Best value: 0. A forecast that repeats the previous observation scores 1. Below 1 beats that forecast. Above 1 is worse. Units: none.
        Points with NaN or infinite values are removed first, which can make distant points neighbors. A warning reports the removal.
        Undefined (NaN with a warning) when: fewer than 2 points remain, every observed change is 0, or a difference overflows. Exact agreement returns 0.
        Variants: Kyriakidis et al. (2015, eq. 3) apply the same ratio to raw values, which was the formula here before 0.2.0. A no-change forecast does not score 1 there. Obs 10, 11, 12 with pred 10, 10, 11 gives 0.074 there and 1 here. The R forecast package divides each change by the previous observation. A no-change forecast also scores 1 there, but other values differ.

        References:
            Theil (1966). Applied Economic Forecasting. https://archive.org/details/appliedeconomicf0000thei
            DescTools, TheilU help page. https://search.r-project.org/CRAN/refmans/DescTools/html/TheilU.html
            Bliemel (1973). Theil's Forecast Accuracy Coefficient: A Clarification. Journal of Marketing Research 10(4):444-446. https://doi.org/10.1177/002224377301000413 (paywalled; not read).
            Kyriakidis, Kukkonen, Karatzas, Papadourakis and Ware (2015). New Statistical Indices for Evaluating Model Forecasting Performance. Conference paper, Skiathos Island, Greece, pp. 105-118. https://www.researchgate.net/publication/301542011_New_Statistical_Indices_for_Evaluating_Model_Forecasting_Performance
        """
        if self._n_dropped:
            warnings.warn(
                f"U2 skipped {_points(self._n_dropped)} with NaN or infinite values."
                + self._gap_sentence(),
                MetricWarning,
                stacklevel=2,
            )
        if self.N < 2:
            raise _Undefined("there are fewer than 2 points")
        with np.errstate(all="ignore"):
            error = self.predictions[1:] - self.observations[1:]
            change = self.observations[1:] - self.observations[:-1]
        if not (np.all(np.isfinite(error)) and np.all(np.isfinite(change))):
            raise _Undefined("a difference overflows")
        if not np.any(change):
            raise _Undefined("the observations are constant")
        # Scale each norm on its own so squares neither underflow nor overflow.
        err_scale = np.max(np.abs(error))
        if err_scale == 0:
            return 0.0
        chg_scale = np.max(np.abs(change))
        num = np.sqrt(np.sum((error / err_scale) ** 2))
        den = np.sqrt(np.sum((change / chg_scale) ** 2))
        with np.errstate(all="ignore"):
            value = (err_scale / chg_scale) * (num / den)
        if not np.isfinite(value):
            raise _Undefined("the result overflows")
        return float(value)

    @MetricRegistry.register("Berry-Mielke Index", "BM", "Berry & Mielke's agreement score", best=1.0)
    def berry_mielke_score(self) -> float:
        """Berry-Mielke Index (BM).

        Agreement between predictions and observations: one minus the mean paired absolute difference divided by the mean absolute difference over all prediction-observation pairs.

        Formula: 1 - delta / mu, with delta = (1/N) * sum_i |pred_i - obs_i| and mu = (1/N^2) * sum_i sum_j |pred_j - obs_i|.
        There is no constant in mu. mu equals the average of delta over all N! ways of pairing the predictions with the observations. So 0 means no better than a random pairing, 1 is a perfect forecast, and below 0 is worse than random pairing.
        Range: [-1, 1]. Best value: 1. Units: none.
        The ratio does not change when both series are scaled together, so values are scaled by the largest absolute value first. Huge or tiny values do not overflow or underflow.
        Undefined (NaN with a warning) when: every value is the same number, which makes mu 0. That case is a perfect forecast and returns 1.
        Variants: this library used mu = (2 / N^2) * sum_i sum_j |pred_j - obs_i| before 0.2.0, with an argument c for the factor 2. No source supports the factor. It moved "no better than random" from 0 to 0.5. Obs 1, 2 with pred 2, 1 gave 0 there and gives -1 here.

        References:
            Berry and Mielke (1988). A generalization of Cohen's kappa agreement measure to interval measurement and multiple raters. Educational and Psychological Measurement 48:921-933. https://doi.org/10.1177/0013164488484007 (full text not read).
            Kyriakidis, Kukkonen, Karatzas, Papadourakis and Ware (2015). New Statistical Indices for Evaluating Model Forecasting Performance. Conference paper, Skiathos Island, Greece, pp. 105-118. https://www.researchgate.net/publication/301542011_New_Statistical_Indices_for_Evaluating_Model_Forecasting_Performance
        """
        scale = np.max(np.abs(np.concatenate((self.predictions, self.observations))))
        if scale == 0:
            raise _Undefined("every value is the same number")
        pred = self.predictions / scale
        obs = self.observations / scale
        delta = np.mean(np.abs(pred - obs))
        mu = np.mean(np.abs(np.subtract.outer(pred, obs)))
        if mu == 0:
            raise _Undefined("every value is the same number")
        return float(1 - delta / mu)

    @MetricRegistry.register(
        "Distance Correlation", "dCor", "Distance correlation (Székely et al. 2007)",
        best=1.0,
    )
    def distance_correlation(self) -> float:
        """Distance Correlation (dCor).

        Dependence between predictions and observations. It detects linear and non-linear relationships, but not direction: an inverted series scores 1.

        Formula: dCov(obs, pred) / sqrt(dCov(obs, obs) * dCov(pred, pred)), with dCov^2(x, y) = mean(A * B). A and B are the double-centered pairwise distance matrices of the two series.
        Range: [0, 1]. Best value: 1 (perfect dependence). Units: none.
        Undefined (NaN with a warning) when: fewer than 2 points remain, or either series is constant. Exact agreement returns 1.
        This is the sample estimator of Szekely, Rizzo and Bakirov (2007). For unrelated data it is biased upward in small samples: 10 unrelated random points give about 0.5, not 0.

        References:
            Szekely, Rizzo, and Bakirov (2007). Measuring and testing dependence by correlation of distances. Annals of Statistics 35:2769-2794. https://doi.org/10.1214/009053607000000505
        """
        if self.N < 2:
            return np.nan

        obs = self.observations[:, None]
        preds = self.predictions[:, None]

        # Compute pairwise Euclidean distance matrices
        a = squareform(pdist(obs, metric="euclidean"))
        b = squareform(pdist(preds, metric="euclidean"))

        # Double centering
        mu_a = np.mean(a)
        mu_b = np.mean(b)
        mu_a_row = np.mean(a, axis=1)
        mu_b_row = np.mean(b, axis=1)

        A = a - mu_a_row[:, None] - mu_a_row[None, :] + mu_a
        B = b - mu_b_row[:, None] - mu_b_row[None, :] + mu_b

        # Distance covariance components
        dcov2_xy = max(np.mean(A * B), 0.0)
        dcov2_xx = max(np.mean(A * A), 0.0)
        dcov2_yy = max(np.mean(B * B), 0.0)

        if dcov2_xx == 0 or dcov2_yy == 0:
            return np.nan

        dcov_xy = np.sqrt(dcov2_xy)
        dcov_xx = np.sqrt(dcov2_xx)
        dcov_yy = np.sqrt(dcov2_yy)

        return dcov_xy / np.sqrt(dcov_xx * dcov_yy)

    @MetricRegistry.register(
        "Duveiller Agreement Coefficient", "lambda", "Symmetric agreement coefficient (Duveiller et al. 2016)",
        best=1.0,
    )
    def duveiller_agreement_coefficient(self) -> float:
        """Duveiller Agreement Coefficient (lambda).

        Symmetric agreement index between predictions and observations. It equals Lin's concordance coefficient (LCCC) when the covariance is not negative, and 0 when it is negative.

        Formula (eq 13 to 15, per-n form): 1 - MSE / (Var(obs) + Var(pred) + MBE^2 + kappa), with kappa = 0 if Cov >= 0 and kappa = 2 * |Cov(obs, pred)| otherwise.
        MSE is mean((pred - obs)^2). Var and Cov are population moments. MBE is mean(obs) - mean(pred). The sign of Cov decides kappa, which matches the sign of r wherever r is defined.
        When Cov < 0, MSE equals the denominator exactly, so lambda is 0.
        Range: [0, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: never. A zero denominator (equal constant series) returns 1.
        Shares its engine with LCCC (same formula; differs in the kappa term for a negative covariance, and at a zero denominator lambda gives 1 and LCCC gives NaN).

        References:
            Duveiller, Fasbender, and Meroni (2016). Revisiting the concept of a symmetric index of agreement for continuous datasets. Scientific Reports 6:19401. https://doi.org/10.1038/srep19401
            Duveiller, Fasbender, and Meroni (2022). Author Correction: Revisiting the concept of a symmetric index of agreement for continuous datasets. Scientific Reports 12. It corrects the kappa equation: kappa is not divided by the sample size. https://doi.org/10.1038/s41598-022-23771-z
        """
        return self._concordance(kappa=True)

    @MetricRegistry.register(
        "Inter-Quartile RMSE", "iqRMSE", "Inter-Quartile Root Mean Squared Error",
        best=0.0,
    )
    def interquartile_rmse(self) -> float:
        """Inter-Quartile RMSE (iqRMSE).

        RMSE divided by the inter-quartile range (IQR) of the observations.

        Formula: RMSE / (Q75(obs) - Q25(obs)), with linearly interpolated percentiles.
        Range: [0, +inf). Best value: 0. Units: none.
        Undefined (NaN with a warning) when: the IQR of the observations is 0. Exact agreement returns 0.

        References:
            No paper read here defines iqRMSE.
            metrica R package vignette, which defines iqRMSE as RMSE normalized by the interquartile range length (between percentiles 25th and 75th) and cites no paper for it. https://cran.r-project.org/web/packages/metrica/vignettes/available_metrics_regression.html
            Correndo, metrica R package. https://adriancorrendo.github.io/metrica/
            HydroErr nrmse_iqr, same formula RMSE / (Q3 - Q1). https://hydroerr.readthedocs.io/en/stable/api/HydroErr.HydroErr.nrmse_iqr.html
            Pontius, Thontteh and Chen (2008). Components of information for multiple resolution comparison between maps that share a real variable. Environmental and Ecological Statistics 15:111-142. https://doi.org/10.1007/s10651-007-0043-y (cited by HydroErr; full text not read).
            Correndo and coauthors (2021). Revisiting linear regression to test agreement in continuous predicted-observed datasets. Agricultural Systems 192:103194. https://doi.org/10.1016/j.agsy.2021.103194 (closed access; full text not read; the metrica vignette does not cite it for iqRMSE).
        """
        rmse = self.root_mean_squared_error()
        q75 = np.percentile(self.observations, 75)
        q25 = np.percentile(self.observations, 25)
        iqr = q75 - q25
        if iqr == 0:
            raise _Undefined("the IQR of the observations is 0")
        return rmse / iqr

    @MetricRegistry.register(
        "SMA Decomposition", "SMAdecomposition", "SMA regression and error decomposition (Correndo et al. 2021)",
        best=(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        overall_first=False,
    )
    def sma_decomposition(self) -> Tuple[float, float, float, float, float, float, float]:
        """SMA Decomposition (SMAdecomposition).

        Standardized major axis (SMA) regression of predictions on observations, plus a split of the MSE into a lack of accuracy (MLA) and a lack of precision (MLP).

        Formulas, with population standard deviations s and Pearson r:
            slope = sign(r) * s_pred / s_obs;  intercept = mean(pred) - slope * mean(obs)
            MSE = mean((pred - obs)^2)
            MLA = (mean(pred) - mean(obs))^2 + (s_pred - s_obs)^2
            MLP = 2 * s_pred * s_obs * (1 - r)
            PLA = 100 * MLA / MSE;  PLP = 100 * MLP / MSE (both 0 when MSE is 0)
        Returns: the tuple (slope, intercept, MSE, MLA, MLP, PLA, PLP).
        Range: slope and intercept are signed. MSE, MLA and MLP are nonnegative. PLA and PLP are percentages. Best value: (1, 0, 0, 0, 0, 0, 0).
        Units: slope is unitless, intercept is in data units, MSE, MLA and MLP are in squared data units, PLA and PLP are percent.
        Undefined (NaN with a warning) when: r is undefined or the observations are constant (slope, intercept, MLP and PLP are NaN). Exact agreement returns the best value.

        References:
            Correndo and coauthors (2021). Revisiting linear regression to test agreement in continuous predicted-observed datasets. Agricultural Systems 192:103194. https://doi.org/10.1016/j.agsy.2021.103194
        """
        mean_obs = self.obs_mean
        mean_sim = self.pred_mean

        std_obs = self._obs_std
        std_sim = self._pred_std

        r = self._pearson_r
        if np.isnan(r) or std_obs == 0:
            slope_sma = np.nan
        else:
            slope_sma = np.sign(r) * (std_sim / std_obs)
        intercept_sma = mean_sim - (slope_sma * mean_obs)

        mse = bn.nanmean(self.diff ** 2)
        mla = (mean_sim - mean_obs) ** 2 + (std_sim - std_obs) ** 2
        mlp = 2 * std_sim * std_obs * (1 - r)

        if mse == 0:
            pla = 0.0
            plp = 0.0
        else:
            pla = (mla / mse) * 100
            plp = (mlp / mse) * 100

        return slope_sma, intercept_sma, mse, mla, mlp, pla, plp

    def linear_regression(self) -> Tuple[float, float]:
        """Perform linear regression of observations on predictions."""
        return self._linreg

    @MetricRegistry.register(
        "Non-parametric KGE", "RNP", "Non-parametric Kling-Gupta efficiency",
        best=(1.0, 1.0, 1.0, 1.0),
        overall_first=True,
        ratio=frozenset([3]),
    )
    def rnp(self) -> Tuple[float, float, float, float]:
        """Non-parametric Kling-Gupta Efficiency (RNP).

        Distance from a perfect fit, built from a rank correlation, a flow duration curve (FDC) match and a mean ratio.

        Formula: RNP = 1 - sqrt((alpha - 1)^2 + (beta - 1)^2 + (r - 1)^2), with
            r = Spearman rank correlation of pred and obs
            alpha = 1 - 0.5 * sum(|FDC_pred - FDC_obs|), FDC = sorted(x / (mean(x) * N))
            beta = mean(pred) / mean(obs)
        Returns: the tuple (RNP, r, alpha, beta).
        Range: (-inf, 1]. Best value: 1. Units: none.
        Undefined (NaN with a warning) when: the observation mean is 0 (alpha and beta are NaN), the prediction mean is 0 (alpha is NaN), or either series is constant (r is NaN). Exact constant agreement returns (1, 1, 1, 1).

        References:
            Pool, Vis, Knight, and Seibert (2018). Evaluating model performance: towards a non-parametric variant of the Kling-Gupta efficiency. Hydrological Sciences Journal 63:1941-1953. https://doi.org/10.1080/02626667.2018.1552002
        """
        # Calculate means
        mean_sim = self.pred_mean
        mean_obs = self.obs_mean
        
        # Calculate normalized flow duration curves (undefined for a zero mean)
        if self._pred_mean_is_zero or self._obs_mean_is_zero:
            rnp_alpha = np.nan
        else:
            fdc_sim = np.sort(self.predictions / (mean_sim * self.N))
            fdc_obs = np.sort(self.observations / (mean_obs * self.N))
            # Calculate alpha component (flow duration curve similarity)
            rnp_alpha = 1 - 0.5 * bn.nansum(np.abs(fdc_sim - fdc_obs))
        
        # Calculate beta component (mean ratio)
        rnp_beta = self._over_obs_mean(mean_sim)
        
        # Calculate r component (Spearman correlation)
        from scipy.stats import spearmanr
        rnp_r = spearmanr(self.predictions, self.observations)[0]
        
        # Calculate RNP value
        rnp = 1 - np.sqrt((rnp_alpha - 1)**2 + (rnp_beta - 1)**2 + (rnp_r - 1)**2)
        
        return rnp, rnp_r, rnp_alpha, rnp_beta

    @MetricRegistry.register("Taylor Skill Score", "TSS", "Taylor skill score", best=1.0)
    def taylor_skill_score(self) -> float:
        """Taylor Skill Score (TSS).

        Skill from the correlation and the ratio of standard deviations, as used with the Taylor diagram.

        Formula: 4 * (1 + r)^4 / ((s + 1 / s)^2 * (1 + R0)^4), with r the Pearson correlation, s = std(pred) / std(obs) and R0 = 1.
        Range: [0, 1]. Best value: 1 (r = 1 and s = 1). Units: none.
        Undefined (NaN with a warning) when: either series is constant. Exact agreement returns 1.
        The standard deviation convention does not matter. s is a ratio of two standard deviations over the same points, so the divisor cancels.

        References:
            Taylor (2001). Summarizing multiple aspects of model performance in a single diagram. Journal of Geophysical Research: Atmospheres 106:7183-7192. https://doi.org/10.1029/2000JD900719
        """
        r = self.correlation_coefficient()
        std_ratio = _safe_divide(self._pred_std, self._obs_std)
        return _safe_divide(
            4 * (1 + r)**4,
            (_safe_divide(1, std_ratio) + std_ratio)**2 * (1 + 1)**4,
        )

    @MetricRegistry.register(
        "Mean Values", "MEAN", "Mean values of observations and predictions",
        best=NO_IDEAL,
        nan_length=2,
    )
    def meann(self) -> Tuple[float, float]:
        """Mean Values (MEAN).

        Mean of the observations and mean of the predictions.

        Formula: (mean(obs), mean(pred))
        Range: each value is any finite real number. Best value: equal components. Units: same as data.
        Undefined (NaN with a warning) when: no case for finite data.

        References:
            NIST/SEMATECH (2012). e-Handbook of Statistical Methods: Measures of Location (the sample mean). https://www.itl.nist.gov/div898/handbook/eda/section3/eda351.htm
        """
        return self.obs_mean, self.pred_mean

    @MetricRegistry.register(
        "Median Values", "MEDIAN", "Median values of observations and predictions",
        best=NO_IDEAL,
        nan_length=2,
    )
    def mediann(self) -> Tuple[float, float]:
        """Median Values (MEDIAN).

        Median of the observations and median of the predictions.

        Formula: (median(obs), median(pred))
        Range: each value is any finite real number. Best value: equal components. Units: same as data.
        Undefined (NaN with a warning) when: no case for finite data.

        References:
            NIST/SEMATECH (2012). e-Handbook of Statistical Methods: Measures of Location (the median as a robust measure of location). https://www.itl.nist.gov/div898/handbook/eda/section3/eda351.htm
        """
        return bn.nanmedian(self.observations), bn.nanmedian(self.predictions)

    def normed_mean_bias_factor(self) -> Tuple[float, float]:
        """Calculate Normed Mean Bias Factor and Normalized Mean Absolute Error Factor."""
        mage = self.mean_absolute_gross_error()
        if self.pred_mean >= self.obs_mean:
            nmbf = _safe_divide(bn.nansum(self.predictions), bn.nansum(self.observations)) - 1
            nmaef = _safe_divide(mage, self.obs_mean)
        else:
            nmbf = 1 - _safe_divide(bn.nansum(self.observations), bn.nansum(self.predictions))
            nmaef = _safe_divide(mage, self.pred_mean)
        return nmbf, nmaef

    def revised_nmbf(self) -> Tuple[float, float]:
        """Return NMBF and NMAEF from Gustafson and Yu (2012) eq 4 and eq 5.

        NMAEF = sum|M_i - O_i| / |sum O_i| if |M| >= |O|,
        sum|M_i - O_i| / |sum M_i| if |M| < |O|. NaN when the means differ in sign.
        """
        try:
            nmbf = self._nmbf_value()
        except _Undefined:
            return np.nan, np.nan
        sum_abs_error = bn.nansum(np.abs(self.diff))
        if abs(self.pred_mean) >= abs(self.obs_mean):
            divisor = abs(bn.nansum(self.observations))
        else:
            divisor = abs(bn.nansum(self.predictions))
        return nmbf, _safe_divide(sum_abs_error, divisor)

    @MetricRegistry.register(
        "Centered Root Mean Square", "CRMSE", "Centered root mean square error",
        best=0.0,
    )
    def centered_root_mean_square(self) -> float:
        """Centered Root Mean Square (CRMSE).

        RMSE after each series has its own mean removed. A constant offset between the series has no effect.

        Formula: sqrt(mean(((pred - mean(pred)) - (obs - mean(obs)))^2))
        Range: [0, +inf). Best value: 0. Units: same as data.
        Any two constant series return 0, even when their levels differ.
        Undefined (NaN with a warning) when: no case for finite data.
        Pair it with a bias score such as MB, because CRMSE ignores a constant offset. RMSE^2 = CRMSE^2 + MB^2 (Taylor 2001).

        References:
            Taylor (2001). Summarizing multiple aspects of model performance in a single diagram. Journal of Geophysical Research: Atmospheres 106:7183-7192 (centered RMS difference). https://doi.org/10.1029/2000JD900719
        """
        return np.sqrt(
            np.mean(
                (
                    (self.predictions - self.pred_mean)
                    - (self.observations - self.obs_mean)
                )
                ** 2
            )
        )

    @MetricRegistry.register(
        "Mean Squared Logarithmic Error", "MSLE", "Mean squared logarithmic error",
        best=0.0,
    )
    def mean_squared_logarithmic_error(self) -> float:
        """Mean Squared Logarithmic Error (MSLE).

        Mean squared difference of the log(1 + x) values. A prediction that is too low costs more than one that is too high by the same amount (obs = 100: pred 50 gives 0.47, pred 150 gives 0.16).

        Formula: mean((ln(1 + pred) - ln(1 + obs))^2)
        Range: [0, +inf). Best value: 0. Units: none.
        Undefined (NaN with a warning) when: any retained value is negative. Equal negative constants are exact agreement and return 0 with a warning.

        References:
            scikit-learn developers (2026). mean_squared_log_error (the log(1 + x) squared-error definition; it rejects negative values). https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_squared_log_error.html
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/MSLE.html (same formula; permetrics drops zero rows by default).
        """
        if np.any(self.predictions < 0) or np.any(self.observations < 0):
            raise _Undefined("some values are negative")
        # Add 1 to avoid log(0)
        log_pred = np.log1p(self.predictions)
        log_obs = np.log1p(self.observations)
        return bn.nanmean((log_pred - log_obs) ** 2)

    @MetricRegistry.register(
        "Normalized Mean Absolute p-Error", "NMAEp", "Lp-norm accuracy normalized by mean observation",
        best=0.0,
    )
    def nmaep(self, p: float = 1.0) -> float:
        """Normalized Mean Absolute p-Error (NMAEp).

        The p-norm average of the absolute errors, divided by the absolute mean of the observations. With p = 1 it is MAE / |mean(obs)|.

        Formula: mean(|pred - obs|^p)^(1 / p) / |mean(obs)|
        Range: [0, +inf). Best value: 0. Units: fraction.
        Undefined (NaN with a warning) when: the observation mean is 0 (up to rounding). Exact agreement returns 0.
        Wu et al. (2026) eq 4 define it this way.

        Args:
            p: Order of the norm, a finite number above 0 (default 1.0). Other values raise ValueError.

        References:
            Wu, Wei, Lu, Wei, Li, Zhang, Yuan, Liu and Dai (2026). Introducing the Model Fidelity Metric (MFM) for robust and diagnostic land surface model evaluation. Hydrology and Earth System Sciences 30:2651-2666, eq 4. https://doi.org/10.5194/hess-30-2651-2026
            NumPy developers (2026). numpy.linalg.norm (vector p-norm convention behind the p-th root). https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html
        """
        _reject_complex(p, "p")
        if p is None or isinstance(p, str) or not np.isscalar(p):
            raise _ArgumentError("p must be a positive number")
        if isinstance(p, (bool, np.bool_)) or not np.isfinite(p) or p <= 0:
            raise _ArgumentError("p must be finite and > 0")
        if self._obs_mean_is_zero:
            raise _Undefined("the observation mean is 0")
        lp_norm = bn.nanmean(np.abs(self.diff) ** p) ** (1.0 / p)
        return float(lp_norm / np.abs(self.obs_mean))

    @MetricRegistry.register(
        "Gini Coefficient", "Gini", "Gini coefficient for ranking evaluation",
        best=NO_IDEAL,
    )
    def gini_coefficient(self) -> float:
        """Gini Coefficient (Gini).

        Ranking score. Sort the pairs by prediction, highest first, and measure how much of the total observation falls early in that order. This is the unnormalized form of Ben Hamner's implementation.

        Formula: (1 / N) * sum_k (L_k - k / N), where L_k is the cumulative share of the observations in the first k pairs of that order.
        Range: data-dependent, not [0, 1]. For nonnegative observations it lies within +/- (N - 1) / (2N). Units: none.
        Observations: meant for nonnegative values (losses, counts). Negative observations are accepted when they do not sum to 0. The shares L_k are then relative to a total that can be small or negative, they can leave [0, 1], and the +/- (N - 1) / (2N) bound does not hold.
        Best value: the largest value reachable with the given observations, which is when the predictions rank the observations from highest to lowest.
        Tied predictions are ordered by argsort, so the score can depend on input order. There is no perfect-forecast value.
        Undefined (NaN with a warning) when: the observations sum to 0 (up to rounding) or the sum overflows.

        References:
            Sen (1973). On Economic Inequality. Oxford University Press. https://doi.org/10.1093/0198281935.001.0001
            Hamner, Metrics repository (2012), MATLAB gini.m. https://github.com/benhamner/Metrics/blob/master/MATLAB/metrics/gini.m
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/GINI.html (same unnormalized form).
        """
        if self.N == 0:
            return np.nan
            
        # Sort by predictions in descending order
        sort_indices = np.argsort(-self.predictions)
        
        population_delta = 1.0 / self.N
        accumulated_population_percentage_sum = 0.0
        accumulated_loss_percentage_sum = 0.0
        score = 0.0
        total_losses = bn.nansum(self.observations)
        
        if _sum_is_zero(self.observations):
            raise _Undefined("the observations sum to 0")
        if not np.isfinite(total_losses):
            raise _Undefined("the observation sum overflows")
            
        for i in range(self.N):
            loc = sort_indices[i]
            accumulated_loss_percentage_sum += self.observations[loc] / total_losses
            accumulated_population_percentage_sum += population_delta
            score += accumulated_loss_percentage_sum - accumulated_population_percentage_sum
            
        return score / self.N

    @MetricRegistry.register(
        "Prediction of Change in Direction", "PCD", "Prediction of Change in Direction",
        best=1.0,
    )
    def prediction_of_change_in_direction(self) -> float:
        """Prediction of Change in Direction (PCD).

        Share of steps where the prediction moves in the same direction as the observation. The data must be in time order.

        Formula: (1 / (N - 1)) * count((pred_i - pred_(i-1)) * (obs_i - obs_(i-1)) > 0)
        A step where either series is flat does not count as correct.
        Range: [0, 1]. Best value: 1. Units: fraction.
        Points with NaN or infinite values are removed first, which can make distant points neighbors. A warning reports the removal.
        Undefined (NaN with a warning) when: fewer than 2 points remain. Exact agreement returns 1.

        References:
            Pesaran and Timmermann (1992). A Simple Nonparametric Test of Predictive Performance. J. Bus. Econ. Stat. 10:461-465. https://doi.org/10.1080/07350015.1992.10509922
            Also in permetrics v1.4.3: https://permetrics.readthedocs.io/v1.4.3/pages/regression/PCD.html (this library follows the docs, strict > 0; the permetrics code counts a flat step in both series as correct).
        """
        if self._n_dropped:
            warnings.warn(
                f"PCD skipped {_points(self._n_dropped)} with NaN or infinite values."
                + self._gap_sentence(),
                MetricWarning,
                stacklevel=2,
            )
        if self.N < 2:
            return np.nan
            
        # Calculate differences between consecutive points
        pred_diff = self.predictions[1:] - self.predictions[:-1]
        obs_diff = self.observations[1:] - self.observations[:-1]
        
        # Check if direction changes match (both positive or both negative)
        # This is equivalent to checking if their product is positive
        direction_matches = (pred_diff * obs_diff) > 0
        
        # Calculate PCD as proportion of correct direction predictions
        return np.sum(direction_matches) / (self.N - 1)

    def _a_index_tolerance(self, tolerance) -> float:
        _reject_complex(tolerance, "tolerance")
        message = "tolerance must be a finite number with 0 < tolerance < 1"
        if isinstance(tolerance, (bool, np.bool_)) \
                or not isinstance(tolerance, (numbers.Real, decimal.Decimal)):
            raise _ArgumentError(message)
        try:
            value = float(tolerance)
        except (TypeError, ValueError, OverflowError):
            raise _ArgumentError(message) from None
        if not np.isfinite(value) or not 0 < value < 1:
            raise _ArgumentError(message)
        return value

    @MetricRegistry.register(
        "A-Index", "AIndex", "Share of points with observation/prediction within 1 +/- tolerance",
        best=1.0,
    )
    def a_index(self, tolerance: float = 0.20) -> float:
        """A-Index (AIndex).

        Share of points whose observation-to-prediction ratio lies within 1 +/- tolerance.

        Formula: (1 / N) * count(1 - t <= obs / pred <= 1 + t)
        A (0, 0) pair is a hit. A zero on one side only is a miss. A negative ratio is a miss.
        Range: [0, 1]. Best value: 1. Units: fraction.
        Undefined (NaN with a warning) when: no case for finite data.
        Shares its engine with A10 and A20 (same formula; differs only in tolerance).
        Le et al. (2022) credit the index to Apostolopoulou et al. (2019, 2020) and Asteris and Mokos (2019).

        Args:
            tolerance: Finite real number with 0 < tolerance < 1 (default 0.20). Other values raise ValueError.

        References:
            Getachew and coauthors (2026). Data-informed multi-scale prediction of compressive strength in concrete with ground recycled cement. Mater. Today Commun. 53:115277, eq 7. https://doi.org/10.1016/j.mtcomm.2026.115277
            Le and coauthors (2022). Correlating the Unconfined Compressive Strength of Rock with the Compressional Wave Velocity Effective Porosity and Schmidt Hammer Rebound Number Using Artificial Neural Networks. Rock Mech. Rock Eng. 55:6805-6840, eq 9. https://doi.org/10.1007/s00603-022-02992-8
        """
        return self._a_index(self._a_index_tolerance(tolerance))

    @MetricRegistry.register("A20 Index", "A20", "A20 Index", best=1.0)
    def a20_index(self) -> float:
        """A20 Index (A20).

        Share of points whose observation-to-prediction ratio lies within 20 percent of 1. It is AIndex with tolerance 0.20.

        Formula: (1 / N) * count(0.8 <= obs / pred <= 1.2)
        A (0, 0) pair is a hit. A zero on one side only is a miss. A negative ratio is a miss.
        Range: [0, 1]. Best value: 1. Units: fraction.
        Undefined (NaN with a warning) when: no case for finite data.
        Shares its engine with A10 and AIndex (same formula; differs only in tolerance).
        Le et al. (2022) credit the index to Apostolopoulou et al. (2019, 2020) and Asteris and Mokos (2019).

        References:
            Getachew and coauthors (2026). Data-informed multi-scale prediction of compressive strength in concrete with ground recycled cement. Mater. Today Commun. 53:115277, eq 7. https://doi.org/10.1016/j.mtcomm.2026.115277
            Le and coauthors (2022). Correlating the Unconfined Compressive Strength of Rock with the Compressional Wave Velocity Effective Porosity and Schmidt Hammer Rebound Number Using Artificial Neural Networks. Rock Mech. Rock Eng. 55:6805-6840, eq 9. https://doi.org/10.1007/s00603-022-02992-8
        """
        return self._a_index(0.20)

    @MetricRegistry.register(
        "Bias-Variance Decomposition", "BVdecomposition", "Mean squared error split into squared bias and error variance (Hodson et al. 2021)",
        best=(0.0, 0.0, 0.0),
        overall_first=True,
    )
    def bias_variance_decomposition(self) -> Tuple[float, float, float]:
        """Bias-Variance Decomposition (BVdecomposition).

        Splits the mean squared error into the squared mean error (bias) and the variance of the errors. The two parts add up to the MSE.

        Formula: MSE = Bias^2 + Var(e), with e = pred - obs, Bias = mean(e), MSE = mean(e^2) and Var(e) = mean((e - Bias)^2). Var is the population variance (divide by N).
        Returns: the tuple (MSE, Bias^2, Var(e)).
        Range: each part is nonnegative. Best value: (0, 0, 0). Units: squared data units.
        Undefined (NaN with a warning) when: a squared error overflows (values above about 1e154). Exact agreement returns (0, 0, 0).

        References:
            Hodson, Over and Foks (2021). Mean Squared Error, Deconstructed. Journal of Advances in Modeling Earth Systems 13(12):e2021MS002681, eq 13. https://doi.org/10.1029/2021MS002681
            Geman, Bienenstock and Doursat (1992). Neural Networks and the Bias/Variance Dilemma. Neural Computation 4(1):1-58. https://doi.org/10.1162/neco.1992.4.1.1
        """
        errors = self.predictions - self.observations
        mse = float(np.mean(errors ** 2))
        bias = float(np.mean(errors))
        variance = float(np.mean((errors - bias) ** 2))
        return mse, bias ** 2, variance

    @MetricRegistry.register(
        "Bias-Distribution-Sequence Decomposition", "BDSdecomposition", "Mean squared error split into bias, distribution and sequence parts (Hodson et al. 2021)",
        best=(0.0, 0.0, 0.0, 0.0),
        overall_first=True,
    )
    def bias_distribution_sequence_decomposition(self) -> Tuple[float, float, float, float]:
        """Bias-Distribution-Sequence Decomposition (BDSdecomposition).

        Splits the mean squared error into three additive parts: the squared bias, a distribution part and a sequence part. Hodson et al. (2021) also call it the bias-distribution-phase decomposition once.

        Formula: MSE = Bias^2 + Distribution + Sequence, with e = pred - obs and Bias = mean(e).
        Distribution = Var(w), where w = sort(pred) - sort(obs), both sorted ascending.
        Sequence = Var(e) - Var(w).
        Var is the population variance (divide by N).
        Returns: the tuple (MSE, Bias^2, Distribution, Sequence).
        Distribution measures wrong values, regardless of timing: it is the error left when each prediction is matched to the observation of the same rank. Sequence measures wrong order or timing: it is the extra error from the actual pairing.
        Sequence is never negative, because pairing the sorted series minimizes the sum of squared differences (rearrangement inequality). A tiny negative value from rounding is set to 0.
        Range: each part is nonnegative. Best value: (0, 0, 0, 0). Units: squared data units.
        Undefined (NaN with a warning) when: a squared error overflows (values above about 1e154). Exact agreement returns (0, 0, 0, 0).

        References:
            Hodson, Over and Foks (2021). Mean Squared Error, Deconstructed. Journal of Advances in Modeling Earth Systems 13(12):e2021MS002681, eq 23-31. https://doi.org/10.1029/2021MS002681
        """
        errors = self.predictions - self.observations
        sorted_errors = np.sort(self.predictions) - np.sort(self.observations)
        mse = float(np.mean(errors ** 2))
        bias = float(np.mean(errors))
        distribution = float(np.mean((sorted_errors - np.mean(sorted_errors)) ** 2))
        error_variance = float(np.mean((errors - bias) ** 2))
        sequence = error_variance - distribution
        if sequence < 0:
            sequence = 0.0
        return mse, bias ** 2, distribution, sequence

    @MetricRegistry.register(
        "Quantile Decomposition", "QuantileDecomposition", "Mean squared error split by observation quantile bins (Hodson et al. 2021)",
        best=(0.0, 0.0, 0.0, 0.0, 0.0),
        per_bin_default=4,
        overall_first=True,
        domain_note=_few_points_note,
    )
    def quantile_decomposition(self, n_bins: int = 4) -> Tuple[float, ...]:
        """Quantile Decomposition (QuantileDecomposition).

        Splits the mean squared error by the size of the observation. The pairs are sorted by observation and cut into n_bins groups of nearly equal size, from the lowest observations to the highest. Each share is the part of the MSE that comes from one group.

        Formula: MSE = share_1 + ... + share_k, with k = n_bins, e = pred - obs, MSE = mean(e^2) and share_j = sum of e^2 over group j / N. Every share divides by the total N, so the shares add up to the MSE.
        Returns: the tuple (MSE, share_1, ..., share_k), of length n_bins + 1.
        Groups come from a stable sort by observation and numpy.array_split, so the first groups get one more pair when N is not a multiple of n_bins. Tied observations at a group edge are split by input order.
        Hodson et al. (2021) use 4 groups (quartiles). The value depends on n_bins. Compare values only when they use the same n_bins.
        Range: each part is nonnegative. Best value: all zeros, (0, ..., 0) with n_bins + 1 entries. Units: squared data units.
        Undefined (NaN with a warning) when: a squared error overflows (values above about 1e154). Exact agreement returns all zeros.
        Warns when there are fewer points than bins. The extra groups are empty and their shares are 0.

        Args:
            n_bins: Number of groups, an integer >= 1 (default 4). NumPy integers are accepted. Other values raise ValueError.

        References:
            Hodson, Over and Foks (2021). Mean Squared Error, Deconstructed. Journal of Advances in Modeling Earth Systems 13(12):e2021MS002681, eq 32-35. https://doi.org/10.1029/2021MS002681
        """
        _reject_complex(n_bins, "n_bins")
        if isinstance(n_bins, (bool, np.bool_)) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
            raise _ArgumentError("n_bins must be an integer >= 1")
        n_bins = int(n_bins)
        order = np.argsort(self.observations, kind="stable")
        squared = (self.predictions - self.observations)[order] ** 2
        count = len(squared)
        shares = [float(np.sum(group)) / count for group in np.array_split(squared, n_bins)]
        return (float(np.sum(squared)) / count, *shares)

    def _ols_fit_of_pred_on_obs(self) -> np.ndarray:
        """OLS fit of the predictions on the observations, P_hat = a + s * O.

        Used by MAEdecomposition and MSEsystematic. Undefined when there are
        fewer than 2 points or the observations are constant (no slope).
        """
        if self.N < 2:
            raise _Undefined("there are fewer than 2 points, so no regression line exists")
        obs, pred = self.observations, self.predictions
        if np.all(obs == obs[0]):
            raise _Undefined("the observations are constant, so the slope of the predictions on the observations is undefined")
        obs_dev = obs - np.mean(obs)
        slope = np.sum(obs_dev * (pred - np.mean(pred))) / np.sum(obs_dev ** 2)
        intercept = np.mean(pred) - slope * np.mean(obs)
        return intercept + slope * obs

    @MetricRegistry.register(
        "MAE Decomposition", "MAEdecomposition", "Mean absolute error split into bias, proportionality and unsystematic parts (Robeson and Willmott 2023)",
        best=(0.0, 0.0, 0.0, 0.0),
        overall_first=True,
    )
    def mae_decomposition(self) -> Tuple[float, float, float, float]:
        """MAE Decomposition (MAEdecomposition).

        Shares each point's absolute error among three sources: the overall bias, the proportionality error (the slope of the predictions on the observations is not 1) and the unsystematic scatter around the regression line. The shares are in proportion to the size of each source at that point, and the three parts add up to the MAE. Points with no error add nothing. It is the absolute-error counterpart of MSEsystematic.

        Formula: MAE = MAE_b + MAE_p + MAE_u, with P_hat = a + s * O the OLS fit of the predictions on the observations, MBE = mean(P) - mean(O), and per point
            b = |MBE|, p_i = |P_hat_i - MBE - O_i|, u_i = |P_i - P_hat_i|
            MAE_x = (1 / N) * sum_i [w_i / (b + p_i + u_i)] * |P_i - O_i|, with w = b, p_i, u_i for x = b, p, u.
        N is the total number of pairs. A point with b + p_i + u_i = 0 has error 0 and is left out of the sums, as the paper states. The authors' S1 File R and Matlab code does not leave it out and returns NaN in that case.
        Returns: the tuple (MAE, MAE_b, MAE_p, MAE_u).
        Range: each part is nonnegative. Best value: (0, 0, 0, 0). Units: data units.
        Undefined (NaN with a warning) when: the observations are constant (the slope of the predictions on the observations is undefined), or there are fewer than 2 points. Exact agreement returns (0, 0, 0, 0).

        References:
            Robeson and Willmott (2023). Decomposition of the mean absolute error (MAE) into systematic and unsystematic components. PLoS ONE 18(2):e0279774, eq 8-17. https://doi.org/10.1371/journal.pone.0279774
            Robeson and Willmott (2023). S1 File, R and Matlab functions. https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0279774.s001
        """
        fitted = self._ols_fit_of_pred_on_obs()
        obs, pred = self.observations, self.predictions
        abs_error = np.abs(pred - obs)
        mbe = np.mean(pred) - np.mean(obs)
        bias = np.full(self.N, abs(mbe))
        proportional = np.abs(fitted - mbe - obs)
        unsystematic = np.abs(pred - fitted)
        total = bias + proportional + unsystematic
        used = total > 0
        scaled = np.zeros(self.N)
        scaled[used] = abs_error[used] / total[used]
        return (float(np.mean(abs_error)), float(np.mean(bias * scaled)),
                float(np.mean(proportional * scaled)), float(np.mean(unsystematic * scaled)))

    @MetricRegistry.register(
        "Systematic and Unsystematic MSE", "MSEsystematic", "Mean squared error split into systematic and unsystematic parts (Willmott 1981)",
        best=(0.0, 0.0, 0.0),
        overall_first=True,
    )
    def mse_systematic_unsystematic(self) -> Tuple[float, float, float]:
        """Systematic and Unsystematic MSE (MSEsystematic).

        Splits the mean squared error into a systematic part, the error of the regression line against the observations, and an unsystematic part, the scatter of the predictions around that line. The two parts add up to the MSE.

        Formula: MSE = MSE_s + MSE_u, with P_hat = a + s * O the OLS fit of the predictions on the observations, MSE = mean((P - O)^2), MSE_s = mean((P_hat - O)^2) and MSE_u = mean((P - P_hat)^2). The sum rule holds exactly because the OLS residuals are uncorrelated with O and P_hat.
        Returns: the tuple (MSE, MSE_s, MSE_u).
        Range: each part is nonnegative. Best value: (0, 0, 0). Units: squared data units.
        Differs from MSDdecomposition (Gauch et al. 2003), which regresses the observations on the predictions and splits into bias, nonunity slope and lack of correlation.
        Undefined (NaN with a warning) when: the observations are constant (the slope of the predictions on the observations is undefined), or there are fewer than 2 points. Exact agreement returns (0, 0, 0).

        References:
            Willmott (1981). On the validation of models. Physical Geography 2(2):184-194. https://doi.org/10.1080/02723646.1981.10642213
            Robeson and Willmott (2023). Decomposition of the mean absolute error (MAE) into systematic and unsystematic components. PLoS ONE 18(2):e0279774, eq 4-6. https://doi.org/10.1371/journal.pone.0279774
        """
        fitted = self._ols_fit_of_pred_on_obs()
        obs, pred = self.observations, self.predictions
        return (float(np.mean((pred - obs) ** 2)), float(np.mean((fitted - obs) ** 2)),
                float(np.mean((pred - fitted) ** 2)))

    @MetricRegistry.register(
        "Kobayashi-Salam MSD Decomposition", "KSdecomposition", "Mean squared deviation split into squared bias, squared difference between standard deviations and lack of correlation (Kobayashi and Salam 2000)",
        best=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        overall_first=True,
    )
    def kobayashi_salam_decomposition(self) -> Tuple[float, float, float, float, float, float, float]:
        """Kobayashi-Salam MSD Decomposition (KSdecomposition).

        Splits the mean squared deviation (MSD) between predictions and observations into three additive parts: the squared bias (SB), the squared difference between the standard deviations (SDSD) and the lack of positive correlation weighted by the standard deviations (LCS). The tuple also gives each part's share of the MSD.

        Formula: MSD = SB + SDSD + LCS, with s = predictions, m = observations (eq 24) and
            MSD = mean((s - m)^2)
            SB = (mean(s) - mean(m))^2
            SDSD = (SD_s - SD_m)^2
            LCS = 2 * SD_s * SD_m * (1 - r) = 2 * (SD_s * SD_m - cov(s, m))
        SD and cov use the population form (divide by N), as the paper defines them (eq 17-19), and r = cov / (SD_s * SD_m). LCS is computed from the covariance, which equals the paper's form whenever r is defined and stays defined when a series is constant.
        Returns: the tuple (MSD, SB, SDSD, LCS, SB/MSD, SDSD/MSD, LCS/MSD). The last three are each part's share of the MSD, as in Gupta et al. (2009) eq 6; in econometrics the same shares are known as Theil's bias, variance and covariance proportions (U^M, U^S, U^C). Theil (1966) itself was not checked. The three shares add up to 1, and are all 0 when the MSD is 0.
        Range: MSD, SB, SDSD and LCS are nonnegative; each share is in [0, 1]. Best value: (0, 0, 0, 0, 0, 0, 0). Units: squared data units for the first four, none for the shares.
        Relation to SMAdecomposition: SB + SDSD equals its MLA and LCS equals its MLP; this method gives SB and SDSD separately.
        Constant predictions or observations: LCS is 0 whenever either standard deviation is 0, so all seven values stay defined (the correlation itself is not needed). A single point is also defined. Exact agreement returns (0, 0, 0, 0, 0, 0, 0).
        Values are scaled by the largest absolute value first, so huge or tiny values do not overflow or underflow. The shares stay exact at any scale. A squared-unit part (MSD, SB, SDSD or LCS) that overflows, or underflows to 0 while it is above 0 before the scale is undone, is NaN with a warning, and the other values stay defined.

        References:
            Kobayashi and Salam (2000). Comparing simulated and measured values using mean squared deviation and its components. Agronomy Journal 92(2):345-352, eq 13, 15, 17-19, 21, 22 and 24. https://doi.org/10.2134/agronj2000.922345x
            Gupta, Kling, Yilmaz and Martinez (2009). Decomposition of the mean squared error and NSE performance criteria: Implications for improving hydrological modelling. https://doi.org/10.1016/j.jhydrol.2009.08.003, eq 5-6.
        """
        scale = self._common_scale
        if scale == 0 or self._is_perfect:
            return (0.0,) * 7
        pred = self.predictions / scale
        obs = self.observations / scale
        mean_pred, mean_obs = _mean(pred), _mean(obs)
        sd_pred, sd_obs = _std(pred, mean_pred), _std(obs, mean_obs)
        cov = np.mean((pred - mean_pred) * (obs - mean_obs))
        msd = np.mean((pred - obs) ** 2)
        sb = (mean_pred - mean_obs) ** 2
        sdsd = (sd_pred - sd_obs) ** 2
        lcs = max(0.0, 2.0 * (sd_pred * sd_obs - cov))
        if msd == 0:
            shares = (0.0, 0.0, 0.0)
        else:
            shares = (sb / msd, sdsd / msd, lcs / msd)
        # Scaled parts are in units of scale^2. Multiply back one factor at a time.
        parts, too_small, too_large = [], [], []
        for name, part in zip(("MSD", "SB", "SDSD", "LCS"), (msd, sb, sdsd, lcs)):
            with np.errstate(all="ignore"):
                restored = float(part * scale * scale)
            if not np.isfinite(restored):
                too_large.append(name)
                restored = np.nan
            elif restored == 0 and part > 0:
                too_small.append(name)
                restored = np.nan
            parts.append(restored)
        result = (*parts, *(float(x) for x in shares))
        if too_small or too_large:
            clauses = [f"{_name_list(names)} {'is' if len(names) == 1 else 'are'} too {size} to store as a float"
                       for names, size in ((too_large, "large"), (too_small, "small")) if names]
            raise _Undefined(", and ".join(clauses), value=result)
        return result

    @MetricRegistry.register(
        "Murphy NSE Decomposition", "NSEdecomposition", "Skill score against the observation mean (NSE) split into correlation, conditional bias and unconditional bias terms (Murphy 1988)",
        best=(1.0, 1.0, 0.0, 0.0),
        overall_first=True,
    )
    def nse_decomposition(self) -> Tuple[float, float, float, float]:
        """Murphy NSE Decomposition (NSEdecomposition).

        Writes the skill score of the predictions against the observation mean, which is the Nash-Sutcliffe efficiency (NSE) in this library, as a correlation term minus two bias terms.

        Formula: SS = A - B - C (Murphy 1988, eq 12), with s_f, s_x the population standard deviations of the predictions and observations, r their Pearson correlation and
            SS = 1 - MSE / s_x^2, MSE = mean((pred - obs)^2)
            A = r^2, the correlation strength
            B = (r - s_f / s_x)^2, the conditional bias (the reliability of the predictions)
            C = ((mean(pred) - mean(obs)) / s_x)^2, the unconditional bias
        A, B and C are Murphy's terms. Murphy eq 11 and Gupta et al. (2009) eq 4 write the same sum as 2 * alpha * r - alpha^2 - beta_n^2, with alpha = s_f / s_x and beta_n = (mean(pred) - mean(obs)) / s_x.
        Returns: the tuple (SS, A, B, C). SS equals nash_sutcliffe_efficiency() here.
        Values are scaled by the largest absolute value first, so huge or tiny values do not overflow or underflow.
        Range: SS in (-inf, 1], A in [0, 1], B and C in [0, inf). Best value: (1, 1, 0, 0). Units: none.
        Undefined (NaN with a warning) when: the observations are constant (all four values are NaN), or there are fewer than 2 points. Also, when the observations vary far less than the errors, SS is below about -1e308 and cannot be stored, so SS is NaN while A, B and C are kept where they can be stored. When only the predictions are constant, r is undefined, so A and B are NaN while SS and C stay defined. Exact agreement returns (1, 1, 0, 0).

        References:
            Murphy (1988). Skill scores based on the mean square error and their relationships to the correlation coefficient. Monthly Weather Review 116:2417-2424, eq 11-12. https://doi.org/10.1175/1520-0493(1988)116<2417:SSBOTM>2.0.CO;2
            Gupta, Kling, Yilmaz and Martinez (2009). Decomposition of the mean squared error and NSE performance criteria: Implications for improving hydrological modelling. https://doi.org/10.1016/j.jhydrol.2009.08.003, eq 3-4.
        """
        obs, pred = self.observations, self.predictions
        if self.N < 2:
            raise _Undefined("there are fewer than 2 points")
        if np.all(obs == obs[0]):
            raise _Undefined("the observations are constant, so the observation standard deviation is 0")
        scale = self._common_scale
        pred, obs = pred / scale, obs / scale
        mean_pred, mean_obs = _mean(pred), _mean(obs)
        sd_pred, sd_obs = _std(pred, mean_pred), _std(obs, mean_obs)
        pred_constant = bool(np.all(pred == pred[0]))
        r = np.nan if pred_constant else np.corrcoef(pred, obs)[0, 1]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            skill = 1.0 - np.mean((pred - obs) ** 2) / sd_obs ** 2
            c_term = ((mean_pred - mean_obs) / sd_obs) ** 2
            b_term = np.nan if pred_constant else (r - sd_pred / sd_obs) ** 2
        a_term = np.nan if pred_constant else float(r ** 2)
        if not np.isfinite(skill):
            # Observations vary, but far less than the errors: SS is below -1e308.
            parts = (np.nan, a_term, float(b_term) if np.isfinite(b_term) else np.nan,
                     float(c_term) if np.isfinite(c_term) else np.nan)
            raise _Undefined(_SKILL_TOO_NEGATIVE, value=parts)
        return (float(skill), a_term, float(b_term), float(c_term))

    @MetricRegistry.register(
        "Peak Timing Error", "PeakTiming", "Mean time offset between observed peaks and the highest prediction near each (Kratzert et al. 2021)",
        best=(0.0, 0.0),
        trailing_count=True,
        overall_first=False,
    )
    def peak_timing(self, window: int = 3, distance: int = 100,
                    prominence: Optional[float] = None) -> Tuple[float, float, int]:
        """Peak Timing Error (PeakTiming).

        Finds the peaks of the observations, then measures how many time steps the highest prediction near each peak is away from it. The data must be in time order. The score exists only at observed peaks, so it says nothing about timing elsewhere in the series.

        Formula: peaks are the observed peaks from scipy.signal.find_peaks(obs, distance=distance, prominence=prominence), with prominence = std(obs) (population standard deviation) when it is None. Peaks closer than window steps to either end are dropped. For each remaining peak at index i, the predicted peak is index i when pred[i] is larger than both of its neighbours, and otherwise the index of the highest prediction in pred[i - window : i + window + 1] (the first one when values tie). The offset is the predicted peak index minus i.
        Returns: the tuple (mean |offset|, mean offset, number of peaks used). A positive mean offset means the predictions are late. The signed mean is added by this library; Kratzert et al. report only the mean absolute offset. An offset cannot exceed window in size, so a prediction peak outside the window is counted at the window edge.
        Defaults: window 3 and distance 100 come from daily streamflow (a window of 3 days, peaks at least 100 days apart). Adapt them to the time step of the data. Units: time steps.
        NeuralHydrology (BSD-3-Clause), neuralhydrology/evaluation/metrics.py, function mean_peak_timing, is the reference implementation. This method follows its rule for the predicted peak. The paper text takes the highest prediction in the window, which differs only when the predictions have a local maximum at the observed peak and a higher value elsewhere in the window. This method does not copy the date-based gap check of NeuralHydrology.
        Range: mean |offset| in [0, window], mean offset in [-window, window], count an integer >= 1 when defined (0 when undefined). Best value: (0, 0), with the count of peaks used as third entry. Units: time steps.
        Points with NaN or infinite values are removed first, which can make distant points neighbors. A warning reports the removal.
        Undefined (NaN with a warning, count 0) when: no observed peak passes the filters, for example the series is shorter than 2 * window + 1 points, the observations are constant, or the peaks are too close to the ends. Exact agreement returns (0, 0, number of peaks).

        Args:
            window: Half width in time steps of the search window, an integer >= 1 (default 3). NumPy integers are accepted. Other values raise ValueError.
            distance: Smallest distance in time steps between two kept observed peaks, an integer >= 1 (default 100). NumPy integers are accepted. Other values raise ValueError.
            prominence: Smallest prominence of an observed peak, a finite number >= 0, or None (default) for the standard deviation of the observations. Other values raise ValueError.

        References:
            Kratzert, Klotz, Hochreiter and Nearing (2021). A note on leveraging synergy in multiple meteorological data sets with deep learning for rainfall-runoff modeling. Hydrology and Earth System Sciences 25:2685-2703, Appendix B. https://doi.org/10.5194/hess-25-2685-2021
            NeuralHydrology (BSD-3-Clause). neuralhydrology/evaluation/metrics.py, mean_peak_timing. https://github.com/neuralhydrology/neuralhydrology
        """
        for value, name in ((window, "window"), (distance, "distance")):
            _reject_complex(value, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise _ArgumentError(f"{name} must be an integer >= 1")
        window, distance = int(window), int(distance)
        if prominence is not None:
            _reject_complex(prominence, "prominence")
            message = "prominence must be None or a finite number >= 0"
            if isinstance(prominence, (bool, np.bool_)) \
                    or not isinstance(prominence, (numbers.Real, decimal.Decimal)):
                raise _ArgumentError(message)
            try:
                prominence = float(prominence)
            except (TypeError, ValueError, OverflowError):
                raise _ArgumentError(message) from None
            if not np.isfinite(prominence) or prominence < 0:
                raise _ArgumentError(message)
        if self._n_dropped:
            warnings.warn(
                f"PeakTiming skipped {_points(self._n_dropped)} with NaN or infinite values."
                + self._gap_sentence(),
                MetricWarning,
                stacklevel=2,
            )
        nothing = (np.nan, np.nan, 0)
        obs, pred = self.observations, self.predictions
        if self.N < 2 * window + 1:
            raise _Undefined(f"the series has fewer than {2 * window + 1} points", value=nothing)
        if np.all(obs == obs[0]):
            raise _Undefined("the observations are constant, so they have no peaks", value=nothing)
        threshold = float(np.std(obs)) if prominence is None else prominence
        if not np.isfinite(threshold):
            raise _Undefined("the observation spread is too large to store", value=nothing)
        from scipy.signal import find_peaks
        peaks, _ = find_peaks(obs, distance=distance, prominence=threshold)
        offsets = []
        for i in peaks:
            if i - window < 0 or i + window >= self.N:
                continue
            if pred[i] > pred[i - 1] and pred[i] > pred[i + 1]:
                offsets.append(0)
            else:
                offsets.append(int(np.argmax(pred[i - window:i + window + 1])) - window)
        if not offsets:
            raise _Undefined("no observed peak passes the filters", value=nothing)
        offsets = np.asarray(offsets, dtype=float)
        return (float(np.mean(np.abs(offsets))), float(np.mean(offsets)), len(offsets))

    def _spatial_inputs(self, abbr: str, need_means: bool, own_scale: bool = False):
        """Return (pred, obs, pred mean, obs mean, pred std, obs std) of the data divided by the common scale.

        MSPAEF does not change when both series are multiplied by the same positive constant, so it divides both by the common scale. SPAEF and Esp (own_scale=True) do not change when each series is multiplied by its own positive constant, so each is divided by its own largest absolute value. The division only protects against overflow and underflow. Raises _Undefined (all-NaN tuple) when a series is constant, a mean needed for a coefficient of variation is 0, or there are fewer than 2 points.
        """
        nothing = (np.nan,) * len(_spec(abbr).best)
        raw_pred, raw_obs = self.predictions, self.observations
        if self.N < 2:
            raise _Undefined("there are fewer than 2 points", value=nothing)
        if np.all(raw_obs == raw_obs[0]):
            raise _Undefined("the observations are constant, so their standard deviation is 0", value=nothing)
        if np.all(raw_pred == raw_pred[0]):
            raise _Undefined("the predictions are constant, so their standard deviation is 0", value=nothing)
        if own_scale:
            pred = raw_pred / np.max(np.abs(raw_pred))
            obs = raw_obs / np.max(np.abs(raw_obs))
        else:
            scale = self._common_scale
            pred, obs = raw_pred / scale, raw_obs / scale
        mean_pred, mean_obs = float(_mean(pred)), float(_mean(obs))
        std_pred, std_obs = float(_std(pred, mean_pred)), float(_std(obs, mean_obs))
        if std_obs == 0 or std_pred == 0:
            raise _Undefined("the spread of a series is too small to measure next to its largest value", value=nothing)
        if need_means and _sum_is_zero(obs):
            raise _Undefined("the observation mean is 0, so the coefficient of variation is undefined", value=nothing)
        if need_means and _sum_is_zero(pred):
            raise _Undefined("the prediction mean is 0, so the coefficient of variation is undefined", value=nothing)
        return pred, obs, mean_pred, mean_obs, std_pred, std_obs

    @staticmethod
    def _cv_ratio(mean_pred, mean_obs, std_pred, std_obs) -> float:
        """Coefficient of variation of the predictions over that of the observations."""
        return (std_pred / mean_pred) / (std_obs / mean_obs)

    @MetricRegistry.register(
        "Modified Spatial Efficiency", "MSPAEF", "Modified Spatial Efficiency (Karpasitis et al. 2026)",
        best=(1.0, 1.0, 0.0, 0.0, 0.0),
        overall_first=True,
    )
    def modified_spatial_efficiency(self) -> Tuple[float, float, float, float, float]:
        """Modified Spatial Efficiency (MSPAEF).

        A single score for how well a predicted map matches an observed map. It combines correlation, root mean square error, mean bias and a standard deviation ratio, with the errors scaled by the interquartile range (IQR) of the observations. Designed for spatial maps (grid cells), but it works on any paired 1-D data. Pass a map flattened to 1-D. There is no area weighting.

        Formula: 1 - sqrt((r - 1)^2 + NRMSE^2 + G^2 + D^2) / sqrt(4), with r the Pearson correlation, NRMSE = sqrt(mean((pred - obs)^2)) / IQR_obs, G = |mean(pred) - mean(obs)| / IQR_obs, D = sqrt((s^2 - 1)^2 + (1 / s^2 - 1)^2), s = std(pred) / std(obs) (population standard deviation, ddof 0). IQR_obs is the 75th minus the 25th percentile of the observations (numpy.percentile, linear interpolation).
        Returns: the tuple (MSPAEF, r, NRMSE, G, D).
        Range: score (-inf, 1]. Best value: 1 for the score, (1, 1, 0, 0, 0) for the tuple. Units: none.
        D is the same for s and 1 / s, so it does not say which series has the larger spread.
        Undefined (NaN with a warning) when: there are fewer than 2 points, the observation IQR is 0, or either series is constant.
        The paper (Appendix A3) writes the same quantity as a distance from 0 (best value 0). This library uses the 1-minus form of Eq. 7, so 1 is best. The authors' code (Zenodo 10.5281/zenodo.15094921, CC BY 4.0, Metric_counterexample.py) divides the observations by predictions for the standard deviation ratio, which gives the same D.

        References:
            Karpasitis, Hadjinicolaou and Zittis (2026). Geoscientific Model Development 19:345-367, Eq. 7-9. https://doi.org/10.5194/gmd-19-345-2026
            Authors' code (CC BY 4.0): Metric_counterexample.py in https://doi.org/10.5281/zenodo.15094921
        """
        nothing = (np.nan,) * 5
        pred, obs, mean_pred, mean_obs, std_pred, std_obs = self._spatial_inputs("MSPAEF", need_means=False)
        q75, q25 = np.percentile(obs, [75, 25])
        iqr = float(q75 - q25)
        if iqr == 0:
            raise _Undefined("the interquartile range of the observations is 0", value=nothing)
        r = float(np.corrcoef(pred, obs)[0, 1])
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            nrmse = float(np.sqrt(np.mean((pred - obs) ** 2))) / iqr
            g = abs(mean_pred - mean_obs) / iqr
            s2 = (np.float64(std_pred) / std_obs) ** 2
            d = float(np.hypot(s2 - 1, 1 / s2 - 1))
            total = np.hypot(np.hypot(r - 1, nrmse), np.hypot(g, d))
            score = 1 - total / np.sqrt(4)
        if not np.all(np.isfinite([score, nrmse, g, d])):
            raise _Undefined(_SPATIAL_TOO_EXTREME, value=(np.nan, r, nrmse, g, d))
        return float(score), r, nrmse, float(g), d

    @MetricRegistry.register(
        "Spatial Efficiency", "SPAEF", "Spatial Efficiency (Demirel et al. 2018)",
        best=(1.0, 1.0, 1.0, 1.0),
        overall_first=True,
        ratio=frozenset([2]),
    )
    def spatial_efficiency(self, n_bins: Optional[int] = None) -> Tuple[float, float, float, float]:
        """Spatial Efficiency (SPAEF).

        A single score for how well a predicted map matches an observed map. It combines correlation, the ratio of coefficients of variation, and the overlap of the histograms of the standardized values. Designed for spatial maps (grid cells), but it works on any paired 1-D data. Pass a map flattened to 1-D. There is no area weighting.

        Formula: 1 - sqrt((a - 1)^2 + (b - 1)^2 + (g - 1)^2), with a the Pearson correlation, b = (std(pred) / mean(pred)) / (std(obs) / mean(obs)), g = sum(min(K, L)) / sum(K), where K and L are the histogram counts of the z-scores of the observations and of the predictions. z = (x - mean(x)) / std(x), population standard deviation (ddof 0).
        Returns: the tuple (SPAEF, a, b, g).
        Range: score (-inf, 1]. Best value: 1 for the score, (1, 1, 1, 1) for the tuple. Units: none.
        Bins: both histograms use the same n_bins equal-width bins spanning the minimum to the maximum of both z-score sets together (the papers say "n common bins"). The authors' Python reference code bins each map over its own range; this method does not copy that. The code of Karpasitis et al. (2026) uses fixed z-score bin edges from -4 to 4 in steps of 0.1, which differs from both this default and the cuneyd code. n_bins None means int(round(sqrt(N))), as in the authors' reference code, and at least 1. The value depends on n_bins, so compare SPAEF values only when they use the same n_bins.
        Undefined (NaN with a warning) when: there are fewer than 2 points, either mean is 0, or either series is constant.
        The score is not unchanged by adding a constant to the predictions, because the coefficient of variation uses the mean. Multiplying either series, or both, by a positive constant does not change the result, up to rounding. Precision falls when a series' spread is tiny next to its largest value (about 1e-12 of it or less), because digits are lost when the series is divided by its largest value. The coefficient of variation term uses the signed means, as in the papers. For anomaly fields, fields whose mean is near 0, or fields where the predictions and observations have means of opposite sign, that term becomes unstable or negative (for example an observation mean of 5 and a prediction mean of -5 give a negative ratio). MSPAEF has no such term.

        Args:
            n_bins: Number of histogram bins, an integer >= 1, or None (default) for int(round(sqrt(N))). NumPy integers are accepted. Other values raise ValueError.

        References:
            Demirel, Mai, Mendiguren, Koch, Samaniego and Stisen (2018). Combining satellite data and appropriate objective functions for improved spatial pattern performance of a distributed hydrologic model. Hydrology and Earth System Sciences 22:1299-1315, Sect. 4.1, Eq. 7. https://doi.org/10.5194/hess-22-1299-2018
            Koch, Demirel and Stisen (2018). The SPAtial EFficiency metric (SPAEF): multiple-component evaluation of spatial patterns for optimization of hydrological models. Geoscientific Model Development 11:1873-1886. https://doi.org/10.5194/gmd-11-1873-2018
            Authors' code (MIT): https://github.com/cuneyd/spaef
        """
        if n_bins is not None:
            _reject_complex(n_bins, "n_bins")
            if isinstance(n_bins, (bool, np.bool_)) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
                raise _ArgumentError("n_bins must be None or an integer >= 1")
            n_bins = int(n_bins)
        pred, obs, mean_pred, mean_obs, std_pred, std_obs = self._spatial_inputs("SPAEF", need_means=True, own_scale=True)
        if n_bins is None:
            n_bins = max(1, int(round(np.sqrt(self.N))))
        a = float(np.corrcoef(pred, obs)[0, 1])
        b = float(self._cv_ratio(mean_pred, mean_obs, std_pred, std_obs))
        z_obs, z_pred = (obs - mean_obs) / std_obs, (pred - mean_pred) / std_pred
        edges = _bin_edges(np.concatenate((z_obs, z_pred)), n_bins)
        k, _ = np.histogram(z_obs, bins=edges)
        l, _ = np.histogram(z_pred, bins=edges)
        g = float(np.sum(np.minimum(k, l)) / np.sum(k))
        score = 1 - np.hypot(np.hypot(a - 1, b - 1), g - 1)
        if not np.all(np.isfinite([score, b])):
            raise _Undefined(_SPATIAL_TOO_EXTREME, value=(np.nan, a, b, g))
        return float(score), a, b, g

    @MetricRegistry.register(
        "Spatial Pattern Efficiency", "Esp", "Spatial Pattern Efficiency (Dembélé et al. 2020)",
        best=(1.0, 1.0, 1.0, 1.0),
        overall_first=True,
        ratio=frozenset([2]),
    )
    def spatial_pattern_efficiency(self) -> Tuple[float, float, float, float]:
        """Spatial Pattern Efficiency (Esp).

        A single score for how well a predicted map matches an observed map. It combines rank correlation, the ratio of coefficients of variation, and the root mean square difference of the standardized values. Designed for spatial maps (grid cells), but it works on any paired 1-D data. Pass a map flattened to 1-D. There is no area weighting.

        Formula: 1 - sqrt((rs - 1)^2 + (g - 1)^2 + (a - 1)^2), with rs the Spearman rank correlation, g = (std(pred) / mean(pred)) / (std(obs) / mean(obs)), a = 1 - sqrt(mean((zP - zO)^2)), z = (x - mean(x)) / std(x), population standard deviation (ddof 0).
        Returns: the tuple (Esp, rs, g, a).
        Range: score (-inf, 1]. Best value: 1 for the score, (1, 1, 1, 1) for the tuple. Units: none.
        Ties: the paper does not say how ties are ranked. This method uses scipy.stats.spearmanr, which gives tied values their average rank.
        Undefined (NaN with a warning) when: there are fewer than 2 points, either mean is 0, or either series is constant.
        The score is not unchanged by adding a constant to the predictions, because the coefficient of variation uses the mean. Multiplying either series, or both, by a positive constant does not change the result, up to rounding. Precision falls when a series' spread is tiny next to its largest value (about 1e-12 of it or less), because digits are lost when the series is divided by its largest value. The coefficient of variation term uses the signed means, as in the papers. For anomaly fields, fields whose mean is near 0, or fields where the predictions and observations have means of opposite sign, that term becomes unstable or negative (for example an observation mean of 5 and a prediction mean of -5 give a negative ratio). MSPAEF has no such term.

        References:
            Dembélé, Hrachowitz, Savenije, Mariéthoz and Schaefli (2020). Improving the predictive skill of a distributed hydrological model by calibration on spatial patterns with multiple satellite data sets. Water Resources Research 56(1):e2019WR026085, Eq. 4-7. https://doi.org/10.1029/2019WR026085
        """
        pred, obs, mean_pred, mean_obs, std_pred, std_obs = self._spatial_inputs("Esp", need_means=True, own_scale=True)
        from scipy.stats import spearmanr
        rs = float(spearmanr(self.predictions, self.observations)[0])
        g = float(self._cv_ratio(mean_pred, mean_obs, std_pred, std_obs))
        z_obs, z_pred = (obs - mean_obs) / std_obs, (pred - mean_pred) / std_pred
        a = float(1 - np.sqrt(np.mean((z_pred - z_obs) ** 2)))
        score = 1 - np.hypot(np.hypot(rs - 1, g - 1), a - 1)
        if not np.all(np.isfinite([score, g])):
            raise _Undefined(_SPATIAL_TOO_EXTREME, value=(np.nan, rs, g, a))
        return float(score), rs, g, a

    @MetricRegistry.register(
        "Wasserstein Spatial Efficiency", "WASPAEF", "Wasserstein Spatial Efficiency (Gomez et al. 2024)",
        best=(0.0, 1.0, 1.0, 0.0),
        overall_first=True,
        ratio=frozenset([2]),
    )
    def wasserstein_spatial_efficiency(self) -> Tuple[float, float, float, float]:
        """Wasserstein Spatial Efficiency (WASPAEF).

        A single distance for how well a predicted map matches an observed map. It combines the Pearson correlation, the ratio of standard deviations and a Wasserstein distance between the two sets of values after each is centred and scaled to standard deviation 1, plus the gap between the means. Designed for spatial maps (grid cells), but it works on any paired 1-D data. Pass a map flattened to 1-D. There is no area weighting. Karpasitis, Hadjinicolaou and Zittis (2026) call this score WSPAEF.

        Formula: sqrt((r - 1)^2 + (c - 1)^2 + phi^2), with r the Pearson correlation, c = std(pred) / std(obs) (model over reference), and phi = sqrt(mean((sort(zp) + g - sort(zo))^2)) = sqrt(g^2 + mean((sort(zp) - sort(zo))^2)), zo = (obs - mean(obs)) / std(obs), zp = (pred - mean(pred)) / std(pred), g = (mean(pred) - mean(obs)) / std(obs). Population standard deviation (ddof 0).
        Returns: the tuple (WASPAEF, r, c, phi).
        Range: score [0, inf). Best value: 0 for the score, (0, 1, 1, 0) for the tuple. Lower is better, unlike MSPAEF, SPAEF and Esp. Units: none.
        Library readings of the paper: Gomez et al. (2024), Sect. 2.1.3-2.1.4, print phi as the Wasserstein distance of order 2, (sum |x_i - y_i|^2)^(1/2), "applied over the scaled vectors with variance equal to 1", and define the distance generally as the infimum of (E|X - Y|^p)^(1/p). This library reads that as follows. (1) Each series is sorted before pairing, because the distance between two empirical distributions pairs order statistics; the paper says the distance does not consider the position of the values. (2) The sum is averaged (the 1/n of the expectation form), so the score does not grow with the number of grid cells; the printed sum omits 1/n. (3) Each series is centred and scaled to standard deviation 1, and the mean gap enters phi in units of the observation standard deviation, so the score stays unit-free. This reproduces Gomez et al. Fig. 4 (see docs/spatial-behaviour.md); the paper's text does not state the centring.
        Karpasitis et al. (2026) differ in three ways: their text computes phi on the original (unscaled) values, and their code uses 1 - 1/std_ratio (the ratio inverted) and a scipy order-1 Wasserstein distance between 100-bin histograms of the raw values.
        Undefined (NaN with a warning) when: there are fewer than 2 points, or either series is constant.
        r does not change when either series is multiplied by a positive constant or shifted by a constant. phi does not change when the same constant is added to both series or when both are multiplied by the same positive constant; it does change when only one series is shifted or rescaled, because the mean gap then changes. c does not change when both series are multiplied by the same factor or when a constant is added to either series, up to rounding. Precision falls when a series' spread is tiny next to its largest value (about 1e-12 of it or less), because digits are lost when the series is divided by its largest value.

        References:
            Gomez, Barboza, Hidalgo and Alfaro (2024). Comparison of indicators to evaluate the performance of climate models. International Journal of Climatology 44(13):4907-4924, Sect. 2.1.3-2.1.4. https://doi.org/10.1002/joc.8619
            Karpasitis, Hadjinicolaou and Zittis (2026). Geoscientific Model Development 19:345-367. https://doi.org/10.5194/gmd-19-345-2026
        """
        pred, obs, mean_pred, mean_obs, std_pred, std_obs = self._spatial_inputs("WASPAEF", need_means=False, own_scale=True)
        max_pred = np.float64(np.max(np.abs(self.predictions)))
        max_obs = np.float64(np.max(np.abs(self.observations)))
        r = float(np.corrcoef(pred, obs)[0, 1])
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            # c = (std_pred * max_pred) / (std_obs * max_obs), kept in mantissa and exponent so
            # that no intermediate product overflows when c itself can be stored.
            (m1, e1), (m2, e2) = np.frexp(std_pred), np.frexp(std_obs)
            (m3, e3), (m4, e4) = np.frexp(max_pred), np.frexp(max_obs)
            c = float(np.ldexp((m1 / m2) * (m3 / m4), int(e1) - int(e2) + int(e3) - int(e4)))
            # pred and obs were divided by their own largest absolute values, so the mean gap is
            # rebuilt on the raw scale: (mean_pred * max_pred - mean_obs * max_obs) / (std_obs * max_obs).
            # The z-scores do not depend on the division.
            z_obs, z_pred = np.sort((obs - mean_obs) / std_obs), np.sort((pred - mean_pred) / std_pred)
            ratio = np.ldexp(m3 / m4, int(e3) - int(e4))  # max_pred / max_obs
            g = float((mean_pred * ratio - mean_obs) / std_obs) if mean_pred != 0 else float(-mean_obs / std_obs)
            # sqrt(mean((z_pred + g - z_obs)^2)) = hypot(g, rms(z_pred - z_obs)), because each sorted z has mean 0.
            phi = float(np.hypot(g, np.sqrt(np.mean((z_pred - z_obs) ** 2))))
            score = float(np.hypot(np.hypot(r - 1, c - 1), phi))
        if not np.all(np.isfinite([score, c, phi])):
            raise _Undefined(_SPATIAL_TOO_EXTREME, value=(np.nan, r, c, phi))
        return score, r, c, phi

    def _array_at_kept(self, values: np.ndarray, name: str) -> np.ndarray:
        """Float array (a scalar is broadcast) aligned with the kept points, after non-finite pairs were dropped."""
        if values.ndim == 0:
            values = np.full(self._keep_mask.size, float(values))
        elif values.shape == self._input_shape or (values.ndim == 1 and values.size == self._keep_mask.size):
            values = values.ravel()
        else:
            raise _ArgumentError(
                f"{name} has shape {values.shape}, but the inputs have shape {self._input_shape} "
                f"({self._keep_mask.size} values). Pass a number, an array of that shape, or a 1-D array "
                f"with {self._keep_mask.size} values."
            )
        return _cut_by_mask(values, self._keep_mask)

    def _climatology_at_kept(self, climatology) -> np.ndarray:
        """Climatology as a float array aligned with the kept points (after non-finite pairs were dropped)."""
        _reject_complex(climatology, "climatology")
        try:
            clim = np.asarray(climatology, dtype=float)
        except (TypeError, ValueError):
            raise _ArgumentError("climatology must be None, a number or an array of numbers.") from None
        clim = self._array_at_kept(clim, "climatology")
        if not np.all(np.isfinite(clim)):
            raise _ArgumentError("climatology is not finite at some points that have a finite prediction and observation.")
        return clim

    def _weights_at_kept(self, weights) -> np.ndarray:
        """INE weights aligned with the kept points, divided by their maximum and normalised to sum 1."""
        message = "weights must be an array of finite, non-negative real numbers"
        try:
            raw = np.asarray(weights)
        except (TypeError, ValueError):
            raise _ArgumentError(message + ".") from None
        if raw.ndim == 0:
            raise _ArgumentError("weights is a single number. A constant weight is the same as weights=None, pass None.")
        if raw.dtype.kind not in "iuf":
            raise _ArgumentError(message + f"; {raw.dtype} values are not accepted.")
        w = self._array_at_kept(raw.astype(float), "weights")
        if not np.all(np.isfinite(w)) or np.any(w < 0):
            raise _ArgumentError(message + " at every point that has a finite prediction and observation.")
        top = w.max() if w.size else 0.0
        if not top > 0:
            raise _ArgumentError("weights sum to 0 at the kept points.")
        w = w / top
        return w / w.sum()

    @MetricRegistry.register(
        "Information and Noise Error", "INE", "Information error and noise error (Bonavita and Geer 2026)",
        best=(0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
        overall_first=True,
        ratio=frozenset([5]),
        per_point=("climatology", "weights"),
    )
    def information_noise(self, climatology=None, subtract_mean: bool = True, weights=None) -> Tuple[float, float, float, float, float, float]:
        """Information and noise decomposition of the forecast error (INE).

        Splits the error of a forecast into the part along the observed anomaly (information error, IE) and the part at right angles to it (noise error, NE). An anomaly is the departure from a climatology. IE grows when the forecast anomaly is too small or too large. NE grows with forecast variability that is unrelated to the observed anomaly. This is the Bonavita and Geer (2026) convention. Their forecast information (FI) is the signed square root of the FI of Feng et al. (2024). Their NE differs from the forecast noise FN of Feng et al., which is FN = r.r / a_t^2. Optional point weights give the area-weighted form of the paper.

        Formula: let x_f = pred, x_t = obs and x_c = climatology (0 when None). Then d_f = x_f - x_c and d_t = x_t - x_c, each minus its own mean when subtract_mean=True. SDAF = sqrt(mean(d_f^2)), SDAV = sqrt(mean(d_t^2)), p = mean(d_f * d_t), ACC = p / (SDAF * SDAV) and FI = p / SDAV^2 = ACC * SDAF / SDAV. IE = |1 - FI| * SDAV and NE = sqrt(mean((d_f - FI * d_t)^2)). The total is STDE = sqrt(mean((e - mean(e))^2)) with e = pred - obs, or the RMSE = sqrt(mean(e^2)) when subtract_mean=False. All means have equal weights 1/n and no Bessel correction. With weights, every mean is sum(w_i x_i) with w_i normalised to sum 1 (Eq. A1-A12), including the means removed when subtract_mean=True. The total is then sqrt(sum w_i (e_i - m)^2), with m = sum(w_i e_i), or sqrt(sum w_i e_i^2). The paper's Eq. A36 prints the STDE without the square inside the sum; the squared form keeps total^2 = IE^2 + NE^2.
        Identity: total^2 = IE^2 + NE^2. NE comes from the rejection vector d_f - FI * d_t, not from this identity.
        Returns: the tuple (total, IE, NE, FI, ACC, SDAF / SDAV). With subtract_mean=False, ACC is the uncentred cosine (RACC in the paper) and the total is the RMSE.
        Range: total, IE and NE [0, inf). ACC [-1, 1]. FI is any real number: it is negative when ACC is negative and above 1 when the forecast anomaly is too large and well aligned. SDAF / SDAV [0, inf). Best value: (0, 0, 0, 1, 1, 1). Units: total, IE and NE have the units of the data. FI, ACC and the ratio have none.
        Arguments: climatology is None, a number, or an array. The array has the shape of the inputs or the same number of values flattened. It is given for the original inputs, before non-finite pairs are dropped, and must be finite at every kept point. subtract_mean=True (default) removes the mean of each anomaly, as in Appendix A of the paper (ECMWF practice). subtract_mean=False needs a climatology and raises ValueError without one, because uncentred values depend on the zero point of the unit. weights is None (equal weights) or an array of finite, non-negative real numbers with the shape of the inputs or the same number of values flattened. It is given for the original inputs and cut to the kept pairs. A single number, a boolean, complex or string array, a wrong size, a NaN, infinity or negative value at a kept point, and weights that sum to 0 at the kept points raise ValueError.
        Weights: area weights such as cos(latitude) per grid point are the case of the paper. Only the ratios matter, because the weights are scaled to sum 1. FI is then the weighted least-squares slope. A point with weight 0 does not count. Flattening a 2-D field gives one pooled score, not the paper's average of per-forecast scores (Eq. A13-A18). These weights belong to INE per point and are unrelated to rank(weights=...), which weights metrics.
        With equal weights, climatology=None (or a constant climatology) and subtract_mean=True, FI equals the slope of the least-squares fit of pred on obs. IE^2 equals the 'amplitude' part of error_sources. NE^2 equals its 'nonlinearity' plus 'random' parts at lag 0 (error_metrics/diagnose.py). This equivalence holds only for equal weights.
        Adding the same constant to pred, obs and climatology leaves the six values unchanged. Multiplying all three by a positive factor multiplies total, IE and NE by it and leaves FI, ACC and the ratio unchanged.
        Undefined (NaN with a warning) when the observed anomaly is 0 or negligible. Negligible means SDAV is at or below 1e-12 times max(1, C), where the data are divided by their largest absolute value and C is the largest absolute climatology on that scale (after its mean is removed when subtract_mean=True). ACC alone is NaN when SDAF is at or below the same bound.

        References:
            Bonavita and Geer (2026). Forecast verification using information and noise. Quarterly Journal of the Royal Meteorological Society 152:e70109, Eq. 1-15 and Appendix A (A1-A12 for the weights). https://doi.org/10.1002/qj.70109
            Feng, Toth, Zhang and Pena (2024). Ensemble forecasting: a foray of dynamics into the realm of statistics. Quarterly Journal of the Royal Meteorological Society 150(762):2537-2560. Bonavita and Geer revise its forecast information and forecast noise scores. https://doi.org/10.1002/qj.4745
        """
        if not isinstance(subtract_mean, (bool, np.bool_)):
            raise _ArgumentError("subtract_mean must be True or False.")
        if climatology is None:
            if not subtract_mean:
                raise _ArgumentError(
                    "INE with subtract_mean=False needs a climatology: uncentred values depend on the zero point of the unit."
                )
            clim = 0.0
        else:
            clim = self._climatology_at_kept(climatology)
        if weights is None:
            mean = _mean
        else:
            w = self._weights_at_kept(weights)

            def mean(x):
                return x[0] if x.min() == x.max() else float(np.sum(w * x))
        scale = self._common_scale or 1.0
        pred = self.predictions / scale
        obs = self.observations / scale
        clim = np.broadcast_to(np.asarray(clim, dtype=float), pred.shape) / scale
        if subtract_mean:
            # Centre each series before taking differences. This equals removing the mean of each
            # anomaly, and it avoids losing digits when the climatology is far from the data.
            pred = pred - mean(pred)
            obs = obs - mean(obs)
            clim = clim - mean(clim)
        d_f, d_t, err = pred - clim, obs - clim, pred - obs
        var_f = mean(d_f ** 2)
        var_t = mean(d_t ** 2)
        # After rescaling, pred and obs are at most 1 in size. An anomaly spread at or below 1e-12 of
        # max(1, largest |climatology| after the same centring and rescaling) is rounding noise, and
        # dividing by it gives a meaningless FI. Data scaled by 1e-6 or 1e-12 is unaffected, because
        # the rescaling removes the data's unit.
        clim_max = np.abs(clim) if weights is None else np.abs(clim)[w > 0]
        floor = 1e-12 * max(1.0, float(np.max(clim_max)))
        sd_f, sd_t = np.sqrt(var_f), np.sqrt(var_t)
        if sd_t <= floor:
            raise _Undefined("the observed anomaly is 0 or below the rounding bound")
        p = mean(d_f * d_t)
        fi = p / var_t + 0.0
        total = np.sqrt(mean(err ** 2))
        ie = abs(1 - fi) * sd_t
        ne = np.sqrt(mean((d_f - fi * d_t) ** 2))
        ratio = sd_f / sd_t
        if sd_f <= floor:
            raise _Undefined("the forecast anomaly is 0 or below the rounding bound",
                             value=(total * scale, ie * scale, ne * scale, fi, np.nan, ratio))
        acc = min(1.0, max(-1.0, p / (sd_f * sd_t)))
        return total * scale, ie * scale, ne * scale, fi, acc, ratio

    @staticmethod
    def _pinball_alpha(alpha) -> float:
        """Validate the quantile level of the pinball loss."""
        message = "alpha must be a finite real number strictly between 0 and 1"
        if alpha is None:
            raise _ArgumentError(message + "; None is not accepted.")
        _reject_complex(alpha, "alpha")
        if isinstance(alpha, (bool, np.bool_)) \
                or not isinstance(alpha, (numbers.Real, decimal.Decimal)):
            raise _ArgumentError(message)
        try:
            value = float(alpha)
        except (TypeError, ValueError, OverflowError):
            raise _ArgumentError(message) from None
        if not np.isfinite(value) or not 0.0 < value < 1.0:
            raise _ArgumentError(message)
        return value

    @staticmethod
    def _event_arguments(threshold, inclusive) -> Tuple[float, bool]:
        """Validate the threshold and inclusive arguments of the event scores."""
        message = "threshold must be a finite real number in the units of the data"
        if threshold is None:
            raise _ArgumentError(message + "; None is not accepted.")
        _reject_complex(threshold, "threshold")
        if isinstance(threshold, (bool, np.bool_)) \
                or not isinstance(threshold, (numbers.Real, decimal.Decimal)):
            raise _ArgumentError(message)
        try:
            value = float(threshold)
        except (TypeError, ValueError, OverflowError):
            raise _ArgumentError(message) from None
        if not np.isfinite(value):
            raise _ArgumentError(message)
        if not isinstance(inclusive, (bool, np.bool_)):
            raise _ArgumentError("inclusive must be True or False.")
        return value, bool(inclusive)

    def contingency_table(self, threshold, inclusive: bool = True) -> Tuple[int, int, int, int]:
        """2x2 contingency table of events. Not a registered metric.

        An event is a value >= threshold (inclusive=True) or > threshold (inclusive=False). The rule applies to the observations and to the predictions, after pairs with a NaN or an infinity were dropped.
        Returns: the tuple (a, b, c, d) of ints. a = hits (event in both), b = false alarms (event in the predictions only), c = misses (event in the observations only), d = correct negatives (event in neither). Their sum is the number of kept pairs.
        Arguments: threshold is a finite real number in the units of the data. None, bool, complex, non-finite values and other types raise ValueError. inclusive must be True or False.
        """
        value, inclusive = self._event_arguments(threshold, inclusive)
        if inclusive:
            obs_event, pred_event = self.observations >= value, self.predictions >= value
        else:
            obs_event, pred_event = self.observations > value, self.predictions > value
        a = int(np.count_nonzero(obs_event & pred_event))
        b = int(np.count_nonzero(~obs_event & pred_event))
        c = int(np.count_nonzero(obs_event & ~pred_event))
        d = int(np.count_nonzero(~obs_event & ~pred_event))
        return a, b, c, d

    @MetricRegistry.register(
        "Event Scores", "EventScores", "Binary event scores from a 2x2 contingency table (FBI, POD, FAR, POFD, CSI, ETS, HSS, PSS, SEDI)",
        best=(1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        requires=('threshold',),
        overall_first=False,
    )
    def event_scores(self, threshold=None, inclusive: bool = True) -> Tuple[float, float, float, float, float, float, float, float, float]:
        """Binary event scores (EventScores).

        Turns each pair into an event or a non-event and scores the 2x2 table of hits, false alarms, misses and correct negatives. An event is a value >= threshold (inclusive=True) or > threshold (inclusive=False). The rule applies to the observations and to the predictions, after pairs with a NaN or an infinity were dropped.

        Counts: a = hits (event in both), b = false alarms (event in the predictions only), c = misses (event in the observations only), d = correct negatives (event in neither), T = a + b + c + d. H = a / (a + c) is the hit rate and F = b / (b + d) is the false alarm rate.
        Formula: FBI = (a + b) / (a + c). POD = H. FAR = b / (a + b). POFD = F. CSI = a / (a + b + c). ETS = (a - a_r) / (a + b + c - a_r) with a_r = (a + b)(a + c) / T. HSS = 2(ad - bc) / [(a + c)(c + d) + (a + b)(b + d)]. PSS = H - F. SEDI = [ln F - ln H - ln(1 - F) + ln(1 - H)] / [ln F + ln H + ln(1 - F) + ln(1 - H)].
        Returns: the tuple (FBI, POD, FAR, POFD, CSI, ETS, HSS, PSS, SEDI). Best value: (1, 1, 0, 0, 1, 1, 1, 1, 1). Units: none.
        Range: FBI [0, inf), where 1 means as many predicted events as observed ones. POD, FAR, POFD and CSI [0, 1]. ETS [-1/3, 1]. HSS, PSS and SEDI [-1, 1], where 0 means no skill.
        Names: CSI is also called the threat score. ETS is also called the Gilbert skill score. PSS is also called the Hanssen-Kuipers discriminant and the true skill statistic. It is not the TSS of this library, which is the Taylor Skill Score. HSS equals Cohen's kappa for a 2x2 table. When both series hold only 0 and 1 and the threshold is in (0, 1], CSI equals FoM / 100.
        Undefined (NaN with a warning, only the affected parts): a + c = 0 (no observed event) gives NaN for FBI, POD, PSS and SEDI. b + d = 0 (every observation is an event) gives NaN for POFD, PSS and SEDI. a + b = 0 (no predicted event) gives NaN for FAR. a + b + c = 0 (no event in either series) gives NaN for CSI, ETS and HSS. A zero denominator of ETS or HSS gives NaN for that score; this happens when every pair is a hit or every pair is a correct negative. SEDI is also NaN when H or F is 0 or 1, because a logarithm of 0 appears. The other parts are returned.
        A perfect forecast (predictions equal to observations) returns the best tuple. A MetricWarning always accompanies it, because b = c = 0 makes F = 0 and H = 1 or leaves a ratio empty, so the formulas alone give NaN for SEDI.
        Arguments: threshold is required and is a finite real number in the units of the data. None, bool, complex, non-finite values and other types raise ValueError. inclusive must be True or False. all_metrics() skips EventScores unless params has an "EventScores" entry that supplies the threshold, for example params={"EventScores": {"threshold": 5}}. contingency_table(threshold, inclusive) returns the counts (a, b, c, d).

        References:
            Peirce (1884). The numerical measure of the success of predictions. Science ns-4(93):453-454 (PSS). https://doi.org/10.1126/science.ns-4.93.453.b
            Gilbert (1884). Finley's tornado predictions. American Meteorological Journal 1(5):166-172 (ETS and CSI). No DOI was found.
            Heidke (1926). Berechnung des Erfolges und der Guete der Windstaerkevorhersagen im Sturmwarnungsdienst. Geografiska Annaler 8(4):301-349 (HSS). https://doi.org/10.1080/20014422.1926.11881138
            Ferro and Stephenson (2011). Extremal dependence indices: improved verification measures for deterministic forecasts of rare binary events. Weather and Forecasting 26:699-713 (SEDI). https://doi.org/10.1175/WAF-D-10-05030.1
            Hogan and Mason (2012). Deterministic forecasts of binary events. In Jolliffe and Stephenson (eds), Forecast Verification: A Practitioner's Guide in Atmospheric Science, 2nd ed., Wiley (definitions). https://doi.org/10.1002/9781119960003.ch3
        """
        a, b, c, d = self.contingency_table(threshold, inclusive)
        total = a + b + c + d
        nan = float("nan")
        hit_rate = a / (a + c) if a + c else nan
        false_rate = b / (b + d) if b + d else nan
        fbi = (a + b) / (a + c) if a + c else nan
        far = b / (a + b) if a + b else nan
        csi = a / (a + b + c) if a + b + c else nan
        # a_r = (a + b)(a + c) / T. Multiplying by T keeps the zero test of the denominator exact.
        ets_den = (a + b + c) * total - (a + b) * (a + c)
        ets = (a * total - (a + b) * (a + c)) / ets_den if ets_den else nan
        hss_den = (a + c) * (c + d) + (a + b) * (b + d)
        hss = 2 * (a * d - b * c) / hss_den if hss_den else nan
        pss = hit_rate - false_rate
        if a and b and c and d:
            ln_f, ln_h = math.log(b / (b + d)), math.log(a / (a + c))
            ln_nf, ln_nh = math.log(d / (b + d)), math.log(c / (a + c))
            sedi = (ln_f - ln_h - ln_nf + ln_nh) / (ln_f + ln_h + ln_nf + ln_nh)
        else:
            sedi = nan
        value = (fbi, hit_rate, far, false_rate, csi, ets, hss, pss, sedi)
        if all(v == v for v in value):
            return value
        causes = []
        if a + c == 0:
            causes.append("the observations have no event (a + c = 0), so FBI, POD, PSS and SEDI have no hit rate")
        if b + d == 0:
            causes.append("every observation is an event (b + d = 0), so POFD, PSS and SEDI have no false alarm rate")
        if a + b == 0:
            causes.append("the predictions have no event (a + b = 0), so FAR has a zero denominator")
        if a + b + c == 0:
            causes.append("neither series has an event (a + b + c = 0), so CSI, ETS and HSS have a zero denominator")
        elif ets_den == 0:
            causes.append("every pair is a hit (b = c = d = 0), so ETS and HSS have a zero denominator")
        if a + c and b + d and not (a and b and c and d):
            causes.append("the hit rate or the false alarm rate is 0 or 1 (a, b, c or d is 0), so SEDI needs the logarithm of 0")
        raise _Undefined("some parts have a zero denominator or need a logarithm of 0. " + ". Also, ".join(
            c[0].upper() + c[1:] for c in causes), value=value)

    @MetricRegistry.register(
        "Pinball Loss", "PinballLoss", "Mean pinball (quantile) loss at quantile level alpha",
        best=0.0,
        requires=('alpha',),
    )
    def pinball_loss(self, alpha=None) -> float:
        """Mean pinball loss (PinballLoss).

        Weights an under-prediction by alpha and an over-prediction by 1 - alpha, then averages. It is the score of a forecast of the alpha-quantile.

        Formula: mean(alpha * max(o - p, 0) + (1 - alpha) * max(p - o, 0)), with o the observation and p the prediction. Under-prediction (p < o) costs alpha per unit and over-prediction (p > o) costs 1 - alpha per unit.
        Returns: one float. Best value: 0. Units: same as the data.
        Range: [0, inf).
        Arguments: alpha is required and is a finite real number strictly between 0 and 1. None, bool, complex, non-finite values, values at or outside 0 and 1, and other types raise ValueError. all_metrics() skips PinballLoss unless params has a "PinballLoss" entry that supplies alpha, for example params={"PinballLoss": {"alpha": 0.9}}.
        Names: also called quantile loss, check loss and tick loss.
        Notes: alpha = 0.5 gives MAE / 2. PinballLoss(alpha) + PinballLoss(1 - alpha) = MAE. Swapping predictions and observations gives PinballLoss(1 - alpha). The constant prediction that minimises it is an alpha-quantile of the observations.

        References:
            Koenker, R. and Bassett, G. (1978). Regression quantiles. Econometrica 46(1):33-50 (origin of the check loss). https://doi.org/10.2307/1913643
            Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. JASA 102(477):359-378, Sect. 6.1, Eq. (41), Theorem 6 (alpha in (0, 1)). https://doi.org/10.1198/016214506000001437
            Gneiting, T. (2011). Making and evaluating point forecasts. JASA 106(494):746-762, Theorem 9. https://doi.org/10.1198/jasa.2011.r10138
            Cross-check implementation: scikit-learn sklearn.metrics.mean_pinball_loss (BSD-3-Clause). https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_pinball_loss.html
        """
        level = self._pinball_alpha(alpha)
        diff = self.diff  # prediction - observation
        return _mean(np.where(diff < 0, -level * diff, (1.0 - level) * diff))

    def get_metrics(self, metric_names: List[str], round_factor: Optional[int] = None,
                    params: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Calculate specified metrics.

        Every argument is validated before any metric is computed. Data
        problems give NaN plus a MetricWarning. Argument errors raise.

        Args:
            metric_names: List of metric abbreviations to calculate
            round_factor: None for full precision, or an int >= 0 giving the
                number of decimal places for float results
            params: Optional {abbreviation: {keyword: value}}; each inner dict
                is passed as keyword arguments to that metric. Every key must
                appear in metric_names.

        Returns:
            Dictionary of metric abbreviations and their values

        Raises:
            ValueError: unknown or removed metric name, bad round_factor, or
                bad params.
        """
        if isinstance(metric_names, str):
            raise ValueError("metric_names must be a list of abbreviations, not a single string")
        metric_names = list(metric_names)
        registry = MetricRegistry.get_all_metrics()
        for name in metric_names:
            if not isinstance(name, str):
                raise ValueError(f"Metric names must be strings, got {type(name).__name__}.")
            if name in _REMOVED_METRICS:
                raise ValueError(_REMOVED_METRICS[name])
            if name not in registry:
                close = difflib.get_close_matches(str(name), list(registry), n=3)
                hint = f" Close matches: {', '.join(close)}." if close else ""
                raise ValueError(f"Unknown metric {name!r}.{hint}")
        if round_factor is not None and (
                isinstance(round_factor, (bool, np.bool_))
                or not isinstance(round_factor, (int, np.integer))
                or round_factor < 0):
            raise ValueError("round_factor must be None or an integer >= 0")
        if params is None:
            params = {}
        elif not isinstance(params, dict):
            raise ValueError("params must be None or a dict of {abbreviation: dict}")
        for key, kwargs in params.items():
            if key not in metric_names:
                raise ValueError(f"params has a key {key!r} that is not in metric_names")
            if not isinstance(kwargs, dict):
                raise ValueError(f"params[{key!r}] must be a dict of keyword arguments")
            accepted = [
                p.name for p in list(inspect.signature(registry[key].function).parameters.values())[1:]
                if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
            ]
            for keyword in kwargs:
                if keyword not in accepted:
                    raise ValueError(
                        f"{key} does not accept {keyword!r}. "
                        f"Accepted: {', '.join(accepted) if accepted else 'none'}."
                    )

        def _plain(value):
            if isinstance(value, np.floating):
                return float(value)
            if isinstance(value, np.bool_):
                return bool(value)
            if isinstance(value, np.integer):
                return int(value)
            return value

        def _round(value):
            if isinstance(value, tuple):
                return tuple(_round(v) for v in value)
            value = _plain(value)
            if round_factor is not None and isinstance(value, float):
                return round(value, int(round_factor))
            return value

        results = {}
        for name in metric_names:
            value = registry[name].function(self, **params.get(name, {}))
            results[name] = _round(value)
        return results

    def all_metrics(self, round_factor: Optional[int] = None,
                    params: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Calculate all available metrics.

        Metrics that declare requires (REQUIRED_PARAMS) need an argument (EventScores needs a
        threshold, PinballLoss needs alpha), so each is skipped unless params has
        an entry for it, for example params={"EventScores": {"threshold": 5},
        "PinballLoss": {"alpha": 0.9}}. An entry without a valid argument raises
        ValueError.

        Args:
            round_factor: None for full precision, or an int >= 0
            params: Optional {abbreviation: {keyword: value}}

        Returns:
            Dictionary of all metric abbreviations and their values
        """
        names = list(MetricRegistry.get_all_metrics().keys())
        names = [n for n in names if not _spec(n).requires or n in (params or {})]
        return self.get_metrics(names, round_factor, params)

    def print_abbreviations(self, verbose: bool = False) -> None:
        """
        Print available metric abbreviations and their descriptions.
        
        Args:
            verbose: If True, print detailed descriptions
        """
        for abbr, info in MetricRegistry.get_all_metrics().items():
            if verbose:
                print(f"{abbr}: {info.name} - {info.description}")
            else:
                print(f"{abbr}: {info.name}")


_validate_facts(MetricRegistry._facts)

# Snapshot views of the facts, for code that reads one fact for all metrics. They hold the
# metrics registered by this module; a custom metric registered later is not added.
# They are read-only: write facts with MetricRegistry.register(..., best=..., requires=..., ...).
REQUIRED_PARAMS = MappingProxyType({a: f.requires for a, f in MetricRegistry._facts.items() if f.requires})
_BEST_VALUES = MappingProxyType({a: f.best for a, f in MetricRegistry._facts.items() if f.ideal is not None})
_BEST_ZEROS_PER_BIN = MappingProxyType({a: f.per_bin_default for a, f in MetricRegistry._facts.items()
                                        if f.per_bin_default is not None})
_BEST_THEN_COUNT = frozenset(a for a, f in MetricRegistry._facts.items() if f.trailing_count)
_EXEMPT_TUPLE_LENGTHS = MappingProxyType({a: f.nan_length for a, f in MetricRegistry._facts.items()
                                          if f.nan_length is not None})
_DOMAIN_NOTES = MappingProxyType({a: f.domain_note for a, f in MetricRegistry._facts.items()
                                  if f.domain_note is not None})
