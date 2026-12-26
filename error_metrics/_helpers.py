"""Shared numeric helpers, errors and the optional Bottleneck shim used by every metric module."""

import math
import re

import numpy as np


_COMPONENT_NAME = re.compile(r"(.+)\[(\d+)\]")


def split_component(name):
    """Split ``"KGE[2]"`` into ``("KGE", 2)``. A name without brackets gives ``(name, None)``."""
    match = _COMPONENT_NAME.fullmatch(name)
    if match:
        return match.group(1), int(match.group(2))
    return name, None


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
        if _HAS_BOTTLENECK:
            result = func(a, *args, **kwargs)
        else:
            # NumPy warns on overflow and invalid results; bottleneck does not. The inf or NaN is
            # still returned, and the registry turns it into NaN with a MetricWarning.
            with np.errstate(over="ignore", invalid="ignore"):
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


_EPS = float(np.finfo(float).eps)
_LARGE_VALUE = 1e150  # squares of larger values overflow double precision


class MetricWarning(RuntimeWarning):
    """Warning about a metric value that is undefined or set by rule."""

# Report the public class under its historical module path.
MetricWarning.__module__ = "error_metrics.core"


class _Undefined(Exception):
    """Raised inside a metric when its result is undefined for the inputs.

    The reason is a short clause that completes "X is NaN because ...".
    """

    def __init__(self, reason: str, value=None):
        super().__init__(reason)
        self.reason = reason
        # A tuple result with NaN in the undefined components; the edge-case rule returns it.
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
    "FBmean": "FBmean was renamed in 0.2.0. Use FBCH.",
    **{name: f'{name} was removed in 0.2.0. Use get_metrics(["AIndex"], params={{"AIndex": {{"tolerance": {tolerance}}}}}).'
       for name, tolerance in (("A10", 0.1), ("A20", 0.2))},
}

_REMOVED_METHODS = {
    name: f"{name}() was removed in 0.2.0. Use get_metrics([\"NMBF\", \"NMAEF\"]), or the methods nmbf() and nmaef()."
    for name in ("normed_mean_bias_factor", "revised_nmbf")
} | {
    name: f"{name}() was removed in 0.2.0. Use a_index({tolerance})."
    for name, tolerance in (("a10_index", 0.1), ("a20_index", 0.2))
}


def _reject_complex(value, name: str) -> None:
    """Raise _ArgumentError when a numeric argument is a complex number."""
    if isinstance(value, (complex, np.complexfloating)):
        raise _ArgumentError(f"{name} must be a real number, not a complex number")


_SPATIAL_TOO_EXTREME = ("the ratio of the standard deviations (or of the coefficients of variation) is too extreme "
                     "to store the score as a float")
_SKILL_TOO_NEGATIVE = "the skill score is below about -1e308, too large to store as a float"
_RATIO_TOO_LARGE = "the ratio is above about 1e308, too large to store as a float"


def _safe_divide(numerator: float, denominator: float) -> float:
    """Return numerator divided by denominator, or NaN for a zero denominator."""
    if denominator == 0:
        return np.nan
    return numerator / denominator


def _sum_overflows(values, weights=None) -> bool:
    """True when the sum of the absolute values is +inf, that is, it does not fit in a float.

    With ``weights`` (normalised to sum 1) the sum is the weighted one. It is at most the largest absolute
    value, so it cannot overflow for finite data and the answer is False; the test is kept so that the
    weighted and unweighted calls read alike.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        absolute = np.abs(np.asarray(values, dtype=float))
        if weights is not None:
            absolute = weights * absolute
        return bool(np.isinf(np.sum(absolute)))


def _signed_sum_is_zero(values, weights=None) -> bool:
    """True when the sum of signed data is zero up to rounding error (4*sqrt(n)*eps*sum|x|).

    The data are scaled by a power of two first. The scaling is exact, so the decision is the same
    as the unscaled test, and the sums cannot overflow. With ``weights`` (normalised to sum 1) both
    sums are weighted, which tests the weighted mean against the weighted mean of the absolute values; the
    tolerance keeps the raw count n, because it allows for the rounding of n additions.
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return True
    _, exponent = np.frexp(np.max(np.abs(values)))
    scaled = np.ldexp(values, -exponent)
    if weights is None:
        total = np.sum(scaled)
        scale = np.sum(np.abs(scaled))
    else:
        total = np.sum(weights * scaled)
        scale = np.sum(weights * np.abs(scaled))
    return bool(abs(total) <= 4 * np.sqrt(values.size) * _EPS * scale)


def _sum_is_zero(values, weights=None) -> bool:
    """True when the mean is undefined for signed data: the sum is zero up to rounding error, or it overflows.

    An overflowing sum returns True, as before, so the metric stays NaN. The NaN cause names the
    overflow (see ``_undefined_causes``), so the overflow is not reported as a zero mean. ``weights`` are
    the normalised point weights, or None.
    """
    return _sum_overflows(values, weights) or _signed_sum_is_zero(values, weights)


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


def _differences_cancel(mean_diff, mean_abs_diff, n):
    """True where the float sum of the differences pred - obs is zero up to rounding; the one trigger rule of MB.

    The rule is |sum(d)| <= (n + 1) eps sum|d|, the bound on the error of a left-to-right float sum, written on
    the means: |mean(d)| <= (n + 1) eps mean(|d|). It is False when mean(|d|) is 0 (every difference is 0) and when
    either mean or the bound is not finite. The arguments can be numbers or arrays (one entry per group of n pairs).
    """
    with np.errstate(all="ignore"):
        allowance = (n + 1) * _EPS * mean_abs_diff
        return (mean_abs_diff > 0) & np.isfinite(allowance) & np.isfinite(mean_diff) & (np.abs(mean_diff) <= allowance)


_TINY_LIMIT = 2.0 ** -200


def _is_tiny_scale(largest):
    """True where the largest absolute value of the predictions and observations is finite, above 0 and below 2^-200; the one rule of the tiny retry.

    On such data a metric with a ``scale_degree`` is computed on the data multiplied by a power of two (see
    ``_apply_edge_case_rule``), because a square or a product of two values near 2^-518 and below falls into the
    subnormal range and loses digits. Every shortcut that scores a metric without ``_apply_edge_case_rule`` hands
    the data to ``ErrorMetrics`` where this is True. ``largest`` is a number or an array (one entry per group,
    draw or subset).
    """
    if isinstance(largest, float):  # the common case, one value per call: no error state to set
        return 0.0 < largest < _TINY_LIMIT
    with np.errstate(all="ignore"):
        return (largest > 0) & (largest < _TINY_LIMIT)


def _own_exponent(values):
    """The even exponent k that brings the largest absolute value of one series into [0.5, 2) when it is tiny, else 0.

    "Tiny" is ``_is_tiny_scale`` of that series alone. A Pearson correlation does not change when one series is
    multiplied by a positive number, and a standard deviation of ``x * 2 ** k`` times ``2 ** -k`` is the one of ``x``,
    so a series that is tiny next to the other one is multiplied by ``2 ** k`` (exact) before its squares are formed.
    ``values`` holds finite numbers.
    """
    if not values.size:
        return 0
    largest = float(np.max(np.abs(values)))
    if not _is_tiny_scale(largest):
        return 0
    exponent = int(np.frexp(largest)[1])
    return -(exponent if exponent % 2 == 0 else exponent - 1)


_MB_EXACT_RATIO = 2.0 ** 20


def _mb_needs_exact_sum(mean_diff, max_abs_diff, n, mean_abs_diff):
    """True where ``mean_bias`` takes the exactly rounded sum of the differences pred - obs; the one rule of MB.

    Either rule is enough. The float mean of the differences is a poor value when the largest |d| is more than
    ``_MB_EXACT_RATIO`` times |mean(d)|, because each difference near the largest one carries a rounding error that
    the mean of the others does not remove. It is also poor when the float sum is zero up to rounding
    (``_differences_cancel``). The arguments are numbers or arrays (one entry per group of ``n`` pairs). Both
    rules are False when the mean or the largest |d| is not finite, and the first is True for a mean of 0 and a
    largest |d| above 0.

    ``mean_abs_diff`` is a function without arguments that returns the mean of |d|. It is called at most once, and
    only when the second rule can hold where the first does not, which needs (n + 1) eps >= 1 / ``_MB_EXACT_RATIO``,
    so it is not called for ordinary data.
    """
    with np.errstate(all="ignore"):
        usable = np.isfinite(mean_diff) & np.isfinite(max_abs_diff)
        wide = usable & (max_abs_diff > _MB_EXACT_RATIO * np.abs(mean_diff))
        if np.any(usable & ~wide & (max_abs_diff > 0) & (np.abs(mean_diff) <= (n + 1) * _EPS * max_abs_diff)):
            wide = wide | _differences_cancel(mean_diff, mean_abs_diff(), n)
        return wide


def _exact_mean_difference(pred, obs):
    """mean(pred - obs) from one exactly rounded sum, math.fsum of the predictions and the negated observations, or None.

    None when the sum overflows or is not finite, so the caller keeps its float value.
    """
    try:
        total = math.fsum(np.asarray(pred, dtype=float).tolist() + (-np.asarray(obs, dtype=float)).tolist())
    except (OverflowError, ValueError):
        return None
    value = total / len(pred)
    return value if math.isfinite(value) else None


def _accurate_sum(values) -> float:
    """Sum of finite floats with an error of about one rounding of the result, as long as the sum is not much smaller than 1e-16 times the sum of the absolute values.

    Halves the array level by level: each pair is added and the exact rounding error of the addition (TwoSum,
    Knuth 1969) is kept. The errors are added at the end, so the rounding errors of a plain sum (np.sum) do not build up.
    Costs about 6 ms per million values.
    """
    v = np.asarray(values, dtype=float)
    errors = []
    while v.size > 1:
        half = v.size // 2
        a, b = v[:half], v[half:2 * half]
        s = a + b
        t = s - a
        errors.append(float(np.sum((a - (s - t)) + (b - t))))
        v = s if v.size % 2 == 0 else np.append(s, v[-1])
    return math.fsum([float(v[0]) if v.size else 0.0] + errors)


def _std(x: np.ndarray, mean: float) -> float:
    """Population standard deviation by the two-pass formula."""
    return np.sqrt(bn.nanmean((x - mean) ** 2))
