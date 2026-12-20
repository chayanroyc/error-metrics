"""Bootstrap intervals for ``ErrorMetrics.get_metrics(ci=...)`` (private module).

The caller supplies ``evaluate(idx)``, which returns the metric values (one per target) on the
kept pairs at the integer indices ``idx``. This module draws the resamples, counts the undefined
values and forms the interval. It imports only ``_helpers``, so ``core`` can import it.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, ndtri

from ._helpers import _MB_EXACT_RATIO, _differences_cancel, _is_tiny_scale, _mb_needs_exact_sum, _mean

UNDEFINED_SHARE_WARNING = 0.10  # warn when more than this share of resamples is undefined for a value

# Metrics that are a (weighted) mean of one number per pair. ``mean_jackknife`` gives their leave-one-out values in O(N).
MEAN_JACKKNIFE_BASES = frozenset({"MB", "MAE", "MAGE", "CRPS", "MSE", "RMSE"})
_LARGEST_SUM = 1e300       # a sum of the absolute terms above this might overflow, so the retry paths decide
_SMALLEST_WEIGHT = 1e-300  # a normalised weight below this might be dropped when the weights are scaled again
_MIN_RESOLUTION = 1e9      # the spread of the leave-one-out values must exceed this many roundings of the mean


@dataclass(frozen=True)
class Interval:
    """The interval of one value. ``n_undefined`` counts the resamples in which the value was undefined."""

    low: float
    high: float
    n_undefined: int


def percentile_bounds(values, level):
    """(low, high) at the two tails of ``level`` from the finite values, or (nan, nan) when none is finite."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.nan, np.nan
    return (float(np.quantile(finite, (1 - level) / 2)),
            float(np.quantile(finite, (1 + level) / 2)))


def _unit_scaled(values):
    """``values`` times a power of two, so that the largest absolute value is in [0.5, 1). All zeros stay zeros."""
    top = np.max(np.abs(values))
    if not (top > 0 and np.isfinite(top)):
        return values
    return np.ldexp(values, -int(np.frexp(top)[1]))


def acceleration(jackknife):
    """Acceleration a of the BCa method: the skewness of the leave-one-out values, Efron's formula with the 1/6 factor.

    a does not change when the values are multiplied by a positive constant, so the values are scaled by powers
    of two (exact in floating point) before the sums, and no sum or power overflows or underflows. The result is
    NaN only when a value is not finite.
    """
    jackknife = np.asarray(jackknife, dtype=np.float64)
    if jackknife.size == 0:
        return 0.0
    if np.all(jackknife == jackknife[0]):
        return 0.0  # equal values have no skew; their rounded mean may differ from them, so test equality first
    with np.errstate(all="ignore"):
        scaled = _unit_scaled(jackknife)
        d = _unit_scaled(scaled.mean() - scaled)
        # Equal leave-one-out values have no skew, so the acceleration is 0.
        if np.max(np.abs(d)) == 0:
            return 0.0
        return float(np.sum(d ** 3) / (6 * np.sum(d ** 2) ** 1.5))


def _leave_one_out_means(terms, weights):
    """Mean of ``terms`` with each term left out in turn, in O(N).

    The sum of the terms before and after term i is added, so no leave-one-out sum is the difference of two
    large sums. With ``weights`` the mean is sum(w x) / sum(w) over the pairs that remain.
    """
    def around(values):
        before = np.concatenate(([0.0], np.cumsum(values)[:-1]))
        after = np.concatenate((np.cumsum(values[::-1])[::-1][1:], [0.0]))
        return before + after

    if weights is None:
        return around(terms) / (terms.size - 1)
    return around(weights * terms) / around(weights)


def mean_jackknife(base, predictions, observations, weights=None):
    """The delete-1 jackknife values of a metric that is a mean of one number per pair, or None when not valid.

    ``base`` is one of ``MEAN_JACKKNIFE_BASES``. The term of a pair is pred - obs for MB, |pred - obs| for MAE, MAGE
    and CRPS, and (pred - obs) ** 2 for MSE and RMSE, which then takes the square root. ``predictions``,
    ``observations`` and ``weights`` (normalised, or None for equal weights) are the pairs that remain after the
    invalid pairs and the pairs of weight 0 are removed. The result has one value per pair: the metric on the other
    pairs, which equals the slow jackknife up to rounding.

    None means that the jackknife must be computed by evaluating the metric on each subset: fewer than 3 pairs,
    a sample or a subset without its largest pair whose largest value is tiny (``_is_tiny_scale``),
    a term, a sum of the terms or a weight that is not safe from overflow or underflow, or leave-one-out values
    that differ by less than ``_MIN_RESOLUTION`` roundings of the mean. In the last case a leave-one-out value is
    no more exact than its rounding error, and the slow path rounds differently.
    """
    n = predictions.size
    if base not in MEAN_JACKKNIFE_BASES or n < 3:
        return None
    if weights is not None and not weights.min() >= _SMALLEST_WEIGHT:
        return None
    with np.errstate(all="ignore"):
        difference = predictions - observations
        terms = difference if base == "MB" else np.abs(difference) if base in ("MAE", "MAGE", "CRPS") else difference ** 2
        if not np.all(np.isfinite(terms)):
            return None
        magnitude = np.abs(terms)
        size = float(np.sum(magnitude)) / n if weights is None else float(np.sum(weights * magnitude))
        if not size * n < _LARGEST_SUM:
            return None
        # A sample, or a subset without its largest pair, whose largest value is tiny is scored by ErrorMetrics on scaled data.
        largest = np.maximum(np.abs(predictions), np.abs(observations))
        top = int(np.argmax(largest))
        second = np.partition(largest, n - 2)[n - 2]
        if _is_tiny_scale(largest[top]) or _is_tiny_scale(second):
            return None
        if base == "MB" and weights is None and _mb_needs_exact_sum(_mean(terms), magnitude.max(), n, lambda: _mean(magnitude)):
            return None  # mean_bias takes its value from the exactly rounded sum here, so the subsets are scored one by one
        if terms.min() == terms.max():  # equal terms leave every subset the same, so the acceleration is 0
            return np.full(n, np.sqrt(terms[0]) if base == "RMSE" else terms[0])
        values = _leave_one_out_means(terms, weights)
        if not np.all(np.isfinite(values)):
            return None
        if base == "MB" and weights is None:
            # A subset can meet the rule of mean_bias when the full data does not. The fast and the slow sums of a
            # subset differ by up to twice the rounding bound, so a subset within 4 times the bound of either part of
            # the rule is scored one by one. The largest |term| of the subset without pair i is the second largest
            # when pair i holds the largest.
            if np.any(_differences_cancel(values, 4 * _leave_one_out_means(magnitude, None), n - 1)):
                return None
            top = int(np.argmax(magnitude))
            largest_without = np.full(n, magnitude[top])
            largest_without[top] = np.partition(magnitude, n - 2)[n - 2]
            if np.any(largest_without > _MB_EXACT_RATIO / 4 * np.abs(values)):
                return None
        if not float(values.max() - values.min()) > _MIN_RESOLUTION * np.finfo(float).eps * size:
            return None
        if base == "RMSE":
            if values.min() < 0:
                return None
            values = np.sqrt(values)
    return values


def bca_bounds(values, point, jackknife, level):
    """(low, high, note) by the bias-corrected and accelerated method of Efron (1987).

    ``values`` are the resampled values, ``point`` the value on the full data and ``jackknife`` the
    leave-one-out values. z0 is the normal quantile of the share of resamples below ``point``, with
    resamples equal to ``point`` counted half. The
    acceleration a is the skewness of the jackknife values, Efron's formula with the 1/6 factor. The
    limits are the percentiles at Phi(z0 + (z0 + z) / (1 - a (z0 + z))) for z the normal quantiles of
    the two tails. A note explains each case that gives NaN.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.nan, np.nan, "the value is undefined in every resample"
    if not np.all(np.isfinite(jackknife)):
        return np.nan, np.nan, "a leave-one-out value is undefined"
    # Ties count half, as in scipy: resamples equal to the estimate do not move the correction.
    share = (np.count_nonzero(finite < point) + 0.5 * np.count_nonzero(finite == point)) / finite.size
    if share <= 0 or share >= 1:
        return np.nan, np.nan, "every resample lies on one side of the estimate, so the bias correction is undefined"
    z0 = float(ndtri(share))
    a = acceleration(jackknife)
    if not (np.isfinite(z0) and np.isfinite(a)):
        return np.nan, np.nan, "the acceleration could not be computed"
    limits = []
    for z in (ndtri((1 - level) / 2), ndtri((1 + level) / 2)):
        denominator = 1 - a * (z0 + z)
        if denominator <= 0:
            return np.nan, np.nan, "the acceleration is too large for a limit to be defined"
        limits.append(float(ndtr(z0 + (z0 + z) / denominator)))
    if not all(0 <= limit <= 1 for limit in limits):  # also false for NaN
        return np.nan, np.nan, "a limit of the interval could not be computed"
    return (float(np.quantile(finite, limits[0])), float(np.quantile(finite, limits[1])), None)


def _join(names):
    """'A', 'A and B' or 'A, B and C'."""
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def interval_table(points, evaluate, sampler, rng, n_boot, level, method, n_kept, labels, fast_jackknife=None):
    """Intervals for every target, and the notes for the cases that gave none.

    ``points`` holds the value of each target on the full data, ``labels`` its name. For ``method="bca"``,
    ``fast_jackknife`` maps the index of a target to its leave-one-out values when they are known without
    evaluating the metric on each subset. The jackknife loop then calls ``evaluate(idx, left)``, where ``left``
    lists the other targets, and ``evaluate`` computes only those. Without a known target it calls ``evaluate(idx)``.
    Returns (list of Interval, list of notes, list of labels whose undefined share is above the warning level).
    """
    n_targets = len(points)
    draws = np.full((n_boot, n_targets), np.nan)
    for b in range(n_boot):
        draws[b] = evaluate(sampler(rng))
    jackknife = None
    if method == "bca":
        jackknife = np.full((n_kept, n_targets), np.nan)
        known = fast_jackknife or {}
        for t, column in known.items():
            jackknife[:, t] = column
        left = [t for t in range(n_targets) if t not in known]
        everything = np.arange(n_kept)
        if not known:
            for i in range(n_kept):
                jackknife[i] = evaluate(np.delete(everything, i))
        elif left:
            for i in range(n_kept):
                jackknife[i, left] = evaluate(np.delete(everything, i), left)[left]
    intervals, notes, too_many, undefined = [], [], [], {}
    for t in range(n_targets):
        column = draws[:, t]
        n_undefined = int(np.isnan(column).sum())
        if not np.isfinite(points[t]):
            intervals.append(Interval(np.nan, np.nan, n_undefined))
            notes.append(f"{labels[t]} is undefined for the full data, so it has no interval.")
            continue
        if method == "bca":
            low, high, why = bca_bounds(column, points[t], jackknife[:, t], level)
            if why is not None:
                notes.append(f"{labels[t]}: no BCa interval, {why}. Use method='percentile'.")
        else:
            low, high = percentile_bounds(column, level)
        intervals.append(Interval(float(low), float(high), n_undefined))
        if n_undefined:
            undefined.setdefault(n_undefined, []).append(labels[t])
            if n_undefined / n_boot > UNDEFINED_SHARE_WARNING:
                too_many.append(labels[t])
    for count, names in undefined.items():  # one note per count, so tied values share a line
        if count == n_boot:
            notes.append(f"Undefined in every resample: {_join(names)}. Their intervals are NaN.")
        else:
            notes.append(f"Undefined in {count} of {n_boot} resamples: {_join(names)}. Their intervals use the other "
                         f"{n_boot - count} resamples.")
    return intervals, notes, too_many
